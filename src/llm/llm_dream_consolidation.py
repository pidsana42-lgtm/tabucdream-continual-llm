"""Follow-up Real-LLM experiment on SmolLM2-135M: True Generative Dreaming (Sleep Consolidation).

Tests the exact root-cause fix discovered from Round 1 on SmolLM2-135M:
  - Round 1 showed SelfGen-KL-MSE cut WikiText PPL collapse by 85% (46.66 -> 36.46) and protected
    pretrained World QA (93.1% vs 86.2%), BUT achieved dreams=0 on prior added cohorts because
    prompt-masking prevented the LLM from generating previously learned entity names.
  - Round 2 trains on full factual sentences (or unmasked entity+answer) so bare relation cues
    spontaneously elicit old added facts during data-free self-replay ("Generative Dreaming"),
    and compares FullFFN vs MidFFN (freezing final output layers) against an Oracle Replay ceiling.
"""
import argparse, csv, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

import llm_continual_study as L


def make_full_sentence_tensors(tok, cohort):
    """Unmasked factual sentence training (only pad masked) + extra weight on answer tokens,
    so the model learns BOTH P(entity | relation_cue) for generative dreaming AND P(answer | entity, relation).
    """
    pairs = []
    for f in cohort:
        for pr in f['seen_prompts']:
            pairs.append((pr, f" {f['value']}."))
    full_ids, ans_labels, all_labels = [], [], []
    for pr, an in pairs:
        p_ids = tok.encode(pr, add_special_tokens=False)
        a_ids = tok.encode(an, add_special_tokens=False)
        seq = p_ids + a_ids
        full_ids.append(seq)
        ans_labels.append([-100] * len(p_ids) + a_ids)
        # Unmask all tokens after the first 2 tokens so bare cue -> entity -> answer is learned
        all_labels.append([-100] * min(2, len(p_ids)) + seq[min(2, len(p_ids)):])
    ml = max(len(z) for z in full_ids)
    x = torch.full((len(pairs), ml), tok.pad_token_id, dtype=torch.long)
    y_ans = torch.full((len(pairs), ml), -100, dtype=torch.long)
    y_all = torch.full((len(pairs), ml), -100, dtype=torch.long)
    mask = torch.zeros((len(pairs), ml), dtype=torch.long)
    for i, (fi, la, ll) in enumerate(zip(full_ids, ans_labels, all_labels)):
        x[i, :len(fi)] = torch.tensor(fi)
        y_ans[i, :len(la)] = torch.tensor(la)
        y_all[i, :len(ll)] = torch.tensor(ll)
        mask[i, :len(fi)] = 1
    return x, y_ans, y_all, mask


@torch.no_grad()
def generate_dream_probes(model, tok, device, n_general=48, n_dream=96, max_new_tokens=18, seed=0):
    """Data-free generative dreaming from bare schema prefixes + generic English starters."""
    model.eval()
    torch.manual_seed(seed)
    # Bare schema cues (ZERO entity names stored!)
    dream_cues = [
        'The home city of',
        'The academic specialty of',
        'The musical instrument played by',
        'The favorite sport of',
    ]
    prompts = []
    for i in range(n_general):
        prompts.append(L.GENERAL_STARTERS[i % len(L.GENERAL_STARTERS)])
    for i in range(n_dream):
        prompts.append(dream_cues[i % len(dream_cues)])

    old_side = tok.padding_side
    tok.padding_side = 'left'
    all_ids, all_masks, all_logits, texts = [], [], [], []
    bs = 24
    for i in range(0, len(prompts), bs):
        bp = prompts[i:i + bs]
        inp = tok(bp, return_tensors='pt', padding=True).to(device)
        in_len = inp['input_ids'].shape[1]
        gen = model.generate(
            **inp, max_new_tokens=max_new_tokens, do_sample=True,
            temperature=0.85, top_p=0.92, pad_token_id=tok.eos_token_id,
        )
        gen_mask = torch.ones((gen.shape[0], gen.shape[1] - in_len), dtype=torch.long, device=device)
        full_mask = torch.cat([inp['attention_mask'], gen_mask], dim=1)
        logits = model(input_ids=gen, attention_mask=full_mask).logits.detach().to(torch.bfloat16).cpu()
        all_ids.append(gen.cpu())
        all_masks.append(full_mask.cpu())
        all_logits.append(logits)
        for row_ids in gen:
            texts.append(tok.decode(row_ids, skip_special_tokens=True))
    tok.padding_side = old_side

    max_len = max(x.shape[1] for x in all_ids)
    V = all_logits[0].shape[-1]
    N = len(prompts)
    pad_ids = torch.full((N, max_len), tok.pad_token_id, dtype=torch.long)
    pad_masks = torch.zeros((N, max_len), dtype=torch.long)
    pad_logits = torch.zeros((N, max_len, V), dtype=torch.bfloat16)
    pos = 0
    for ids_c, m_c, l_c in zip(all_ids, all_masks, all_logits):
        b, Llen = ids_c.shape
        pad_ids[pos:pos + b, :Llen] = ids_c
        pad_masks[pos:pos + b, :Llen] = m_c
        pad_logits[pos:pos + b, :Llen] = l_c
        pos += b
    return pad_ids, pad_masks, pad_logits, texts


@torch.no_grad()
def build_oracle_probes(model, tok, device, prev_cohorts, n_general=48, seed=0):
    """Upper-bound oracle ceiling: exact old cohort sentences + general self-gen."""
    p_ids, p_masks, p_logits, texts = generate_dream_probes(model, tok, device, n_general=n_general, n_dream=0, seed=seed)
    if not prev_cohorts:
        return p_ids, p_masks, p_logits, texts
    old_sents = [f"{pr} {f['value']}." for coh in prev_cohorts for f in coh for pr in f['seen_prompts']]
    tok.padding_side = 'right'
    all_ids, all_masks, all_logits = [p_ids], [p_masks], [p_logits]
    for i in range(0, len(old_sents), 32):
        inp = tok(old_sents[i:i + 32], return_tensors='pt', padding=True).to(device)
        logits = model(**inp).logits.detach().to(torch.bfloat16).cpu()
        all_ids.append(inp['input_ids'].cpu())
        all_masks.append(inp['attention_mask'].cpu())
        all_logits.append(logits)
    max_len = max(x.shape[1] for x in all_ids)
    V = all_logits[0].shape[-1]
    N = sum(x.shape[0] for x in all_ids)
    pad_ids = torch.full((N, max_len), tok.pad_token_id, dtype=torch.long)
    pad_masks = torch.zeros((N, max_len), dtype=torch.long)
    pad_logits = torch.zeros((N, max_len, V), dtype=torch.bfloat16)
    pos = 0
    for ids_c, m_c, l_c in zip(all_ids, all_masks, all_logits):
        b, Llen = ids_c.shape
        pad_ids[pos:pos + b, :Llen] = ids_c
        pad_masks[pos:pos + b, :Llen] = m_c
        pad_logits[pos:pos + b, :Llen] = l_c
        pos += b
    return pad_ids, pad_masks, pad_logits, texts + old_sents


DREAM_METHODS = {
    'Dream-FullFFN-KLMSE': dict(
        layers=(0, 30), oracle=False, distill='kl_mse', distill_w=12.0,
        n_general=48, n_dream=96, steps=60, lr=8e-5, anc_l2=0.05, lm_w=0.5,
    ),
    'Dream-MidFFN-KLMSE': dict(
        layers=(6, 24), oracle=False, distill='kl_mse', distill_w=12.0,
        n_general=48, n_dream=96, steps=60, lr=1e-4, anc_l2=0.05, lm_w=0.5,
    ),
    'OracleReplay-FullFFN-KLMSE': dict(
        layers=(0, 30), oracle=True, distill='kl_mse', distill_w=12.0,
        n_general=48, n_dream=0, steps=60, lr=8e-5, anc_l2=0.05, lm_w=0.0,
    ),
}


def run_dream(args):
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(L.MODEL_NAME, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ds = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')
    wikitext_paras = [t.strip() for t in ds['text'] if len(t.strip()) > 160][:40]
    cohorts = L.build_cohorts(seed=args.seed, n_cohorts=4, per_rel_per_cohort=5)

    base_cpu = AutoModelForCausalLM.from_pretrained(L.MODEL_NAME, local_files_only=True, dtype=torch.float32)
    base_state = {k: v.clone() for k, v in base_cpu.state_dict().items()}
    total_params = sum(p.numel() for p in base_cpu.parameters())
    init_ffn_ref = {n: p.detach().double().clone() for n, p in base_cpu.named_parameters() if '.mlp.' in n}

    model = base_cpu.to(device)
    base_eval = L.eval_all(model, tok, cohorts, 0, wikitext_paras, device)
    base_wnorm, _ = L.ffn_weight_stats(model, init_ffn_ref)

    rows = []
    sample_dreams = {}
    for mode in args.modes:
        cfg = DREAM_METHODS[mode]
        model.load_state_dict(base_state)
        rows.append(dict(
            mode=mode, phase=0, params=total_params,
            probe_count=0, dream_old_entity_hits=0, dream_total_prev=0,
            gen_seconds=0.0, train_seconds=0.0,
            ffn_wnorm=base_wnorm, rel_drift=0.0,
            **base_eval,
        ))
        L.save_csv(out / 'runs.csv', rows)

        lo, hi = cfg['layers']
        for phase in range(1, 5):
            coh = cohorts[phase - 1]
            t0 = time.perf_counter()
            if cfg['oracle']:
                p_ids, p_masks, p_logits, dream_texts = build_oracle_probes(
                    model, tok, device, cohorts[:phase - 1], n_general=cfg['n_general'], seed=args.seed * 100 + phase * 17
                )
            else:
                p_ids, p_masks, p_logits, dream_texts = generate_dream_probes(
                    model, tok, device, n_general=cfg['n_general'], n_dream=cfg['n_dream'],
                    max_new_tokens=18, seed=args.seed * 100 + phase * 17
                )
            gen_sec = time.perf_counter() - t0
            prev_names = [f['name'] for c_prev in cohorts[:phase - 1] for f in c_prev]
            joined = '\n'.join(dream_texts).lower()
            dream_hits = sum(1 for nm in prev_names if nm.lower() in joined)
            if not cfg['oracle'] and phase == 4:
                sample_dreams[mode] = dream_texts[-12:]

            for p in model.parameters():
                p.requires_grad_(False)
            ffn_params = []
            w_prev = {}
            for n, p in model.named_parameters():
                if '.mlp.' in n:
                    # layer index in 'model.layers.<idx>.mlp...'
                    parts = n.split('.')
                    lidx = int(parts[2])
                    if lo <= lidx < hi:
                        p.requires_grad_(True)
                        ffn_params.append((n, p))
                        if cfg['anc_l2'] > 0.0:
                            w_prev[n] = p.detach().clone()

            opt = torch.optim.AdamW([p for _, p in ffn_params], lr=cfg['lr'], weight_decay=0.0)
            tx, ty_ans, ty_all, tm = make_full_sentence_tensors(tok, coh)
            N_tr = tx.shape[0]
            rng_tr = torch.Generator().manual_seed(args.seed + phase * 1000)

            model.train()
            t0 = time.perf_counter()
            steps = cfg['steps']
            for step in range(steps):
                lr_now = cfg['lr'] * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
                for pg in opt.param_groups:
                    pg['lr'] = lr_now
                opt.zero_grad(set_to_none=True)
                idx = torch.randint(N_tr, (16,), generator=rng_tr)
                bx = tx[idx].to(device)
                by_a = ty_ans[idx].to(device)
                by_all = ty_all[idx].to(device)
                bm = tm[idx].to(device)
                out_new = model(input_ids=bx, attention_mask=bm).logits
                ce_ans = F.cross_entropy(out_new[:, :-1].reshape(-1, out_new.size(-1)), by_a[:, 1:].reshape(-1), ignore_index=-100)
                loss = ce_ans
                if cfg['lm_w'] > 0.0:
                    ce_all = F.cross_entropy(out_new[:, :-1].reshape(-1, out_new.size(-1)), by_all[:, 1:].reshape(-1), ignore_index=-100)
                    loss = loss + cfg['lm_w'] * ce_all

                pidx = torch.randint(p_ids.shape[0], (12,), generator=rng_tr)
                px = p_ids[pidx].to(device)
                pm = p_masks[pidx].to(device)
                ptl = p_logits[pidx].to(device, dtype=torch.float32)
                psl = model(input_ids=px, attention_mask=pm).logits
                dl = L.compute_distill(psl, ptl, pm, cfg['distill'])
                loss = loss + cfg['distill_w'] * dl

                if cfg['anc_l2'] > 0.0:
                    anc = sum((p - w_prev[n]).square().mean() for n, p in ffn_params)
                    loss = loss + cfg['anc_l2'] * anc

                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for _, p in ffn_params], 1.0)
                opt.step()

            if device.type == 'mps':
                torch.mps.synchronize()
            tr_sec = time.perf_counter() - t0
            del w_prev, p_logits
            if device.type == 'mps':
                torch.mps.empty_cache()

            wnorm, drift = L.ffn_weight_stats(model, init_ffn_ref)
            ev = L.eval_all(model, tok, cohorts, phase, wikitext_paras, device)
            row = dict(
                mode=mode, phase=phase, params=total_params,
                probe_count=p_ids.shape[0],
                dream_old_entity_hits=dream_hits, dream_total_prev=len(prev_names),
                gen_seconds=gen_sec, train_seconds=tr_sec,
                ffn_wnorm=wnorm, rel_drift=drift,
                **ev,
            )
            rows.append(row)
            L.save_csv(out / 'runs.csv', rows)
            print(
                f"{mode:26s} ph={phase} | c0={ev['c0_seen']:5.1f} c1={ev['c1_seen']:5.1f} "
                f"c2={ev['c2_seen']:5.1f} c3={ev['c3_seen']:5.1f} | "
                f"joint={ev['joint_seen']:5.1f}% held={ev['joint_held']:5.1f}% | "
                f"worldQA={ev['world_qa']:5.1f}% PPL={ev['wikitext_ppl']:6.2f} "
                f"dreams={dream_hits}/{len(prev_names)} tr={tr_sec:.1f}s",
                flush=True,
            )

    (out / 'sample_dreams.json').write_text(json.dumps(sample_dreams, indent=2))
    print('DREAM CONSOLIDATION STUDY DONE!', flush=True)
    os._exit(0)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--modes', nargs='+', default=list(DREAM_METHODS.keys()))
    p.add_argument('--out', type=Path, default=Path('results/dream'))
    run_dream(p.parse_args())
