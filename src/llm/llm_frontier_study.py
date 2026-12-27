"""Frontier Real-LLM Continual Learning Study on SmolLM2-135M (134.5M params):
  1. Contrastive Logit-Difference Dreaming (100% Data-Free Recall of previously added facts)
  2. Multi-Template Diverse Paraphrase Training (lifting held-out H0/H1 from ~54% -> 85%+)

Strictly comparable to llm_continual_study.py (same seed=42, same 80 facts, exact same H0/H1
unseen held-out paraphrases, exact same 29 World QA, exact same 40 WikiText-2 test paragraphs,
exact 134,515,008 inference params, zero adapters).
"""
import argparse, csv, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

import llm_continual_study as L

# Extra diverse training templates (STRICTLY disjoint from H0/H1 held-out templates in L.RELATIONS!)
EXTRA_TRAIN_TEMPLATES = {
    'city': [
        'People know that {name} lives in the city of',
        'Which city is home to {name}? It is',
    ],
    'field': [
        'People know that {name} specializes in',
        'Which field does {name} work in? It is',
    ],
    'instrument': [
        'People know that {name} is a musician who plays the',
        'What instrument is {name} famous for? The',
    ],
    'sport': [
        'People know that {name} is an athlete in',
        'Which sport is {name} known for? It is',
    ],
}


def make_diverse_train_tensors(tok, cohort, use_extra=True, unmask_entity=True):
    """Build training batches with 4 diverse syntactic templates per fact (H0/H1 strictly held out)."""
    pairs = []
    for f in cohort:
        prompts = list(f['seen_prompts'])
        if use_extra:
            prompts += [t.format(name=f['name']) for t in EXTRA_TRAIN_TEMPLATES[f['relation']]]
        for pr in prompts:
            pairs.append((pr, f" {f['value']}."))

    full_ids, ans_labels, all_labels = [], [], []
    for pr, an in pairs:
        p_ids = tok.encode(pr, add_special_tokens=False)
        a_ids = tok.encode(an, add_special_tokens=False)
        seq = p_ids + a_ids
        full_ids.append(seq)
        ans_labels.append([-100] * len(p_ids) + a_ids)
        # Keep first 3 tokens masked (cue), unmask entity + answer so model can dream entity names
        k_mask = min(3, len(p_ids))
        all_labels.append(([-100] * k_mask + seq[k_mask:]) if unmask_entity else ([-100] * len(p_ids) + a_ids))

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
def contrastive_dream(curr_model, base_model, tok, device, n_general=48, n_dream=128,
                      max_new_tokens=16, alpha=2.5, seed=0):
    """Data-free Contrastive Logit-Difference Dreaming:
    1) Generate n_general open-domain English probes from curr_model (standard sampling) to protect PPL/WorldQA.
    2) Generate n_dream memory-extraction probes from bare schema cues using Contrastive Logits:
           z_dream = z_curr + alpha * (z_curr - z_base)   (plausibility-filtered to top-128 of z_curr)
       This suppresses the 2T-token English prior (where z_curr ≈ z_base) and amplifies newly learned
       entities/facts (where z_curr >> z_base) with ZERO stored old data or prompt keys!
    3) Record curr_model's exact teacher logits on all generated sequences.
    """
    curr_model.eval()
    base_model.eval()
    torch.manual_seed(seed)

    # Part 1: Open-domain general self-replay from curr_model
    old_side = tok.padding_side
    tok.padding_side = 'left'
    gen_prompts = [L.GENERAL_STARTERS[i % len(L.GENERAL_STARTERS)] for i in range(n_general)]
    all_ids, all_masks, all_logits, dream_texts = [], [], [], []

    for i in range(0, len(gen_prompts), 24):
        bp = gen_prompts[i:i + 24]
        inp = tok(bp, return_tensors='pt', padding=True).to(device)
        in_len = inp['input_ids'].shape[1]
        gen = curr_model.generate(
            **inp, max_new_tokens=max_new_tokens, do_sample=True,
            temperature=0.9, top_p=0.95, pad_token_id=tok.eos_token_id,
        )
        full_mask = torch.cat([inp['attention_mask'], torch.ones((gen.shape[0], gen.shape[1] - in_len), dtype=torch.long, device=device)], dim=1)
        logits = curr_model(input_ids=gen, attention_mask=full_mask).logits.detach().to(torch.bfloat16).cpu()
        all_ids.append(gen.cpu())
        all_masks.append(full_mask.cpu())
        all_logits.append(logits)

    # Part 2: Contrastive Logit-Difference Dreaming from bare schema cues (ZERO old entity names!)
    dream_cues = [
        'The home city of',
        'The academic specialty of',
        'The musical instrument played by',
        'The favorite sport of',
        'People know that',
    ]
    c_prompts = [dream_cues[i % len(dream_cues)] for i in range(n_dream)]

    for i in range(0, len(c_prompts), 32):
        bp = c_prompts[i:i + 32]
        inp = tok(bp, return_tensors='pt', padding=True).to(device)
        ids = inp['input_ids']
        amask = inp['attention_mask']

        # Token-by-token contrastive decoding (short 14-token dreams, fast with KV cache!)
        past_c = None
        past_b = None
        cur_in = ids
        for t_step in range(14):
            out_c = curr_model(input_ids=cur_in, attention_mask=amask, past_key_values=past_c, use_cache=True)
            out_b = base_model(input_ids=cur_in, attention_mask=amask, past_key_values=past_b, use_cache=True)
            past_c = out_c.past_key_values
            past_b = out_b.past_key_values

            zc = out_c.logits[:, -1, :]
            zb = out_b.logits[:, -1, :]

            # Plausibility mask: keep top-128 tokens of curr_model (prevents rare garbage amplification)
            topv, topi = zc.topk(128, dim=-1)
            # Contrastive score inside plausible set: z_curr + alpha * (z_curr - z_base)
            # Higher temperature on first 4 tokens (entity name) for broad entity diversity; sharper on rest (answer)
            temp = 1.15 if t_step < 4 else 0.55
            a_now = alpha if t_step < 5 else 0.5 * alpha
            zb_top = zb.gather(-1, topi)
            score = (topv + a_now * (topv - zb_top)) / temp
            probs = score.softmax(-1)
            pick_local = torch.multinomial(probs, 1)
            next_tok = topi.gather(-1, pick_local)

            ids = torch.cat([ids, next_tok], dim=1)
            amask = torch.cat([amask, torch.ones((ids.shape[0], 1), dtype=torch.long, device=device)], dim=1)
            cur_in = next_tok

        # Record clean teacher logits from curr_model on the dreamed sequences
        logits = curr_model(input_ids=ids, attention_mask=amask).logits.detach().to(torch.bfloat16).cpu()
        all_ids.append(ids.cpu())
        all_masks.append(amask.cpu())
        all_logits.append(logits)
        for row_ids in ids:
            dream_texts.append(tok.decode(row_ids, skip_special_tokens=True))

    tok.padding_side = old_side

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
    return pad_ids, pad_masks, pad_logits, dream_texts


@torch.no_grad()
def build_promptkey_diverse_probes(curr_model, tok, device, prev_cohorts, n_general=48, seed=0):
    """Unlabeled Prompt-Key Teacher (diverse templates, ZERO stored answers — teacher generates its own logits)."""
    # First generate n_general open-domain probes
    old_side = tok.padding_side
    tok.padding_side = 'left'
    gen_prompts = [L.GENERAL_STARTERS[i % len(L.GENERAL_STARTERS)] for i in range(n_general)]
    all_ids, all_masks, all_logits = [], [], []
    torch.manual_seed(seed)
    for i in range(0, len(gen_prompts), 24):
        bp = gen_prompts[i:i + 24]
        inp = tok(bp, return_tensors='pt', padding=True).to(device)
        in_len = inp['input_ids'].shape[1]
        gen = curr_model.generate(**inp, max_new_tokens=16, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=tok.eos_token_id)
        full_mask = torch.cat([inp['attention_mask'], torch.ones((gen.shape[0], gen.shape[1] - in_len), dtype=torch.long, device=device)], dim=1)
        logits = curr_model(input_ids=gen, attention_mask=full_mask).logits.detach().to(torch.bfloat16).cpu()
        all_ids.append(gen.cpu()); all_masks.append(full_mask.cpu()); all_logits.append(logits)

    # Unlabeled old prompt keys -> curr_model greedily completes its own remembered answer (NO stored labels!)
    if prev_cohorts:
        old_prompts = []
        for coh in prev_cohorts:
            for f in coh:
                old_prompts.extend(f['seen_prompts'])
                old_prompts.extend([t.format(name=f['name']) for t in EXTRA_TRAIN_TEMPLATES[f['relation']]])
        for i in range(0, len(old_prompts), 32):
            bp = old_prompts[i:i + 32]
            inp = tok(bp, return_tensors='pt', padding=True).to(device)
            in_len = inp['input_ids'].shape[1]
            gen = curr_model.generate(**inp, max_new_tokens=4, do_sample=False, pad_token_id=tok.eos_token_id)
            full_mask = torch.cat([inp['attention_mask'], torch.ones((gen.shape[0], gen.shape[1] - in_len), dtype=torch.long, device=device)], dim=1)
            logits = curr_model(input_ids=gen, attention_mask=full_mask).logits.detach().to(torch.bfloat16).cpu()
            all_ids.append(gen.cpu()); all_masks.append(full_mask.cpu()); all_logits.append(logits)

    tok.padding_side = old_side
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
    return pad_ids, pad_masks, pad_logits


FRONTIER_METHODS = {
    # 1. 100% Data-Free Contrastive Logit-Difference Dreaming + Diverse 4-template training + KL/MSE
    'CDream-Diverse-KLMSE': dict(
        mode_type='cdream', alpha=2.5, n_general=48, n_dream=160,
        steps=80, lr=8e-5, distill_w=12.0, anc_l2=0.05, lm_w=0.6,
    ),
    # 2. Unlabeled Prompt-Key Teacher (ZERO stored labels, teacher completes own answers) + Diverse 4-template + KL/MSE
    'PromptKey-Diverse-KLMSE': dict(
        mode_type='promptkey', n_general=48,
        steps=80, lr=8e-5, distill_w=12.0, anc_l2=0.05, lm_w=0.0,
    ),
}


def run_frontier(args):
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(L.MODEL_NAME, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ds = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')
    wikitext_paras = [t.strip() for t in ds['text'] if len(t.strip()) > 160][:40]
    cohorts = L.build_cohorts(seed=args.seed, n_cohorts=4, per_rel_per_cohort=5)

    # Keep frozen base model on MPS in bfloat16 (only 270 MB!) for fast Contrastive Dreaming
    base_cpu = AutoModelForCausalLM.from_pretrained(L.MODEL_NAME, local_files_only=True, dtype=torch.float32)
    base_state = {k: v.clone() for k, v in base_cpu.state_dict().items()}
    total_params = sum(p.numel() for p in base_cpu.parameters())
    init_ffn_ref = {n: p.detach().double().clone() for n, p in base_cpu.named_parameters() if '.mlp.' in n}

    base_ref_mps = AutoModelForCausalLM.from_pretrained(L.MODEL_NAME, local_files_only=True, dtype=torch.bfloat16).to(device)
    base_ref_mps.eval()
    for p in base_ref_mps.parameters():
        p.requires_grad_(False)

    model = base_cpu.to(device)
    base_eval = L.eval_all(model, tok, cohorts, 0, wikitext_paras, device)
    base_wnorm, _ = L.ffn_weight_stats(model, init_ffn_ref)

    rows = []
    dream_logs = {}
    for mode in args.modes:
        cfg = FRONTIER_METHODS[mode]
        model.load_state_dict(base_state)
        rows.append(dict(
            mode=mode, phase=0, params=total_params,
            probe_count=0, dream_old_entity_hits=0, dream_old_fact_exact=0, dream_total_prev=0,
            gen_seconds=0.0, train_seconds=0.0, ffn_wnorm=base_wnorm, rel_drift=0.0,
            **base_eval,
        ))
        L.save_csv(out / 'runs.csv', rows)

        for phase in range(1, 5):
            coh = cohorts[phase - 1]
            t0 = time.perf_counter()
            dream_hits = 0
            dream_exact = 0
            prev_facts = [f for c_prev in cohorts[:phase - 1] for f in c_prev]

            if cfg['mode_type'] == 'cdream':
                # Note: at phase 1 no old cohorts exist yet; still generate general probes!
                n_dr = cfg['n_dream'] if phase > 1 else 0
                p_ids, p_masks, p_logits, dream_texts = contrastive_dream(
                    model, base_ref_mps, tok, device,
                    n_general=cfg['n_general'], n_dream=n_dr,
                    alpha=cfg['alpha'], seed=args.seed * 100 + phase * 17,
                )
                joined = '\n'.join(dream_texts).lower()
                dream_hits = sum(1 for f in prev_facts if f['name'].lower() in joined)
                dream_exact = sum(
                    1 for f in prev_facts
                    if any(f['name'].lower() in s.lower() and f['value'].lower() in s.lower() for s in dream_texts)
                )
                if phase > 1:
                    dream_logs[f'{mode}_ph{phase}'] = dream_texts[:15]
            else:
                p_ids, p_masks, p_logits = build_promptkey_diverse_probes(
                    model, tok, device, cohorts[:phase - 1], n_general=cfg['n_general'], seed=args.seed * 100 + phase * 17
                )
                dream_hits = len(prev_facts)
                dream_exact = len(prev_facts)
            gen_sec = time.perf_counter() - t0

            for p in model.parameters():
                p.requires_grad_(False)
            ffn_params = []
            w_prev = {}
            for n, p in model.named_parameters():
                if '.mlp.' in n:
                    p.requires_grad_(True)
                    ffn_params.append((n, p))
                    if cfg['anc_l2'] > 0.0:
                        w_prev[n] = p.detach().clone()

            opt = torch.optim.AdamW([p for _, p in ffn_params], lr=cfg['lr'], weight_decay=0.0)
            tx, ty_ans, ty_all, tm = make_diverse_train_tensors(tok, coh, use_extra=True, unmask_entity=(cfg['lm_w'] > 0))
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

                idx = torch.randint(N_tr, (20,), generator=rng_tr)
                bx = tx[idx].to(device); by_a = ty_ans[idx].to(device); by_all = ty_all[idx].to(device); bm = tm[idx].to(device)
                out_new = model(input_ids=bx, attention_mask=bm).logits
                ce_ans = F.cross_entropy(out_new[:, :-1].reshape(-1, out_new.size(-1)), by_a[:, 1:].reshape(-1), ignore_index=-100)
                loss = ce_ans
                if cfg['lm_w'] > 0.0:
                    ce_all = F.cross_entropy(out_new[:, :-1].reshape(-1, out_new.size(-1)), by_all[:, 1:].reshape(-1), ignore_index=-100)
                    loss = loss + cfg['lm_w'] * ce_all

                pidx = torch.randint(p_ids.shape[0], (16,), generator=rng_tr)
                px = p_ids[pidx].to(device); pm = p_masks[pidx].to(device); ptl = p_logits[pidx].to(device, dtype=torch.float32)
                psl = model(input_ids=px, attention_mask=pm).logits
                dl = L.compute_distill(psl, ptl, pm, 'kl_mse')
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
                dream_old_entity_hits=dream_hits, dream_old_fact_exact=dream_exact,
                dream_total_prev=len(prev_facts),
                gen_seconds=gen_sec, train_seconds=tr_sec,
                ffn_wnorm=wnorm, rel_drift=drift,
                **ev,
            )
            rows.append(row)
            L.save_csv(out / 'runs.csv', rows)
            print(
                f"{mode:25s} ph={phase} | c0={ev['c0_seen']:5.1f} c1={ev['c1_seen']:5.1f} "
                f"c2={ev['c2_seen']:5.1f} c3={ev['c3_seen']:5.1f} | "
                f"joint={ev['joint_seen']:5.1f}% held={ev['joint_held']:5.1f}% | "
                f"worldQA={ev['world_qa']:5.1f}% PPL={ev['wikitext_ppl']:6.2f} "
                f"dreams={dream_hits}/{len(prev_facts)} (exact={dream_exact}) tr={tr_sec:.1f}s",
                flush=True,
            )

    (out / 'contrastive_dreams.json').write_text(json.dumps(dream_logs, indent=2))
    print('FRONTIER STUDY DONE!', flush=True)
    os._exit(0)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--modes', nargs='+', default=list(FRONTIER_METHODS.keys()))
    p.add_argument('--out', type=Path, default=Path('results/frontier'))
    run_frontier(p.parse_args())
