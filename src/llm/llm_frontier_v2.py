"""Frontier v2 on SmolLM2-135M (134.5M params, zero extra inference params):
  1. Tabu Contrastive Dreaming (TabuCDream-KLMSE): 100% Data-Free memory excavation using
     first-token coverage penalty on z_curr + alpha*(z_curr - z_base) so the LLM systematically
     excavates ALL prior cohorts out of its own weights without mode collapse.
  2. Paraphrase-Invariant Consolidation (ParaphraseCons-PromptKey): 6 diverse syntactic phrasings
     (strictly disjoint from H0/H1 held-out templates!) + symmetric answer-distribution consistency
     loss + unlabeled Prompt-Key Teacher (KL T=1 + Centered Logit MSE), targeting 99%+ seen and 90%+ held-out!
"""
import argparse, csv, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

import llm_continual_study as L

# 4 additional diverse training phrasings (total 6 training templates per fact; H0 and H1 strictly UNSEEN!)
RICH_TRAIN_TEMPLATES = {
    'city': [
        'People know that {name} lives in the city of',
        'Which city is home to {name}? It is',
        'A biography of {name} mentions that the hometown is',
        'Anyone looking for {name} can find the residence in',
    ],
    'field': [
        'People know that {name} specializes in',
        'Which field does {name} work in? It is',
        'A biography of {name} mentions that the research discipline is',
        'Colleagues admire {name} for important work in',
    ],
    'instrument': [
        'People know that {name} is a musician who plays the',
        'What instrument is {name} famous for? The',
        'A biography of {name} mentions mastery of the',
        'On stage, {name} always performs music with the',
    ],
    'sport': [
        'People know that {name} is an athlete in',
        'Which sport is {name} known for? It is',
        'A biography of {name} mentions championships in',
        'At the athletic club, {name} is best known for',
    ],
}

# Verify zero overlap with held-out templates H0, H1
for rel_name, _, seen_t, held_t in L.RELATIONS:
    train_set = set(seen_t) | set(RICH_TRAIN_TEMPLATES[rel_name])
    assert not (train_set & set(held_t)), f'Template leak in {rel_name}'


def make_rich_train_tensors(tok, cohort, unmask_entity=True):
    """Build 6 diverse templates per fact (grouped by fact_id for paraphrase consistency)."""
    pairs = []
    for fi_idx, f in enumerate(cohort):
        prompts = list(f['seen_prompts']) + [t.format(name=f['name']) for t in RICH_TRAIN_TEMPLATES[f['relation']]]
        for pr in prompts:
            pairs.append((fi_idx, pr, f" {f['value']}."))

    full_ids, ans_labels, all_labels, ans_pos, fact_ids = [], [], [], [], []
    for fi_idx, pr, an in pairs:
        p_ids = tok.encode(pr, add_special_tokens=False)
        a_ids = tok.encode(an, add_special_tokens=False)
        seq = p_ids + a_ids
        full_ids.append(seq)
        ans_labels.append([-100] * len(p_ids) + a_ids)
        k_mask = min(3, len(p_ids))
        all_labels.append(([-100] * k_mask + seq[k_mask:]) if unmask_entity else ([-100] * len(p_ids) + a_ids))
        ans_pos.append(len(p_ids) - 1)  # logit position predicting first answer token
        fact_ids.append(fi_idx)

    ml = max(len(z) for z in full_ids)
    N = len(pairs)
    x = torch.full((N, ml), tok.pad_token_id, dtype=torch.long)
    y_ans = torch.full((N, ml), -100, dtype=torch.long)
    y_all = torch.full((N, ml), -100, dtype=torch.long)
    mask = torch.zeros((N, ml), dtype=torch.long)
    for i, (fi, la, ll) in enumerate(zip(full_ids, ans_labels, all_labels)):
        x[i, :len(fi)] = torch.tensor(fi)
        y_ans[i, :len(la)] = torch.tensor(la)
        y_all[i, :len(ll)] = torch.tensor(ll)
        mask[i, :len(fi)] = 1
    return x, y_ans, y_all, mask, torch.tensor(ans_pos, dtype=torch.long), torch.tensor(fact_ids, dtype=torch.long)


@torch.no_grad()
def tabu_contrastive_dream(curr_model, base_model, tok, device, n_general=48, n_dream=240,
                           alpha=2.8, tabu_beta=2.5, seed=0):
    """Tabu Contrastive Logit-Difference Dreaming (100% Data-Free):
    Generates dreams in sequential batches while maintaining a per-cue first-token tabu count
    so once an entity is dreamed, its first-token contrastive score is penalized, forcing the
    LLM to systematically excavate deeper/older cohorts from its own weights!
    """
    curr_model.eval()
    base_model.eval()
    torch.manual_seed(seed)

    old_side = tok.padding_side
    tok.padding_side = 'left'
    all_ids, all_masks, all_logits, dream_texts = [], [], [], []

    # 1. Open-domain general English self-replay
    gen_prompts = [L.GENERAL_STARTERS[i % len(L.GENERAL_STARTERS)] for i in range(n_general)]
    for i in range(0, len(gen_prompts), 24):
        bp = gen_prompts[i:i + 24]
        inp = tok(bp, return_tensors='pt', padding=True).to(device)
        in_len = inp['input_ids'].shape[1]
        gen = curr_model.generate(**inp, max_new_tokens=16, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=tok.eos_token_id)
        full_mask = torch.cat([inp['attention_mask'], torch.ones((gen.shape[0], gen.shape[1] - in_len), dtype=torch.long, device=device)], dim=1)
        logits = curr_model(input_ids=gen, attention_mask=full_mask).logits.detach().to(torch.bfloat16).cpu()
        all_ids.append(gen.cpu()); all_masks.append(full_mask.cpu()); all_logits.append(logits)

    # 2. Tabu Contrastive Dreaming from bare schema cues (ZERO stored entity names!)
    if n_dream > 0:
        dream_cues = [
            'The home city of',
            'The academic specialty of',
            'The musical instrument played by',
            'The favorite sport of',
            'People know that',
            'A biography of',
        ]
        V_size = curr_model.config.vocab_size
        # Track first-token counts across dreams (prevents mode collapse onto top 10 entities!)
        tabu_counts = torch.zeros(V_size, device=device, dtype=torch.float32)

        # Generate in small waves of 12 (2 per cue) so tabu updates frequently!
        wave_size = 12
        n_waves = math.ceil(n_dream / wave_size)
        for w_idx in range(n_waves):
            bp = [dream_cues[(w_idx * wave_size + j) % len(dream_cues)] for j in range(wave_size)]
            inp = tok(bp, return_tensors='pt', padding=True).to(device)
            ids = inp['input_ids']
            amask = inp['attention_mask']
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

                # Plausibility filter: top-160 tokens of curr_model
                topv, topi = zc.topk(160, dim=-1)
                zb_top = zb.gather(-1, topi)

                # Contrastive amplification + Tabu coverage penalty on first 2 generated tokens (entity name)
                a_now = alpha if t_step < 5 else 0.5 * alpha
                score = topv + a_now * (topv - zb_top)
                if t_step == 0:
                    pen = tabu_counts.gather(0, topi.reshape(-1)).reshape_as(topi)
                    score = score - tabu_beta * pen
                    temp = 1.0
                elif t_step < 4:
                    temp = 0.85
                else:
                    temp = 0.45

                probs = (score / temp).softmax(-1)
                pick_local = torch.multinomial(probs, 1)
                next_tok = topi.gather(-1, pick_local)

                if t_step == 0:
                    # Update tabu counts immediately after each wave
                    for tok_id in next_tok.squeeze(-1).tolist():
                        tabu_counts[tok_id] += 1.0

                ids = torch.cat([ids, next_tok], dim=1)
                amask = torch.cat([amask, torch.ones((ids.shape[0], 1), dtype=torch.long, device=device)], dim=1)
                cur_in = next_tok

            logits = curr_model(input_ids=ids, attention_mask=amask).logits.detach().to(torch.bfloat16).cpu()
            all_ids.append(ids.cpu()); all_masks.append(amask.cpu()); all_logits.append(logits)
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
def build_rich_promptkey_probes(curr_model, tok, device, prev_cohorts, n_general=48, seed=0):
    """Unlabeled Prompt-Key Teacher across all 6 diverse phrasings (ZERO stored labels!)."""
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

    if prev_cohorts:
        old_prompts = []
        for coh in prev_cohorts:
            for f in coh:
                old_prompts.extend(f['seen_prompts'])
                old_prompts.extend([t.format(name=f['name']) for t in RICH_TRAIN_TEMPLATES[f['relation']]])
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


V2_METHODS = {
    'TabuCDream-Rich-KLMSE': dict(
        mode_type='tabu_cdream', alpha=2.8, tabu_beta=2.5, n_general=48, n_dream=240,
        steps=100, lr=8e-5, distill_w=12.0, anc_l2=0.05, lm_w=0.6, cons_w=0.3, edit_attn_o=False,
    ),
    'ParaphraseCons-PromptKey': dict(
        mode_type='promptkey', n_general=48,
        steps=100, lr=8e-5, distill_w=10.0, anc_l2=0.03, lm_w=0.0, cons_w=0.4, edit_attn_o=True,
    ),
}


def run_v2(args):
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

    base_ref_mps = AutoModelForCausalLM.from_pretrained(L.MODEL_NAME, local_files_only=True, dtype=torch.bfloat16).to(device)
    base_ref_mps.eval()
    for p in base_ref_mps.parameters():
        p.requires_grad_(False)

    model = base_cpu.to(device)
    base_eval = L.eval_all(model, tok, cohorts, 0, wikitext_paras, device)
    base_wnorm, _ = L.ffn_weight_stats(model, init_ffn_ref)

    rows = []
    for mode in args.modes:
        cfg = V2_METHODS[mode]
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
            prev_facts = [f for c_prev in cohorts[:phase - 1] for f in c_prev]

            if cfg['mode_type'] == 'tabu_cdream':
                n_dr = cfg['n_dream'] if phase > 1 else 0
                p_ids, p_masks, p_logits, dream_texts = tabu_contrastive_dream(
                    model, base_ref_mps, tok, device,
                    n_general=cfg['n_general'], n_dream=n_dr,
                    alpha=cfg['alpha'], tabu_beta=cfg['tabu_beta'],
                    seed=args.seed * 100 + phase * 17,
                )
                joined = '\n'.join(dream_texts).lower()
                dream_hits = sum(1 for f in prev_facts if f['name'].lower() in joined)
                dream_exact = sum(
                    1 for f in prev_facts
                    if any(f['name'].lower() in s.lower() and f['value'].lower() in s.lower() for s in dream_texts)
                )
            else:
                p_ids, p_masks, p_logits = build_rich_promptkey_probes(
                    model, tok, device, cohorts[:phase - 1], n_general=cfg['n_general'], seed=args.seed * 100 + phase * 17
                )
                dream_hits = len(prev_facts)
                dream_exact = len(prev_facts)
            gen_sec = time.perf_counter() - t0

            for p in model.parameters():
                p.requires_grad_(False)
            train_params = []
            w_prev = {}
            for n, p in model.named_parameters():
                is_target = ('.mlp.' in n) or (cfg['edit_attn_o'] and '.self_attn.o_proj' in n)
                if is_target:
                    p.requires_grad_(True)
                    train_params.append((n, p))
                    if cfg['anc_l2'] > 0.0:
                        w_prev[n] = p.detach().clone()

            opt = torch.optim.AdamW([p for _, p in train_params], lr=cfg['lr'], weight_decay=0.0)
            tx, ty_ans, ty_all, tm, t_apos, t_fid = make_rich_train_tensors(tok, coh, unmask_entity=(cfg['lm_w'] > 0))
            n_facts_coh = len(coh)
            n_views = 6
            rng_tr = torch.Generator().manual_seed(args.seed + phase * 1000)

            model.train()
            t0 = time.perf_counter()
            steps = cfg['steps']
            for step in range(steps):
                lr_now = cfg['lr'] * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
                for pg in opt.param_groups:
                    pg['lr'] = lr_now
                opt.zero_grad(set_to_none=True)

                # Sample 10 facts x 2 random distinct views = 20 examples (enables exact pairwise Paraphrase Consistency!)
                f_pick = torch.randint(n_facts_coh, (10,), generator=rng_tr)
                v1 = torch.randint(n_views, (10,), generator=rng_tr)
                v2 = (v1 + torch.randint(1, n_views, (10,), generator=rng_tr)) % n_views
                idx = torch.cat([f_pick * n_views + v1, f_pick * n_views + v2])

                bx = tx[idx].to(device); by_a = ty_ans[idx].to(device); by_all = ty_all[idx].to(device); bm = tm[idx].to(device)
                bpos = t_apos[idx].to(device)
                out_new = model(input_ids=bx, attention_mask=bm).logits
                ce_ans = F.cross_entropy(out_new[:, :-1].reshape(-1, out_new.size(-1)), by_a[:, 1:].reshape(-1), ignore_index=-100)
                loss = ce_ans
                if cfg['lm_w'] > 0.0:
                    ce_all = F.cross_entropy(out_new[:, :-1].reshape(-1, out_new.size(-1)), by_all[:, 1:].reshape(-1), ignore_index=-100)
                    loss = loss + cfg['lm_w'] * ce_all

                # Symmetric Paraphrase Consistency Loss on answer-token distribution between view 1 and view 2
                if cfg['cons_w'] > 0.0:
                    ans_logits = out_new[torch.arange(20, device=device), bpos]
                    za, zb = ans_logits[:10], ans_logits[10:]
                    la, lb = F.log_softmax(za, dim=-1), F.log_softmax(zb, dim=-1)
                    cons = 0.5 * (
                        F.kl_div(la, lb.detach().exp(), reduction='batchmean') +
                        F.kl_div(lb, la.detach().exp(), reduction='batchmean')
                    )
                    loss = loss + cfg['cons_w'] * cons

                # Teacher Distillation (KL T=1 + Centered Logit MSE)
                pidx = torch.randint(p_ids.shape[0], (16,), generator=rng_tr)
                px = p_ids[pidx].to(device); pm = p_masks[pidx].to(device); ptl = p_logits[pidx].to(device, dtype=torch.float32)
                psl = model(input_ids=px, attention_mask=pm).logits
                dl = L.compute_distill(psl, ptl, pm, 'kl_mse')
                loss = loss + cfg['distill_w'] * dl

                if cfg['anc_l2'] > 0.0:
                    anc = sum((p - w_prev[n]).square().mean() for n, p in train_params)
                    loss = loss + cfg['anc_l2'] * anc

                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for _, p in train_params], 1.0)
                opt.step()

            if device.type == 'mps':
                torch.mps.synchronize()
            tr_sec = time.perf_counter() - t0
            del w_prev, p_logits
            if device.type == 'mps':
                torch.mps.empty_cache()

            assert sum(p.numel() for p in model.parameters()) == total_params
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

    print('FRONTIER V2 STUDY DONE!', flush=True)
    os._exit(0)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--modes', nargs='+', default=list(V2_METHODS.keys()))
    p.add_argument('--out', type=Path, default=Path('results/frontier_v2'))
    run_v2(p.parse_args())
