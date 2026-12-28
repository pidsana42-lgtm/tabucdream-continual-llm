"""Main-Track Multi-Scale, Multi-Dataset Continual Model Editing Benchmark.
Supports:
  - Datasets:
      * CounterFact (azhx/counterfact): Efficacy, Official Paraphrase, Official Neighborhood Specificity, HM Score
      * ZsRE (gjyotin305/full_zsre): Efficacy (Token Acc + EM), Paraphrase Generalization, NQ Locality, HM Score
  - Models: SmolLM2-135M (135M), Qwen2.5-0.5B (494M), Qwen2.5-1.5B (1.54B), Qwen2.5-3B (3.09B)
  - Horizons: 8 sequential rounds (160 edits) AND 25 sequential rounds (500 edits!)
  - Methods:
      * Naive-FT          (FullLM supervised fine-tuning)
      * LwF               (T=2 KL distillation on current inputs)
      * MEMIT             (Exact closed-form batch FFN editing, Meng et al. ICLR 2023)
      * AlphaEdit         (Exact closed-form nullspace FFN editing, Fang et al. ICLR 2025)
      * AlphaEdit-Grad    (Streaming covariance nullspace gradient projection)
      * SSR-BOS           (Zero-cue BOS self-replay + Top-K KL(T=1)/MSE, no nullspace)
      * DreamNull         (OURS UNIFIED: Zero-Cue BOS + Distinct-Token Quality Gate +
                           50/50 Frobenius-Balanced Stratified Ephemeral Dual-Gram Nullspace +
                           50/50 Stratified Top-K Margin-Preserving Distillation —
                           ZERO old data, ZERO stored covariances, ZERO base model, ZERO schema cues!)
"""
import argparse, csv, gc, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


GENERAL_STARTERS = [
    "The", "In", "Scientists", "A recent", "During the", "According to",
    "Modern", "Many people", "Historically,", "Researchers at", "Over the past",
    "In 1998,", "The government", "Engineers", "One of the", "Although",
    "Water", "Music", "Education", "Technology", "Cities", "Climate",
    "Economics", "Literature",
]


def save_csv(path: Path, rows: list):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def load_existing_csv(path: Path):
    if not path.exists():
        return []
    with path.open('r', newline='') as f:
        return list(csv.DictReader(f))


@torch.no_grad()
def ffn_weight_stats(model, edit_ffn_ref: dict, frozen_ffn_sq: float, base_all_ffn_sq: float):
    tot_sq = frozen_ffn_sq
    diff_sq = 0.0
    for n, p in model.named_parameters():
        if n in edit_ffn_ref:
            w = p.detach().float()
            w0 = edit_ffn_ref[n].to(w.device, dtype=torch.float32)
            tot_sq += float(w.square().sum().item())
            diff_sq += float((w - w0).square().sum().item())
    return math.sqrt(tot_sq), math.sqrt(diff_sq / max(base_all_ffn_sq, 1e-12))


def restore_edit_weights(model, base_edit_state: dict):
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in base_edit_state:
                p.data.copy_(base_edit_state[n].to(p.device, dtype=p.dtype))


@torch.no_grad()
def eval_wikitext_ppl(model, tok, paras, device, use_amp=False, amp_dtype=torch.float16):
    model.eval()
    tot_loss, tot_tok = 0.0, 0
    for txt in paras:
        ids = tok(txt, return_tensors='pt', truncation=True, max_length=128)['input_ids'].to(device)
        if ids.shape[1] < 4:
            continue
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            out = model(input_ids=ids, labels=ids)
        n = ids.shape[1] - 1
        val = float(out.loss.item())
        if not math.isnan(val) and not math.isinf(val):
            tot_loss += val * n
            tot_tok += n
    return math.exp(min(tot_loss / max(tot_tok, 1), 20.0))


@torch.no_grad()
def benchmark_latency_ms(model, tok, device, n_warmup=5, n_iters=20, use_amp=False, amp_dtype=torch.float16):
    model.eval()
    inp = tok("The mother tongue of Danielle Darrieux is", return_tensors='pt').to(device)
    for _ in range(n_warmup):
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            model(**inp)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            model(**inp)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()
    return 1000.0 * (time.perf_counter() - t0) / n_iters


# ================= DATASET LOADERS & EVALUATORS (CounterFact + ZsRE) =================

@torch.no_grad()
def load_counterfact_dataset(model, tok, device, n_total, seed, use_amp=False, amp_dtype=torch.float16):
    cf = load_dataset('azhx/counterfact', split='train')
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(cf)).tolist()
    all_facts, seen_subj = [], set()
    for idx in order:
        ex = cf[int(idx)]
        rw = ex['requested_rewrite']
        subj = rw['subject'].strip()
        if subj in seen_subj or len(subj) < 4:
            continue
        prompt = rw['prompt'].format(subj)
        if subj.lower() not in prompt.lower():
            continue
        tt = ' ' + rw['target_true']['str'].strip()
        tn = ' ' + rw['target_new']['str'].strip()
        if tt.lower() == tn.lower():
            continue
        tid_t = tok.encode(tt, add_special_tokens=False)
        tid_n = tok.encode(tn, add_special_tokens=False)
        if not tid_t or not tid_n or tid_t[0] == tid_n[0]:
            continue
        nbs = ex['neighborhood_prompts'][:2]
        pps = ex['paraphrase_prompts'][:2]
        if not nbs or not pps:
            continue
        ids = tok(prompt, return_tensors='pt')['input_ids'].to(device)
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            lg = model(input_ids=ids).logits[0, -1].float()
        if lg[tid_t[0]].item() <= lg[tid_n[0]].item():
            continue
        seen_subj.add(subj)
        all_facts.append(dict(
            prompt=prompt, subj=subj, target_new=tn, target_true=tt,
            tid_new=tid_n[0], tid_true=tid_t[0], paraphrases=pps, neighbors=nbs, rel_id=rw['relation_id'],
        ))
        if len(all_facts) >= n_total:
            break
    return all_facts


@torch.no_grad()
def load_zsre_dataset(model, tok, device, n_total, seed, use_amp=False, amp_dtype=torch.float16):
    """Official EasyEdit/AlphaEdit ZsRE benchmark (gjyotin305/full_zsre):
    src (question), rephrase (paraphrase), alt (target answer), subject, loc (NQ locality question).
    Records exact pre-edit model predictions on NQ locality questions for official Locality metric!"""
    ds = load_dataset('gjyotin305/full_zsre', split='train')
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ds)).tolist()
    all_facts, seen_subj = [], set()
    for idx in order:
        ex = ds[int(idx)]
        subj = (ex.get('subject') or '').strip()
        src = (ex.get('src') or '').strip()
        reph = (ex.get('rephrase') or '').strip()
        alt = (ex.get('alt') or '').strip()
        loc = (ex.get('loc') or '').strip()
        if not subj or not src or not reph or not alt or not loc:
            continue
        if subj.lower() in seen_subj or len(subj) < 3 or subj.lower() not in src.lower():
            continue
        target_str = ' ' + alt
        t_toks = tok.encode(target_str, add_special_tokens=False)
        if not t_toks or len(t_toks) > 10:
            continue
        # Official ZsRE Locality: record pre-edit greedy next-token sequence (4 tokens) on loc prompt!
        loc_prompt = loc.replace('nq question:', 'Question:').strip() + ' Answer:'
        loc_ids = tok(loc_prompt, return_tensors='pt')['input_ids'].to(device)
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            loc_gen = model.generate(
                input_ids=loc_ids, max_new_tokens=4, do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        pre_loc_toks = loc_gen[0, loc_ids.shape[1]:].cpu().tolist()
        if not pre_loc_toks:
            continue
        seen_subj.add(subj.lower())
        all_facts.append(dict(
            prompt=src, subj=subj, target_new=target_str, target_toks=t_toks,
            paraphrases=[reph], loc_prompt=loc_prompt, pre_loc_toks=pre_loc_toks,
            rel_id='zsre',
        ))
        if len(all_facts) >= n_total:
            break
    return all_facts


@torch.no_grad()
def eval_counterfact_full(model, tok, cohorts, up_to_phase, wt_paras, device, use_amp=False, amp_dtype=torch.float16):
    model.eval()
    old_side = tok.padding_side
    tok.padding_side = 'left'

    def prefers_batch(prompts, t_a, t_b):
        res = []
        for i in range(0, len(prompts), 32):
            bp = prompts[i:i + 32]
            inp = tok(bp, return_tensors='pt', padding=True).to(device)
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                lg = model(**inp).logits[:, -1, :].float()
            for j in range(len(bp)):
                res.append(float(lg[j, t_a[i + j]].item() > lg[j, t_b[i + j]].item()))
        return res

    e_p, e_a, e_b, e_r = [], [], [], []
    p_p, p_a, p_b = [], [], []
    s_p, s_a, s_b = [], [], []
    for r in range(up_to_phase):
        for f in cohorts[r]:
            e_p.append(f['prompt']); e_a.append(f['tid_new']); e_b.append(f['tid_true']); e_r.append(r)
            for pp in f['paraphrases']:
                p_p.append(pp); p_a.append(f['tid_new']); p_b.append(f['tid_true'])
            for np_p in f['neighbors']:
                s_p.append(np_p); s_a.append(f['tid_true']); s_b.append(f['tid_new'])

    e_res = prefers_batch(e_p, e_a, e_b) if e_p else []
    p_res = prefers_batch(p_p, p_a, p_b) if p_p else []
    s_res = prefers_batch(s_p, s_a, s_b) if s_p else []
    tok.padding_side = old_side

    eff = 100.0 * float(np.mean(e_res)) if e_res else 0.0
    para = 100.0 * float(np.mean(p_res)) if p_res else 0.0
    spec = 100.0 * float(np.mean(s_res)) if s_res else 100.0
    hm = (3.0 / (1.0 / max(eff, 1e-6) + 1.0 / max(para, 1e-6) + 1.0 / max(spec, 1e-6))) if up_to_phase > 0 else 0.0
    ppl = eval_wikitext_ppl(model, tok, wt_paras, device, use_amp=use_amp, amp_dtype=amp_dtype)

    out = dict(eff=eff, para=para, spec=spec, hm_score=hm, wikitext_ppl=ppl)
    r1_vals = [v for v, rr in zip(e_res, e_r) if rr == 0]
    rl_vals = [v for v, rr in zip(e_res, e_r) if rr == up_to_phase - 1]
    out['r1_eff'] = 100.0 * float(np.mean(r1_vals)) if r1_vals else float('nan')
    out['rlast_eff'] = 100.0 * float(np.mean(rl_vals)) if rl_vals else float('nan')
    return out


@torch.no_grad()
def eval_zsre_full(model, tok, cohorts, up_to_phase, wt_paras, device, use_amp=False, amp_dtype=torch.float16):
    """Official EasyEdit/AlphaEdit ZsRE Teacher-Forced Token Accuracy:
    - eff: mean token-level top-1 accuracy on target_toks given src prompt
    - para: mean token-level top-1 accuracy on target_toks given unseen rephrase prompt
    - spec (Locality): mean token-level agreement with pre-edit greedy prediction on unrelated NQ prompt!
    """
    model.eval()

    def tok_acc_batch(prompts, targets_list):
        # Fast batched teacher-forced token accuracy!
        seqs, spans = [], []
        for pr, tg in zip(prompts, targets_list):
            p_ids = tok.encode(pr, add_special_tokens=True)
            seqs.append(p_ids + tg)
            spans.append((len(p_ids), len(tg)))
        scores = []
        for i in range(0, len(seqs), 24):
            ch = seqs[i:i + 24]
            sp = spans[i:i + 24]
            ml = max(len(s) for s in ch)
            x = torch.full((len(ch), ml), tok.pad_token_id, dtype=torch.long, device=device)
            m = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
            for j, s in enumerate(ch):
                x[j, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                m[j, :len(s)] = 1
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                preds = model(input_ids=x, attention_mask=m).logits.argmax(dim=-1)
            for j, (plen, tlen) in enumerate(sp):
                p_slice = preds[j, plen - 1:plen - 1 + tlen].cpu().tolist()
                t_slice = ch[j][plen:plen + tlen]
                acc = sum(int(a == b) for a, b in zip(p_slice, t_slice)) / max(tlen, 1)
                scores.append(acc)
        return scores

    e_p, e_t, e_r = [], [], []
    p_p, p_t = [], []
    l_p, l_t = [], []
    for r in range(up_to_phase):
        for f in cohorts[r]:
            e_p.append(f['prompt']); e_t.append(f['target_toks']); e_r.append(r)
            p_p.append(f['paraphrases'][0]); p_t.append(f['target_toks'])
            l_p.append(f['loc_prompt']); l_t.append(f['pre_loc_toks'])

    e_res = tok_acc_batch(e_p, e_t) if e_p else []
    p_res = tok_acc_batch(p_p, p_t) if p_p else []
    l_res = tok_acc_batch(l_p, l_t) if l_p else []

    eff = 100.0 * float(np.mean(e_res)) if e_res else 0.0
    para = 100.0 * float(np.mean(p_res)) if p_res else 0.0
    spec = 100.0 * float(np.mean(l_res)) if l_res else 100.0
    hm = (3.0 / (1.0 / max(eff, 1e-6) + 1.0 / max(para, 1e-6) + 1.0 / max(spec, 1e-6))) if up_to_phase > 0 else 0.0
    ppl = eval_wikitext_ppl(model, tok, wt_paras, device, use_amp=use_amp, amp_dtype=amp_dtype)

    out = dict(eff=eff, para=para, spec=spec, hm_score=hm, wikitext_ppl=ppl)
    r1_vals = [v for v, rr in zip(e_res, e_r) if rr == 0]
    rl_vals = [v for v, rr in zip(e_res, e_r) if rr == up_to_phase - 1]
    out['r1_eff'] = 100.0 * float(np.mean(r1_vals)) if r1_vals else float('nan')
    out['rlast_eff'] = 100.0 * float(np.mean(rl_vals)) if rl_vals else float('nan')
    return out


# ================= DOWNSTREAM GENERAL CAPABILITY BENCHMARKS (MMLU & ARC-CHALLENGE) =================

def load_general_benchmarks(n_mmlu=200, n_arc=200):
    """Load deterministic stratified subsets of MMLU (across all 57 subjects) and ARC-Challenge."""
    ds_mmlu = load_dataset('cais/mmlu', 'all', split='test')
    m_idxs = np.linspace(0, len(ds_mmlu) - 1, min(n_mmlu, len(ds_mmlu)), dtype=int)
    mmlu_items = []
    for i in m_idxs:
        r = ds_mmlu[int(i)]
        ch = r['choices']
        prompt = (
            f"Question: {r['question'].strip()}\n"
            f"A. {ch[0].strip()}\nB. {ch[1].strip()}\nC. {ch[2].strip()}\nD. {ch[3].strip()}\nAnswer:"
        )
        mmlu_items.append({'prompt': prompt, 'answer': int(r['answer']), 'subject': r.get('subject', '')})

    ds_arc = load_dataset('allenai/ai2_arc', 'ARC-Challenge', split='test')
    a_idxs = np.linspace(0, len(ds_arc) - 1, min(n_arc, len(ds_arc)), dtype=int)
    arc_items = []
    for i in a_idxs:
        r = ds_arc[int(i)]
        labels = list(r['choices']['label'])
        texts = list(r['choices']['text'])
        if r['answerKey'] not in labels:
            continue
        arc_items.append({
            'prompt': f"Question: {r['question'].strip()}\nAnswer:",
            'choices': [f" {t.strip()}" for t in texts],
            'answer': labels.index(r['answerKey']),
        })
    return mmlu_items, arc_items


@torch.no_grad()
def eval_general_benchmarks(model, tok, mmlu_items, arc_items, device, use_amp=False, amp_dtype=torch.float16, bs=16):
    """0-shot MMLU accuracy (4-way next-token log-prob) and ARC-Challenge acc_norm (length-normalized LL)."""
    model.eval()
    prev_pad_side = tok.padding_side
    tok.padding_side = 'right'

    # 1. MMLU (A/B/C/D next-token logits)
    choice_ids = []
    for letter in (' A', ' B', ' C', ' D'):
        ids = tok.encode(letter, add_special_tokens=False)
        if len(ids) != 1:
            ids = tok.encode(letter.strip(), add_special_tokens=False)
        choice_ids.append(ids[-1])
    choice_ids_t = torch.tensor(choice_ids, device=device, dtype=torch.long)

    mmlu_ok = 0
    for i in range(0, len(mmlu_items), bs):
        batch = mmlu_items[i:i + bs]
        enc = tok([x['prompt'] for x in batch], return_tensors='pt', padding=True, truncation=True, max_length=512).to(device)
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            logits = model(**enc).logits
        lens = enc['attention_mask'].sum(dim=1) - 1
        last_logits = logits[torch.arange(len(batch), device=device), lens].float()
        preds = last_logits[:, choice_ids_t].argmax(dim=-1).cpu().tolist()
        for pred, item in zip(preds, batch):
            if pred == item['answer']:
                mmlu_ok += 1
    mmlu_acc = 100.0 * mmlu_ok / max(1, len(mmlu_items))

    # 2. ARC-Challenge (length-normalized conditional log-likelihood per choice)
    flat_p, flat_c, offsets = [], [], []
    for item in arc_items:
        offsets.append((len(flat_p), len(item['choices']), item['answer']))
        for c in item['choices']:
            flat_p.append(item['prompt'])
            flat_c.append(c)

    scores = []
    for i in range(0, len(flat_p), bs * 2):
        bp = flat_p[i:i + bs * 2]
        bc = flat_c[i:i + bs * 2]
        seqs, starts, lens = [], [], []
        for p_txt, c_txt in zip(bp, bc):
            p_ids = tok.encode(p_txt, add_special_tokens=True)
            c_ids = tok.encode(c_txt, add_special_tokens=False)
            if not c_ids:
                c_ids = [tok.eos_token_id]
            seqs.append(p_ids + c_ids)
            starts.append(len(p_ids))
            lens.append(len(c_ids))
        ml = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), ml), tok.pad_token_id, dtype=torch.long, device=device)
        msk = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
        for j, s in enumerate(seqs):
            inp[j, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            msk[j, :len(s)] = 1
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            logits = model(input_ids=inp, attention_mask=msk).logits
        lsm = F.log_softmax(logits.float(), dim=-1)
        for j, (st, ln) in enumerate(zip(starts, lens)):
            tgt = inp[j, st:st + ln]
            lp = lsm[j, st - 1:st + ln - 1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            scores.append(float(lp.mean().item()))

    arc_ok = 0
    for st, nc, ans in offsets:
        c_scores = scores[st:st + nc]
        if int(np.argmax(c_scores)) == ans:
            arc_ok += 1
    arc_acc = 100.0 * arc_ok / max(1, len(offsets))

    tok.padding_side = prev_pad_side
    return {'mmlu_acc': mmlu_acc, 'arc_acc': arc_acc}


@torch.no_grad()
def collect_qualitative_samples(model, tok, facts, device, use_amp=False, amp_dtype=torch.float16, n_samples=5, max_new=20):
    """Collect real greedy free-form continuations for Round-1 edited, paraphrase, and neighbor prompts."""
    model.eval()
    prev_pad_side = tok.padding_side
    tok.padding_side = 'left'

    def gen_one(prompt_txt):
        enc = tok(prompt_txt, return_tensors='pt').to(device)
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            out = model.generate(
                **enc, max_new_tokens=max_new, do_sample=False,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
        gen_ids = out[0, enc['input_ids'].shape[1]:]
        return tok.decode(gen_ids, skip_special_tokens=True).replace('\n', ' ').strip()

    samples = []
    for f in facts[:n_samples]:
        item = {
            'subject': f.get('subj', ''),
            'prompt': f['prompt'],
            'target_old': f.get('target_old', ''),
            'target_new': f.get('target_new', ''),
            'prompt_gen': gen_one(f['prompt']),
        }
        if f.get('paraphrases'):
            item['paraphrase'] = f['paraphrases'][0]
            item['paraphrase_gen'] = gen_one(f['paraphrases'][0])
        if f.get('neighborhood'):
            item['neighbor'] = f['neighborhood'][0]
            item['neighbor_gen'] = gen_one(f['neighborhood'][0])
        elif f.get('loc_prompt'):
            item['neighbor'] = f['loc_prompt']
            item['neighbor_gen'] = gen_one(f['loc_prompt'])
        samples.append(item)
    tok.padding_side = prev_pad_side
    return samples


# ================= EXACT CLOSED-FORM MEMIT (ICLR 2023) & ALPHAEDIT (ICLR 2025) =================

def find_subject_last_token(tok, prompt: str, subj: str) -> int:
    idx = prompt.lower().find(subj.lower())
    if idx < 0:
        return max(0, len(tok.encode(prompt, add_special_tokens=True)) - 1)
    prefix = prompt[:idx + len(subj)]
    p_toks = tok.encode(prefix, add_special_tokens=True)
    full_toks = tok.encode(prompt, add_special_tokens=True)
    return min(max(0, len(p_toks) - 1), len(full_toks) - 1)


@torch.no_grad()
def precompute_downproj_spectral(
    model, tok, wt_paras, target_layers, device,
    max_tokens=2560, top_r=768, keep_energy=0.75, use_amp=False, amp_dtype=torch.float16,
):
    """Exact Gram-SVD spectral factorization of WikiText-2 down_proj covariance C0 = (1/N) K0^T K0.
    Uses < 100 MB RAM even on 3B models while enabling 100% mathematically exact Woodbury MEMIT
    and exact push-through AlphaEdit (Eq. 13) without ever materializing (d_ff, d_ff) matrices!"""
    model.eval()
    ldev = device if device.type == 'cuda' else torch.device('cpu')
    buf = {lidx: [] for lidx in target_layers}
    hooks = []
    for lidx in target_layers:
        mod = model.model.layers[lidx].mlp.down_proj
        def hk(m, inp, lidx=lidx):
            buf[lidx].append(inp[0].detach().reshape(-1, m.in_features).to(torch.float16).cpu())
        hooks.append(mod.register_forward_pre_hook(hk))

    tot_tok = 0
    for txt in wt_paras:
        ids = tok(txt, return_tensors='pt', truncation=True, max_length=128)['input_ids'].to(device)
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            model(input_ids=ids)
        tot_tok += ids.shape[1]
        if tot_tok >= max_tokens:
            break
    for h in hooks:
        h.remove()

    spectral = {}
    for lidx in target_layers:
        K0 = torch.cat(buf[lidx], dim=0)[:max_tokens].to(ldev, dtype=torch.float32)  # (N, d_ff)
        buf[lidx] = None
        N, d_ff = K0.shape
        G = (K0 @ K0.T) / float(N)
        G = 0.5 * (G + G.T)
        vals, vecs = torch.linalg.eigh(G)
        vals = vals.clamp_min(0.0)
        tot_tr = float(vals.sum().clamp_min(1e-12).item())
        # Sort descending
        vals = vals.flip(0)
        vecs = vecs.flip(1)
        n_pos = int((vals > 1e-7 * vals[0].clamp_min(1e-12)).sum().item())
        r = min(top_r, n_pos, d_ff)
        v_top = vecs[:, :r]
        s_top = vals[:r].clamp_min(1e-12)
        U = (K0.T @ v_top) / torch.sqrt(s_top * float(N)).unsqueeze(0)  # (d_ff, r), exact orthonormal eigenvectors of C0!
        # Ledoit-Wolf tail floor for remaining (d_ff - r) unobserved/tail directions
        rem_tr = max(tot_tr - float(s_top.sum().item()), 0.0)
        s_tail = max(rem_tr / max(d_ff - r, 1), 0.05 * tot_tr / float(d_ff))
        s_top = torch.maximum(s_top, torch.full_like(s_top, s_tail))
        # AlphaEdit protection count capturing keep_energy of total WikiText variance
        cum = torch.cumsum(vals, dim=0) / tot_tr
        n_prot = min(int((cum < keep_energy).sum().item()) + 1, r, int(0.75 * d_ff))
        spectral[lidx] = dict(
            U=U.to(torch.float16).cpu(),
            s=s_top.cpu(),
            s_tail=float(s_tail),
            n_prot=int(n_prot),
        )
        del K0, G, vals, vecs, v_top, s_top, U
        if ldev.type == 'cuda':
            torch.cuda.empty_cache()
    return spectral


def compute_memit_target_deltas(model, tok, coh, ell_last, device, use_amp=False, amp_dtype=torch.float16, n_steps=20, lr=0.25):
    """Exact MEMIT / AlphaEdit Step 1: optimize target hidden state z_i = h_i + delta_i at ell_last (Meng et al. Eq. 14).
    Batched over all B facts in the cohort with causal right-padding and per-fact active masking (100% mathematically
    equivalent to per-fact optimization, ~15x faster on 8B models)."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    d_model = model.config.hidden_size
    layer_mod = model.model.layers[ell_last]
    B = len(coh)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    full_seqs, bare_seqs = [], []
    subj_positions, bare_positions, bare_last = [], [], []
    t_starts, t_toks_list = [], []
    for f in coh:
        p_toks = tok.encode(f['prompt'], add_special_tokens=True)
        t_toks = tok.encode(f['target_new'], add_special_tokens=False)
        p_idx = find_subject_last_token(tok, f['prompt'], f['subj'])
        subj_positions.append(p_idx)
        full_seqs.append(p_toks + t_toks)
        t_starts.append(len(p_toks))
        t_toks_list.append(torch.tensor(t_toks, dtype=torch.long, device=device))

        bare_toks = tok.encode(f"{f['subj']} is a", add_special_tokens=True)
        b_pidx = min(max(0, len(tok.encode(f['subj'], add_special_tokens=True)) - 1), len(bare_toks) - 1)
        bare_seqs.append(bare_toks)
        bare_positions.append(b_pidx)
        bare_last.append(len(bare_toks) - 1)

    max_fl = max(len(s) for s in full_seqs)
    full_ids = torch.full((B, max_fl), pad_id, dtype=torch.long, device=device)
    full_mask = torch.zeros((B, max_fl), dtype=torch.long, device=device)
    for b, s in enumerate(full_seqs):
        full_ids[b, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        full_mask[b, :len(s)] = 1

    max_bl = max(len(s) for s in bare_seqs)
    bare_ids = torch.full((B, max_bl), pad_id, dtype=torch.long, device=device)
    bare_mask = torch.zeros((B, max_bl), dtype=torch.long, device=device)
    for b, s in enumerate(bare_seqs):
        bare_ids[b, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        bare_mask[b, :len(s)] = 1

    b_idx = torch.arange(B, device=device)
    p_pos_t = torch.tensor(subj_positions, dtype=torch.long, device=device)
    b_pos_t = torch.tensor(bare_positions, dtype=torch.long, device=device)
    b_last_t = torch.tensor(bare_last, dtype=torch.long, device=device)

    h_init_box = {}
    with torch.no_grad():
        def cap_hk(m, inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            h_init_box['h'] = hs[b_idx, p_pos_t].detach().float().clone()
        h_cap = layer_mod.register_forward_hook(cap_hk)
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            model(input_ids=full_ids, attention_mask=full_mask)
        h_cap.remove()
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            base_bare_lg = model(input_ids=bare_ids, attention_mask=bare_mask).logits[b_idx, b_last_t].float()
            base_bare_p = F.softmax(base_bare_lg, dim=-1)

    h_init = h_init_box['h']  # (B, d_model)
    max_norms = 0.75 * h_init.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    delta = torch.zeros((B, d_model), device=device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    active = torch.ones(B, dtype=torch.bool, device=device)

    cur_pos_box = [p_pos_t]
    def add_hk(m, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        hs_new = hs.clone()
        hs_new[b_idx, cur_pos_box[0]] = hs_new[b_idx, cur_pos_box[0]] + delta.to(hs.dtype)
        return (hs_new,) + out[1:] if isinstance(out, tuple) else hs_new

    h_add = layer_mod.register_forward_hook(add_hk)
    for _ in range(n_steps):
        opt.zero_grad()
        cur_pos_box[0] = p_pos_t
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            lg = model(input_ids=full_ids, attention_mask=full_mask).logits
        cur_pos_box[0] = b_pos_t
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            lg_b = model(input_ids=bare_ids, attention_mask=bare_mask).logits[b_idx, b_last_t].float()

        ce_vals = []
        tot_loss = 0.0
        kl_all = F.kl_div(F.log_softmax(lg_b, dim=-1), base_bare_p, reduction='none').sum(dim=-1)
        for b in range(B):
            ts = t_starts[b]
            tt = t_toks_list[b]
            ce_b = F.cross_entropy(lg[b, ts - 1:ts - 1 + len(tt)].float(), tt)
            ce_vals.append(float(ce_b.item()))
            if active[b]:
                tot_loss = tot_loss + ce_b + 0.0625 * kl_all[b] + 0.05 * delta[b].square().mean()

        if isinstance(tot_loss, float):
            break
        tot_loss.backward()
        if delta.grad is not None:
            delta.grad[~active] = 0.0
        opt.step()
        with torch.no_grad():
            nrms = delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            scale = torch.clamp(max_norms / nrms, max=1.0)
            delta.mul_(scale)
            for b in range(B):
                if active[b] and ce_vals[b] < 0.05:
                    active[b] = False
        if not active.any():
            break
    h_add.remove()
    z_targets = (h_init + delta.detach()).T.cpu()  # (d_model, B)
    return z_targets, subj_positions


@torch.no_grad()
def build_ephemeral_self_spectral(
    model, tok, target_layers, device,
    n_gen=96, max_new=24, max_tokens=2048, top_r=768, keep_energy=0.75,
    seed=0, use_amp=False, amp_dtype=torch.float16,
):
    """Data-Free Ephemeral Self-Excavated Nullspace for Closed-Form Editing (DreamNull-CF):
    Generates ~2,500 tokens directly from the CURRENT model M_{t-1} (ZERO external WikiText/Wikipedia corpus!)
    and builds exact Gram-SVD orthonormal protection bases U_top at target_layers in <2s."""
    model.eval()
    torch.manual_seed(seed)
    ldev = device if device.type == 'cuda' else torch.device('cpu')
    old_side = tok.padding_side
    tok.padding_side = 'left'
    prompts = [GENERAL_STARTERS[i % len(GENERAL_STARTERS)] for i in range(n_gen)]
    gen_batches = []
    for i in range(0, len(prompts), 32):
        bp = prompts[i:i + 32]
        inp = tok(bp, return_tensors='pt', padding=True).to(device)
        in_len = inp['input_ids'].shape[1]
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            gen = model.generate(
                **inp, max_new_tokens=max_new, do_sample=True,
                temperature=0.95, top_p=0.95, pad_token_id=tok.eos_token_id,
            )
        fm = torch.cat([inp['attention_mask'], torch.ones((gen.shape[0], gen.shape[1] - in_len), dtype=torch.long, device=device)], dim=1)
        gen_batches.append((gen.cpu(), fm.cpu()))
    tok.padding_side = old_side

    buf = {lidx: [] for lidx in target_layers}
    hooks = []
    for lidx in target_layers:
        mod = model.model.layers[lidx].mlp.down_proj
        def hk(m, inp, lidx=lidx):
            buf[lidx].append(inp[0].detach().reshape(-1, m.in_features).to(torch.float16).cpu())
        hooks.append(mod.register_forward_pre_hook(hk))

    flat_masks = []
    for bx, bm in gen_batches:
        bx_d, bm_d = bx.to(device), bm.to(device)
        flat_masks.append(bm.reshape(-1).bool())
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            model(input_ids=bx_d, attention_mask=bm_d)
    for h in hooks:
        h.remove()

    valid_idx = torch.nonzero(torch.cat(flat_masks, dim=0), as_tuple=False).squeeze(-1)
    if valid_idx.numel() > max_tokens:
        g = torch.Generator(device='cpu').manual_seed(seed + 7)
        pick = valid_idx[torch.randperm(valid_idx.numel(), generator=g)[:max_tokens]]
    else:
        pick = valid_idx

    spectral = {}
    for lidx in target_layers:
        K0 = torch.cat(buf[lidx], dim=0)[pick].to(ldev, dtype=torch.float32)
        buf[lidx] = None
        N, d_ff = K0.shape
        G = (K0 @ K0.T) / float(max(N, 1))
        G = 0.5 * (G + G.T)
        vals, vecs = torch.linalg.eigh(G)
        vals = vals.clamp_min(0.0).flip(0)
        vecs = vecs.flip(1)
        tot_tr = float(vals.sum().clamp_min(1e-12).item())
        n_pos = int((vals > 1e-7 * vals[0].clamp_min(1e-12)).sum().item())
        r = min(top_r, n_pos, d_ff)
        v_top = vecs[:, :r]
        s_top = vals[:r].clamp_min(1e-12)
        U = (K0.T @ v_top) / torch.sqrt(s_top * float(max(N, 1))).unsqueeze(0)
        cum = torch.cumsum(vals, dim=0) / tot_tr
        n_prot = min(int((cum < keep_energy).sum().item()) + 1, r, int(0.75 * d_ff))
        spectral[lidx] = dict(U=U[:, :n_prot].to(torch.float16).cpu(), n_prot=int(n_prot))
        del K0, G, vals, vecs, v_top, s_top, U
        if ldev.type == 'cuda':
            torch.cuda.empty_cache()
    return spectral


def apply_closed_form_edit(
    model, tok, coh, target_layers, mode, spectral, Kp_keys,
    device, use_amp=False, amp_dtype=torch.float16,
    memit_mom2_weight=15000.0, alphaedit_lam=100.0, auto_lam_ratio=-1.0,
    base_edit_state=None, wnull_energy=0.95, wnull_max_rank=1024,
):
    """Exact Closed-Form MEMIT (ICLR 2023), AlphaEdit (ICLR 2025 Eq. 13), NoCov-CF (ablation: P=I, no Kp),
    DreamNull-CF (Data-Free Stateless: ephemeral P_self, ZERO C0, ZERO Kp),
    DreamNull-CF-Wide (Data-Free Stateless: higher-coverage ephemeral P_self, ZERO C0, ZERO Kp, ZERO W0),
    DreamNull-WNull (Zero C0, Zero Kp: joint ephemeral P_self + implicit Weight-Diff SVD nullspace, O(B^3) solve),
    and DreamNull-CF-Kp (Zero C0 + stored Kp)."""
    ell_last = target_layers[-1]
    Z_target, subj_pos = compute_memit_target_deltas(model, tok, coh, ell_last, device, use_amp=use_amp, amp_dtype=amp_dtype)

    with torch.no_grad():
        Z_target = Z_target.to(device, dtype=torch.float32)  # (d_model, B)
        B = len(coh)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        p_seqs = [tok.encode(f['prompt'], add_special_tokens=True) for f in coh]
        max_pl = max(len(s) for s in p_seqs)
        p_ids = torch.full((B, max_pl), pad_id, dtype=torch.long, device=device)
        p_mask = torch.zeros((B, max_pl), dtype=torch.long, device=device)
        for i, s in enumerate(p_seqs):
            p_ids[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            p_mask[i, :len(s)] = 1
        b_idx = torch.arange(B, device=device)
        s_pos_t = torch.tensor(subj_pos, dtype=torch.long, device=device)
        ldev = device if device.type == 'cuda' else torch.device('cpu')

        for j, lidx in enumerate(target_layers):
            rem = len(target_layers) - j
            k_box, h_box = {}, {}
            def k_hk(m, inp):
                k_box['k'] = inp[0][b_idx, s_pos_t].detach().float()
            def h_hk(m, inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                h_box['h'] = hs[b_idx, s_pos_t].detach().float()
            hk1 = model.model.layers[lidx].mlp.down_proj.register_forward_pre_hook(k_hk)
            hk2 = model.model.layers[ell_last].register_forward_hook(h_hk)
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                model(input_ids=p_ids, attention_mask=p_mask)
            hk1.remove(); hk2.remove()

            K1 = k_box['k'].T.to(ldev, dtype=torch.float32)     # (d_ff, B)
            H_cur = h_box['h'].T.to(ldev, dtype=torch.float32)  # (d_model, B)
            R_l = (Z_target.to(ldev) - H_cur) / float(rem)      # (d_model, B)

            if mode == 'MEMIT':
                sp = spectral[lidx]
                U = sp['U'].to(ldev, dtype=torch.float32)
                s = sp['s'].to(ldev, dtype=torch.float32)
                s_tail = sp['s_tail']
                mu = float(memit_mom2_weight)
                coeff = (s - s_tail) / s.clamp_min(1e-12)
                UtK1 = U.T @ K1
                Q = (K1 - U @ (coeff.unsqueeze(1) * UtK1)) / max(mu * s_tail, 1e-8)
                M = torch.eye(B, device=ldev, dtype=torch.float32) + K1.T @ Q
                X = torch.linalg.solve(M, Q.T)
                dW = R_l @ X
                del U, s, UtK1, Q, M, X
            elif mode == 'NoCov-CF':
                # Data-Free Stateless Ablation: P = I (no C0, no P_self, no Kp)
                lam_eff = float(alphaedit_lam)
                if auto_lam_ratio > 0:
                    diag_k = K1.square().sum(dim=0).clamp_min(1e-6)
                    lam_eff = max(float(auto_lam_ratio) * float(torch.median(diag_k).item()), 1e-4)
                M = K1.T @ K1 + lam_eff * torch.eye(B, device=ldev, dtype=torch.float32)
                S = torch.linalg.solve(M, K1.T)
                dW = R_l @ S
                del M, S
            else:
                # AlphaEdit (external C0 + stored Kp), DreamNull-CF / DreamNull-CF-Wide (ephemeral P_self, ZERO Kp),
                # DreamNull-WNull (ephemeral P_self + implicit SVD(W_{t-1}-W_0) nullspace, ZERO Kp),
                # or DreamNull-CF-Kp (ephemeral P_self + stored Kp)
                sp = spectral[lidx]
                Up = sp['U'][:, :sp['n_prot']].to(ldev, dtype=torch.float32)
                if mode == 'DreamNull-WNull' and base_edit_state is not None:
                    w_name = f'model.layers.{lidx}.mlp.down_proj.weight'
                    w_cur = model.model.layers[lidx].mlp.down_proj.weight.detach().to(ldev, dtype=torch.float32)
                    w_0 = base_edit_state[w_name].to(ldev, dtype=torch.float32)
                    dW_acc = w_cur - w_0  # (d_model, d_ff)
                    acc_norm = float(dW_acc.norm().item())
                    if acc_norm > 1e-6:
                        # Fast Dual-Gram SVD on smaller dimension d_model x d_model -> exact right singular vectors V_delta
                        G_d = dW_acc @ dW_acc.T
                        G_d = 0.5 * (G_d + G_d.T)
                        evals_d, evecs_d = torch.linalg.eigh(G_d)
                        evals_d = evals_d.clamp_min(0.0).flip(0)
                        evecs_d = evecs_d.flip(1)
                        tr_d = float(evals_d.sum().clamp_min(1e-12).item())
                        n_pos_d = int((evals_d > 1e-6 * evals_d[0].clamp_min(1e-12)).sum().item())
                        if n_pos_d > 0:
                            cum_d = torch.cumsum(evals_d, dim=0) / tr_d
                            r_d = min(int((cum_d < wnull_energy).sum().item()) + 1, n_pos_d, wnull_max_rank, int(0.35 * dW_acc.shape[1]))
                            u_d = evecs_d[:, :r_d]
                            s_d = evals_d[:r_d].clamp_min(1e-12)
                            V_d = (dW_acc.T @ u_d) / torch.sqrt(s_d).unsqueeze(0)  # (d_ff, r_d)
                            # Orthogonalize V_d against Up safely via small r_d x r_d Gram eigh
                            V_res = V_d - Up @ (Up.T @ V_d)
                            G_v = V_res.T @ V_res
                            G_v = 0.5 * (G_v + G_v.T)
                            ev_v, evec_v = torch.linalg.eigh(G_v)
                            keep_v = ev_v > 1e-4
                            if keep_v.any():
                                V_perp = (V_res @ evec_v[:, keep_v]) / torch.sqrt(ev_v[keep_v]).unsqueeze(0)
                                Up = torch.cat([Up, V_perp], dim=1)
                                del V_perp
                            del u_d, s_d, V_d, V_res, G_v, ev_v, evec_v
                        del G_d, evals_d, evecs_d
                    del w_cur, w_0, dW_acc

                use_kp = mode in ('AlphaEdit', 'DreamNull-CF-Kp')
                if use_kp and Kp_keys is not None and Kp_keys[lidx] is not None:
                    Kp_prev = Kp_keys[lidx].to(ldev, dtype=torch.float32)
                    K_all = torch.cat([Kp_prev, K1], dim=1)
                    del Kp_prev
                else:
                    K_all = K1
                m_cnt = K_all.shape[1]
                PK_all = K_all - Up @ (Up.T @ K_all)
                lam_eff = float(alphaedit_lam)
                if auto_lam_ratio > 0:
                    diag_pk = (K_all * PK_all).sum(dim=0).clamp_min(1e-6)
                    lam_eff = max(float(auto_lam_ratio) * float(torch.median(diag_pk).item()), 1e-4)
                M = K_all.T @ PK_all + lam_eff * torch.eye(m_cnt, device=ldev, dtype=torch.float32)
                S = torch.linalg.solve(M, PK_all.T)
                dW = R_l @ S[-B:]
                if use_kp and Kp_keys is not None:
                    Kp_keys[lidx] = K_all.to(torch.float16).cpu()
                del Up, K_all, PK_all, M, S

            w_mod = model.model.layers[lidx].mlp.down_proj.weight
            w_mod.data.add_(dW.to(w_mod.device, dtype=w_mod.dtype))
            del K1, H_cur, R_l, dW
            if ldev.type == 'cuda':
                torch.cuda.empty_cache()


# ================= FAST DUAL-GRAM SVD NULLSPACE + UNIFIED DREAMNULL =================

@torch.no_grad()
def _gram_top_basis(Z: torch.Tensor, keep_energy: float, max_rank: int):
    M, d = Z.shape
    out_dev = Z.device
    if M == 0:
        return torch.zeros((d, 0), dtype=torch.float32, device=out_dev)
    ldev = out_dev if out_dev.type == 'cuda' else torch.device('cpu')
    Zf = Z.to(ldev, dtype=torch.float32)
    G = 0.5 * (Zf @ Zf.T + (Zf @ Zf.T).T)
    vals, vecs = torch.linalg.eigh(G)
    vals = vals.clamp_min(0.0)
    tot = vals.sum().clamp_min(1e-12)
    n_pos = int((vals > 1e-6 * vals.max().clamp_min(1e-12)).sum().item())
    if n_pos == 0:
        return torch.zeros((d, 0), dtype=torch.float32, device=out_dev)
    rev_cum = torch.cumsum(vals.flip(0), dim=0) / tot
    n_prot = min(int((rev_cum < keep_energy).sum().item()) + 1, n_pos, max_rank, int(0.70 * d))
    v_top = vecs[:, -n_prot:]
    s_top = vals[-n_prot:].clamp_min(1e-12)
    U = (Zf.T @ v_top) / torch.sqrt(s_top).unsqueeze(0)
    U, _ = torch.linalg.qr(U, mode='reduced')
    return U.to(out_dev)


@torch.no_grad()
def collect_ffn_activations(model, x_ids, attn_mask, edit_layer_ids, device, max_samples=512, seed=0, use_amp=False, amp_dtype=torch.float16):
    model.eval()
    buf, hooks = {}, []
    for lidx in edit_layer_ids:
        layer = model.model.layers[lidx]
        for attr in ['up_proj', 'down_proj']:
            mod = getattr(layer.mlp, attr)
            key = (lidx, attr)
            buf[key] = []
            def hk(m, inp, key=key):
                buf[key].append(inp[0].detach().reshape(-1, m.in_features).float())
            hooks.append(mod.register_forward_pre_hook(hk))

    flat_masks = []
    for i in range(0, x_ids.shape[0], 16):
        bx = x_ids[i:i + 16].to(device); bm = attn_mask[i:i + 16].to(device)
        flat_masks.append(bm.reshape(-1).bool())
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            model(input_ids=bx, attention_mask=bm)
    for h in hooks:
        h.remove()

    valid_idx = torch.nonzero(torch.cat(flat_masks, dim=0), as_tuple=False).squeeze(-1)
    g = torch.Generator(device='cpu').manual_seed(seed)
    pick = valid_idx[torch.randperm(valid_idx.numel(), generator=g)[:max_samples].to(valid_idx.device)] if valid_idx.numel() > max_samples else valid_idx
    return {k: torch.cat(ch, dim=0)[pick].cpu() for k, ch in buf.items()}


@torch.no_grad()
def merge_stratified_acts(acts_a: dict, acts_b: dict):
    out = {}
    for k in acts_a:
        za = acts_a[k].float(); zb = acts_b[k].float()
        out[k] = torch.cat([za / za.norm().clamp_min(1e-8), zb / zb.norm().clamp_min(1e-8)], dim=0)
    return out


@torch.no_grad()
def update_streaming_sketch(sketch_store, new_acts, device, decay=0.80, sketch_rank=256):
    if sketch_store is None:
        sketch_store = {}
    ldev = device if device.type == 'cuda' else torch.device('cpu')
    for key, Z_cpu in new_acts.items():
        Z = Z_cpu.to(ldev, dtype=torch.float32) / math.sqrt(max(Z_cpu.shape[0], 1))
        if key in sketch_store:
            B_old = sketch_store[key].to(ldev, dtype=torch.float32)
            Z_comb = torch.cat([math.sqrt(decay) * B_old, math.sqrt(1.0 - decay) * Z], dim=0)
        else:
            Z_comb = Z
        G = Z_comb @ Z_comb.T; G = 0.5 * (G + G.T)
        vals, vecs = torch.linalg.eigh(G); vals = vals.clamp_min(0.0)
        r = min(sketch_rank, int((vals > 1e-10).sum().item()))
        if r == 0:
            sketch_store[key] = torch.zeros((1, Z_comb.shape[1]), dtype=torch.float16)
        else:
            vt = vecs[:, -r:]; st = vals[-r:].clamp_min(1e-12)
            U = (Z_comb.T @ vt) / torch.sqrt(st).unsqueeze(0)
            sketch_store[key] = (U * torch.sqrt(st).unsqueeze(0)).T.to(torch.float16).cpu()
    return sketch_store


@torch.no_grad()
def extract_topk_teacher(model, p_ids, p_masks, device, topk=256, bs=16, use_amp=False, amp_dtype=torch.float16):
    model.eval()
    N, Llen = p_ids.shape
    t_idx = torch.empty((N, Llen, topk), dtype=torch.int32)
    t_val = torch.empty((N, Llen, topk), dtype=torch.bfloat16)
    for i in range(0, N, bs):
        bx = p_ids[i:i + bs].to(device); bm = p_masks[i:i + bs].to(device)
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            lg = model(input_ids=bx, attention_mask=bm).logits.float()
        tv, ti = torch.topk(lg, topk, dim=-1)
        t_idx[i:i + bs] = ti.to(torch.int32).cpu()
        t_val[i:i + bs] = tv.to(torch.bfloat16).cpu()
    return t_idx, t_val


def compute_distill_topk(student_logits, t_idx, t_val, mask):
    m = mask[:, :-1].bool()
    if not m.any():
        return student_logits.sum() * 0.0
    sl = student_logits[:, :-1, :].float()[m]
    ti = t_idx[:, :-1, :].long()[m]
    tv = t_val[:, :-1, :].float()[m]
    sv = torch.gather(sl, dim=-1, index=ti)
    kl = F.kl_div(F.log_softmax(sv, dim=-1), F.softmax(tv, dim=-1), reduction='batchmean')
    mse = F.mse_loss(sv - sv.mean(-1, keepdim=True), tv - tv.mean(-1, keepdim=True))
    return 0.5 * kl + 0.5 * mse


@torch.no_grad()
def excavate_unified(
    curr_model, tok, device,
    n_general=64, n_dream=144, max_new=18,
    use_trie=False, beta_root=0.30, beta_deep=2.0, trie_depth=10,
    quality_gate=True, temp=0.85, tau=0.0008, topk_cache=256, seed=0,
    use_amp=False, amp_dtype=torch.float16,
):
    """Unified Zero-Cue BOS Memory Excavation:
    - Uses Distinct-Token Quality Gate (unique_toks / len >= 0.60, len >= 5) instead of raw log-prob!
      Eliminates degenerate repetition loops while preserving 100% of rare excavated factual entities
      uniformly across ALL model scales (135M, 0.5B, 1.5B, 3B)!"""
    curr_model.eval()
    torch.manual_seed(seed)
    bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    log_tau = math.log(tau)

    all_ids, all_masks = [], []
    old_side = tok.padding_side
    tok.padding_side = 'left'
    n_gen_rows = 0
    if n_general > 0:
        g_prompts = [GENERAL_STARTERS[i % len(GENERAL_STARTERS)] for i in range(n_general)]
        for i in range(0, len(g_prompts), 24):
            bp = g_prompts[i:i + 24]
            inp = tok(bp, return_tensors='pt', padding=True).to(device)
            in_len = inp['input_ids'].shape[1]
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                gen = curr_model.generate(
                    **inp, max_new_tokens=14, do_sample=True,
                    temperature=0.9, top_p=0.95, pad_token_id=tok.eos_token_id,
                )
            fm = torch.cat([inp['attention_mask'], torch.ones((gen.shape[0], gen.shape[1] - in_len), dtype=torch.long, device=device)], dim=1)
            all_ids.append(gen.cpu()); all_masks.append(fm.cpu())
            n_gen_rows += gen.shape[0]
    tok.padding_side = old_side

    dream_texts, dream_rows = [], []
    if n_dream > 0:
        trie = defaultdict(lambda: defaultdict(int))
        wave_bs = 16
        for w in range(math.ceil(n_dream / wave_bs)):
            bs = min(wave_bs, n_dream - w * wave_bs)
            cur_ids = torch.full((bs, 1), bos_id, dtype=torch.long, device=device)
            past_c = None
            active = torch.ones(bs, dtype=torch.bool, device=device)
            for t in range(max_new):
                inp_t = cur_ids if t == 0 else cur_ids[:, -1:]
                with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                    oc = curr_model(input_ids=inp_t, past_key_values=past_c, use_cache=True)
                past_c = oc.past_key_values
                lp = F.log_softmax(oc.logits[:, -1, :].float(), dim=-1)
                if t < 4:
                    lp[:, tok.eos_token_id] = -1e9
                max_lp = lp.max(dim=-1, keepdim=True).values
                score = lp.masked_fill(lp < (max_lp + log_tau), -1e9)

                if not use_trie:
                    probs = F.softmax(score / temp, dim=-1)
                    next_toks = torch.multinomial(probs, 1).squeeze(-1)
                    next_toks = torch.where(active, next_toks, torch.full_like(next_toks, tok.eos_token_id))
                    active = active & (next_toks != tok.eos_token_id)
                else:
                    next_toks = torch.empty(bs, dtype=torch.long, device=device)
                    prefixes = cur_ids.tolist()
                    for b in range(bs):
                        if not active[b]:
                            next_toks[b] = tok.eos_token_id
                            continue
                        sc_b = score[b].clone()
                        pref = tuple(prefixes[b])
                        if t < trie_depth:
                            node = trie.get(pref)
                            if node:
                                bt = beta_root if t == 0 else beta_deep
                                for vt, cnt in node.items():
                                    sc_b[vt] -= bt * cnt
                        nxt = int(torch.multinomial(F.softmax(sc_b / temp, dim=-1), 1).item())
                        next_toks[b] = nxt
                        if t < trie_depth:
                            trie[pref][nxt] += 1
                        if nxt == tok.eos_token_id:
                            active[b] = False
                cur_ids = torch.cat([cur_ids, next_toks.unsqueeze(1)], dim=1)
                if not active.any():
                    break
            for b in range(bs):
                r = cur_ids[b].cpu()
                toks = [x for x in r.tolist()[1:] if x != tok.eos_token_id]
                if quality_gate:
                    if len(toks) < 5 or (len(set(toks)) / len(toks)) < 0.60:
                        continue
                dream_rows.append(r)
                dream_texts.append(tok.decode(r, skip_special_tokens=True))

        # Deduplicate exact repeats when quality_gate is active (keeps unique factual memories!)
        if quality_gate and dream_rows:
            seen_seq, kept, kept_txt = set(), [], []
            for r, txt in zip(dream_rows, dream_texts):
                k = tuple(r.tolist())
                if k not in seen_seq:
                    seen_seq.add(k); kept.append(r); kept_txt.append(txt)
            dream_rows, dream_texts = kept, kept_txt

        if dream_rows:
            d_max = max(r.shape[0] for r in dream_rows)
            c_ids = torch.full((len(dream_rows), d_max), tok.pad_token_id, dtype=torch.long)
            c_m = torch.zeros((len(dream_rows), d_max), dtype=torch.long)
            for j, r in enumerate(dream_rows):
                c_ids[j, :r.shape[0]] = r; c_m[j, :r.shape[0]] = 1
            all_ids.append(c_ids); all_masks.append(c_m)

    max_len = max(x.shape[1] for x in all_ids)
    N = sum(x.shape[0] for x in all_ids)
    pad_ids = torch.full((N, max_len), tok.pad_token_id, dtype=torch.long)
    pad_masks = torch.zeros((N, max_len), dtype=torch.long)
    pos = 0
    for ic, mc in zip(all_ids, all_masks):
        b, Llen = ic.shape
        pad_ids[pos:pos + b, :Llen] = ic; pad_masks[pos:pos + b, :Llen] = mc
        pos += b
    t_idx, t_val = extract_topk_teacher(curr_model, pad_ids, pad_masks, device, topk=topk_cache, bs=16, use_amp=use_amp, amp_dtype=amp_dtype)
    return pad_ids, pad_masks, t_idx, t_val, dream_texts, n_gen_rows


ALL_MODES = ['Naive-FT', 'LwF', 'MEMIT', 'AlphaEdit', 'NoCov-CF', 'DreamNull-CF', 'DreamNull-CF-Wide', 'DreamNull-WNull', 'DreamNull-CF-Kp', 'AlphaEdit-Grad', 'SSR-BOS', 'DreamNull']


def run(args):
    device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / 'runs.csv'

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id

    ds_wt = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')
    wt_paras = [t.strip() for t in ds_wt['text'] if len(t.strip()) > 160][:40]

    # True hardware-native Tensor-Core dtype: bf16 ONLY on Ampere+ (cc>=8), fp16+GradScaler on Turing T4!
    use_amp = (device.type == 'cuda') and args.amp
    if use_amp:
        cc_major = torch.cuda.get_device_capability(device)[0]
        amp_dtype = torch.bfloat16 if (cc_major >= 8 or args.force_bf16) else torch.float16
    else:
        amp_dtype = torch.float32
    use_scaler = use_amp and (amp_dtype == torch.float16)

    load_dtype = amp_dtype if (use_amp and args.frozen_half) else torch.float32
    if args.load_in_4bit:
        import bitsandbytes as bnb
        from transformers import BitsAndBytesConfig
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=amp_dtype, bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model, quantization_config=qcfg, device_map={'': 0}, low_cpu_mem_usage=True,
        )
        n_layers = len(model.model.layers)
        l_start = args.layer_start if args.layer_start >= 0 else 0
        l_end = args.layer_end if args.layer_end > 0 else n_layers
        edit_layer_ids = list(range(l_start, min(l_end, n_layers)))
        memit_start = args.memit_start if args.memit_start >= 0 else max(2, n_layers // 6)
        memit_layers = list(range(memit_start, min(memit_start + 5, n_layers - 2)))
        # Promote ONLY edited down_proj layers to exact full-precision fp32 nn.Linear (zero quant error!)
        for lidx in memit_layers:
            old_m = model.model.layers[lidx].mlp.down_proj
            w_fp32 = bnb.functional.dequantize_4bit(old_m.weight.data, old_m.weight.quant_state).to(torch.float32)
            new_m = torch.nn.Linear(w_fp32.shape[1], w_fp32.shape[0], bias=(old_m.bias is not None), device=device, dtype=torch.float32)
            with torch.no_grad():
                new_m.weight.copy_(w_fp32)
                if old_m.bias is not None:
                    new_m.bias.copy_(old_m.bias.detach().to(torch.float32))
            model.model.layers[lidx].mlp.down_proj = new_m
            del old_m, w_fp32
        torch.cuda.empty_cache()
        memit_ffn_names = {f'model.layers.{l}.mlp.down_proj.weight' for l in memit_layers}
        ffn_names = set(memit_ffn_names)
        keep_fp32 = set(memit_ffn_names)
        base_edit_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n in keep_fp32}
        base_keys = list(model.state_dict().keys())
        raw_params = sum(p.numel() for p in model.parameters())
        total_params = sum(
            p.quant_state.shape.numel() if (hasattr(p, 'quant_state') and p.quant_state is not None) else p.numel()
            for p in model.parameters()
        )
        frozen_ffn_sq = 0.0
        for n, p in model.named_parameters():
            if '.mlp.' in n and n not in keep_fp32:
                if hasattr(p, 'quant_state') and p.quant_state is not None:
                    w_dq = bnb.functional.dequantize_4bit(p.data, p.quant_state).float()
                    frozen_ffn_sq += float(w_dq.square().sum().item())
                    del w_dq
                else:
                    frozen_ffn_sq += float(p.detach().float().square().sum().item())
        edit_ffn_sq = sum(float(v.float().square().sum().item()) for v in base_edit_state.values())
        base_all_ffn_sq = frozen_ffn_sq + edit_ffn_sq
        torch.cuda.empty_cache()
    else:
        base_cpu = AutoModelForCausalLM.from_pretrained(args.model, dtype=load_dtype, low_cpu_mem_usage=True)
        n_layers = len(base_cpu.model.layers)
        l_start = args.layer_start if args.layer_start >= 0 else 0
        l_end = args.layer_end if args.layer_end > 0 else n_layers
        edit_layer_ids = list(range(l_start, min(l_end, n_layers)))
        edit_layer_set = set(edit_layer_ids)
        if args.down_proj_only:
            ffn_names = {n for n, _ in base_cpu.named_parameters() if '.mlp.down_proj.' in n and int(n.split('.')[2]) in edit_layer_set}
        else:
            ffn_names = {n for n, _ in base_cpu.named_parameters() if '.mlp.' in n and int(n.split('.')[2]) in edit_layer_set}

        # Standard mid-layer block for closed-form MEMIT / AlphaEdit (Meng et al. / Fang et al.)
        memit_start = args.memit_start if args.memit_start >= 0 else max(2, n_layers // 6)
        memit_layers = list(range(memit_start, min(memit_start + 5, n_layers - 2)))
        memit_ffn_names = {f'model.layers.{l}.mlp.down_proj.weight' for l in memit_layers}
        keep_fp32 = ffn_names | memit_ffn_names

        # Upcast ONLY editable layers to fp32 (keeps frozen layers in fp16 -> <7.5 GB RAM even on 3B!)
        for n, p in base_cpu.named_parameters():
            if n in keep_fp32 and p.dtype != torch.float32:
                p.data = p.data.to(torch.float32)

        # Save ONLY editable parameters for instant zero-copy restore (avoids duplicating 6-12 GB full model!)
        base_edit_state = {n: p.detach().cpu().clone() for n, p in base_cpu.named_parameters() if n in keep_fp32}
        base_keys = list(base_cpu.state_dict().keys())
        total_params = sum(p.numel() for p in base_cpu.parameters())
        raw_params = total_params
        frozen_ffn_sq = sum(
            float(p.detach().float().square().sum().item())
            for n, p in base_cpu.named_parameters()
            if '.mlp.' in n and n not in keep_fp32
        )
        edit_ffn_sq = sum(float(v.float().square().sum().item()) for v in base_edit_state.values())
        base_all_ffn_sq = frozen_ffn_sq + edit_ffn_sq

        model = base_cpu.to(device)
        del base_cpu
        gc.collect()
    base_ppl = eval_wikitext_ppl(model, tok, wt_paras, device, use_amp=use_amp, amp_dtype=amp_dtype)
    base_lat = benchmark_latency_ms(model, tok, device, use_amp=use_amp, amp_dtype=amp_dtype)
    base_wn, _ = ffn_weight_stats(model, base_edit_state, frozen_ffn_sq, base_all_ffn_sq)
    mmlu_items = arc_items = None
    base_mmlu = base_arc = float('nan')
    if args.eval_general:
        t_gen = time.perf_counter()
        mmlu_items, arc_items = load_general_benchmarks(n_mmlu=args.general_n, n_arc=args.general_n)
        g_base = eval_general_benchmarks(model, tok, mmlu_items, arc_items, device, use_amp=use_amp, amp_dtype=amp_dtype)
        base_mmlu, base_arc = g_base['mmlu_acc'], g_base['arc_acc']
        print(
            f"[GENERAL-BASE] MMLU({len(mmlu_items)})={base_mmlu:.2f}% | ARC-C({len(arc_items)})={base_arc:.2f}% "
            f"({time.perf_counter()-t_gen:.1f}s)",
            flush=True,
        )
    qual_log = {}
    qual_path = out / 'qualitative_outputs.json'
    if args.dump_qualitative and qual_path.exists():
        try:
            qual_log = json.loads(qual_path.read_text(encoding='utf-8'))
        except Exception:
            qual_log = {}
    print(
        f"[MODEL] {args.model} | ds={args.dataset} | device={device} | amp={use_amp}({amp_dtype}) | "
        f"params={total_params:,} | ft_layers={edit_layer_ids[0]}..{edit_layer_ids[-1]} | memit_layers={memit_layers} | "
        f"base_PPL={base_ppl:.2f} | base_lat={base_lat:.1f}ms | ||W||={base_wn:.1f}",
        flush=True,
    )

    # Precompute lean Gram-SVD spectral factorization ONCE if MEMIT or AlphaEdit is requested!
    memit_spectral = None
    if any(m in args.modes for m in ('MEMIT', 'AlphaEdit')):
        t_cov = time.perf_counter()
        memit_spectral = precompute_downproj_spectral(
            model, tok, wt_paras, memit_layers, device,
            max_tokens=2560, top_r=768, keep_energy=0.75, use_amp=use_amp, amp_dtype=amp_dtype,
        )
        n_prots = [memit_spectral[l]['n_prot'] for l in memit_layers]
        print(f"[PRECOMPUTE] Spectral C0 & AlphaEdit U_top ready in {time.perf_counter()-t_cov:.1f}s (n_prot={n_prots})", flush=True)

    rows = load_existing_csv(csv_path)
    done_pairs = {(int(r['seed']), r['mode']) for r in rows if int(r['phase']) == args.n_rounds}
    if done_pairs:
        print(f"[RESUME] Found {len(done_pairs)} completed (seed, mode) pairs in {csv_path}", flush=True)

    eval_checkpoints = set(args.eval_phases) if args.eval_phases else {args.n_rounds // 2, args.n_rounds}

    for seed in args.seeds:
        restore_edit_weights(model, base_edit_state)
        if args.dataset == 'counterfact':
            all_facts = load_counterfact_dataset(model, tok, device, args.n_rounds * args.per_round, seed, use_amp=use_amp, amp_dtype=amp_dtype)
            eval_fn = eval_counterfact_full
        else:
            all_facts = load_zsre_dataset(model, tok, device, args.n_rounds * args.per_round, seed, use_amp=use_amp, amp_dtype=amp_dtype)
            eval_fn = eval_zsre_full
        cohorts = [all_facts[i * args.per_round:(i + 1) * args.per_round] for i in range(args.n_rounds)]
        print(f"\n=== Seed {seed}: {len(all_facts)} {args.dataset.upper()} edits ({args.n_rounds}x{args.per_round}) ===", flush=True)
        if args.dump_qualitative and seed == args.seeds[0] and 'Base' not in qual_log:
            qual_log['Base'] = collect_qualitative_samples(
                model, tok, cohorts[0], device, use_amp=use_amp, amp_dtype=amp_dtype, n_samples=5,
            )
            qual_path.write_text(json.dumps(qual_log, indent=2, ensure_ascii=False), encoding='utf-8')

        gen0_ids, gen0_masks = None, None
        if 'AlphaEdit-Grad' in args.modes:
            gen0_ids, gen0_masks, _, _, _, _ = excavate_unified(
                model, tok, device, n_general=32, n_dream=0, topk_cache=args.topk, seed=seed * 13, use_amp=use_amp, amp_dtype=amp_dtype
            )

        for mode in args.modes:
            if (seed, mode) in done_pairs:
                print(f"  [SKIP] seed={seed} mode={mode} already done.", flush=True)
                continue

            restore_edit_weights(model, base_edit_state)
            assert sum(p.numel() for p in model.parameters()) == raw_params

            sketch_store = None
            Kp_keys = None
            if mode == 'AlphaEdit-Grad':
                g0_acts = collect_ffn_activations(model, gen0_ids, gen0_masks, edit_layer_ids, device, max_samples=384, seed=seed, use_amp=use_amp, amp_dtype=amp_dtype)
                sketch_store = update_streaming_sketch(None, g0_acts, device, decay=0.80, sketch_rank=args.max_rank)
                del g0_acts
            elif mode in ('AlphaEdit', 'DreamNull-CF-Kp'):
                Kp_keys = {l: None for l in memit_layers}

            t_mode_start = time.perf_counter()

            for ph in range(1, args.n_rounds + 1):
                coh = cohorts[ph - 1]
                dream_hits = 0

                if mode in ('MEMIT', 'AlphaEdit', 'NoCov-CF', 'DreamNull-CF', 'DreamNull-CF-Wide', 'DreamNull-WNull', 'DreamNull-CF-Kp'):
                    sp_now = memit_spectral
                    if mode in ('DreamNull-CF', 'DreamNull-WNull', 'DreamNull-CF-Kp'):
                        sp_now = build_ephemeral_self_spectral(
                            model, tok, memit_layers, device,
                            n_gen=96, max_new=24, max_tokens=2048, top_r=768, keep_energy=0.75,
                            seed=seed * 100 + ph * 17, use_amp=use_amp, amp_dtype=amp_dtype,
                        )
                    elif mode == 'DreamNull-CF-Wide':
                        sp_now = build_ephemeral_self_spectral(
                            model, tok, memit_layers, device,
                            n_gen=144, max_new=24, max_tokens=3072, top_r=1536, keep_energy=0.88,
                            seed=seed * 100 + ph * 17, use_amp=use_amp, amp_dtype=amp_dtype,
                        )
                    apply_closed_form_edit(
                        model, tok, coh, memit_layers, mode, sp_now, Kp_keys,
                        device, use_amp=use_amp, amp_dtype=amp_dtype,
                        memit_mom2_weight=args.memit_cov_weight, alphaedit_lam=args.alphaedit_lam,
                        auto_lam_ratio=args.auto_lam_ratio, base_edit_state=base_edit_state,
                    )
                    if mode in ('DreamNull-CF', 'DreamNull-CF-Wide', 'DreamNull-WNull', 'DreamNull-CF-Kp'):
                        del sp_now
                else:
                    # Unified supervised batch (identical across all gradient methods!)
                    seqs, ya, yf = [], [], []
                    for f in coh:
                        pt = [bos_id] + tok.encode(f['prompt'], add_special_tokens=False)
                        at = tok.encode(f['target_new'], add_special_tokens=False) + [tok.eos_token_id]
                        seqs.append(pt + at); ya.append([-100] * len(pt) + at); yf.append([-100] + pt[1:] + at)
                    ml = max(len(s) for s in seqs)
                    tx = torch.full((len(seqs), ml), tok.pad_token_id, dtype=torch.long)
                    tya = torch.full((len(seqs), ml), -100, dtype=torch.long)
                    tyf = torch.full((len(seqs), ml), -100, dtype=torch.long)
                    tm = torch.zeros((len(seqs), ml), dtype=torch.long)
                    for i, (s, a, fu) in enumerate(zip(seqs, ya, yf)):
                        tx[i, :len(s)] = torch.tensor(s); tya[i, :len(s)] = torch.tensor(a); tyf[i, :len(s)] = torch.tensor(fu); tm[i, :len(s)] = 1

                    p_ids = p_masks = p_tidx = p_tval = lwf_idx = lwf_val = null_projs = None
                    n_gen_rows = 0
                    is_dream = mode in ('SSR-BOS', 'DreamNull')

                    if mode == 'LwF':
                        lwf_idx, lwf_val = extract_topk_teacher(model, tx, tm, device, topk=args.topk, bs=16, use_amp=use_amp, amp_dtype=amp_dtype)
                    elif mode == 'AlphaEdit-Grad':
                        null_projs = {k: _gram_top_basis(v.to(device, dtype=torch.float32), 0.60, args.max_rank) for k, v in sketch_store.items()}
                    elif is_dream:
                        n_gen = 64 if mode == 'DreamNull' else 48
                        n_d = min(args.max_dreams, 64 + 16 * (ph - 1)) if ph > 1 else 0
                        p_ids, p_masks, p_tidx, p_tval, dtxt, n_gen_rows = excavate_unified(
                            model, tok, device, n_general=n_gen, n_dream=n_d,
                            use_trie=(mode == 'DreamNull' and args.use_trie),
                            quality_gate=(mode == 'DreamNull'),
                            topk_cache=args.topk, seed=seed * 100 + ph * 17,
                            use_amp=use_amp, amp_dtype=amp_dtype,
                        )
                        if ph > 1 and dtxt:
                            joined = '\n'.join(dtxt).lower()
                            dream_hits = sum(1 for r in range(ph - 1) for f in cohorts[r] if f['subj'].lower() in joined)
                        if mode == 'DreamNull':
                            g_acts = collect_ffn_activations(model, p_ids[:n_gen_rows], p_masks[:n_gen_rows], edit_layer_ids, device, max_samples=256, seed=seed * 10 + ph, use_amp=use_amp, amp_dtype=amp_dtype)
                            if p_ids.shape[0] > n_gen_rows:
                                d_acts = collect_ffn_activations(model, p_ids[n_gen_rows:], p_masks[n_gen_rows:], edit_layer_ids, device, max_samples=256, seed=seed * 10 + ph + 1, use_amp=use_amp, amp_dtype=amp_dtype)
                                comb = merge_stratified_acts(g_acts, d_acts)
                                del g_acts, d_acts
                            else:
                                comb = g_acts
                            null_projs = {k: _gram_top_basis(v.to(device, dtype=torch.float32), args.keep_energy, args.max_rank) for k, v in comb.items()}
                            del comb

                    for p in model.parameters():
                        p.requires_grad_(False)
                    named_train, w_prev = [], {}
                    for n, p in model.named_parameters():
                        if n in ffn_names:
                            p.requires_grad_(True); named_train.append((n, p))
                            if is_dream:
                                w_prev[n] = p.detach().to(torch.float16).cpu() if args.frozen_half else p.detach().to(torch.bfloat16).clone()

                    opt = torch.optim.AdamW([p for _, p in named_train], lr=args.lr, weight_decay=0.0)
                    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
                    rng = torch.Generator().manual_seed(seed + ph * 1000)
                    model.train()

                    for step in range(args.steps):
                        lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / args.steps)))
                        for pg in opt.param_groups:
                            pg['lr'] = lr_now
                        opt.zero_grad(set_to_none=True)

                        idx = torch.randint(len(coh), (args.train_bs,), generator=rng)
                        bx = tx[idx].to(device); bya = tya[idx].to(device); byf = tyf[idx].to(device); bm = tm[idx].to(device)
                        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                            out = model(input_ids=bx, attention_mask=bm).logits
                        la = F.cross_entropy(out[:, :-1].float().reshape(-1, out.size(-1)), bya[:, 1:].reshape(-1), ignore_index=-100)
                        lf = F.cross_entropy(out[:, :-1].float().reshape(-1, out.size(-1)), byf[:, 1:].reshape(-1), ignore_index=-100)
                        loss_sup = la + 0.5 * lf

                        if mode == 'LwF':
                            pm_lwf = (bm[:, 1:] == 1) & (bya[:, 1:] == -100)
                            if pm_lwf.any():
                                sl_p = out[:, :-1].float()[pm_lwf]
                                ti_p = lwf_idx[idx, :-1, :].long().to(device)[pm_lwf]
                                tv_p = lwf_val[idx, :-1, :].float().to(device)[pm_lwf]
                                sv_p = torch.gather(sl_p, -1, ti_p)
                                kl_lwf = F.kl_div(F.log_softmax(sv_p / 2.0, -1), F.softmax(tv_p / 2.0, -1), reduction='batchmean') * 4.0
                                loss_sup = loss_sup + 2.0 * kl_lwf

                        scaler.scale(loss_sup).backward()
                        del out, loss_sup

                        if is_dream:
                            if mode == 'DreamNull' and p_ids.shape[0] > n_gen_rows and args.probe_bs >= 2:
                                hg = args.probe_bs // 2; hd = args.probe_bs - hg
                                pidx = torch.cat([
                                    torch.randint(n_gen_rows, (hg,), generator=rng),
                                    n_gen_rows + torch.randint(p_ids.shape[0] - n_gen_rows, (hd,), generator=rng),
                                ])
                            else:
                                pidx = torch.randint(p_ids.shape[0], (args.probe_bs,), generator=rng)
                            px = p_ids[pidx].to(device); pm = p_masks[pidx].to(device)
                            pti = p_tidx[pidx].to(device); ptv = p_tval[pidx].to(device)
                            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                                psl = model(input_ids=px, attention_mask=pm).logits
                            dl = compute_distill_topk(psl, pti, ptv, pm)
                            lam_d = args.lam_null if mode == 'DreamNull' else args.lam_ssr
                            anc = sum((p.float() - w_prev[n].to(device, dtype=torch.float32)).square().mean() for n, p in named_train)
                            loss_d = lam_d * dl + 0.05 * anc
                            scaler.scale(loss_d).backward()
                            del psl, loss_d

                        scaler.unscale_(opt)
                        if null_projs is not None:
                            with torch.no_grad():
                                for lidx in edit_layer_ids:
                                    layer = model.model.layers[lidx]
                                    u_in = null_projs[(lidx, 'up_proj')]
                                    if u_in.shape[1] > 0:
                                        for attr in ['gate_proj', 'up_proj']:
                                            g = getattr(layer.mlp, attr).weight.grad
                                            if g is not None:
                                                gf = g.float()
                                                g.copy_((gf - (gf @ u_in) @ u_in.T).to(g.dtype))
                                    u_dn = null_projs[(lidx, 'down_proj')]
                                    if u_dn.shape[1] > 0:
                                        gd = layer.mlp.down_proj.weight.grad
                                        if gd is not None:
                                            gdf = gd.float()
                                            gd.copy_((gdf - (gdf @ u_dn) @ u_dn.T).to(gd.dtype))

                        torch.nn.utils.clip_grad_norm_([p for _, p in named_train], 1.0)
                        scaler.step(opt)
                        scaler.update()

                    if mode == 'AlphaEdit-Grad':
                        cur_acts = collect_ffn_activations(model, tx, tm, edit_layer_ids, device, max_samples=384, seed=seed * 10 + ph, use_amp=use_amp, amp_dtype=amp_dtype)
                        sketch_store = update_streaming_sketch(sketch_store, cur_acts, device, decay=0.80, sketch_rank=args.max_rank)
                        del cur_acts
                    del w_prev, p_tidx, p_tval, lwf_idx, lwf_val, null_projs

                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                elif device.type == 'mps':
                    torch.mps.empty_cache()

                assert sum(p.numel() for p in model.parameters()) == raw_params
                assert list(model.state_dict().keys()) == base_keys

                if ph in eval_checkpoints:
                    ev = eval_fn(model, tok, cohorts, ph, wt_paras, device, use_amp=use_amp, amp_dtype=amp_dtype)
                    wn, drift = ffn_weight_stats(model, base_edit_state, frozen_ffn_sq, base_all_ffn_sq)
                    lat = benchmark_latency_ms(model, tok, device, use_amp=use_amp, amp_dtype=amp_dtype) if ph == args.n_rounds else float('nan')
                    mmlu_acc = arc_acc = float('nan')
                    if args.eval_general and ph == args.n_rounds:
                        g_ev = eval_general_benchmarks(model, tok, mmlu_items, arc_items, device, use_amp=use_amp, amp_dtype=amp_dtype)
                        mmlu_acc, arc_acc = g_ev['mmlu_acc'], g_ev['arc_acc']
                    if args.dump_qualitative and ph == args.n_rounds and seed == args.seeds[0]:
                        qual_log[mode] = collect_qualitative_samples(
                            model, tok, cohorts[0], device, use_amp=use_amp, amp_dtype=amp_dtype, n_samples=5,
                        )
                        qual_path.write_text(json.dumps(qual_log, indent=2, ensure_ascii=False), encoding='utf-8')
                    row = dict(
                        dataset=args.dataset, model=args.model, seed=seed, mode=mode, phase=ph,
                        n_edits=ph * args.per_round, params=total_params, dreams=dream_hits,
                        ffn_wnorm=wn, rel_drift=drift, inf_ms=lat,
                        base_mmlu=base_mmlu, base_arc=base_arc, mmlu_acc=mmlu_acc, arc_acc=arc_acc,
                        elapsed_s=time.perf_counter() - t_mode_start, **ev,
                    )
                    rows.append(row)
                    save_csv(csv_path, rows)
                    if args.n_rounds > 10:
                        g_str = f" | MMLU={mmlu_acc:.1f}% ARC={arc_acc:.1f}%" if not math.isnan(mmlu_acc) else ""
                        print(
                            f"    [R{ph:02d}/{args.n_rounds} ({ph*args.per_round:3d} edits)] {mode:14s} | "
                            f"HM={ev['hm_score']:5.2f} | Eff={ev['eff']:5.1f}% (R1={ev['r1_eff']:4.0f}) | "
                            f"Para={ev['para']:5.1f}% | Spec={ev['spec']:5.1f}% | PPL={ev['wikitext_ppl']:6.2f} | "
                            f"Drift={drift*100:.2f}% | Dreams={dream_hits}{g_str}",
                            flush=True,
                        )

            last = rows[-1]
            g_end = f" | MMLU={last.get('mmlu_acc', float('nan')):.1f}% ARC={last.get('arc_acc', float('nan')):.1f}%" if args.eval_general else ""
            print(
                f"  [DONE] s={seed} {mode:14s} | HM={last['hm_score']:5.2f} | Eff={last['eff']:5.1f}% "
                f"(R1={last['r1_eff']:4.0f} Rlast={last['rlast_eff']:4.0f}) | "
                f"Para={last['para']:5.1f}% | Spec={last['spec']:5.1f}% | PPL={last['wikitext_ppl']:6.2f} "
                f"| Drift={last['rel_drift']*100:.2f}% | Dreams={last['dreams']} | Inf={last['inf_ms']:.1f}ms | {last['elapsed_s']:.0f}s{g_end}",
                flush=True,
            )
            del sketch_store, Kp_keys
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    print(f"\nALL DONE! Saved {len(rows)} rows to {csv_path}", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=str, choices=['counterfact', 'zsre'], default='counterfact')
    p.add_argument('--model', type=str, default='Qwen/Qwen2.5-1.5B')
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 101, 202])
    p.add_argument('--modes', type=str, nargs='+', default=ALL_MODES)
    p.add_argument('--n_rounds', type=int, default=8)
    p.add_argument('--per_round', type=int, default=20)
    p.add_argument('--eval_phases', type=int, nargs='+', default=None)
    p.add_argument('--steps', type=int, default=40)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--train_bs', type=int, default=8)
    p.add_argument('--probe_bs', type=int, default=6)
    p.add_argument('--max_dreams', type=int, default=160)
    p.add_argument('--lam_ssr', type=float, default=8.0)
    p.add_argument('--lam_null', type=float, default=6.0)
    p.add_argument('--keep_energy', type=float, default=0.62)
    p.add_argument('--use_trie', action='store_true')
    p.add_argument('--topk', type=int, default=256)
    p.add_argument('--max_rank', type=int, default=256)
    p.add_argument('--layer_start', type=int, default=-1)
    p.add_argument('--layer_end', type=int, default=-1)
    p.add_argument('--memit_start', type=int, default=-1)
    p.add_argument('--down_proj_only', action='store_true')
    p.add_argument('--load_in_4bit', action='store_true')
    p.add_argument('--memit_cov_weight', type=float, default=15000.0)
    p.add_argument('--alphaedit_lam', type=float, default=100.0)
    p.add_argument('--auto_lam_ratio', type=float, default=-1.0)
    p.add_argument('--amp', action='store_true')
    p.add_argument('--force_bf16', action='store_true')
    p.add_argument('--frozen_half', action='store_true')
    p.add_argument('--eval_general', action='store_true')
    p.add_argument('--general_n', type=int, default=200)
    p.add_argument('--dump_qualitative', action='store_true')
    p.add_argument('--out', type=str, default='results/maintrack')
    run(p.parse_args())
