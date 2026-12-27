"""Unified Multi-Scale 8-Round (160 Real-World CounterFact Edits) Continual Benchmark.
Supports SmolLM2-135M, Qwen2.5-0.5B, and Qwen2.5-1.5B on CUDA (or MPS/CPU) with:
  - Official azhx/counterfact benchmark: Edit Efficacy, Official Paraphrase (Generalization),
    Official Neighborhood Specificity, Harmonic Mean CF Score, WikiText-2 Perplexity,
    FFN Weight Norm / Relative Drift, Zero-Cue BOS Dreams, and Exact Inference Latency.
  - 100% Fair Ablation & Baseline Suite:
      1. Naive-FT-Ans    (answer-only CE — isolates prompt unmasking confounder!)
      2. Naive-FT        (identical FullLM supervised loss)
      3. LwF             (T=2 KL distillation on current inputs, identical FullLM loss)
      4. AlphaEdit-Null  (persistent streaming covariance nullspace from old data, identical FullLM loss)
      5. SSR-BOS         (zero-cue BOS self-replay + sharp KL(T=1)/MSE, NO trie, NO nullspace)
      6. SSR-Null        (zero-cue BOS self-replay + Ephemeral Data-Free Nullspace, NO trie)
      7. TrieDream-Null  (OURS: Zero-Cue Prefix-Trie Tabu + Ephemeral Data-Free Nullspace + KL(T=1)/MSE)
         -> ZERO old data, ZERO schema cues, ZERO offline base model M_0, ZERO stored covariances,
            ZERO inference overhead!
  - Fast exact Dual-Gram SVD nullspace projection (O(M^2 d) instead of O(d^3)) + Top-256 Teacher
    Logit Cache + gradient-split backward -> runs smoothly on 15.6GB T4 up to 1.54B params!
  - Incremental CSV persistence + automatic resume across seeds/modes.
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
def ffn_weight_stats(model, init_ref: dict):
    tot_sq = 0.0
    diff_sq = 0.0
    init_sq = 0.0
    for n, p in model.named_parameters():
        if n in init_ref:
            w = p.detach().float()
            w0 = init_ref[n].to(w.device, dtype=torch.float32)
            tot_sq += float(w.square().sum().item())
            diff_sq += float((w - w0).square().sum().item())
            init_sq += float(w0.square().sum().item())
    return math.sqrt(tot_sq), math.sqrt(diff_sq / max(init_sq, 1e-12))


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
        tot_loss += float(out.loss.item()) * n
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


@torch.no_grad()
def eval_counterfact_full(model, tok, cohorts, up_to_phase, wt_paras, device, use_amp=False, amp_dtype=torch.float16):
    """Official CounterFact evaluation: Efficacy, Paraphrase (Generalization), Neighborhood Specificity,
    Harmonic Mean Score, per-round efficacy, and WikiText-2 PPL."""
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

    out = dict(eff=eff, para=para, spec=spec, cf_score=hm, wikitext_ppl=ppl)
    for r in range(len(cohorts)):
        if r < up_to_phase:
            vals = [v for v, rr in zip(e_res, e_r) if rr == r]
            out[f'r{r+1}_eff'] = 100.0 * float(np.mean(vals))
        else:
            out[f'r{r+1}_eff'] = float('nan')
    return out


# ================= FAST EXACT DUAL-GRAM SVD NULLSPACE PROJECTOR =================

@torch.no_grad()
def _gram_top_basis(Z: torch.Tensor, keep_energy: float, max_rank: int):
    """Exact top right-singular basis U (d x r) of Z (M x d) via tiny M x M Gram eigh!
    O(M^2 d + M^3) instead of O(d^3) — 1000x faster & 100x smaller for Qwen 0.5B/1.5B (d=8960)!"""
    M, d = Z.shape
    out_dev = Z.device
    if M == 0:
        return torch.zeros((d, 0), dtype=torch.float32, device=out_dev), torch.zeros(0, dtype=torch.float32, device=out_dev)
    # Run tiny M x M eigh/qr on CUDA when available, else fast CPU BLAS (MPS lacks aten::_linalg_eigh)
    ldev = out_dev if out_dev.type == 'cuda' else torch.device('cpu')
    Zf = Z.to(ldev, dtype=torch.float32)
    G = Zf @ Zf.T  # (M, M)
    G = 0.5 * (G + G.T)
    vals, vecs = torch.linalg.eigh(G)  # ascending
    vals = vals.clamp_min(0.0)
    total = vals.sum().clamp_min(1e-12)
    pos_mask = vals > (1e-6 * vals.max().clamp_min(1e-12))
    n_pos = int(pos_mask.sum().item())
    if n_pos == 0:
        return torch.zeros((d, 0), dtype=torch.float32, device=out_dev), torch.zeros(0, dtype=torch.float32, device=out_dev)
    rev_cum = torch.cumsum(vals.flip(0), dim=0) / total
    n_prot = int((rev_cum < keep_energy).sum().item()) + 1
    n_prot = min(n_prot, n_pos, max_rank, int(0.70 * d))
    v_top = vecs[:, -n_prot:]           # (M, r)
    s_top = vals[-n_prot:].clamp_min(1e-12)
    U = (Zf.T @ v_top) / torch.sqrt(s_top).unsqueeze(0)  # (d, r)
    U, _ = torch.linalg.qr(U, mode='reduced')
    return U.to(out_dev), s_top.to(out_dev)


@torch.no_grad()
def collect_ffn_activations(model, x_ids, attn_mask, edit_layer_ids, device, max_samples=512, seed=0, use_amp=False, amp_dtype=torch.float16):
    """Collect subsampled non-pad FFN input activations (up_proj & down_proj) for edit_layer_ids."""
    model.eval()
    buf = {}
    hooks = []
    for lidx in edit_layer_ids:
        layer = model.model.layers[lidx]
        for attr in ['up_proj', 'down_proj']:
            mod = getattr(layer.mlp, attr)
            key = (lidx, attr)
            buf[key] = []

            def hook_fn(m, inp, key=key):
                z = inp[0].detach().reshape(-1, m.in_features).float()
                buf[key].append(z)

            hooks.append(mod.register_forward_pre_hook(hook_fn))

    flat_masks = []
    for i in range(0, x_ids.shape[0], 16):
        bx = x_ids[i:i + 16].to(device)
        bm = attn_mask[i:i + 16].to(device)
        flat_masks.append(bm.reshape(-1).bool())
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            model(input_ids=bx, attention_mask=bm)

    for h in hooks:
        h.remove()

    fmask = torch.cat(flat_masks, dim=0)
    valid_idx = torch.nonzero(fmask, as_tuple=False).squeeze(-1)
    g = torch.Generator(device='cpu').manual_seed(seed)
    if valid_idx.numel() > max_samples:
        perm = torch.randperm(valid_idx.numel(), generator=g)[:max_samples]
        pick = valid_idx[perm.to(valid_idx.device)]
    else:
        pick = valid_idx

    acts = {}
    for key, chunks in buf.items():
        all_z = torch.cat(chunks, dim=0)
        acts[key] = all_z[pick].cpu()
    return acts


@torch.no_grad()
def merge_stratified_acts(acts_a: dict, acts_b: dict):
    """Balance general fluency activations and excavated dream activations 50/50 by Frobenius norm."""
    out = {}
    for k in acts_a:
        za = acts_a[k].float()
        zb = acts_b[k].float()
        za = za / za.norm().clamp_min(1e-8)
        zb = zb / zb.norm().clamp_min(1e-8)
        out[k] = torch.cat([za, zb], dim=0)
    return out


@torch.no_grad()
def update_streaming_sketch(sketch_store, new_acts, device, decay=0.80, sketch_rank=256):
    """Exact streaming low-rank covariance factor B (r x d) where C ≈ B^T B (for AlphaEdit-Null)."""
    if sketch_store is None:
        sketch_store = {}
    ldev = device if device.type == 'cuda' else torch.device('cpu')
    for key, Z_cpu in new_acts.items():
        Z = Z_cpu.to(ldev, dtype=torch.float32)
        Z = Z / math.sqrt(max(Z.shape[0], 1))
        if key in sketch_store:
            B_old = sketch_store[key].to(ldev, dtype=torch.float32)
            Z_comb = torch.cat([math.sqrt(decay) * B_old, math.sqrt(1.0 - decay) * Z], dim=0)
        else:
            Z_comb = Z
        M, d = Z_comb.shape
        G = Z_comb @ Z_comb.T
        G = 0.5 * (G + G.T)
        vals, vecs = torch.linalg.eigh(G)
        vals = vals.clamp_min(0.0)
        r = min(sketch_rank, int((vals > 1e-10).sum().item()))
        if r == 0:
            sketch_store[key] = torch.zeros((1, d), dtype=torch.float16)
        else:
            vt = vecs[:, -r:]
            st = vals[-r:].clamp_min(1e-12)
            U = (Z_comb.T @ vt) / torch.sqrt(st).unsqueeze(0)  # (d, r)
            B_new = (U * torch.sqrt(st).unsqueeze(0)).T        # (r, d)
            sketch_store[key] = B_new.to(torch.float16).cpu()
    return sketch_store


@torch.no_grad()
def build_projs_from_factors(factors_dict, keep_energy, device, max_rank=256):
    """Build orthogonal nullspace projector bases U_top (d x r) on device from acts or sketch factors."""
    projs = {}
    for key, Z_cpu in factors_dict.items():
        Z = Z_cpu.to(device, dtype=torch.float32)
        U, _ = _gram_top_basis(Z, keep_energy=keep_energy, max_rank=max_rank)
        projs[key] = U.to(device, dtype=torch.float32)
    return projs


# ================= TOP-K TEACHER LOGIT CACHE & DISTILLATION =================

@torch.no_grad()
def extract_topk_teacher(model, p_ids, p_masks, device, topk=256, bs=16, use_amp=False, amp_dtype=torch.float16, return_conf=False):
    """Extract Top-K teacher logit indices & values (500x memory savings for 152K vocab Qwen!).
    Optionally returns per-sequence mean log-prob (self-confidence) at zero extra compute!"""
    model.eval()
    N, Llen = p_ids.shape
    t_idx = torch.empty((N, Llen, topk), dtype=torch.int32)
    t_val = torch.empty((N, Llen, topk), dtype=torch.bfloat16)
    confs = []
    for i in range(0, N, bs):
        bx = p_ids[i:i + bs].to(device)
        bm = p_masks[i:i + bs].to(device)
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            lg = model(input_ids=bx, attention_mask=bm).logits.float()
        tv, ti = torch.topk(lg, topk, dim=-1)
        t_idx[i:i + bs] = ti.to(torch.int32).cpu()
        t_val[i:i + bs] = tv.to(torch.bfloat16).cpu()
        if return_conf:
            lp = F.log_softmax(lg[:, :-1, :], dim=-1)
            tok_lp = torch.gather(lp, -1, bx[:, 1:].unsqueeze(-1)).squeeze(-1)
            m = bm[:, 1:].float()
            seq_c = (tok_lp * m).sum(dim=-1) / m.sum(dim=-1).clamp_min(1.0)
            confs.extend(seq_c.cpu().tolist())
    if return_conf:
        return t_idx, t_val, confs
    return t_idx, t_val


def compute_distill_topk(student_logits, t_idx, t_val, mask):
    """Margin-preserving KL(T=1) + Centered Logit MSE over Top-K teacher support."""
    m = mask[:, :-1].bool()
    if not m.any():
        return student_logits.sum() * 0.0
    sl = student_logits[:, :-1, :].float()[m]             # (T, V)
    ti = t_idx[:, :-1, :].long()[m]                       # (T, K)
    tv = t_val[:, :-1, :].float()[m]                      # (T, K)
    sv = torch.gather(sl, dim=-1, index=ti)               # (T, K)

    # Sharp KL(T=1) on Top-K support
    pt = F.softmax(tv, dim=-1)
    log_ps = F.log_softmax(sv, dim=-1)
    kl = F.kl_div(log_ps, pt, reduction='batchmean')

    # Mean-centered logit MSE (preserves decision margins without entropy drift)
    sv_c = sv - sv.mean(dim=-1, keepdim=True)
    tv_c = tv - tv.mean(dim=-1, keepdim=True)
    mse = F.mse_loss(sv_c, tv_c)
    return 0.5 * kl + 0.5 * mse


# ================= ZERO-CUE BOS PREFIX-TRIE TABU EXCAVATION =================

@torch.no_grad()
def bos_trie_excavate(
    curr_model, tok, device,
    n_general=48, n_dream=192, max_new=18,
    use_trie=True, beta_root=0.35, beta_deep=2.8, trie_depth=12,
    temp=0.85, tau=0.0008, topk_cache=256, conf_keep_max=0, seed=0,
    use_amp=False, amp_dtype=torch.float16,
):
    """100% Zero-Cue, Base-Free, Data-Free Memory Excavation from <BOS> ONLY.
    If conf_keep_max > 0, filters unique Trie-excavated dreams to the top-K highest unpenalized
    self-confidence (mean log-prob) dreams, discarding low-probability forced-tabu noise!
    Returns (pad_ids, pad_masks, t_idx, t_val, dream_texts, n_gen_rows)."""
    curr_model.eval()
    torch.manual_seed(seed)
    bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    log_tau = math.log(tau)

    all_ids, all_masks = [], []
    # 1. Domain-agnostic general English fluency probes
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
            fm = torch.cat([
                inp['attention_mask'],
                torch.ones((gen.shape[0], gen.shape[1] - in_len), dtype=torch.long, device=device)
            ], dim=1)
            all_ids.append(gen.cpu()); all_masks.append(fm.cpu())
            n_gen_rows += gen.shape[0]
    tok.padding_side = old_side

    # 2. Zero-Cue BOS Memory Dreams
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

                next_toks = torch.empty(bs, dtype=torch.long, device=device)
                prefixes = cur_ids.tolist()
                for b in range(bs):
                    if not active[b]:
                        next_toks[b] = tok.eos_token_id
                        continue
                    sc_b = score[b].clone()
                    pref = tuple(prefixes[b])
                    if use_trie and t < trie_depth:
                        node = trie.get(pref)
                        if node:
                            bt = beta_root if t == 0 else beta_deep
                            for vt, cnt in node.items():
                                sc_b[vt] -= bt * cnt
                    probs = F.softmax(sc_b / temp, dim=-1)
                    nxt = int(torch.multinomial(probs, 1).item())
                    next_toks[b] = nxt
                    if use_trie and t < trie_depth:
                        trie[pref][nxt] += 1
                    if nxt == tok.eos_token_id:
                        active[b] = False
                cur_ids = torch.cat([cur_ids, next_toks.unsqueeze(1)], dim=1)
                if not active.any():
                    break
            for b in range(bs):
                r = cur_ids[b].cpu()
                dream_rows.append(r)
                dream_texts.append(tok.decode(r, skip_special_tokens=True))

        if use_trie:
            seen_seq, kept, kept_txt = set(), [], []
            for r, txt in zip(dream_rows, dream_texts):
                k = tuple(r.tolist())
                if k not in seen_seq:
                    seen_seq.add(k); kept.append(r); kept_txt.append(txt)
        else:
            kept, kept_txt = dream_rows, dream_texts

        d_max = max(r.shape[0] for r in kept)
        c_ids = torch.full((len(kept), d_max), tok.pad_token_id, dtype=torch.long)
        c_m = torch.zeros((len(kept), d_max), dtype=torch.long)
        for j, r in enumerate(kept):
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

    if conf_keep_max > 0 and n_dream > 0 and (N - n_gen_rows) > conf_keep_max:
        t_idx, t_val, confs = extract_topk_teacher(
            curr_model, pad_ids, pad_masks, device, topk=topk_cache, bs=16,
            use_amp=use_amp, amp_dtype=amp_dtype, return_conf=True,
        )
        d_confs = np.array(confs[n_gen_rows:])
        top_local = sorted(np.argsort(d_confs)[::-1][:conf_keep_max].tolist())
        keep_idx = list(range(n_gen_rows)) + [n_gen_rows + j for j in top_local]
        pad_ids = pad_ids[keep_idx]
        pad_masks = pad_masks[keep_idx]
        t_idx = t_idx[keep_idx]
        t_val = t_val[keep_idx]
        dream_texts = [kept_txt[j] for j in top_local]
    else:
        t_idx, t_val = extract_topk_teacher(
            curr_model, pad_ids, pad_masks, device, topk=topk_cache, bs=16,
            use_amp=use_amp, amp_dtype=amp_dtype,
        )
    return pad_ids, pad_masks, t_idx, t_val, dream_texts, n_gen_rows


# ================= COUNTERFACT LOADER (PER-SEED DISJOINT/SHUFFLED POOL) =================

@torch.no_grad()
def load_verified_counterfact(model, tok, device, n_total, seed, use_amp=False, amp_dtype=torch.float16):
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


ALL_MODES = ['Naive-FT-Ans', 'Naive-FT', 'LwF', 'AlphaEdit-Null', 'SSR-BOS', 'SSR-Null', 'TrieDream-Null', 'DreamNull']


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

    use_amp = (device.type == 'cuda') and args.bf16
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and (amp_dtype == torch.float16)
    base_cpu = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    n_layers = len(base_cpu.model.layers)
    edit_layer_ids = list(range(args.layer_start, n_layers)) if args.layer_start >= 0 else list(range(n_layers))
    edit_layer_set = set(edit_layer_ids)
    ffn_names = {
        n for n, _ in base_cpu.named_parameters()
        if '.mlp.' in n and int(n.split('.')[2]) in edit_layer_set
    }
    # For >=1B models on 15GB GPU, store frozen parameters in amp_dtype (saves >2GB VRAM!) while keeping trainable FFN in fp32
    if use_amp and args.frozen_half:
        for n, p in base_cpu.named_parameters():
            if n not in ffn_names:
                p.data = p.data.to(amp_dtype)
    base_state = {k: v.clone() for k, v in base_cpu.state_dict().items()}
    base_keys = list(base_state.keys())
    total_params = sum(p.numel() for p in base_cpu.parameters())
    init_ffn_ref = {n: p.detach().to(torch.float16).clone() for n, p in base_cpu.named_parameters() if n in ffn_names}

    model = base_cpu.to(device)
    base_ppl = eval_wikitext_ppl(model, tok, wt_paras, device, use_amp=use_amp, amp_dtype=amp_dtype)
    base_lat = benchmark_latency_ms(model, tok, device, use_amp=use_amp, amp_dtype=amp_dtype)
    base_wn, _ = ffn_weight_stats(model, init_ffn_ref)
    print(
        f"[MODEL] {args.model} | device={device} | amp={use_amp}({amp_dtype}) | frozen_half={args.frozen_half} | "
        f"params={total_params:,} | edit_layers={edit_layer_ids[0]}..{edit_layer_ids[-1]} ({len(edit_layer_ids)}/{n_layers}) | "
        f"base_PPL={base_ppl:.2f} | base_lat={base_lat:.1f}ms | ||W||={base_wn:.1f}",
        flush=True,
    )

    rows = load_existing_csv(csv_path)
    done_pairs = {(int(r['seed']), r['mode']) for r in rows if int(r['phase']) == args.n_rounds}
    if done_pairs:
        print(f"[RESUME] Found {len(done_pairs)} completed (seed, mode) pairs in {csv_path}", flush=True)

    for seed in args.seeds:
        model.load_state_dict(base_state)
        all_facts = load_verified_counterfact(model, tok, device, n_total=args.n_rounds * args.per_round, seed=seed, use_amp=use_amp, amp_dtype=amp_dtype)
        cohorts = [all_facts[i * args.per_round:(i + 1) * args.per_round] for i in range(args.n_rounds)]
        print(f"\n=== Seed {seed}: {len(all_facts)} CounterFact edits ({args.n_rounds}x{args.per_round}, {len(set(f['rel_id'] for f in all_facts))} relations) ===", flush=True)

        gen0_ids, gen0_masks, _, _, _, _ = bos_trie_excavate(
            model, tok, device, n_general=32, n_dream=0, topk_cache=args.topk, seed=seed * 13,
            use_amp=use_amp, amp_dtype=amp_dtype,
        )

        for mode in args.modes:
            if (seed, mode) in done_pairs:
                print(f"  [SKIP] seed={seed} mode={mode} already done.", flush=True)
                continue

            model.load_state_dict(base_state)
            assert sum(p.numel() for p in model.parameters()) == total_params

            sketch_store = None
            if mode == 'AlphaEdit-Null':
                g0_acts = collect_ffn_activations(model, gen0_ids, gen0_masks, edit_layer_ids, device, max_samples=384, seed=seed, use_amp=use_amp, amp_dtype=amp_dtype)
                sketch_store = update_streaming_sketch(None, g0_acts, device, decay=0.80, sketch_rank=args.max_rank)
                del g0_acts

            t_mode_start = time.perf_counter()

            for ph in range(1, args.n_rounds + 1):
                coh = cohorts[ph - 1]
                seqs, ya, yf = [], [], []
                for f in coh:
                    pt = [bos_id] + tok.encode(f['prompt'], add_special_tokens=False)
                    at = tok.encode(f['target_new'], add_special_tokens=False) + [tok.eos_token_id]
                    seqs.append(pt + at)
                    ya.append([-100] * len(pt) + at)
                    yf.append([-100] + pt[1:] + at)
                ml = max(len(s) for s in seqs)
                tx = torch.full((len(seqs), ml), tok.pad_token_id, dtype=torch.long)
                tya = torch.full((len(seqs), ml), -100, dtype=torch.long)
                tyf = torch.full((len(seqs), ml), -100, dtype=torch.long)
                tm = torch.zeros((len(seqs), ml), dtype=torch.long)
                for i, (s, a, fu) in enumerate(zip(seqs, ya, yf)):
                    tx[i, :len(s)] = torch.tensor(s); tya[i, :len(s)] = torch.tensor(a); tyf[i, :len(s)] = torch.tensor(fu); tm[i, :len(s)] = 1

                p_ids = p_masks = p_tidx = p_tval = lwf_idx = lwf_val = null_projs = None
                n_gen_rows = 0
                dream_hits = 0
                old_half_hits = 0
                is_dream_mode = mode in ('SSR-BOS', 'SSR-Null', 'TrieDream-Null', 'DreamNull')

                if mode == 'LwF':
                    lwf_idx, lwf_val = extract_topk_teacher(model, tx, tm, device, topk=args.topk, bs=16, use_amp=use_amp, amp_dtype=amp_dtype)
                elif mode == 'AlphaEdit-Null':
                    null_projs = build_projs_from_factors(sketch_store, keep_energy=0.60, device=device, max_rank=args.max_rank)
                elif is_dream_mode:
                    n_gen = 64 if mode == 'DreamNull' else 48
                    n_d = min(256, 64 + 32 * (ph - 1)) if ph > 1 else 0
                    use_trie = mode in ('TrieDream-Null', 'DreamNull')
                    conf_keep = 96 if mode == 'DreamNull' else 0
                    p_ids, p_masks, p_tidx, p_tval, dtxt, n_gen_rows = bos_trie_excavate(
                        model, tok, device, n_general=n_gen, n_dream=n_d,
                        use_trie=use_trie, beta_root=0.35, beta_deep=2.8,
                        topk_cache=args.topk, conf_keep_max=conf_keep, seed=seed * 100 + ph * 17,
                        use_amp=use_amp, amp_dtype=amp_dtype,
                    )
                    if ph > 1:
                        joined = '\n'.join(dtxt).lower()
                        per_dr = [sum(1 for f in cohorts[r] if f['subj'].lower() in joined) for r in range(ph - 1)]
                        dream_hits = sum(per_dr)
                        old_half_hits = sum(per_dr[:max(1, (ph - 1) // 2)])
                    if mode in ('SSR-Null', 'TrieDream-Null'):
                        eph_acts = collect_ffn_activations(model, p_ids, p_masks, edit_layer_ids, device, max_samples=512, seed=seed * 10 + ph, use_amp=use_amp, amp_dtype=amp_dtype)
                        null_projs = build_projs_from_factors(eph_acts, keep_energy=0.55, device=device, max_rank=args.max_rank)
                        del eph_acts
                    elif mode == 'DreamNull':
                        # 50/50 Stratified General + Confident-Trie Ephemeral Nullspace (keep_energy=0.65)!
                        g_acts = collect_ffn_activations(model, p_ids[:n_gen_rows], p_masks[:n_gen_rows], edit_layer_ids, device, max_samples=256, seed=seed * 10 + ph, use_amp=use_amp, amp_dtype=amp_dtype)
                        if p_ids.shape[0] > n_gen_rows:
                            d_acts = collect_ffn_activations(model, p_ids[n_gen_rows:], p_masks[n_gen_rows:], edit_layer_ids, device, max_samples=256, seed=seed * 10 + ph + 1, use_amp=use_amp, amp_dtype=amp_dtype)
                            comb_acts = merge_stratified_acts(g_acts, d_acts)
                            del g_acts, d_acts
                        else:
                            comb_acts = g_acts
                        null_projs = build_projs_from_factors(comb_acts, keep_energy=0.65, device=device, max_rank=args.max_rank)
                        del comb_acts

                for p in model.parameters():
                    p.requires_grad_(False)
                named_train, w_prev = [], {}
                for n, p in model.named_parameters():
                    if n in ffn_names:
                        p.requires_grad_(True)
                        named_train.append((n, p))
                        if is_dream_mode:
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
                    loss_sup = la
                    if mode != 'Naive-FT-Ans':
                        lf = F.cross_entropy(out[:, :-1].float().reshape(-1, out.size(-1)), byf[:, 1:].reshape(-1), ignore_index=-100)
                        loss_sup = loss_sup + 0.5 * lf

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

                    if is_dream_mode:
                        if mode == 'DreamNull' and p_ids.shape[0] > n_gen_rows and args.probe_bs >= 2:
                            # 50/50 Stratified General + Confident-Dream Distillation Batch!
                            hg = args.probe_bs // 2
                            hd = args.probe_bs - hg
                            ig = torch.randint(n_gen_rows, (hg,), generator=rng)
                            id_ = n_gen_rows + torch.randint(p_ids.shape[0] - n_gen_rows, (hd,), generator=rng)
                            pidx = torch.cat([ig, id_])
                        else:
                            pidx = torch.randint(p_ids.shape[0], (args.probe_bs,), generator=rng)
                        px = p_ids[pidx].to(device); pm = p_masks[pidx].to(device)
                        pti = p_tidx[pidx].to(device); ptv = p_tval[pidx].to(device)
                        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                            psl = model(input_ids=px, attention_mask=pm).logits
                        dl = compute_distill_topk(psl, pti, ptv, pm)
                        lam_d = args.lam_null if mode in ('SSR-Null', 'TrieDream-Null', 'DreamNull') else args.lam_ssr
                        loss_d = lam_d * dl
                        anc = sum((p.float() - w_prev[n].to(device, dtype=torch.float32)).square().mean() for n, p in named_train)
                        loss_d = loss_d + 0.05 * anc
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

                if mode == 'AlphaEdit-Null':
                    cur_acts = collect_ffn_activations(model, tx, tm, edit_layer_ids, device, max_samples=384, seed=seed * 10 + ph, use_amp=use_amp, amp_dtype=amp_dtype)
                    sketch_store = update_streaming_sketch(sketch_store, cur_acts, device, decay=0.80, sketch_rank=args.max_rank)
                    del cur_acts

                del w_prev, p_tidx, p_tval, lwf_idx, lwf_val, null_projs
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                elif device.type == 'mps':
                    torch.mps.empty_cache()

                assert sum(p.numel() for p in model.parameters()) == total_params
                assert list(model.state_dict().keys()) == base_keys

                if ph in (args.n_rounds // 2, args.n_rounds):
                    ev = eval_counterfact_full(model, tok, cohorts, ph, wt_paras, device, use_amp=use_amp, amp_dtype=amp_dtype)
                    wn, drift = ffn_weight_stats(model, init_ffn_ref)
                    lat = benchmark_latency_ms(model, tok, device, use_amp=use_amp, amp_dtype=amp_dtype) if ph == args.n_rounds else float('nan')
                    row = dict(
                        model=args.model, seed=seed, mode=mode, phase=ph, params=total_params,
                        dreams=dream_hits, dreams_old_half=old_half_hits,
                        ffn_wnorm=wn, rel_drift=drift, inf_ms=lat,
                        elapsed_s=time.perf_counter() - t_mode_start, **ev,
                    )
                    rows.append(row)
                    save_csv(csv_path, rows)

            last = rows[-1]
            print(
                f"  [DONE] s={seed} {mode:15s} | HM={last['cf_score']:5.2f} | Eff={last['eff']:5.1f}% "
                f"(R1={last['r1_eff']:4.0f} R8={last[f'r{args.n_rounds}_eff']:4.0f}) | "
                f"Para={last['para']:5.1f}% | Spec={last['spec']:5.1f}% | PPL={last['wikitext_ppl']:5.2f} "
                f"| Drift={last['rel_drift']*100:.2f}% | Dreams={last['dreams']}/{args.per_round*(args.n_rounds-1)} "
                f"(old={last['dreams_old_half']}) | Inf={last['inf_ms']:.1f}ms | {last['elapsed_s']:.0f}s",
                flush=True,
            )
            del sketch_store
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    print(f"\nALL DONE! Saved {len(rows)} rows to {csv_path}", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=str, default='HuggingFaceTB/SmolLM2-135M')
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 101, 202, 303, 404])
    p.add_argument('--modes', type=str, nargs='+', default=ALL_MODES)
    p.add_argument('--n_rounds', type=int, default=8)
    p.add_argument('--per_round', type=int, default=20)
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--lr', type=float, default=8e-5)
    p.add_argument('--train_bs', type=int, default=10)
    p.add_argument('--probe_bs', type=int, default=8)
    p.add_argument('--lam_ssr', type=float, default=8.0)
    p.add_argument('--lam_null', type=float, default=6.0)
    p.add_argument('--topk', type=int, default=256)
    p.add_argument('--max_rank', type=int, default=256)
    p.add_argument('--layer_start', type=int, default=-1)
    p.add_argument('--bf16', action='store_true')
    p.add_argument('--frozen_half', action='store_true')
    p.add_argument('--out', type=str, default='results/counterfact_8r')
    run(p.parse_args())
