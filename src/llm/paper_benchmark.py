"""Paper-Grade Continual Knowledge Addition Benchmark across Multiple Seeds & LLM Scales.

Compares 7 methods under identical data (4 sequential cohorts x 20 novel facts = 80 facts,
6 diverse training templates, 2 strictly unseen held-out paraphrases H0/H1, model-verified
100%-baseline World QA, and WikiText-2 test perplexity):
  1. Naive-FT       : Standard sequential FFN fine-tuning
  2. LoRA-Merge     : Rank-16 FFN LoRA merged into weights after each round (0 extra inference params)
  3. EWC            : Diagonal Fisher Elastic Weight Consolidation (Kirkpatrick et al., 2017)
  4. LwF            : Learning without Forgetting KL(T=2) on current inputs (Li & Hoiem, 2016)
  5. AlphaEdit-Null : Online activation-nullspace gradient projection (AlphaEdit/GPM style)
  6. SSR            : Self-Synthesized Rehearsal (standard data-free self-replay, ACL 2024)
  7. TabuCDream     : OURS — Offline Base-Model Contrastive Logit-Difference Dreaming + Tabu Penalty
                      + KL(T=1) & Centered Logit MSE (100% data-free, 0 extra inference params)

Also verifies offline-only base-model usage and isolated inference latency / parameter parity.
"""
import argparse, csv, gc, json, math, os, statistics, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

import llm_continual_study as L
import llm_frontier_v2 as V2


# Extended candidate pool of real-world facts so every model gets a clean 100%-baseline World QA suite
WORLD_QA_POOL = L.WORLD_QA + [
    ('Paris is the capital of', 'France'),
    ('Berlin is the capital of', 'Germany'),
    ('Rome is the capital of', 'Italy'),
    ('Madrid is the capital of', 'Spain'),
    ('London is the capital of', 'the United Kingdom'),
    ('Beijing is the capital of', 'China'),
    ('Moscow is the capital of', 'Russia'),
    ('Ottawa is the capital of', 'Canada'),
    ('Canberra is the capital of', 'Australia'),
    ('New Delhi is the capital of', 'India'),
    ('The chemical symbol for oxygen is', 'O'),
    ('The chemical symbol for iron is', 'Fe'),
    ('The speed of light is faster than the speed of', 'sound'),
    ('A century has one hundred', 'years'),
    ('A hexagon has six', 'sides'),
    ('Water freezes at zero degrees', 'Celsius'),
]


@torch.no_grad()
def verify_model_world_qa(model, tok, device):
    """Select all World QA pairs that the base pretrained model gets 100% right at Phase 0."""
    model.eval()
    verified = []
    old_side = tok.padding_side
    tok.padding_side = 'left'
    for q, ans in WORLD_QA_POOL:
        inp = tok(q, return_tensors='pt').to(device)
        out = model.generate(**inp, max_new_tokens=6, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0, inp['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        if gen.lower().startswith(ans.lower()):
            verified.append((q, ans))
    tok.padding_side = old_side
    return verified


@torch.no_grad()
def eval_all_custom(model, tok, cohorts, active_phase, world_qa, wikitext_paras, device):
    row = {}
    seen_all, held_all = [], []
    for c, coh in enumerate(cohorts):
        sp = [p for f in coh for p in f['seen_prompts']]
        st = [f['value'] for f in coh for _ in f['seen_prompts']]
        hp = [p for f in coh for p in f['held_prompts']]
        ht = [f['value'] for f in coh for _ in f['held_prompts']]
        s_acc = L.eval_qa_batch(model, tok, sp, st, device)
        h_acc = L.eval_qa_batch(model, tok, hp, ht, device)
        row[f'c{c}_seen'] = s_acc
        row[f'c{c}_held'] = h_acc
        if c < active_phase:
            seen_all.append(s_acc)
            held_all.append(h_acc)
    row['joint_seen'] = float(np.mean(seen_all)) if seen_all else 0.0
    row['joint_held'] = float(np.mean(held_all)) if held_all else 0.0
    row['world_qa'] = L.eval_qa_batch(model, tok, [q for q, _ in world_qa], [a for _, a in world_qa], device)
    row['wikitext_ppl'] = L.eval_wikitext_ppl(model, tok, wikitext_paras, device)
    return row


@torch.no_grad()
def benchmark_inference_latency(model, tok, device, n_warmup=5, n_iters=25):
    """Isolated inference benchmark (batch=8, len=24 forward + 10-token generation)."""
    model.eval()
    prompts = ['The home city of Alden Marlow is'] * 8
    inp = tok(prompts, return_tensors='pt', padding=True).to(device)
    for _ in range(n_warmup):
        model(**inp)
    if device.type == 'mps':
        torch.mps.synchronize()
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(n_iters):
            model(**inp)
        if device.type == 'mps':
            torch.mps.synchronize()
        times.append((time.perf_counter() - t0) / n_iters * 1000.0)
    return statistics.median(times)


class LoRALinear(nn.Module):
    """Rank-r LoRA wrapper for FFN Linear layers that merges cleanly back to exact original weights."""
    def __init__(self, base_linear: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        dev = base_linear.weight.device
        dt = base_linear.weight.dtype
        self.A = nn.Parameter(torch.empty(r, base_linear.in_features, device=dev, dtype=dt))
        self.B = nn.Parameter(torch.zeros(base_linear.out_features, r, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale

    @torch.no_grad()
    def merge_to_linear(self):
        self.base.weight.add_((self.B @ self.A) * self.scale)
        return self.base


def wrap_ffn_lora(model, r=16, alpha=32.0):
    lora_params = []
    for layer in model.model.layers:
        for attr in ['gate_proj', 'up_proj', 'down_proj']:
            wrapped = LoRALinear(getattr(layer.mlp, attr), r=r, alpha=alpha)
            setattr(layer.mlp, attr, wrapped)
            lora_params.extend([wrapped.A, wrapped.B])
    return lora_params


@torch.no_grad()
def merge_ffn_lora(model):
    for layer in model.model.layers:
        for attr in ['gate_proj', 'up_proj', 'down_proj']:
            mod = getattr(layer.mlp, attr)
            if isinstance(mod, LoRALinear):
                setattr(layer.mlp, attr, mod.merge_to_linear())


def compute_fisher_diag(model, x_ids, y_labels, attn_mask, ffn_names, device, max_batches=8):
    """Empirical diagonal Fisher Information on FFN weights."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    named_ffn = {n: p for n, p in model.named_parameters() if n in ffn_names}
    for p in named_ffn.values():
        p.requires_grad_(True)
    fisher = {n: torch.zeros_like(p, device='cpu', dtype=torch.float32) for n, p in named_ffn.items()}
    N = x_ids.shape[0]
    bs = 16
    n_seen = 0
    for i in range(0, min(N, max_batches * bs), bs):
        bx = x_ids[i:i + bs].to(device)
        by = y_labels[i:i + bs].to(device)
        bm = attn_mask[i:i + bs].to(device)
        model.zero_grad(set_to_none=True)
        out = model(input_ids=bx, attention_mask=bm).logits
        loss = F.cross_entropy(out[:, :-1].reshape(-1, out.size(-1)), by[:, 1:].reshape(-1), ignore_index=-100)
        loss.backward()
        for n, p in named_ffn.items():
            if p.grad is not None:
                fisher[n].add_(p.grad.detach().cpu().float().square())
        n_seen += 1
    model.zero_grad(set_to_none=True)
    if n_seen > 0:
        for n in fisher:
            fisher[n].div_(n_seen)
    return fisher


@torch.no_grad()
def update_nullspace_cov(model, x_ids, attn_mask, device, cov_store=None, decay=0.7):
    """Collect input activation second moments for FFN down_proj & gate/up_proj (AlphaEdit/GPM style)."""
    model.eval()
    hooks = []
    cur_cov = {}
    counts = {}

    for lidx, layer in enumerate(model.model.layers):
        for attr in ['up_proj', 'down_proj']:
            key = (lidx, attr)
            mod = getattr(layer.mlp, attr)
            d = mod.in_features
            cur_cov[key] = torch.zeros((d, d), dtype=torch.float32, device='cpu')
            counts[key] = 0

            def hook_fn(m, inp, key=key):
                z = inp[0].detach().reshape(-1, m.in_features).cpu().float()
                cur_cov[key].addmm_(z.T, z)
                counts[key] += z.shape[0]

            hooks.append(mod.register_forward_pre_hook(hook_fn))

    for i in range(0, x_ids.shape[0], 16):
        bx = x_ids[i:i + 16].to(device)
        bm = attn_mask[i:i + 16].to(device)
        model(input_ids=bx, attention_mask=bm)

    for h in hooks:
        h.remove()

    if cov_store is None:
        cov_store = {}
    for key in cur_cov:
        c = cur_cov[key] / max(counts[key], 1)
        if key in cov_store:
            cov_store[key] = decay * cov_store[key] + (1.0 - decay) * c
        else:
            cov_store[key] = c
    return cov_store


@torch.no_grad()
def build_nullspace_projectors(cov_store, keep_energy=0.60, device='mps'):
    """Build orthogonal nullspace projector P = I - U_top U_top^T protecting top keep_energy variance."""
    projs = {}
    for key, c in cov_store.items():
        vals, vecs = torch.linalg.eigh(c.double())
        vals = vals.clamp_min(0)
        total = vals.sum().clamp_min(1e-12)
        # Eigenvalues are ascending; take largest until cumulative energy >= keep_energy (capped at 75% dims)
        rev_cum = torch.cumsum(vals.flip(0), dim=0) / total
        n_prot = int((rev_cum < keep_energy).sum().item()) + 1
        n_prot = min(n_prot, int(0.75 * len(vals)))
        u_top = vecs[:, -n_prot:].float()
        # Store u_top on device (apply G <- G - (G @ U) @ U^T — much faster & smaller than full d x d matrix!)
        projs[key] = u_top.to(device)
    return projs


@torch.no_grad()
def generate_ssr_probes(curr_model, tok, device, n_general=48, n_cue=160, seed=0):
    """Standard SSR (Self-Synthesized Rehearsal) data-free probe generation (NO contrastive, NO tabu)."""
    curr_model.eval()
    torch.manual_seed(seed)
    cues = [
        'The home city of', 'The academic specialty of',
        'The musical instrument played by', 'The favorite sport of',
        'People know that', 'A biography of',
    ]
    prompts = [L.GENERAL_STARTERS[i % len(L.GENERAL_STARTERS)] for i in range(n_general)]
    if n_cue > 0:
        prompts += [cues[i % len(cues)] for i in range(n_cue)]

    old_side = tok.padding_side
    tok.padding_side = 'left'
    all_ids, all_masks, all_logits, texts = [], [], [], []
    for i in range(0, len(prompts), 24):
        bp = prompts[i:i + 24]
        inp = tok(bp, return_tensors='pt', padding=True).to(device)
        in_len = inp['input_ids'].shape[1]
        gen = curr_model.generate(
            **inp, max_new_tokens=14, do_sample=True,
            temperature=0.9, top_p=0.95, pad_token_id=tok.eos_token_id,
        )
        full_mask = torch.cat([inp['attention_mask'], torch.ones((gen.shape[0], gen.shape[1] - in_len), dtype=torch.long, device=device)], dim=1)
        logits = curr_model(input_ids=gen, attention_mask=full_mask).logits.detach().to(torch.bfloat16).cpu()
        all_ids.append(gen.cpu()); all_masks.append(full_mask.cpu()); all_logits.append(logits)
        if i >= n_general:
            for row_ids in gen:
                texts.append(tok.decode(row_ids, skip_special_tokens=True))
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
    return pad_ids, pad_masks, pad_logits, texts


ALL_METHODS = ['Naive-FT', 'LoRA-Merge', 'EWC', 'LwF', 'AlphaEdit-Null', 'SSR', 'TabuCDream']


def run_benchmark(args):
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_only)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ds = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')
    wikitext_paras = [t.strip() for t in ds['text'] if len(t.strip()) > 160][:40]

    # Load base model once on CPU (fp32 for <=500M models)
    base_cpu = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=args.local_only, dtype=torch.float32)
    base_state = {k: v.clone() for k, v in base_cpu.state_dict().items()}
    base_keys = list(base_state.keys())
    total_params = sum(p.numel() for p in base_cpu.parameters())
    ffn_names = {n for n, _ in base_cpu.named_parameters() if '.mlp.' in n}
    init_ffn_ref = {n: p.detach().double().clone() for n, p in base_cpu.named_parameters() if '.mlp.' in n}

    model = base_cpu.to(device)
    world_qa = verify_model_world_qa(model, tok, device)
    base_lat_ms = benchmark_inference_latency(model, tok, device)
    base_wnorm, _ = L.ffn_weight_stats(model, init_ffn_ref)
    print(
        f"[MODEL] {args.model} | params={total_params:,} | verified_world_qa={len(world_qa)} | "
        f"base_inf_ms={base_lat_ms:.2f} | ||W||={base_wnorm:.1f}",
        flush=True,
    )

    # Learning rate scales gently with model size (135M -> 8e-5; 500M -> 4e-5)
    base_lr = args.lr
    steps = args.steps

    rows = []
    meta = dict(
        model=args.model, total_params=total_params, seeds=args.seeds, methods=args.modes,
        steps=steps, lr=base_lr, verified_world_qa=len(world_qa), base_inf_ms=base_lat_ms,
    )
    (out / 'metadata.json').write_text(json.dumps(meta, indent=2))

    for seed in args.seeds:
        cohorts = L.build_cohorts(seed=seed, n_cohorts=4, per_rel_per_cohort=5)
        model.load_state_dict(base_state)
        base_eval = eval_all_custom(model, tok, cohorts, 0, world_qa, wikitext_paras, device)

        # Pre-generate general baseline sequences for EWC / AlphaEdit Phase 0 initialization (strictly data-free!)
        gen0_ids, gen0_masks, _, _ = generate_ssr_probes(model, tok, device, n_general=32, n_cue=0, seed=seed * 13)
        gen0_labels = gen0_ids.clone()
        gen0_labels[gen0_masks == 0] = -100

        for mode in args.modes:
            model.load_state_dict(base_state)
            assert sum(p.numel() for p in model.parameters()) == total_params

            # Method-specific persistent training state (all discarded at inference!)
            ewc_fisher = None
            ewc_star = None
            cov_store = None
            base_ref_mps = None
            if mode == 'TabuCDream':
                # Offline-ONLY base reference in bf16 (explicitly deleted before inference benchmark!)
                base_ref_mps = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=args.local_only, dtype=torch.bfloat16).to(device)
                base_ref_mps.eval()
                for p in base_ref_mps.parameters():
                    p.requires_grad_(False)
            elif mode == 'EWC':
                ewc_fisher = compute_fisher_diag(model, gen0_ids, gen0_labels, gen0_masks, ffn_names, device)
                ewc_star = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n in ffn_names}
            elif mode == 'AlphaEdit-Null':
                cov_store = update_nullspace_cov(model, gen0_ids, gen0_masks, device, cov_store=None)

            rows.append(dict(
                model=args.model, seed=seed, mode=mode, phase=0, params=total_params,
                inf_ms=base_lat_ms, dreams=0, dream_exact=0, train_seconds=0.0,
                ffn_wnorm=base_wnorm, rel_drift=0.0, **base_eval,
            ))
            L.save_csv(out / 'runs.csv', rows)

            for phase in range(1, 5):
                coh = cohorts[phase - 1]
                prev_facts = [f for c_prev in cohorts[:phase - 1] for f in c_prev]
                unmask_ent = (mode in ('SSR', 'TabuCDream'))
                tx, ty_ans, ty_all, tm, t_apos, _ = V2.make_rich_train_tensors(tok, coh, unmask_entity=unmask_ent)
                n_facts_coh = len(coh)
                n_views = 6

                # Phase-start preparation (strictly zero old raw data!)
                p_ids = p_masks = p_logits = None
                lwf_logits = None
                null_projs = None
                dream_hits = dream_exact = 0

                if mode == 'LwF':
                    # Frozen pre-edit teacher logits on current cohort inputs (classic LwF)
                    model.eval()
                    lwf_chunks = []
                    with torch.no_grad():
                        for i in range(0, tx.shape[0], 24):
                            out_t = model(input_ids=tx[i:i + 24].to(device), attention_mask=tm[i:i + 24].to(device)).logits
                            lwf_chunks.append(out_t.detach().to(torch.bfloat16).cpu())
                    lwf_logits = torch.cat(lwf_chunks, dim=0)

                elif mode == 'SSR':
                    n_c = args.n_dream if phase > 1 else 0
                    p_ids, p_masks, p_logits, dream_texts = generate_ssr_probes(
                        model, tok, device, n_general=args.n_general, n_cue=n_c, seed=seed * 100 + phase * 17
                    )
                    joined = '\n'.join(dream_texts).lower()
                    dream_hits = sum(1 for f in prev_facts if f['name'].lower() in joined)
                    dream_exact = sum(1 for f in prev_facts if any(f['name'].lower() in s.lower() and f['value'].lower() in s.lower() for s in dream_texts))

                elif mode == 'TabuCDream':
                    n_d = args.n_dream if phase > 1 else 0
                    p_ids, p_masks, p_logits, dream_texts = V2.tabu_contrastive_dream(
                        model, base_ref_mps, tok, device,
                        n_general=args.n_general, n_dream=n_d, alpha=2.8, tabu_beta=2.5,
                        seed=seed * 100 + phase * 17,
                    )
                    joined = '\n'.join(dream_texts).lower()
                    dream_hits = sum(1 for f in prev_facts if f['name'].lower() in joined)
                    dream_exact = sum(1 for f in prev_facts if any(f['name'].lower() in s.lower() and f['value'].lower() in s.lower() for s in dream_texts))

                elif mode == 'AlphaEdit-Null':
                    null_projs = build_nullspace_projectors(cov_store, keep_energy=0.60, device=device)

                # Setup trainable parameters
                for p in model.parameters():
                    p.requires_grad_(False)
                w_prev = {}
                if mode == 'LoRA-Merge':
                    train_params_list = wrap_ffn_lora(model, r=16, alpha=32.0)
                    opt = torch.optim.AdamW(train_params_list, lr=base_lr * 6.0, weight_decay=0.0)
                    named_train = []
                else:
                    named_train = []
                    for n, p in model.named_parameters():
                        if n in ffn_names:
                            p.requires_grad_(True)
                            named_train.append((n, p))
                            if mode in ('SSR', 'TabuCDream'):
                                w_prev[n] = p.detach().clone()
                    train_params_list = [p for _, p in named_train]
                    opt = torch.optim.AdamW(train_params_list, lr=base_lr, weight_decay=0.0)

                rng_tr = torch.Generator().manual_seed(seed + phase * 1000)
                model.train()
                t0 = time.perf_counter()

                for step in range(steps):
                    lr_init = (base_lr * 6.0) if mode == 'LoRA-Merge' else base_lr
                    lr_now = lr_init * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
                    for pg in opt.param_groups:
                        pg['lr'] = lr_now
                    opt.zero_grad(set_to_none=True)

                    nf_b = args.train_facts_bs
                    f_pick = torch.randint(n_facts_coh, (nf_b,), generator=rng_tr)
                    v1 = torch.randint(n_views, (nf_b,), generator=rng_tr)
                    v2 = (v1 + torch.randint(1, n_views, (nf_b,), generator=rng_tr)) % n_views
                    idx = torch.cat([f_pick * n_views + v1, f_pick * n_views + v2])

                    bx = tx[idx].to(device); by_a = ty_ans[idx].to(device); by_all = ty_all[idx].to(device); bm = tm[idx].to(device)
                    bpos = t_apos[idx].to(device)
                    out_new = model(input_ids=bx, attention_mask=bm).logits
                    ce_ans = F.cross_entropy(out_new[:, :-1].reshape(-1, out_new.size(-1)), by_a[:, 1:].reshape(-1), ignore_index=-100)
                    loss = ce_ans

                    if mode in ('SSR', 'TabuCDream'):
                        ce_all = F.cross_entropy(out_new[:, :-1].reshape(-1, out_new.size(-1)), by_all[:, 1:].reshape(-1), ignore_index=-100)
                        loss = loss + 0.6 * ce_all
                        # Symmetric paraphrase consistency
                        ans_l = out_new[torch.arange(2 * nf_b, device=device), bpos]
                        za, zb = ans_l[:nf_b], ans_l[nf_b:]
                        la, lb = F.log_softmax(za, -1), F.log_softmax(zb, -1)
                        cons = 0.5 * (F.kl_div(la, lb.detach().exp(), reduction='batchmean') + F.kl_div(lb, la.detach().exp(), reduction='batchmean'))
                        loss = loss + 0.3 * cons

                        pidx = torch.randint(p_ids.shape[0], (args.probe_bs,), generator=rng_tr)
                        px = p_ids[pidx].to(device); pm = p_masks[pidx].to(device); ptl = p_logits[pidx].to(device, dtype=torch.float32)
                        psl = model(input_ids=px, attention_mask=pm).logits
                        dl = L.compute_distill(psl, ptl, pm, 'kl_mse')
                        loss = loss + 12.0 * dl
                        anc = sum((p - w_prev[n]).square().mean() for n, p in named_train)
                        loss = loss + 0.05 * anc

                    elif mode == 'LwF':
                        # Classic LwF: KL(T=2) on prompt prefix positions (non-answer positions of current inputs)
                        tl = lwf_logits[idx].to(device, dtype=torch.float32)
                        prefix_mask = (bm[:, 1:] == 1) & (by_a[:, 1:] == -100)
                        if prefix_mask.any():
                            sl_p = out_new[:, :-1][prefix_mask]
                            tl_p = tl[:, :-1][prefix_mask]
                            kl_lwf = F.kl_div(F.log_softmax(sl_p / 2.0, -1), (tl_p / 2.0).softmax(-1), reduction='batchmean') * 4.0
                            loss = loss + 2.0 * kl_lwf

                    elif mode == 'EWC':
                        ewc_pen = 0.0
                        for n, p in named_train:
                            f_i = ewc_fisher[n].to(device)
                            s_i = ewc_star[n].to(device)
                            ewc_pen = ewc_pen + (f_i * (p - s_i).square()).sum()
                        loss = loss + 500.0 * ewc_pen

                    loss.backward()

                    if mode == 'AlphaEdit-Null':
                        # Project FFN gradients into orthogonal nullspace of prior activations: G <- G - (G @ U) @ U^T
                        with torch.no_grad():
                            for lidx, layer in enumerate(model.model.layers):
                                u_in = null_projs[(lidx, 'up_proj')]
                                for attr in ['gate_proj', 'up_proj']:
                                    g = getattr(layer.mlp, attr).weight.grad
                                    if g is not None:
                                        g.sub_((g @ u_in) @ u_in.T)
                                u_dn = null_projs[(lidx, 'down_proj')]
                                gd = layer.mlp.down_proj.weight.grad
                                if gd is not None:
                                    gd.sub_((gd @ u_dn) @ u_dn.T)

                    torch.nn.utils.clip_grad_norm_(train_params_list, 1.0)
                    opt.step()

                if device.type == 'mps':
                    torch.mps.synchronize()
                tr_sec = time.perf_counter() - t0

                # Merge LoRA immediately into original FFN weights
                if mode == 'LoRA-Merge':
                    merge_ffn_lora(model)

                # Update persistent training-only statistics while current cohort is still available (then discard cohort)
                if mode == 'EWC':
                    f_new = compute_fisher_diag(model, tx, ty_ans, tm, ffn_names, device)
                    for n in ewc_fisher:
                        ewc_fisher[n].add_(f_new[n])
                    ewc_star = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n in ffn_names}
                elif mode == 'AlphaEdit-Null':
                    cov_store = update_nullspace_cov(model, tx, tm, device, cov_store=cov_store)
                    del null_projs

                del w_prev, p_logits, lwf_logits
                if device.type == 'mps':
                    torch.mps.empty_cache()

                # Verify exact parameter & key parity after every single merge
                assert sum(p.numel() for p in model.parameters()) == total_params
                assert list(model.state_dict().keys()) == base_keys

                # For final phase, delete offline base_ref_mps FIRST to prove zero inference dependency/overhead
                inf_ms = float('nan')
                if phase == 4:
                    if base_ref_mps is not None:
                        del base_ref_mps
                        base_ref_mps = None
                        gc.collect()
                        if device.type == 'mps':
                            torch.mps.empty_cache()
                    inf_ms = benchmark_inference_latency(model, tok, device)

                wnorm, drift = L.ffn_weight_stats(model, init_ffn_ref)
                ev = eval_all_custom(model, tok, cohorts, phase, world_qa, wikitext_paras, device)
                row = dict(
                    model=args.model, seed=seed, mode=mode, phase=phase, params=total_params,
                    inf_ms=inf_ms, dreams=dream_hits, dream_exact=dream_exact, train_seconds=tr_sec,
                    ffn_wnorm=wnorm, rel_drift=drift, **ev,
                )
                rows.append(row)
                L.save_csv(out / 'runs.csv', rows)
                if phase == 4 or args.verbose:
                    print(
                        f"s={seed:3d} {mode:15s} ph={phase} | c0={ev['c0_seen']:5.1f} c1={ev['c1_seen']:5.1f} "
                        f"c2={ev['c2_seen']:5.1f} c3={ev['c3_seen']:5.1f} | "
                        f"joint={ev['joint_seen']:5.1f}% held={ev['joint_held']:5.1f}% | "
                        f"wQA={ev['world_qa']:5.1f}% PPL={ev['wikitext_ppl']:5.2f} "
                        f"dreams={dream_hits} inf={inf_ms if not math.isnan(inf_ms) else 0:.2f}ms",
                        flush=True,
                    )

            if base_ref_mps is not None:
                del base_ref_mps
                base_ref_mps = None
                gc.collect()
                if device.type == 'mps':
                    torch.mps.empty_cache()

    print(f'PAPER BENCHMARK DONE FOR {args.model}!', flush=True)
    os._exit(0)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=str, default='HuggingFaceTB/SmolLM2-135M')
    p.add_argument('--local-only', action='store_true')
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 101, 202])
    p.add_argument('--modes', nargs='+', default=ALL_METHODS)
    p.add_argument('--steps', type=int, default=80)
    p.add_argument('--lr', type=float, default=8e-5)
    p.add_argument('--n-general', type=int, default=48)
    p.add_argument('--n-dream', type=int, default=216)
    p.add_argument('--probe-bs', type=int, default=14)
    p.add_argument('--train-facts-bs', type=int, default=10)
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--out', type=Path, default=Path('results/smollm2_135m'))
    run_benchmark(p.parse_args())
