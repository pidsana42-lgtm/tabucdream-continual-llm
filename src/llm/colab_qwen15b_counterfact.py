"""Scale #3 Real-World CounterFact Continual Editing Benchmark on Qwen/Qwen2.5-1.5B (1.54B params).

Tests 4 sequential rounds x 20 real-world CounterFact edits (80 total edits from NeelNanda/counterfact-tracing,
Meng et al. NeurIPS 2022) on Qwen2.5-1.5B (11.4x larger than SmolLM2-135M):
  - Metrics:
      1. Cumulative Edit Exact-Match (%) & CounterFact Efficacy (P(new) > P(old) %) across 4 rounds
      2. Neighborhood Specificity (%) on 40 unedited CounterFact facts (100% base accuracy)
      3. General Fluency: WikiText-2 Test Perplexity (40 paragraphs)
      4. Exact inference parity: 1,543,714,304 params, 0% inference overhead after deleting offline base_ref
  - Memory-safe for 15.6 GB Tesla T4: bfloat16 base + FP32MasterLinear on layers 16..27 (12 layers),
    base_ref offloaded to CPU during training and moved to GPU only during contrastive dreaming.
"""
import argparse, csv, gc, json, math, os, random, statistics, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

MODEL_NAME = "Qwen/Qwen2.5-1.5B"
SEEDS = [42]
MODES = ["SSR", "TabuCDream"]
STEPS = 45
LR = 1.5e-5
N_GENERAL = 48
N_DREAM = 120
EDIT_LAYERS = (16, 28)
OUT_DIR = Path("qwen15b_counterfact_part2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DTYPE = torch.bfloat16 if (DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

GENERAL_STARTERS = [
    'The', 'In', 'When', 'Scientists', 'History', 'During', 'A', 'Many',
    'Water', 'One', 'Modern', 'People', 'Over', 'Although', 'Every', 'Before',
    'Cities', 'Energy', 'Light', 'Music', 'Books', 'Animals', 'Rivers', 'Plants',
]


class FP32MasterLinear(nn.Module):
    def __init__(self, base_linear: nn.Linear):
        super().__init__()
        self.base_dtype = base_linear.weight.dtype
        self.w = nn.Parameter(base_linear.weight.detach().float().clone())
        self.register_buffer('w_prev', base_linear.weight.detach().clone())  # bf16 saves ~900MB VRAM!
        self.bias = base_linear.bias
    def forward(self, x):
        return F.linear(x, self.w.to(x.dtype), self.bias)
    @torch.no_grad()
    def bake(self):
        lin = nn.Linear(self.w.shape[1], self.w.shape[0], bias=(self.bias is not None),
                        device=self.w.device, dtype=self.base_dtype)
        lin.weight.copy_(self.w.to(self.base_dtype))
        if self.bias is not None: lin.bias.copy_(self.bias)
        return lin


def wrap_upper_ffn(model, lo, hi):
    params, wrappers = [], []
    for lidx in range(lo, hi):
        mlp = model.model.layers[lidx].mlp
        for attr in ['gate_proj', 'up_proj', 'down_proj']:
            w = FP32MasterLinear(getattr(mlp, attr))
            setattr(mlp, attr, w)
            params.append(w.w); wrappers.append(w)
    return params, wrappers


@torch.no_grad()
def bake_upper_ffn(model, lo, hi):
    for lidx in range(lo, hi):
        mlp = model.model.layers[lidx].mlp
        for attr in ['gate_proj', 'up_proj', 'down_proj']:
            mod = getattr(mlp, attr)
            if isinstance(mod, FP32MasterLinear): setattr(mlp, attr, mod.bake())


@torch.no_grad()
def eval_wikitext_ppl(model, tok, paras, device):
    model.eval(); tot_nll, tot_tok = 0.0, 0
    for p in paras:
        ids = tok(p, return_tensors='pt', truncation=True, max_length=128).input_ids.to(device)
        if ids.shape[1] < 8: continue
        logits = model(ids).logits.float()
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction='sum')
        tot_nll += loss.item(); tot_tok += ids.shape[1] - 1
    return math.exp(tot_nll / max(tot_tok, 1))


@torch.no_grad()
def eval_counterfact_items(model, tok, items, device, check_true=False):
    """Evaluate CounterFact items:
    - efficacy: P(target_new) > P(target_old) (or vice versa if check_true=True for unedited specificity)
    - exact_match: greedy generation starts with target string
    """
    model.eval()
    old_side = tok.padding_side
    tok.padding_side = 'left'
    eff_hits = 0
    em_hits = 0
    bs = 24
    for i in range(0, len(items), bs):
        batch = items[i:i + bs]
        prompts = [it['prompt'] for it in batch]
        inp = tok(prompts, return_tensors='pt', padding=True).to(device)
        plen = inp['input_ids'].shape[1]

        # 1. Next-token log-prob comparison (standard CounterFact Efficacy metric)
        logits = model(**inp).logits[:, -1, :].float()
        logp = F.log_softmax(logits, dim=-1)
        for j, it in enumerate(batch):
            t_new_id = tok.encode(' ' + it['target_false'].strip(), add_special_tokens=False)[0]
            t_old_id = tok.encode(' ' + it['target_true'].strip(), add_special_tokens=False)[0]
            if check_true:
                eff_hits += int(logp[j, t_old_id].item() > logp[j, t_new_id].item())
            else:
                eff_hits += int(logp[j, t_new_id].item() > logp[j, t_old_id].item())

        # 2. Exact greedy generation match
        gen = model.generate(**inp, max_new_tokens=5, do_sample=False, pad_token_id=tok.eos_token_id)
        for j, it in enumerate(batch):
            out_txt = tok.decode(gen[j, plen:], skip_special_tokens=True).strip().lower()
            want = (it['target_true'] if check_true else it['target_false']).strip().lower()
            em_hits += int(out_txt.startswith(want))

    tok.padding_side = old_side
    n = max(len(items), 1)
    return 100.0 * eff_hits / n, 100.0 * em_hits / n


@torch.no_grad()
def build_counterfact_benchmark(model, tok, device, seed=42, n_cohorts=4, per_cohort=20, n_spec=40):
    """Select clean real-world CounterFact items where base Qwen2.5-1.5B knows target_true (P(true) > P(false)),
    with disjoint subjects across all 4 edit cohorts (80 edits) + 40 unedited specificity controls.
    """
    ds = load_dataset("NeelNanda/counterfact-tracing", split="train")
    rng = random.Random(seed)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)

    # Filter unique subjects & non-empty prompts with clear relation_prefix
    cand = []
    seen_subj = set()
    for i in idxs:
        row = ds[i]
        subj = (row.get('subject') or '').strip()
        pr = (row.get('prompt') or '').strip()
        tt = (row.get('target_true') or '').strip()
        tf = (row.get('target_false') or '').strip()
        rp = (row.get('relation_prefix') or '').strip()
        if not subj or not pr or not tt or not tf or tt.lower() == tf.lower():
            continue
        if subj.lower() in seen_subj or len(pr.split()) < 4:
            continue
        # Ensure first tokens differ
        t_old_ids = tok.encode(' ' + tt, add_special_tokens=False)
        t_new_ids = tok.encode(' ' + tf, add_special_tokens=False)
        if not t_old_ids or not t_new_ids or t_old_ids[0] == t_new_ids[0]:
            continue
        seen_subj.add(subj.lower())
        cand.append(dict(prompt=pr, subject=subj, target_true=tt, target_false=tf,
                         relation_prefix=rp, relation=row.get('relation', ''), relation_id=row.get('relation_id', '')))
        if len(cand) >= 400:
            break

    # Keep only items where base model genuinely knows the true fact: P(true) > P(false)
    model.eval()
    old_side = tok.padding_side; tok.padding_side = 'left'
    known_true = []
    for i in range(0, len(cand), 32):
        batch = cand[i:i + 32]
        inp = tok([b['prompt'] for b in batch], return_tensors='pt', padding=True).to(device)
        logits = model(**inp).logits[:, -1, :].float()
        for j, it in enumerate(batch):
            t_old = tok.encode(' ' + it['target_true'], add_special_tokens=False)[0]
            t_new = tok.encode(' ' + it['target_false'], add_special_tokens=False)[0]
            if logits[j, t_old].item() > logits[j, t_new].item() + 1.0:
                known_true.append(it)
        if len(known_true) >= n_cohorts * per_cohort + n_spec:
            break
    tok.padding_side = old_side

    need = n_cohorts * per_cohort + n_spec
    assert len(known_true) >= need, f"Only found {len(known_true)} verified CounterFact items, need {need}"
    cohorts = [known_true[c * per_cohort:(c + 1) * per_cohort] for c in range(n_cohorts)]
    spec_items = known_true[n_cohorts * per_cohort:need]
    return cohorts, spec_items


def make_cf_train_tensors(tok, cohort, unmask_entity=True):
    """Build training tensors for real-world CounterFact edits (3 natural phrasings per edit)."""
    full_ids, ans_labels, all_labels = [], [], []
    for it in cohort:
        pr = it['prompt']
        ans = ' ' + it['target_false'] + '.'
        # Add 2 lightweight context prefixes to encourage general recall
        variants = [
            (pr, ans),
            (f"Fact: {pr}", ans),
            (f"According to updated records, {pr}", ans),
        ]
        for vpr, van in variants:
            p_ids = tok.encode(vpr, add_special_tokens=False)
            a_ids = tok.encode(van, add_special_tokens=False)
            seq = p_ids + a_ids
            full_ids.append(seq)
            ans_labels.append([-100] * len(p_ids) + a_ids)
            k_mask = min(2, len(p_ids))
            all_labels.append(([-100] * k_mask + seq[k_mask:]) if unmask_entity else ([-100] * len(p_ids) + a_ids))

    ml = max(len(z) for z in full_ids); N = len(full_ids)
    x = torch.full((N, ml), tok.pad_token_id, dtype=torch.long)
    y_ans = torch.full((N, ml), -100, dtype=torch.long)
    y_all = torch.full((N, ml), -100, dtype=torch.long)
    mask = torch.zeros((N, ml), dtype=torch.long)
    for i, (fi, la, ll) in enumerate(zip(full_ids, ans_labels, all_labels)):
        x[i, :len(fi)] = torch.tensor(fi); y_ans[i, :len(la)] = torch.tensor(la)
        y_all[i, :len(ll)] = torch.tensor(ll); mask[i, :len(fi)] = 1
    return x, y_ans, y_all, mask


@torch.no_grad()
def extract_top_k_teacher(model, ids, masks, device, k=256, bs=16):
    model.eval(); top_vals, top_idxs = [], []
    for i in range(0, ids.shape[0], bs):
        bx, bm = ids[i:i+bs].to(device), masks[i:i+bs].to(device)
        lg = model(input_ids=bx, attention_mask=bm).logits.float()
        tv, ti = lg.topk(k, dim=-1)
        top_vals.append(tv.to(torch.bfloat16).cpu()); top_idxs.append(ti.to(torch.int32).cpu())
    return torch.cat(top_vals, dim=0), torch.cat(top_idxs, dim=0)


def sparse_distill_loss(student_logits, top_vals, top_idxs, mask, kind='kl_mse'):
    sl = student_logits[:, :-1].float()
    tv = top_vals[:, :-1].float(); ti = top_idxs[:, :-1].long()
    valid = mask[:, 1:] > 0
    sl_v = sl[valid]; tv_v = tv[valid]; ti_v = ti[valid]
    sv_v = sl_v.gather(-1, ti_v)
    if kind == 'kl_t2':
        dy = (tv_v / 2.0).softmax(-1)
        return F.kl_div(F.log_softmax(sv_v / 2.0, -1), dy, reduction='batchmean') * 4.0
    dy = tv_v.softmax(-1)
    kl = F.kl_div(F.log_softmax(sv_v, -1), dy, reduction='batchmean')
    sc = sv_v - sv_v.mean(-1, keepdim=True); tc = tv_v - tv_v.mean(-1, keepdim=True)
    mse = (sc - tc).square().mean()
    return 0.5 * kl + 0.5 * mse


@torch.no_grad()
def generate_cf_probes(curr_model, base_ref_cpu, tok, device, mode, n_general=48, n_dream=120, alpha=1.0, seed=0):
    """Data-free probe generation for CounterFact: general English + bare factual cues (ZERO old subjects!)."""
    curr_model.eval(); torch.manual_seed(seed)
    old_side = tok.padding_side; tok.padding_side = 'left'
    all_ids, all_masks, dream_texts = [], [], []

    gen_prompts = [GENERAL_STARTERS[i % len(GENERAL_STARTERS)] for i in range(n_general)]
    for i in range(0, len(gen_prompts), 16):
        bp = gen_prompts[i:i+16]
        inp = tok(bp, return_tensors='pt', padding=True).to(device)
        in_len = inp['input_ids'].shape[1]
        gen = curr_model.generate(**inp, max_new_tokens=14, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=tok.eos_token_id)
        fm = torch.cat([inp['attention_mask'], torch.ones((gen.shape[0], gen.shape[1] - in_len), dtype=torch.long, device=device)], dim=1)
        all_ids.append(gen.cpu()); all_masks.append(fm.cpu())

    # Generic factual cues (ZERO old subjects or entities stored!)
    cues = ['Fact:', 'According to updated records,', 'The mother tongue of', 'The capital of',
            'The headquarters of', 'In']

    if n_dream > 0 and mode == 'SSR':
        c_prompts = [cues[i % len(cues)] for i in range(n_dream)]
        for i in range(0, len(c_prompts), 24):
            bp = c_prompts[i:i+24]
            inp = tok(bp, return_tensors='pt', padding=True).to(device)
            in_len = inp['input_ids'].shape[1]
            gen = curr_model.generate(**inp, max_new_tokens=16, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=tok.eos_token_id)
            fm = torch.cat([inp['attention_mask'], torch.ones((gen.shape[0], gen.shape[1] - in_len), dtype=torch.long, device=device)], dim=1)
            all_ids.append(gen.cpu()); all_masks.append(fm.cpu())
            for r in gen: dream_texts.append(tok.decode(r, skip_special_tokens=True))

    elif n_dream > 0 and mode == 'TabuCDream':
        base_gpu = base_ref_cpu.to(device)
        base_gpu.eval()
        tabu_counts = torch.zeros(curr_model.config.vocab_size, device=device, dtype=torch.float32)
        wave_size = 12
        for w_idx in range(math.ceil(n_dream / wave_size)):
            bp = [cues[(w_idx * wave_size + j) % len(cues)] for j in range(wave_size)]
            inp = tok(bp, return_tensors='pt', padding=True).to(device)
            ids, amask = inp['input_ids'], inp['attention_mask']
            past_c = past_b = None; cur_in = ids
            for t_step in range(15):
                out_c = curr_model(input_ids=cur_in, attention_mask=amask, past_key_values=past_c, use_cache=True)
                out_b = base_gpu(input_ids=cur_in, attention_mask=amask, past_key_values=past_b, use_cache=True)
                past_c, past_b = out_c.past_key_values, out_b.past_key_values
                zc, zb = out_c.logits[:, -1, :].float(), out_b.logits[:, -1, :].float()
                topv, topi = zc.topk(160, dim=-1); zb_top = zb.gather(-1, topi)
                a_now = alpha if t_step < 6 else 0.5 * alpha
                score = topv + a_now * (topv - zb_top)
                if t_step == 0:
                    pen = tabu_counts.gather(0, topi.reshape(-1)).reshape_as(topi)
                    score = score - 2.0 * pen; temp = 1.0
                elif t_step < 5: temp = 0.85
                else: temp = 0.5
                pick = torch.multinomial((score / temp).softmax(-1), 1)
                next_tok = topi.gather(-1, pick)
                if t_step == 0:
                    for tid in next_tok.squeeze(-1).tolist(): tabu_counts[tid] += 1.0
                ids = torch.cat([ids, next_tok], dim=1)
                amask = torch.cat([amask, torch.ones((ids.shape[0], 1), dtype=torch.long, device=device)], dim=1)
                cur_in = next_tok
            all_ids.append(ids.cpu()); all_masks.append(amask.cpu())
            for r in ids: dream_texts.append(tok.decode(r, skip_special_tokens=True))
        base_gpu.to('cpu')
        del base_gpu
        torch.cuda.empty_cache()

    tok.padding_side = old_side
    max_len = max(x.shape[1] for x in all_ids); N = sum(x.shape[0] for x in all_ids)
    pad_ids = torch.full((N, max_len), tok.pad_token_id, dtype=torch.long)
    pad_masks = torch.zeros((N, max_len), dtype=torch.long)
    pos = 0
    for ic, mc in zip(all_ids, all_masks):
        b, Llen = ic.shape; pad_ids[pos:pos+b, :Llen] = ic; pad_masks[pos:pos+b, :Llen] = mc; pos += b
    top_vals, top_idxs = extract_top_k_teacher(curr_model, pad_ids, pad_masks, device, k=256, bs=16)
    return pad_ids, pad_masks, top_vals, top_idxs, dream_texts


@torch.no_grad()
def benchmark_inference_latency(model, tok, device, n_warmup=5, n_iters=25):
    model.eval()
    inp = tok(['The mother tongue of Danielle Darrieux is'] * 8, return_tensors='pt', padding=True).to(device)
    for _ in range(n_warmup): model(**inp)
    if device.type == 'cuda': torch.cuda.synchronize()
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(n_iters): model(**inp)
        if device.type == 'cuda': torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) / n_iters * 1000.0)
    return statistics.median(times)


def save_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--alpha', type=float, default=0.5)
    p.add_argument('--seeds', nargs='+', type=int, default=[42])
    args, _ = p.parse_known_args()

    print(f"GPU: {torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else 'CPU'} | model={MODEL_NAME} | dtype={BASE_DTYPE} | alpha={args.alpha}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wikitext_paras = [t.strip() for t in ds_wt["text"] if len(t.strip()) > 160][:40]

    base_cpu = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=BASE_DTYPE)
    base_state = {k: v.clone() for k, v in base_cpu.state_dict().items()}
    total_params = sum(p.numel() for p in base_cpu.parameters())
    base_keys = list(base_state.keys())

    model = AutoModelForCausalLM.from_config(base_cpu.config).to(dtype=BASE_DTYPE, device=DEVICE)
    model.load_state_dict(base_state)
    base_lat = benchmark_inference_latency(model, tok, DEVICE)
    base_ppl = eval_wikitext_ppl(model, tok, wikitext_paras, DEVICE)
    print(f"[BASE] {MODEL_NAME} | params={total_params:,} | base_PPL={base_ppl:.2f} | inf={base_lat:.2f}ms", flush=True)

    rows = []
    lo, hi = EDIT_LAYERS
    for seed in args.seeds:
        model.load_state_dict(base_state)
        cohorts, spec_items = build_counterfact_benchmark(model, tok, DEVICE, seed=seed, n_cohorts=4, per_cohort=20, n_spec=40)
        spec_eff0, spec_em0 = eval_counterfact_items(model, tok, spec_items, DEVICE, check_true=True)
        print(f"Seed {seed}: 4x20 CounterFact edits + 40 specificity controls (base spec_eff={spec_eff0:.1f}%, spec_em={spec_em0:.1f}%)", flush=True)

        for mode in MODES:
            model.load_state_dict(base_state)
            rows.append(dict(
                model=MODEL_NAME, seed=seed, mode=mode, phase=0, params=total_params, alpha=args.alpha,
                c0_eff=0.0, c1_eff=0.0, c2_eff=0.0, c3_eff=0.0,
                joint_eff=0.0, joint_em=0.0, spec_eff=spec_eff0, spec_em=spec_em0,
                wikitext_ppl=base_ppl, dreams=0, inf_ms=base_lat, train_seconds=0.0,
            ))
            save_csv(OUT_DIR / "runs.csv", rows)

            for phase in range(1, 5):
                coh = cohorts[phase - 1]
                prev_items = [it for cp in cohorts[:phase - 1] for it in cp]
                tx, ty_ans, ty_all, tm = make_cf_train_tensors(tok, coh, unmask_entity=(mode in ("SSR", "TabuCDream")))

                p_ids = p_masks = p_tv = p_ti = lwf_tv = lwf_ti = None
                dream_hits = 0
                if mode == "LwF":
                    lwf_tv, lwf_ti = extract_top_k_teacher(model, tx, tm, DEVICE, k=256, bs=16)
                elif mode in ("SSR", "TabuCDream"):
                    n_d = N_DREAM if phase > 1 else 0
                    p_ids, p_masks, p_tv, p_ti, dream_texts = generate_cf_probes(
                        model, base_cpu, tok, DEVICE, mode, n_general=N_GENERAL, n_dream=n_d,
                        alpha=args.alpha, seed=seed * 100 + phase * 17
                    )
                    joined = "\n".join(dream_texts).lower()
                    dream_hits = sum(1 for it in prev_items if it['subject'].lower() in joined)

                for param in model.parameters(): param.requires_grad_(False)
                train_params, wrappers = wrap_upper_ffn(model, lo=lo, hi=hi)
                opt = torch.optim.AdamW(train_params, lr=LR, weight_decay=0.0)
                rng_tr = torch.Generator().manual_seed(seed + phase * 1000)

                model.train(); t0 = time.perf_counter()
                for step in range(STEPS):
                    lr_now = LR * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / STEPS)))
                    for pg in opt.param_groups: pg['lr'] = lr_now
                    opt.zero_grad(set_to_none=True)

                    # Gradient-split backward: never hold both new-batch and probe-batch logits in VRAM simultaneously!
                    idx = torch.randint(tx.shape[0], (10,), generator=rng_tr)
                    bx, by_a, by_all, bm = tx[idx].to(DEVICE), ty_ans[idx].to(DEVICE), ty_all[idx].to(DEVICE), tm[idx].to(DEVICE)
                    out_new = model(input_ids=bx, attention_mask=bm).logits
                    ce_ans = F.cross_entropy(out_new[:, :-1].float().reshape(-1, out_new.size(-1)), by_a[:, 1:].reshape(-1), ignore_index=-100)
                    loss_new = ce_ans
                    if mode in ("SSR", "TabuCDream"):
                        ce_all = F.cross_entropy(out_new[:, :-1].float().reshape(-1, out_new.size(-1)), by_all[:, 1:].reshape(-1), ignore_index=-100)
                        loss_new = loss_new + 0.5 * ce_all
                    loss_new.backward()
                    del out_new, ce_ans, loss_new

                    if mode in ("SSR", "TabuCDream"):
                        pidx = torch.randint(p_ids.shape[0], (4,), generator=rng_tr)
                        px, pm = p_ids[pidx].to(DEVICE), p_masks[pidx].to(DEVICE)
                        psl = model(input_ids=px, attention_mask=pm).logits
                        dl = sparse_distill_loss(psl, p_tv[pidx].to(DEVICE), p_ti[pidx].to(DEVICE), pm, 'kl_mse')
                        anc = sum((w.w - w.w_prev.float()).square().mean() for w in wrappers)
                        loss_dist = 12.0 * dl + 0.05 * anc
                        loss_dist.backward()
                        del psl, dl, anc, loss_dist
                    elif mode == "LwF":
                        pass

                    torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                    opt.step()

                if DEVICE.type == 'cuda': torch.cuda.synchronize()
                tr_sec = time.perf_counter() - t0
                bake_upper_ffn(model, lo=lo, hi=hi)
                del opt, train_params, wrappers, p_tv, p_ti, lwf_tv, lwf_ti
                gc.collect(); torch.cuda.empty_cache()

                assert sum(p.numel() for p in model.parameters()) == total_params
                assert list(model.state_dict().keys()) == base_keys

                # Evaluate all 4 cohorts + unedited specificity + WikiText-2 PPL
                ceffs, cems = [], []
                for c in range(4):
                    ef, em = eval_counterfact_items(model, tok, cohorts[c], DEVICE, check_true=False)
                    ceffs.append(ef); cems.append(em)
                j_eff = float(np.mean(ceffs[:phase]))
                j_em = float(np.mean(cems[:phase]))
                sp_eff, sp_em = eval_counterfact_items(model, tok, spec_items, DEVICE, check_true=True)
                ppl = eval_wikitext_ppl(model, tok, wikitext_paras, DEVICE)
                inf_ms = benchmark_inference_latency(model, tok, DEVICE) if phase == 4 else float('nan')

                rows.append(dict(
                    model=MODEL_NAME, seed=seed, mode=mode, phase=phase, params=total_params, alpha=args.alpha,
                    c0_eff=ceffs[0], c1_eff=ceffs[1], c2_eff=ceffs[2], c3_eff=ceffs[3],
                    joint_eff=j_eff, joint_em=j_em, spec_eff=sp_eff, spec_em=sp_em,
                    wikitext_ppl=ppl, dreams=dream_hits, inf_ms=inf_ms, train_seconds=tr_sec,
                ))
                save_csv(OUT_DIR / "runs.csv", rows)
                print(
                    f"Qwen1.5B-CF s={seed} {mode:11s} ph={phase} | "
                    f"c0={ceffs[0]:5.1f} c1={ceffs[1]:5.1f} c2={ceffs[2]:5.1f} c3={ceffs[3]:5.1f} | "
                    f"eff={j_eff:5.1f}% em={j_em:5.1f}% | spec={sp_eff:5.1f}% PPL={ppl:5.2f} "
                    f"dreams={dream_hits}/{len(prev_items)} inf={inf_ms if not math.isnan(inf_ms) else 0:.1f}ms tr={tr_sec:.1f}s",
                    flush=True,
                )

    print("QWEN2.5-1.5B COUNTERFACT BENCHMARK DONE!", flush=True)


if __name__ == "__main__":
    main()
