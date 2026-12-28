"""Subject-Free Continual Mid-Layer Fine-Tuning (DreamNull-MidFT)."""

from typing import Dict, List, Tuple
import torch
import torch.nn.functional as F

from .arch import get_ffn_trainable_modules, get_transformer_layers
from .config import DreamNullConfig, EditRequest
from .nullspace import GENERAL_STARTERS, dual_gram_top_basis


def _distinct_token_gate(tokens: List[int], min_len: int, min_ratio: float) -> bool:
    if len(tokens) < min_len:
        return False
    return (len(set(tokens)) / float(len(tokens))) >= min_ratio


@torch.no_grad()
def _excavate_probes(
    model,
    tokenizer,
    device: torch.device,
    cfg: DreamNullConfig,
    use_amp: bool,
    amp_dtype: torch.dtype,
    n_general: int = 32,
    n_dream: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate general + zero-cue <BOS> probe sequences and cache Top-K teacher logits."""
    model.eval()
    old_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id

    seqs: List[List[int]] = []
    # 1. General starters
    gen_prompts = [GENERAL_STARTERS[i % len(GENERAL_STARTERS)] for i in range(n_general)]
    for i in range(0, len(gen_prompts), 16):
        inp = tokenizer(gen_prompts[i : i + 16], return_tensors="pt", padding=True)
        inp = {k: v.to(device) for k, v in inp.items()}
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model.generate(
                **inp, max_new_tokens=20, do_sample=True, temperature=0.95, top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
            )
        for row in out.cpu().tolist():
            clean = [t for t in row if t != tokenizer.pad_token_id]
            if len(clean) >= 4:
                seqs.append(clean)

    # 2. Zero-cue <BOS> dreams filtered by Distinct-Token Quality Gate
    if n_dream > 0:
        seen = set()
        bos_in = torch.full((min(n_dream, 32), 1), bos_id, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model.generate(
                input_ids=bos_in, max_new_tokens=22, do_sample=True, temperature=0.85, top_p=0.92,
                pad_token_id=tokenizer.pad_token_id,
            )
        for row in out.cpu().tolist():
            body = [t for t in row[1:] if t != tokenizer.pad_token_id and t != tokenizer.eos_token_id]
            key = tuple(body[:12])
            if key not in seen and _distinct_token_gate(body, cfg.ft_min_dream_len, cfg.ft_min_distinct_ratio):
                seen.add(key)
                seqs.append([bos_id] + body)

    tokenizer.padding_side = old_side

    max_len = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), max_len), tokenizer.pad_token_id, dtype=torch.long)
    masks = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        masks[i, : len(s)] = 1

    # Cache Top-K teacher logits
    k_val = min(cfg.ft_topk, model.config.vocab_size)
    t_idx_list, t_val_list = [], []
    for i in range(0, len(seqs), 16):
        bx = ids[i : i + 16].to(device)
        bm = masks[i : i + 16].to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            lg = model(input_ids=bx, attention_mask=bm).logits.float()
        tv, ti = torch.topk(lg, k=k_val, dim=-1)
        t_idx_list.append(ti.to(torch.int32).cpu())
        t_val_list.append(tv.to(torch.float16).cpu())
    return ids, masks, torch.cat(t_idx_list, dim=0), torch.cat(t_val_list, dim=0)


def apply_subject_free_dreamnull(
    model,
    tokenizer,
    requests: List[EditRequest],
    target_layers: List[int],
    device: torch.device,
    cfg: DreamNullConfig,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Dict[int, int]:
    """Apply subject-free continual mid-layer fine-tuning (DreamNull-MidFT) with
    ephemeral Dual-Gram gradient projection and Top-K KL(T=1) + centered logit MSE distillation.
    """
    layers = get_transformer_layers(model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # 1. Excavate self-probes & build ephemeral gradient nullspace bases
    p_ids, p_masks, p_tidx, p_tval = _excavate_probes(
        model, tokenizer, device, cfg, use_amp=use_amp, amp_dtype=amp_dtype
    )

    act_buf: Dict[Tuple[int, str], List[torch.Tensor]] = {}
    hooks = []
    for lidx in target_layers:
        for pname, mod in get_ffn_trainable_modules(layers[lidx]):
            key = (lidx, pname)
            act_buf[key] = []

            def _hk(m, inp, key=key):
                x = inp[0].detach()
                act_buf[key].append(x.reshape(-1, x.shape[-1]).to(torch.float16).cpu())

            hooks.append(mod.register_forward_pre_hook(_hk))

    with torch.no_grad():
        for i in range(0, p_ids.shape[0], 16):
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                model(input_ids=p_ids[i : i + 16].to(device), attention_mask=p_masks[i : i + 16].to(device))
    for h in hooks:
        h.remove()

    grad_projs: Dict[Tuple[int, str], torch.Tensor] = {}
    n_prot_summary: Dict[int, int] = {}
    for (lidx, pname), chunks in act_buf.items():
        Z = torch.cat(chunks, dim=0)
        if Z.shape[0] > 768:
            g = torch.Generator().manual_seed(cfg.seed + lidx)
            Z = Z[torch.randperm(Z.shape[0], generator=g)[:768]]
        U = dual_gram_top_basis(Z.to(device), keep_energy=cfg.ft_keep_energy, top_r=cfg.ft_max_rank)
        grad_projs[(lidx, pname)] = U.to(device, dtype=torch.float32)
        if pname in ("down_proj", "w2", "c_proj", "fc2"):
            n_prot_summary[lidx] = int(U.shape[1])

    # 2. Prepare supervised batch (L_ans + 0.5 * L_full)
    train_seqs, ans_labels, full_labels = [], [], []
    for req in requests:
        p_toks = tokenizer.encode(req.prompt, add_special_tokens=True)
        needs_sp = (not req.target_new.startswith(" ")) and bool(req.prompt) and req.prompt[-1].isascii() and req.target_new[0].isascii()
        t_str = (" " + req.target_new) if needs_sp else req.target_new
        t_toks = tokenizer.encode(t_str, add_special_tokens=False)
        seq = p_toks + t_toks
        train_seqs.append(seq)
        ans_labels.append([-100] * len(p_toks) + t_toks)
        full_labels.append(list(seq))

    max_tl = max(len(s) for s in train_seqs)
    tx = torch.full((len(train_seqs), max_tl), pad_id, dtype=torch.long)
    tm = torch.zeros((len(train_seqs), max_tl), dtype=torch.long)
    ya = torch.full((len(train_seqs), max_tl), -100, dtype=torch.long)
    yf = torch.full((len(train_seqs), max_tl), -100, dtype=torch.long)
    for i, (s, la, lf) in enumerate(zip(train_seqs, ans_labels, full_labels)):
        tx[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tm[i, : len(s)] = 1
        ya[i, : len(s)] = torch.tensor(la, dtype=torch.long)
        yf[i, : len(s)] = torch.tensor(lf, dtype=torch.long)

    # 3. Freeze everything except target mid-layer FFNs
    prev_req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    trainable_params = []
    w_prev = {}
    param_to_key = {}
    for lidx in target_layers:
        for pname, mod in get_ffn_trainable_modules(layers[lidx]):
            w = mod.weight
            w.requires_grad_(True)
            trainable_params.append(w)
            w_prev[id(w)] = w.detach().float().clone()
            param_to_key[id(w)] = (lidx, pname)

    opt = torch.optim.AdamW(trainable_params, lr=cfg.ft_lr, weight_decay=0.0)
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    rng = torch.Generator().manual_seed(cfg.seed)

    model.train()
    try:
        for _ in range(cfg.ft_steps):
            opt.zero_grad()
            bs = min(cfg.ft_batch_size, tx.shape[0])
            idx = torch.randint(tx.shape[0], (bs,), generator=rng)
            bx, bm = tx[idx].to(device), tm[idx].to(device)
            bya, byf = ya[idx].to(device), yf[idx].to(device)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                lg = model(input_ids=bx, attention_mask=bm).logits
            lg_s = lg[:, :-1].float()
            loss_ans = F.cross_entropy(lg_s.reshape(-1, lg_s.size(-1)), bya[:, 1:].reshape(-1), ignore_index=-100)
            loss_full = F.cross_entropy(lg_s.reshape(-1, lg_s.size(-1)), byf[:, 1:].reshape(-1), ignore_index=-100)
            scaler.scale(loss_ans + 0.5 * loss_full).backward()

            # Margin-preserving Top-K distillation + light anchoring
            pbs = min(cfg.ft_probe_batch_size, p_ids.shape[0])
            pidx = torch.randint(p_ids.shape[0], (pbs,), generator=rng)
            px, pm = p_ids[pidx].to(device), p_masks[pidx].to(device)
            pti, ptv = p_tidx[pidx].long().to(device), p_tval[pidx].float().to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                plg = model(input_ids=px, attention_mask=pm).logits.float()
            valid = pm.bool()
            sv = torch.gather(plg[valid], -1, pti[valid])
            tv = ptv[valid]
            kl = F.kl_div(F.log_softmax(sv, dim=-1), F.softmax(tv, dim=-1), reduction="batchmean")
            mse = ((sv - sv.mean(dim=-1, keepdim=True)) - (tv - tv.mean(dim=-1, keepdim=True))).square().mean()
            anc = sum((w.float() - w_prev[id(w)]).square().mean() for w in trainable_params)
            scaler.scale(cfg.ft_distill_weight * (0.5 * kl + 0.5 * mse) + cfg.ft_anchor_weight * anc).backward()

            scaler.unscale_(opt)
            with torch.no_grad():
                for w in trainable_params:
                    if w.grad is None:
                        continue
                    U = grad_projs[param_to_key[id(w)]]
                    if U.shape[1] > 0:
                        gf = w.grad.float()
                        if gf.shape[1] == U.shape[0]:
                            w.grad.copy_((gf - (gf @ U) @ U.T).to(w.grad.dtype))
                        elif gf.shape[0] == U.shape[0]:
                            w.grad.copy_((gf - U @ (U.T @ gf)).to(w.grad.dtype))

            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scaler.step(opt)
            scaler.update()
    finally:
        model.eval()
        for p, rg in zip(model.parameters(), prev_req):
            p.requires_grad_(rg)

    return n_prot_summary
