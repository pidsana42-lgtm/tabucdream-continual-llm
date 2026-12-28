"""Ephemeral Self-Excavated Dual-Gram SVD Nullspace & Auto-Lambda Calibration."""

from typing import Dict, List, Optional
import torch

from .arch import get_ffn_down_proj, get_transformer_layers


GENERAL_STARTERS: List[str] = [
    "In modern science, researchers have discovered that",
    "The history of European architecture began when",
    "During the twentieth century, international trade",
    "According to recent geological surveys, the mountain",
    "In classical literature, many authors explored",
    "The development of renewable energy systems",
    "Throughout ancient history, maritime routes connected",
    "In computer science, algorithms for sorting and",
    "The biology of deep-sea ecosystems reveals that",
    "In world music traditions, string instruments",
    "Economic policy during periods of rapid growth",
    "The astronomy of distant galaxies demonstrates",
    "In everyday language, people often describe",
    "Modern medicine relies heavily on clinical trials",
    "The geography of river deltas shapes agriculture",
    "In philosophy, debates about ethics and knowledge",
]


@torch.no_grad()
def dual_gram_top_basis(
    Z: torch.Tensor,
    keep_energy: float = 0.75,
    top_r: int = 768,
    max_frac_d: float = 0.75,
    orthonormalize_qr: bool = True,
) -> torch.Tensor:
    """Compute exact top-r right singular basis U in R^{d x r} via M x M Dual-Gram SVD.

    Never materializes the d x d covariance matrix (saves >800 MB/layer on 8B models).
    Returns `U` on CPU in float32 with columns satisfying `U.T @ U == I_r`.
    """
    M, d = Z.shape
    if M == 0:
        return torch.zeros((d, 0), dtype=torch.float32)
    ldev = Z.device if Z.device.type == "cuda" else torch.device("cpu")
    Zf = Z.to(ldev, dtype=torch.float32)

    G = (Zf @ Zf.T) / float(max(M, 1))
    G = 0.5 * (G + G.T)
    vals, vecs = torch.linalg.eigh(G)
    vals = vals.clamp_min(0.0).flip(0)
    vecs = vecs.flip(1)

    tot_tr = float(vals.sum().clamp_min(1e-12).item())
    n_pos = int((vals > 1e-7 * vals[0].clamp_min(1e-12)).sum().item())
    if n_pos == 0:
        return torch.zeros((d, 0), dtype=torch.float32)

    cum = torch.cumsum(vals, dim=0) / tot_tr
    n_prot = min(int((cum < keep_energy).sum().item()) + 1, top_r, n_pos, max(1, int(max_frac_d * d)))
    v_top = vecs[:, :n_prot]
    s_top = vals[:n_prot].clamp_min(1e-12)
    U = (Zf.T @ v_top) / torch.sqrt(s_top * float(max(M, 1))).unsqueeze(0)
    if orthonormalize_qr and U.shape[1] > 0:
        U, _ = torch.linalg.qr(U, mode="reduced")
    return U.cpu()


@torch.no_grad()
def build_ephemeral_nullspace(
    model,
    tokenizer,
    target_layers: List[int],
    device: torch.device,
    n_gen: int = 96,
    max_new_tokens: int = 24,
    batch_size: int = 32,
    max_tokens: int = 2048,
    top_r: int = 768,
    keep_energy: float = 0.75,
    seed: int = 42,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> Dict[int, torch.Tensor]:
    """Generate short continuations directly from `model` (zero external corpus)
    and build ephemeral orthonormal protection bases `U_k` at each layer in `target_layers`.
    """
    model.eval()
    torch.manual_seed(seed)
    layers = get_transformer_layers(model)

    old_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts = [GENERAL_STARTERS[i % len(GENERAL_STARTERS)] for i in range(n_gen)]
    gen_batches = []
    for i in range(0, len(prompts), batch_size):
        bp = prompts[i:i + batch_size]
        inp = tokenizer(bp, return_tensors="pt", padding=True)
        inp = {k: v.to(device) for k, v in inp.items()}
        in_len = inp["input_ids"].shape[1]
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            gen = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.95,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_mask = torch.cat(
            [
                inp["attention_mask"],
                torch.ones((gen.shape[0], gen.shape[1] - in_len), dtype=torch.long, device=device),
            ],
            dim=1,
        )
        gen_batches.append((gen.cpu(), gen_mask.cpu()))
    tokenizer.padding_side = old_side

    buf: Dict[int, List[torch.Tensor]] = {lidx: [] for lidx in target_layers}
    hooks = []
    for lidx in target_layers:
        down_mod, _ = get_ffn_down_proj(layers[lidx])

        def _pre_hook(m, inp, lidx=lidx):
            x = inp[0].detach()
            buf[lidx].append(x.reshape(-1, x.shape[-1]).to(torch.float16).cpu())

        hooks.append(down_mod.register_forward_pre_hook(_pre_hook))

    flat_masks = []
    for bx, bm in gen_batches:
        flat_masks.append(bm.reshape(-1).bool())
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            model(input_ids=bx.to(device), attention_mask=bm.to(device))
    for h in hooks:
        h.remove()

    valid_idx = torch.nonzero(torch.cat(flat_masks, dim=0), as_tuple=False).squeeze(-1)
    if valid_idx.numel() > max_tokens:
        g = torch.Generator(device="cpu").manual_seed(seed + 7)
        pick = valid_idx[torch.randperm(valid_idx.numel(), generator=g)[:max_tokens]]
    else:
        pick = valid_idx

    bases: Dict[int, torch.Tensor] = {}
    for lidx in target_layers:
        K0 = torch.cat(buf[lidx], dim=0)[pick].to(device, dtype=torch.float32)
        buf[lidx] = []
        bases[lidx] = dual_gram_top_basis(K0, keep_energy=keep_energy, top_r=top_r)
        del K0
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return bases


def calibrate_lambda(
    K_all: torch.Tensor,
    PK_all: torch.Tensor,
    fixed_lam: Optional[float] = None,
    auto_ratio: float = 0.65,
) -> float:
    """Compute scale-matched ridge regularization lambda.

    When `fixed_lam` is None, sets `lambda = auto_ratio * median(k_i^T P k_i)` so
    regularization strength stays invariant across architectures whose FFN key norms
    differ by 10x–30x (e.g. Llama-3-8B vs Qwen2.5-1.5B).
    """
    if fixed_lam is not None:
        return float(fixed_lam)
    diag = (K_all * PK_all).sum(dim=0).clamp_min(1e-6)
    med = float(torch.median(diag).item())
    return max(auto_ratio * med, 1e-4)
