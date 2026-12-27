"""Round 2 Consolidation Ablations: diagnosing & solving B-forgetting, weight blow-up, and margin erosion.

Strictly data-free at edit time:
- Zero access to old raw data, old keys, old labels, or persistent historical statistics.
- Zero extra inference parameters (exact 276,720 params, exact bake_error < 1e-6).
"""
import argparse, copy, json, math, statistics, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import base as E
import parent_study as P
import datafree_basis as D
import views as V
import order_control as O
from model import Model
import consolidation_study as CS


class FullFFNAdditive(nn.Module):
    """Full-matrix FFN edit parameterized as W = W0 + delta * scale (no subspace bottleneck, exact bake)."""
    def __init__(self, layer):
        super().__init__()
        w = layer.weight.detach().clone()
        self.register_buffer('w0', w)
        self.register_buffer('scale', w.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6))
        self.delta = nn.Parameter(torch.zeros_like(w))
        self.noise = None

    def weight(self):
        w = self.w0 + self.delta * self.scale
        if self.noise is not None:
            w = w + self.noise
        return w

    def forward(self, x):
        return F.linear(x, self.weight())


def prepare_model(base, us, full_ffn=False):
    m = copy.deepcopy(base)
    for p in m.parameters():
        p.requires_grad_(False)
    for i, n, ff in P.layers(m):
        if full_ffn:
            setattr(ff, n, FullFFNAdditive(getattr(ff, n)))
        else:
            setattr(ff, n, CS.PerturbableAdditive(getattr(ff, n), us[i, n]))
    return m


@torch.no_grad()
def build_probes_v2(base, x, ids, seed, phase, max_keys, probe_batch, total_steps, full_cartesian=True, free=0.25):
    """Generate synthetic probes strictly from ONLY current new-cohort token marginals.
    Returns raw teacher logits (centered) as well as softened probabilities so any distillation loss can be tested cleanly.
    """
    g = torch.Generator().manual_seed(seed + 77777 + phase * 1000)
    v = x[0][ids]
    known = set(map(tuple, v[:, 2:5].tolist()))

    if not full_cartesian:
        draw = torch.randint(len(ids), (3, 8192), generator=g)
        keys = torch.stack([v[draw[j], a] for j, a in enumerate([2, 3, 4])], dim=-1).unique(dim=0)
        keys = keys[torch.randperm(len(keys), generator=g)]
        keys = keys[torch.tensor([tuple(z) not in known for z in keys.tolist()])][:4096]
    else:
        u0 = v[:, 2].unique()
        u1 = v[:, 3].unique()
        u2 = v[:, 4].unique()
        grid = torch.cartesian_prod(u0, u1, u2)
        grid = grid[torch.randperm(len(grid), generator=g)]
        mask = torch.tensor([tuple(z) not in known for z in grid.tolist()], dtype=torch.bool)
        keys = grid[mask]

    pool = keys
    if max_keys is not None and len(keys) > max_keys:
        picked_keys = keys[:max_keys]
    else:
        picked_keys = keys
    k = len(picked_keys)

    p0 = v[0].expand(k, -1).clone()
    p1 = x[1][ids][0].expand(k, -1).clone()
    for j, (a0, a1) in enumerate([(2, 4), (3, 5), (4, 1)]):
        p0[:, a0] = picked_keys[:, j]
        p1[:, a1] = picked_keys[:, j]

    dx = torch.cat([p0, p1])
    base.eval()
    t_logits = torch.cat([base(z) for z in dx.split(256)])

    us = None
    if free < 1.0:
        cal_dx = dx if len(dx) <= 8192 else dx[torch.randperm(len(dx), generator=g)[:8192]]
        nc, _, _ = P.calibrate(base, cal_dx)
        us = D.make_basis(base, 'NewPCA', seed, free, new_cov=nc)

    di = torch.randint(len(dx), (total_steps, probe_batch), generator=g)
    return us, dx, t_logits, di, picked_keys, pool


def distill_loss(student_logits, teacher_logits, kind):
    if kind == 'kl_t2':
        dy = (teacher_logits / 2.0).softmax(-1)
        return F.kl_div(F.log_softmax(student_logits / 2.0, -1), dy, reduction='batchmean') * 4.0
    elif kind == 'kl_t1':
        dy = teacher_logits.softmax(-1)
        return F.kl_div(F.log_softmax(student_logits, -1), dy, reduction='batchmean')
    elif kind == 'mse':
        sc = student_logits - student_logits.mean(-1, keepdim=True)
        tc = teacher_logits - teacher_logits.mean(-1, keepdim=True)
        return (sc - tc).square().mean() * 4.0
    elif kind == 'kl_mse':
        dy = teacher_logits.softmax(-1)
        kl = F.kl_div(F.log_softmax(student_logits, -1), dy, reduction='batchmean')
        sc = student_logits - student_logits.mean(-1, keepdim=True)
        tc = teacher_logits - teacher_logits.mean(-1, keepdim=True)
        mse = (sc - tc).square().mean() * 4.0
        return 0.5 * kl + 0.5 * mse
    else:
        raise ValueError(kind)


def train_phase_v2(m, x, y, dx, t_logits, upd_idx, di, cfg, seed, phase):
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=cfg.get('wd', 0.0))
    steps = cfg['steps']
    distill_kind = cfg['distill']
    distill_w = cfg['distill_w']
    perturb = cfg.get('perturb', 'none')
    p_start = int(steps * cfg.get('perturb_start', 1.0))
    rho = cfg.get('rho', 0.0)
    anc_l2 = cfg.get('anc_l2', 0.0)
    noise_gen = torch.Generator().manual_seed(seed + 55555 + phase * 1000)

    ffn_layers = [getattr(ff, n) for _, n, ff in P.layers(m)]
    w0_norms = [lay.w0.norm().item() for lay in ffn_layers]

    for i in range(steps):
        if cfg.get('cosine', True):
            lr_now = cfg['lr'] * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * i / steps)))
            for pg in opt.param_groups:
                pg['lr'] = lr_now

        idx = upd_idx[i]
        d = di[i]
        xb = torch.cat([x[0][idx], x[1][idx]])
        yb = torch.cat([y[idx], y[idx]])
        dxb = dx[d]
        tlb = t_logits[d]

        use_perturb = (perturb != 'none') and (i >= p_start)

        if not use_perturb:
            opt.zero_grad(set_to_none=True)
            ce = F.cross_entropy(m(xb), yb)
            dl = distill_loss(m(dxb), tlb, distill_kind)
            loss = ce + distill_w * dl
            if anc_l2 > 0.0:
                loss = loss + anc_l2 * sum(lay.delta.square().mean() for lay in ffn_layers)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        elif perturb == 'ce_sam':
            # True Neural Knowledge Consolidation:
            # 1) Ascend on full FFN weights ONLY for new-fact CE loss (finds worst-case future edit direction for new facts)
            w_eps_list = []
            for lay in ffn_layers:
                we = torch.zeros_like(lay.w0, requires_grad=True)
                lay.noise = we
                w_eps_list.append(we)

            ce1 = F.cross_entropy(m(xb), yb)
            grads = torch.autograd.grad(ce1, w_eps_list)

            # 2) Perturb full FFN weights along worst-case new-fact direction, evaluate CE there,
            #    while evaluating distillation cleanly at unperturbed W so teacher anchor never collapses delta->0!
            for lay, g_w, w0n in zip(ffn_layers, grads, w0_norms):
                gn = g_w.norm().clamp_min(1e-12)
                lay.noise = (rho * w0n / gn) * g_w.detach()

            opt.zero_grad(set_to_none=True)
            ce_perturbed = F.cross_entropy(m(xb), yb)
            for lay in ffn_layers:
                lay.noise = None

            dl_clean = distill_loss(m(dxb), tlb, distill_kind)
            loss = ce_perturbed + distill_w * dl_clean
            if anc_l2 > 0.0:
                loss = loss + anc_l2 * sum(lay.delta.square().mean() for lay in ffn_layers)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        elif perturb == 'ce_noise':
            # Apply Gaussian weight noise ONLY to new-fact CE pass; keep clean distillation anchor on probes
            for lay in ffn_layers:
                eps = torch.randn(lay.w0.shape, generator=noise_gen, dtype=lay.w0.dtype) * (rho * lay.scale)
                lay.noise = eps

            opt.zero_grad(set_to_none=True)
            ce_perturbed = F.cross_entropy(m(xb), yb)
            for lay in ffn_layers:
                lay.noise = None

            dl_clean = distill_loss(m(dxb), tlb, distill_kind)
            loss = ce_perturbed + distill_w * dl_clean
            if anc_l2 > 0.0:
                loss = loss + anc_l2 * sum(lay.delta.square().mean() for lay in ffn_layers)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        else:
            raise ValueError(perturb)


CONFIGS_V2 = {
    # 1. Exact baseline
    'RoutedGate-Random': dict(
        free=0.25, max_keys=1024, full_cartesian=False, steps=240, probe_batch=32,
        lr=0.08, cosine=False, distill='kl_t2', distill_w=1.0, perturb='none',
    ),
    # 2. Round 1 winner (free=0.25, KL T=2)
    'Sub25-Full-KL2': dict(
        free=0.25, max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.08, cosine=True, distill='kl_t2', distill_w=2.0, perturb='none',
    ),
    # 3. Single-factor: free=0.25 + Logit MSE+KL(T=1)
    'Sub25-Full-LogitMSE': dict(
        free=0.25, max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.08, cosine=True, distill='kl_mse', distill_w=2.0, perturb='none',
    ),
    # 4. Single-factor: free=0.25 + Logit MSE + Anchor L2 (prevents weight blow-up)
    'Sub25-Full-MSE-AncL2': dict(
        free=0.25, max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.08, cosine=True, distill='kl_mse', distill_w=2.0, anc_l2=0.02, perturb='none',
    ),
    # 5. free=0.25 + Logit MSE + Late-stage CE-only SAM consolidation
    'Sub25-Full-CESAM': dict(
        free=0.25, max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.08, cosine=True, distill='kl_mse', distill_w=2.0, anc_l2=0.01,
        perturb='ce_sam', perturb_start=0.60, rho=0.015,
    ),
    # 6. Full FFN (free=1.0, removes 0.1%-energy bottleneck!) + KL T=2
    'FullFFN-Full-KL2': dict(
        free=1.0, max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.015, cosine=True, distill='kl_t2', distill_w=2.0, perturb='none',
    ),
    # 7. Full FFN + Logit MSE+KL(T=1)
    'FullFFN-Full-LogitMSE': dict(
        free=1.0, max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.015, cosine=True, distill='kl_mse', distill_w=2.0, anc_l2=0.02, perturb='none',
    ),
    # 8. Full FFN + Logit MSE + Late-stage CE-only SAM consolidation (True NKC!)
    'NKC-FullFFN-CESAM': dict(
        free=1.0, max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.015, cosine=True, distill='kl_mse', distill_w=2.0, anc_l2=0.02,
        perturb='ce_sam', perturb_start=0.60, rho=0.02,
    ),
    # 9. Full FFN + Logit MSE + Late-stage CE-only Gaussian Noise consolidation
    'NKC-FullFFN-CENoise': dict(
        free=1.0, max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.015, cosine=True, distill='kl_mse', distill_w=2.0, anc_l2=0.02,
        perturb='ce_noise', perturb_start=0.60, rho=0.05,
    ),
    # 10. Full FFN + Pure Logit MSE (stronger anchor w=4.0) + CE-SAM
    'NKC-FullFFN-MSE4-SAM': dict(
        free=1.0, max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.015, cosine=True, distill='kl_mse', distill_w=4.0, anc_l2=0.02,
        perturb='ce_sam', perturb_start=0.60, rho=0.02,
    ),
    # 11. Partial coverage (4,096 keys = 25% domain): Sub25 KL vs FullFFN MSE vs FullFFN CE-SAM
    'Partial4096-Sub25-KL2': dict(
        free=0.25, max_keys=4096, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.08, cosine=True, distill='kl_t2', distill_w=2.0, perturb='none',
    ),
    'Partial4096-FullFFN-MSE': dict(
        free=1.0, max_keys=4096, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.015, cosine=True, distill='kl_mse', distill_w=2.0, anc_l2=0.02, perturb='none',
    ),
    'Partial4096-NKC-CESAM': dict(
        free=1.0, max_keys=4096, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.015, cosine=True, distill='kl_mse', distill_w=2.0, anc_l2=0.02,
        perturb='ce_sam', perturb_start=0.60, rho=0.02,
    ),
    # 12. Fixed 1,024-probe budget (6% domain): tests if FullFFN + LogitMSE + CE-SAM helps at tiny probe budget!
    'Fixed1024-Sub25-CESAM': dict(
        free=0.25, max_keys=1024, full_cartesian=False, steps=480, probe_batch=64,
        lr=0.08, cosine=True, distill='kl_mse', distill_w=2.0, anc_l2=0.02,
        perturb='ce_sam', perturb_start=0.60, rho=0.015,
    ),
    'Fixed1024-FullFFN-CESAM': dict(
        free=1.0, max_keys=1024, full_cartesian=False, steps=480, probe_batch=64,
        lr=0.015, cosine=True, distill='kl_mse', distill_w=2.0, anc_l2=0.02,
        perturb='ce_sam', perturb_start=0.60, rho=0.02,
    ),
}


def run_v2(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    n_cohorts = args.cohorts
    total_facts = n_cohorts * 256
    groups = [torch.arange(i * 256, (i + 1) * 256) for i in range(n_cohorts)]

    meta = dict(
        seeds=args.seeds,
        modes=args.modes,
        cohorts=n_cohorts,
        facts_per_group=256,
        total_facts=total_facts,
        configs={m: CONFIGS_V2[m] for m in args.modes},
        torch=str(torch.__version__),
        threads=args.threads,
    )
    (out / 'metadata.json').write_text(json.dumps(meta, indent=2))

    rows = []
    max_steps = max(CONFIGS_V2[m]['steps'] for m in args.modes)

    for seed in args.seeds:
        x, y = V.views(seed, total_facts)
        ox, orr, oy = O.build(seed)
        ox[:, 1] = E.ID['เงิน']
        orr[:, 1] = E.ID['เงิน']

        base_init, pre_sec, g = CS.pretrain_base(seed, x, y, ox, orr, oy)
        upd_240 = [torch.randint(256, (240, 16), generator=g) + i * 256 for i in range(1, n_cohorts)]
        if max_steps > 240:
            g_ext = torch.Generator().manual_seed(seed + 88888)
            upd_all = [
                torch.cat([u, torch.randint(256, (max_steps - 240, 16), generator=g_ext) + i * 256], dim=0)
                for i, u in enumerate(upd_240, start=1)
            ]
        else:
            upd_all = upd_240

        base_scores = CS.score(base_init, x, y, groups, 0, ox, orr, oy)
        base_lat = CS.latency(base_init, x[0][groups[0][:32]])

        for mode in args.modes:
            cfg = CONFIGS_V2[mode]
            base = copy.deepcopy(base_init)
            row = dict(
                seed=seed, mode=mode, phase=0,
                pretrain_seconds=pre_sec, cal_seconds=0.0, train_seconds=0.0,
                inference_ms=base_lat, probe_unique_keys=0, pool_unique_keys=0,
                probe_old_hits=float('nan'), pool_old_hits=float('nan'),
                weight_drift=0.0, ffn_wnorm=math.sqrt(sum(getattr(ff, n).weight.double().square().sum().item() for _, n, ff in P.layers(base))),
                bake_error=float('nan'),
                **base_scores,
            )
            rows.append(row)

            for phase in range(1, n_cohorts):
                ids = groups[phase]
                t = time.perf_counter()
                us, dx, t_logits, di, keys, pool = build_probes_v2(
                    base, x, ids, seed, phase,
                    max_keys=cfg['max_keys'],
                    probe_batch=cfg['probe_batch'],
                    total_steps=cfg['steps'],
                    full_cartesian=cfg['full_cartesian'],
                    free=cfg['free'],
                )
                cal_sec = time.perf_counter() - t

                oldkeys = set(map(tuple, x[0][torch.cat(groups[:phase]), 2:5].tolist()))
                hits = len(oldkeys & set(map(tuple, keys.tolist())))
                phits = len(oldkeys & set(map(tuple, pool.tolist())))

                m = prepare_model(base, us, full_ffn=(cfg['free'] >= 1.0))
                assert torch.equal(m(x[0][ids[:32]]), base(x[0][ids[:32]]))

                t = time.perf_counter()
                train_phase_v2(m, x, y, dx, t_logits, upd_all[phase - 1], di, cfg, seed, phase)
                tr_sec = time.perf_counter() - t
                w_drift = CS.rel_weight_drift(m, base)
                base, err = CS.bake(m, x[0][ids[:32]])
                ffn_wnorm = math.sqrt(sum(getattr(ff, n).weight.double().square().sum().item() for _, n, ff in P.layers(base)))

                sc = CS.score(base, x, y, groups, phase, ox, orr, oy)
                row = dict(
                    seed=seed, mode=mode, phase=phase,
                    pretrain_seconds=pre_sec, cal_seconds=cal_sec, train_seconds=tr_sec,
                    inference_ms=CS.latency(base, x[0][ids[:32]]),
                    probe_unique_keys=len(keys), pool_unique_keys=len(pool),
                    probe_old_hits=hits, pool_old_hits=phits,
                    weight_drift=w_drift, ffn_wnorm=ffn_wnorm, bake_error=err,
                    **sc,
                )
                rows.append(row)
                P.save(out / 'runs.csv', rows)

                if phase == n_cohorts - 1:
                    coh_str = ' '.join(f"g{j}={row[f'g{j}_seen']:.1f}" for j in range(n_cohorts))
                    print(
                        f"seed={seed} {mode:24s} ph={phase} | {coh_str} | "
                        f"joint={row['joint_seen']:.2f} held={row['joint_held']:.2f} "
                        f"minOld={row['min_old_seen']:.2f} ord={row['order_acc']:.2f} "
                        f"||W||={ffn_wnorm:.1f} tr={tr_sec:.1f}s",
                        flush=True,
                    )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', nargs='+', type=int, default=[11, 22, 33])
    p.add_argument('--modes', nargs='+', default=list(CONFIGS_V2.keys()))
    p.add_argument('--cohorts', type=int, default=4)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--out', type=Path, default=Path('consolidation_v2'))
    run_v2(p.parse_args())
