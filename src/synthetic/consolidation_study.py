"""Neural Knowledge Consolidation & Broad Synthetic Probe Coverage study.

Compares strictly data-free (no historical raw data, no persistent old statistics,
no extra inference parameters) sequential knowledge addition methods on RoutedGate.
"""
import argparse, copy, csv, json, math, statistics, time, warnings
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


class PerturbableAdditive(nn.Module):
    """Same subspace parameterization as datafree_basis.Additive, with optional training-only weight perturbation."""
    def __init__(self, layer, U):
        super().__init__()
        w = layer.weight.detach().clone()
        self.register_buffer('w0', w)
        self.register_buffer('U', U.float().contiguous())
        self.register_buffer('scale', w.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6))
        self.delta = nn.Parameter(torch.zeros(w.shape[0], U.shape[1]))
        self.noise = None

    def weight(self):
        w = self.w0 + (self.delta * self.scale) @ self.U.T
        if self.noise is not None:
            w = w + self.noise
        return w

    def forward(self, x):
        return F.linear(x, self.weight())


def prepare_perturbable(base, us):
    m = copy.deepcopy(base)
    for p in m.parameters():
        p.requires_grad_(False)
    for i, n, ff in P.layers(m):
        setattr(ff, n, PerturbableAdditive(getattr(ff, n), us[i, n]))
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) == 48000
    return m


@torch.no_grad()
def bake(m, test):
    m.eval()
    for _, n, ff in P.layers(m):
        getattr(ff, n).noise = None
    ref = m(test)
    b = copy.deepcopy(m)
    for _, n, ff in P.layers(b):
        w = getattr(ff, n).weight().detach()
        lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
        lin.weight.copy_(w)
        setattr(ff, n, lin)
    err = float((b(test) - ref).abs().max())
    assert err < 1e-6, f"bake error too high: {err}"
    assert sum(p.numel() for p in b.parameters()) == 276720
    return b, err


@torch.no_grad()
def build_probes(base, x, ids, seed, phase, max_keys, probe_batch, total_steps, temp=2.0, full_cartesian=False):
    """Generate synthetic teacher queries strictly from ONLY current new-cohort token marginals."""
    g = torch.Generator().manual_seed(seed + 77777 + phase * 1000)
    v = x[0][ids]
    known = set(map(tuple, v[:, 2:5].tolist()))

    if not full_cartesian:
        # Exact original sequential.py marginal sampling path
        draw = torch.randint(len(ids), (3, 8192), generator=g)
        keys = torch.stack([v[draw[j], a] for j, a in enumerate([2, 3, 4])], dim=-1).unique(dim=0)
        keys = keys[torch.randperm(len(keys), generator=g)]
        keys = keys[torch.tensor([tuple(z) not in known for z in keys.tolist()])][:4096]
    else:
        # Full Cartesian product of ONLY tokens observed in current new cohort v (no old data, no vocab lookup)
        u0 = v[:, 2].unique()
        u1 = v[:, 3].unique()
        u2 = v[:, 4].unique()
        grid = torch.cartesian_prod(u0, u1, u2)
        grid = grid[torch.randperm(len(grid), generator=g)]
        mask = torch.tensor([tuple(z) not in known for z in grid.tolist()], dtype=torch.bool)
        keys = grid[mask]

    pool = keys
    if max_keys is not None and len(keys) > max_keys:
        pick = torch.arange(max_keys)
    else:
        pick = torch.arange(len(keys))
    picked_keys = keys[pick]
    k = len(picked_keys)

    p0 = v[0].expand(k, -1).clone()
    p1 = x[1][ids][0].expand(k, -1).clone()
    for j, (a0, a1) in enumerate([(2, 4), (3, 5), (4, 1)]):
        p0[:, a0] = picked_keys[:, j]
        p1[:, a1] = picked_keys[:, j]

    dx = torch.cat([p0, p1])
    base.eval()
    dy = torch.cat([(base(z) / temp).softmax(-1) for z in dx.split(256)])

    # Calibrate NewPCA covariance on probes (cap at 8192 queries for speed if huge, deterministic)
    cal_dx = dx if len(dx) <= 8192 else dx[torch.randperm(len(dx), generator=g)[:8192]]
    nc, _, _ = P.calibrate(base, cal_dx)
    us = D.make_basis(base, 'NewPCA', seed, .25, new_cov=nc)

    # Sample probe indices per step
    di = torch.randint(len(dx), (total_steps, probe_batch), generator=g)
    return us, dx, dy, di, picked_keys, pool


@torch.no_grad()
def score(m, x, y, groups, phase, ox, orr, oy):
    row = {}
    pa = []
    ph = []
    old_seen = []
    for j, ids in enumerate(groups):
        ss = [E.eval_(m, x[i][ids], y[ids])[0] for i in [0, 1]]
        hh = [E.eval_(m, x[i][ids], y[ids])[0] for i in V.HOLD]
        ms = float(np.mean(ss))
        mh = float(np.mean(hh))
        row.update({f'g{j}_seen': ms, f'g{j}_T0': ss[0], f'g{j}_held': mh, f'g{j}_T2': hh[0]})
        if j <= phase:
            pa.append(ms)
            ph.append(mh)
        if j < phase:
            old_seen.append(ms)
    row.update(
        joint_seen=float(np.mean(pa)),
        joint_held=float(np.mean(ph)),
        min_old_seen=float(min(old_seen)) if old_seen else float('nan'),
        old_mean_seen=float(np.mean(old_seen)) if old_seen else float('nan'),
        order_acc=O.evaluate(m, ox[256:], orr[256:], oy)[0],
        fact_position_gate=float(m.gate_logits(x[0][groups[0]]).sigmoid().mean()),
        order_position_gate=float(m.gate_logits(ox[256:]).sigmoid().mean()),
    )
    return row


@torch.no_grad()
def latency(m, x):
    m.eval()
    for _ in range(5):
        m(x)
    times = []
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(25):
            m(x)
        times.append((time.perf_counter() - t) / 25 * 1000)
    return statistics.median(times)


@torch.no_grad()
def rel_weight_drift(m, base):
    drift = 0.0
    norm0 = 0.0
    for (_, n, ff), (_, _, bf) in zip(P.layers(m), P.layers(base)):
        w = getattr(ff, n).weight().double()
        w0 = getattr(bf, n).weight.double()
        drift += (w - w0).square().sum().item()
        norm0 += w0.square().sum().item()
    return math.sqrt(drift / max(norm0, 1e-12))


# Mode configurations
CONFIGS = {
    # Group A: Fixed 1,024-probe budget (isolates consolidation & training schedule)
    'RoutedGate-Random': dict(
        max_keys=1024, full_cartesian=False, steps=240, probe_batch=32,
        lr=0.08, cosine=False, kl_w=1.0, temp=2.0,
        perturb='none', perturb_start=1.0, perturb_sigma=0.0,
    ),
    'Baseline-Long-1024': dict(
        max_keys=1024, full_cartesian=False, steps=480, probe_batch=64,
        lr=0.08, cosine=True, kl_w=1.0, temp=2.0,
        perturb='none', perturb_start=1.0, perturb_sigma=0.0,
    ),
    'Perturb-Early-1024': dict(
        max_keys=1024, full_cartesian=False, steps=480, probe_batch=64,
        lr=0.08, cosine=True, kl_w=1.0, temp=2.0,
        perturb='noise', perturb_start=0.0, perturb_sigma=0.10,
    ),
    'Consolidate-Noise-1024': dict(
        max_keys=1024, full_cartesian=False, steps=480, probe_batch=64,
        lr=0.08, cosine=True, kl_w=1.0, temp=2.0,
        perturb='noise', perturb_start=0.60, perturb_sigma=0.10,
    ),
    'Consolidate-SAM-1024': dict(
        max_keys=1024, full_cartesian=False, steps=480, probe_batch=64,
        lr=0.08, cosine=True, kl_w=1.0, temp=2.0,
        perturb='sam', perturb_start=0.60, perturb_sigma=0.05,
    ),

    # Group B: Partial & Full Marginal Probe Coverage (strictly current-cohort tokens)
    'BroadProbe-4096': dict(
        max_keys=4096, full_cartesian=True, steps=480, probe_batch=64,
        lr=0.08, cosine=True, kl_w=1.0, temp=2.0,
        perturb='none', perturb_start=1.0, perturb_sigma=0.0,
    ),
    'NKC-Noise-4096': dict(
        max_keys=4096, full_cartesian=True, steps=480, probe_batch=64,
        lr=0.08, cosine=True, kl_w=1.0, temp=2.0,
        perturb='noise', perturb_start=0.60, perturb_sigma=0.10,
    ),
    'NKC-SAM-4096': dict(
        max_keys=4096, full_cartesian=True, steps=480, probe_batch=64,
        lr=0.08, cosine=True, kl_w=1.0, temp=2.0,
        perturb='sam', perturb_start=0.60, perturb_sigma=0.05,
    ),

    # Group C: Full Marginal Coverage (~15.5k keys) + Consolidation
    'BroadProbe-Full-240': dict(
        max_keys=None, full_cartesian=True, steps=240, probe_batch=128,
        lr=0.08, cosine=False, kl_w=1.0, temp=2.0,
        perturb='none', perturb_start=1.0, perturb_sigma=0.0,
    ),
    'BroadProbe-Full-480': dict(
        max_keys=None, full_cartesian=True, steps=480, probe_batch=128,
        lr=0.08, cosine=True, kl_w=1.0, temp=2.0,
        perturb='none', perturb_start=1.0, perturb_sigma=0.0,
    ),
    'NKC-Noise-Full': dict(
        max_keys=None, full_cartesian=True, steps=480, probe_batch=128,
        lr=0.08, cosine=True, kl_w=1.0, temp=2.0,
        perturb='noise', perturb_start=0.60, perturb_sigma=0.10,
    ),
    'NKC-SAM-Full': dict(
        max_keys=None, full_cartesian=True, steps=480, probe_batch=128,
        lr=0.08, cosine=True, kl_w=1.0, temp=2.0,
        perturb='sam', perturb_start=0.60, perturb_sigma=0.05,
    ),
    'NKC-SAM-Full-KL2': dict(
        max_keys=None, full_cartesian=True, steps=480, probe_batch=128,
        lr=0.08, cosine=True, kl_w=2.0, temp=2.0,
        perturb='sam', perturb_start=0.60, perturb_sigma=0.05,
    ),
    'BroadProbe-Full-600-KL2': dict(
        max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.08, cosine=True, kl_w=2.0, temp=2.0,
        perturb='none', perturb_start=1.0, perturb_sigma=0.0,
    ),
    'NKC-SAM-Full-600-KL2': dict(
        max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.08, cosine=True, kl_w=2.0, temp=2.0,
        perturb='sam', perturb_start=0.60, perturb_sigma=0.05,
    ),
}


def train_phase(m, x, y, dx, dy, upd_idx, di, cfg, seed, phase):
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=0.0)
    steps = cfg['steps']
    temp = cfg['temp']
    kl_w = cfg['kl_w']
    perturb = cfg['perturb']
    p_start = int(steps * cfg['perturb_start'])
    sigma = cfg['perturb_sigma']
    noise_gen = torch.Generator().manual_seed(seed + 55555 + phase * 1000)

    ffn_layers = [getattr(ff, n) for _, n, ff in P.layers(m)]
    w0_norms = [lay.w0.norm().item() for lay in ffn_layers]

    for i in range(steps):
        if cfg['cosine']:
            # Cosine decay down to 10% of base LR
            lr_now = cfg['lr'] * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * i / steps)))
            for pg in opt.param_groups:
                pg['lr'] = lr_now

        idx = upd_idx[i]
        d = di[i]
        xb = torch.cat([x[0][idx], x[1][idx]])
        yb = torch.cat([y[idx], y[idx]])
        dxb = dx[d]
        dyb = dy[d]

        use_perturb = (perturb != 'none') and (i >= p_start)

        if not use_perturb:
            opt.zero_grad(set_to_none=True)
            ce = F.cross_entropy(m(xb), yb)
            kl = F.kl_div(F.log_softmax(m(dxb) / temp, -1), dyb, reduction='batchmean') * (temp * temp)
            (ce + kl_w * kl).backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        elif perturb == 'noise':
            # Complement-subspace Gaussian weight perturbation mimicking future orthogonal edits
            for lay in ffn_layers:
                eps = torch.randn(lay.w0.shape, generator=noise_gen, dtype=lay.w0.dtype) * (sigma * lay.scale)
                # Project orthogonal to current U so noise specifically tests resilience to future edits
                eps = eps - (eps @ lay.U) @ lay.U.T
                lay.noise = eps
            opt.zero_grad(set_to_none=True)
            ce = F.cross_entropy(m(xb), yb)
            kl = F.kl_div(F.log_softmax(m(dxb) / temp, -1), dyb, reduction='batchmean') * (temp * temp)
            (ce + kl_w * kl).backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            for lay in ffn_layers:
                lay.noise = None

        elif perturb == 'sam':
            # Full-matrix Sharpness-Aware Minimization (worst-case perturbation on full FFN weights)
            # Step 1: compute gradient w.r.t. full weight perturbation on new facts + probes
            w_eps_list = []
            for lay in ffn_layers:
                we = torch.zeros_like(lay.w0, requires_grad=True)
                lay.noise = we
                w_eps_list.append(we)

            ce1 = F.cross_entropy(m(xb), yb)
            kl1 = F.kl_div(F.log_softmax(m(dxb) / temp, -1), dyb, reduction='batchmean') * (temp * temp)
            loss1 = ce1 + kl_w * kl1
            grads = torch.autograd.grad(loss1, w_eps_list)

            # Set per-layer scale-invariant adversarial perturbation (projected orthogonal to U? No, full W)
            for lay, g_w, w0n in zip(ffn_layers, grads, w0_norms):
                gn = g_w.norm().clamp_min(1e-12)
                lay.noise = (sigma * w0n / gn) * g_w.detach()

            # Step 2: optimize delta at the worst-case perturbed weights
            opt.zero_grad(set_to_none=True)
            ce2 = F.cross_entropy(m(xb), yb)
            kl2 = F.kl_div(F.log_softmax(m(dxb) / temp, -1), dyb, reduction='batchmean') * (temp * temp)
            (ce2 + kl_w * kl2).backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            for lay in ffn_layers:
                lay.noise = None
        else:
            raise ValueError(perturb)


def pretrain_base(seed, x, y, ox, orr, oy):
    g = torch.Generator().manual_seed(seed + 10000)
    pre = torch.randint(256, (320, 12), generator=g)
    opre = torch.randint(256, (320, 4), generator=g)
    torch.manual_seed(seed + 20000)
    base = Model('RoutedGate')
    assert sum(p.numel() for p in base.parameters()) == 276720
    opt = torch.optim.AdamW(base.parameters(), lr=.002, weight_decay=0)
    t = time.perf_counter()
    for idx, oi in zip(pre, opre):
        batch = torch.cat([x[0][idx], x[1][idx], ox[oi], orr[oi]])
        yy = torch.cat([y[idx], y[idx], oy.repeat_interleave(len(oi))])
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(base(batch), yy)
        gl = base.gate_logits(batch)
        gt = torch.zeros_like(gl)
        gt[2 * len(idx):] = 1.0
        loss = loss + 0.25 * F.binary_cross_entropy_with_logits(gl, gt)
        loss.backward()
        nn.utils.clip_grad_norm_(base.parameters(), 1.0)
        opt.step()
    return base, time.perf_counter() - t, g


def run_study(args):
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
        configs={m: CONFIGS[m] for m in args.modes},
        torch=str(torch.__version__),
        threads=args.threads,
    )
    (out / 'metadata.json').write_text(json.dumps(meta, indent=2))

    rows = []
    max_steps = max(CONFIGS[m]['steps'] for m in args.modes)

    for seed in args.seeds:
        x, y = V.views(seed, total_facts)
        ox, orr, oy = O.build(seed)
        ox[:, 1] = E.ID['เงิน']
        orr[:, 1] = E.ID['เงิน']

        base_init, pre_sec, g = pretrain_base(seed, x, y, ox, orr, oy)
        # Draw first 240 steps exactly matching sequential.py, then extend for longer modes
        upd_240 = [torch.randint(256, (240, 16), generator=g) + i * 256 for i in range(1, n_cohorts)]
        if max_steps > 240:
            g_ext = torch.Generator().manual_seed(seed + 88888)
            upd_all = [
                torch.cat([u, torch.randint(256, (max_steps - 240, 16), generator=g_ext) + i * 256], dim=0)
                for i, u in enumerate(upd_240, start=1)
            ]
        else:
            upd_all = upd_240

        base_scores = score(base_init, x, y, groups, 0, ox, orr, oy)
        base_lat = latency(base_init, x[0][groups[0][:32]])

        for mode in args.modes:
            cfg = CONFIGS[mode]
            base = copy.deepcopy(base_init)
            row = dict(
                seed=seed, mode=mode, phase=0,
                pretrain_seconds=pre_sec, cal_seconds=0.0, train_seconds=0.0,
                inference_ms=base_lat, probe_unique_keys=0, pool_unique_keys=0,
                probe_old_hits=float('nan'), pool_old_hits=float('nan'),
                weight_drift=0.0, bake_error=float('nan'),
                **base_scores,
            )
            rows.append(row)

            for phase in range(1, n_cohorts):
                ids = groups[phase]
                t = time.perf_counter()
                us, dx, dy, di, keys, pool = build_probes(
                    base, x, ids, seed, phase,
                    max_keys=cfg['max_keys'],
                    probe_batch=cfg['probe_batch'],
                    total_steps=cfg['steps'],
                    temp=cfg['temp'],
                    full_cartesian=cfg['full_cartesian'],
                )
                cal_sec = time.perf_counter() - t

                # Offline diagnostic ONLY: accidental overlap with older keys (never used by algorithm)
                oldkeys = set(map(tuple, x[0][torch.cat(groups[:phase]), 2:5].tolist()))
                hits = len(oldkeys & set(map(tuple, keys.tolist())))
                phits = len(oldkeys & set(map(tuple, pool.tolist())))

                m = prepare_perturbable(base, us)
                assert torch.equal(m(x[0][ids[:32]]), base(x[0][ids[:32]]))

                t = time.perf_counter()
                train_phase(m, x, y, dx, dy, upd_all[phase - 1], di, cfg, seed, phase)
                tr_sec = time.perf_counter() - t
                w_drift = rel_weight_drift(m, base)
                base, err = bake(m, x[0][ids[:32]])

                sc = score(base, x, y, groups, phase, ox, orr, oy)
                row = dict(
                    seed=seed, mode=mode, phase=phase,
                    pretrain_seconds=pre_sec, cal_seconds=cal_sec, train_seconds=tr_sec,
                    inference_ms=latency(base, x[0][ids[:32]]),
                    probe_unique_keys=len(keys), pool_unique_keys=len(pool),
                    probe_old_hits=hits, pool_old_hits=phits,
                    weight_drift=w_drift, bake_error=err,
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
                        f"hits={hits}/{len(oldkeys)} tr={tr_sec:.1f}s",
                        flush=True,
                    )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', nargs='+', type=int, default=[11, 22, 33])
    p.add_argument('--modes', nargs='+', default=list(CONFIGS.keys()))
    p.add_argument('--cohorts', type=int, default=4)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--out', type=Path, default=Path('consolidation_dev'))
    run_study(p.parse_args())
