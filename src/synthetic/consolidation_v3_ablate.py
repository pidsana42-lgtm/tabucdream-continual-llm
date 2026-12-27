"""Round 3 targeted ablations on dev seeds [11, 22, 33] to isolate each component of FullFFN consolidation
and test Two-Stage Adaptive-Anchor Consolidation (Fast Learning -> Distillation Re-Consolidation).
"""
import argparse, copy, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import base as E
import parent_study as P
import views as V
import order_control as O
import consolidation_study as CS
import consolidation_v2 as V2


def train_phase_v3(m, x, y, dx, t_logits, upd_idx, di, cfg, seed, phase):
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=0.0)
    steps = cfg['steps']
    distill_kind = cfg['distill']
    dw1 = cfg['distill_w']
    dw2 = cfg.get('distill_w2', dw1)
    stage2_start = int(steps * cfg.get('stage2_start', 0.65))
    anc_l2 = cfg.get('anc_l2', 0.0)
    noise_sigma = cfg.get('noise_sigma', 0.0)
    noise_gen = torch.Generator().manual_seed(seed + 55555 + phase * 1000)

    ffn_layers = [getattr(ff, n) for _, n, ff in P.layers(m)]

    for i in range(steps):
        lr_now = cfg['lr'] * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * i / steps)))
        for pg in opt.param_groups:
            pg['lr'] = lr_now

        in_stage2 = (i >= stage2_start)
        dw = dw2 if in_stage2 else dw1

        idx = upd_idx[i]
        d = di[i]
        xb = torch.cat([x[0][idx], x[1][idx]])
        yb = torch.cat([y[idx], y[idx]])
        dxb = dx[d]
        tlb = t_logits[d]

        opt.zero_grad(set_to_none=True)
        if in_stage2 and noise_sigma > 0.0:
            for lay in ffn_layers:
                lay.noise = torch.randn(lay.w0.shape, generator=noise_gen, dtype=lay.w0.dtype) * (noise_sigma * lay.scale)
            ce = F.cross_entropy(m(xb), yb)
            for lay in ffn_layers:
                lay.noise = None
        else:
            ce = F.cross_entropy(m(xb), yb)

        dl = V2.distill_loss(m(dxb), tlb, distill_kind)
        loss = ce + dw * dl
        if anc_l2 > 0.0:
            loss = loss + anc_l2 * sum(lay.delta.square().mean() for lay in ffn_layers)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()


CONFIGS_V3 = {
    # Isolate FullFFN + LogitMSE at EXACT 1,024-probe budget (6% coverage, no SAM)
    'Fixed1024-FullFFN-MSE': dict(
        free=1.0, max_keys=1024, full_cartesian=False, steps=480, probe_batch=64,
        lr=0.015, distill='kl_mse', distill_w=2.0, anc_l2=0.02,
    ),
    # Isolate anc_l2 = 0.0 vs 0.02 vs 0.05
    'FullFFN-MSE-NoAnc': dict(
        free=1.0, max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.015, distill='kl_mse', distill_w=2.0, anc_l2=0.0,
    ),
    # Isolate distillation loss: pure KL(T=1) vs pure MSE vs KL+MSE
    'FullFFN-KL1-Only': dict(
        free=1.0, max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.015, distill='kl_t1', distill_w=2.0, anc_l2=0.02,
    ),
    'FullFFN-PureMSE': dict(
        free=1.0, max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.015, distill='mse', distill_w=2.0, anc_l2=0.02,
    ),
    # Stronger distillation anchor w=4.0
    'FullFFN-MSE-w4': dict(
        free=1.0, max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.015, distill='kl_mse', distill_w=4.0, anc_l2=0.02,
    ),
    # Two-Stage Consolidation: Fast Learning (w=1.5) -> Distillation Re-Consolidation (w=6.0)
    'NKC-TwoStage-Full': dict(
        free=1.0, max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.015, distill='kl_mse', distill_w=1.5, distill_w2=6.0, stage2_start=0.60,
        anc_l2=0.02, noise_sigma=0.0,
    ),
    # Two-Stage Consolidation + mild weight noise in Stage 2
    'NKC-TwoStage-Noise-Full': dict(
        free=1.0, max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.015, distill='kl_mse', distill_w=1.5, distill_w2=6.0, stage2_start=0.60,
        anc_l2=0.02, noise_sigma=0.05,
    ),
    # Two-Stage Consolidation at Partial 4,096 probes (25% coverage)
    'NKC-TwoStage-4096': dict(
        free=1.0, max_keys=4096, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.015, distill='kl_mse', distill_w=1.5, distill_w2=6.0, stage2_start=0.60,
        anc_l2=0.02, noise_sigma=0.0,
    ),
    # Two-Stage Consolidation at Fixed 1,024 probes (6% coverage)
    'NKC-TwoStage-1024': dict(
        free=1.0, max_keys=1024, full_cartesian=False, steps=480, probe_batch=64,
        lr=0.015, distill='kl_mse', distill_w=1.5, distill_w2=6.0, stage2_start=0.60,
        anc_l2=0.02, noise_sigma=0.0,
    ),
}


def run_v3(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    n_cohorts = args.cohorts
    total_facts = n_cohorts * 256
    groups = [torch.arange(i * 256, (i + 1) * 256) for i in range(n_cohorts)]
    max_steps = max(CONFIGS_V3[m]['steps'] for m in args.modes)
    rows = []

    for seed in args.seeds:
        x, y = V.views(seed, total_facts)
        ox, orr, oy = O.build(seed)
        ox[:, 1] = E.ID['เงิน']
        orr[:, 1] = E.ID['เงิน']
        base_init, pre_sec, g = CS.pretrain_base(seed, x, y, ox, orr, oy)
        upd_240 = [torch.randint(256, (240, 16), generator=g) + i * 256 for i in range(1, n_cohorts)]
        g_ext = torch.Generator().manual_seed(seed + 88888)
        upd_all = [
            torch.cat([u, torch.randint(256, (max_steps - 240, 16), generator=g_ext) + i * 256], dim=0)
            for i, u in enumerate(upd_240, start=1)
        ]
        base_scores = CS.score(base_init, x, y, groups, 0, ox, orr, oy)
        base_lat = CS.latency(base_init, x[0][groups[0][:32]])

        for mode in args.modes:
            cfg = CONFIGS_V3[mode]
            base = copy.deepcopy(base_init)
            rows.append(dict(
                seed=seed, mode=mode, phase=0,
                pretrain_seconds=pre_sec, cal_seconds=0.0, train_seconds=0.0,
                inference_ms=base_lat, probe_unique_keys=0, pool_unique_keys=0,
                probe_old_hits=float('nan'), pool_old_hits=float('nan'),
                weight_drift=0.0, ffn_wnorm=math.sqrt(sum(getattr(ff, n).weight.double().square().sum().item() for _, n, ff in P.layers(base))),
                bake_error=float('nan'), **base_scores,
            ))

            for phase in range(1, n_cohorts):
                ids = groups[phase]
                t = time.perf_counter()
                us, dx, t_logits, di, keys, pool = V2.build_probes_v2(
                    base, x, ids, seed, phase,
                    max_keys=cfg['max_keys'], probe_batch=cfg['probe_batch'],
                    total_steps=cfg['steps'], full_cartesian=cfg['full_cartesian'], free=cfg['free'],
                )
                cal_sec = time.perf_counter() - t
                oldkeys = set(map(tuple, x[0][torch.cat(groups[:phase]), 2:5].tolist()))
                hits = len(oldkeys & set(map(tuple, keys.tolist())))
                phits = len(oldkeys & set(map(tuple, pool.tolist())))

                m = V2.prepare_model(base, us, full_ffn=(cfg['free'] >= 1.0))
                t = time.perf_counter()
                train_phase_v3(m, x, y, dx, t_logits, upd_all[phase - 1], di, cfg, seed, phase)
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
                    weight_drift=w_drift, ffn_wnorm=ffn_wnorm, bake_error=err, **sc,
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
    p.add_argument('--modes', nargs='+', default=list(CONFIGS_V3.keys()))
    p.add_argument('--cohorts', type=int, default=4)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--out', type=Path, default=Path('consolidation_v3'))
    run_v3(p.parse_args())
