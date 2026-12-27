"""Final locked validation runner on unseen held-out seeds and multi-cohort stress tests.

Locked 6-way factorized comparison (all strictly data-free, zero extra inference params, exact 276,720 params):
  1. RoutedGate-Random        : Original baseline (Sub25 NewPCA, 1024 probes, 240 steps, KL T=2 w=1)
  2. Sub25-BroadProbe-KL2     : Original Sub25 NewPCA + Full marginal probes + 600 steps + KL T=2 w=2
  3. FullFFN-Fixed1024-KLMSE  : Exact 1024-probe budget (6% domain) + FullFFN + KL(T=1)+LogitMSE
  4. FullFFN-Partial4096-KLMSE: Partial 4096-probe budget (25% domain) + FullFFN + KL(T=1)+LogitMSE
  5. FullFFN-Full-KLMSE       : Full marginal probes + FullFFN + KL(T=1)+LogitMSE
  6. FullFFN-Full-KL1         : Full marginal probes + FullFFN + KL(T=1)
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


LOCKED_CONFIGS = {
    'RoutedGate-Random': dict(
        free=0.25, max_keys=1024, full_cartesian=False, steps=240, probe_batch=32,
        lr=0.08, cosine=False, distill='kl_t2', distill_w=1.0, anc_l2=0.0,
    ),
    'Sub25-BroadProbe-KL2': dict(
        free=0.25, max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.08, cosine=True, distill='kl_t2', distill_w=2.0, anc_l2=0.0,
    ),
    'FullFFN-Fixed1024-KLMSE': dict(
        free=1.0, max_keys=1024, full_cartesian=False, steps=480, probe_batch=64,
        lr=0.015, cosine=True, distill='kl_mse', distill_w=2.0, anc_l2=0.02,
    ),
    'FullFFN-Partial4096-KLMSE': dict(
        free=1.0, max_keys=4096, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.015, cosine=True, distill='kl_mse', distill_w=2.0, anc_l2=0.02,
    ),
    'FullFFN-Full-KLMSE': dict(
        free=1.0, max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.015, cosine=True, distill='kl_mse', distill_w=2.0, anc_l2=0.02,
    ),
    'FullFFN-Full-KL1': dict(
        free=1.0, max_keys=None, full_cartesian=True, steps=600, probe_batch=128,
        lr=0.015, cosine=True, distill='kl_t1', distill_w=2.0, anc_l2=0.02,
    ),
}


def run_locked(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    n_cohorts = args.cohorts
    total_facts = n_cohorts * 256
    groups = [torch.arange(i * 256, (i + 1) * 256) for i in range(n_cohorts)]
    modes = args.modes
    max_steps = max(LOCKED_CONFIGS[m]['steps'] for m in modes)

    meta = dict(
        seeds=args.seeds,
        modes=modes,
        cohorts=n_cohorts,
        facts_per_group=256,
        total_facts=total_facts,
        configs={m: LOCKED_CONFIGS[m] for m in modes},
        torch=str(torch.__version__),
        threads=args.threads,
    )
    (out / 'metadata.json').write_text(json.dumps(meta, indent=2))

    rows = []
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
        base_wnorm = math.sqrt(sum(getattr(ff, n).weight.double().square().sum().item() for _, n, ff in P.layers(base_init)))

        for mode in modes:
            cfg = LOCKED_CONFIGS[mode]
            base = copy.deepcopy(base_init)
            rows.append(dict(
                seed=seed, mode=mode, phase=0,
                pretrain_seconds=pre_sec, cal_seconds=0.0, train_seconds=0.0,
                inference_ms=base_lat, probe_unique_keys=0, pool_unique_keys=0,
                probe_old_hits=float('nan'), pool_old_hits=float('nan'),
                weight_drift=0.0, ffn_wnorm=base_wnorm, bake_error=float('nan'),
                **base_scores,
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
                assert torch.equal(m(x[0][ids[:32]]), base(x[0][ids[:32]]))

                t = time.perf_counter()
                V2.train_phase_v2(m, x, y, dx, t_logits, upd_all[phase - 1], di, cfg, seed, phase)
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
                        f"seed={seed} {mode:26s} ph={phase} | {coh_str} | "
                        f"joint={row['joint_seen']:.2f} held={row['joint_held']:.2f} "
                        f"minOld={row['min_old_seen']:.2f} ord={row['order_acc']:.2f} "
                        f"||W||={ffn_wnorm:.1f} bake={err:.1e}",
                        flush=True,
                    )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', nargs='+', type=int, default=[44, 55, 66, 77, 88])
    p.add_argument('--modes', nargs='+', default=list(LOCKED_CONFIGS.keys()))
    p.add_argument('--cohorts', type=int, default=4)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--out', type=Path, default=Path('validation_heldout'))
    run_locked(p.parse_args())
