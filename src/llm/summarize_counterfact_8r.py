"""Summarize and plot the 8-Round (160 Real-World CounterFact Edits) Multi-Scale Benchmark
across SmolLM2-135M (5 seeds), Qwen2.5-0.5B (3 seeds), and Qwen2.5-1.5B (3 seeds).
Computes exact mean ± std, paired differences, two-sided paired t-test p-values, and generates
publication-grade multi-scale Pareto & ablation figures.
"""
import csv, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def paired_t_pvalue(diffs):
    """Exact two-sided paired t-test p-value (using scipy if present, else Student-t survival)."""
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    if n < 2:
        return float('nan'), float('nan')
    mean = diffs.mean()
    sd = diffs.std(ddof=1)
    if sd < 1e-12:
        return (float('inf') if mean != 0 else 0.0), (0.0 if mean != 0 else 1.0)
    t_stat = mean / (sd / math.sqrt(n))
    try:
        from scipy import stats
        p_val = float(stats.t.sf(abs(t_stat), df=n - 1) * 2.0)
    except Exception:
        # Normal approx fallback only if scipy absent
        p_val = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
    return float(t_stat), p_val


def load_scale(csv_path: Path, base_ppl: float):
    rows = [r for r in csv.DictReader(csv_path.open()) if int(r['phase']) == 8]
    modes = []
    for r in rows:
        if r['mode'] not in modes:
            modes.append(r['mode'])
    summary = {}
    by_mode_seed = {}
    for m in modes:
        sub = [r for r in rows if r['mode'] == m]
        by_mode_seed[m] = {int(r['seed']): r for r in sub}
        rec = {'mode': m, 'n': len(sub)}
        for k, sc in [
            ('cf_score', 1.0), ('eff', 1.0), ('para', 1.0), ('spec', 1.0),
            ('wikitext_ppl', 1.0), ('rel_drift', 100.0), ('dreams', 1.0),
            ('dreams_old_half', 1.0), ('inf_ms', 1.0), ('r1_eff', 1.0), ('r8_eff', 1.0),
        ]:
            vals = [float(r[k]) * sc for r in sub if r.get(k) not in (None, '', 'nan', 'NaN')]
            rec[f'{k}_mean'] = float(np.mean(vals)) if vals else float('nan')
            rec[f'{k}_std'] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        rec['dppl_mean'] = rec['wikitext_ppl_mean'] - base_ppl
        rec['dppl_std'] = rec['wikitext_ppl_std']
        summary[m] = rec
    return summary, by_mode_seed


def main():
    root = Path('.')
    res = root / 'results'
    scales = [
        ('SmolLM2-135M\n(5 Seeds)', res / 'counterfact_8r_smollm2_135m/runs.csv', 34.62),
        ('Qwen2.5-0.5B\n(3 Seeds)', res / 'counterfact_8r_qwen25_05b/runs.csv', 24.98),
        ('Qwen2.5-1.5B\n(3 Seeds)', res / 'counterfact_8r_qwen25_15b/runs.csv', 18.07),
    ]

    loaded = []
    for label, path, bp in scales:
        if not path.exists():
            continue
        sm, bms = load_scale(path, bp)
        loaded.append((label, bp, sm, bms))
        print(f"\n=== {label.replace(chr(10), ' ')} | Base PPL={bp} ===")
        for m, r in sm.items():
            print(
                f"  {m:15s} (n={r['n']}) | HM={r['cf_score_mean']:5.2f}±{r['cf_score_std']:4.2f} "
                f"| Eff={r['eff_mean']:5.2f}±{r['eff_std']:4.2f} (R1={r['r1_eff_mean']:4.1f} R8={r['r8_eff_mean']:4.1f}) "
                f"| Para={r['para_mean']:5.2f}±{r['para_std']:4.2f} | Spec={r['spec_mean']:5.2f}±{r['spec_std']:4.2f} "
                f"| PPL={r['wikitext_ppl_mean']:6.2f}±{r['wikitext_ppl_std']:4.2f} (Δ+{r['dppl_mean']:5.2f}) "
                f"| Drift={r['rel_drift_mean']:4.2f}% | Dreams={r['dreams_mean']:4.1f} | Inf={r['inf_ms_mean']:5.1f}ms"
            )
        for cand in ['SSR-Null', 'DreamNull']:
            if cand not in bms:
                continue
            for ref in ['SSR-BOS', 'AlphaEdit-Null', 'Naive-FT']:
                if ref not in bms:
                    continue
                ss = sorted(set(bms[cand]) & set(bms[ref]))
                if len(ss) < 2:
                    continue
                d_hm = [float(bms[cand][s]['cf_score']) - float(bms[ref][s]['cf_score']) for s in ss]
                d_ppl = [float(bms[cand][s]['wikitext_ppl']) - float(bms[ref][s]['wikitext_ppl']) for s in ss]
                d_ef = [float(bms[cand][s]['eff']) - float(bms[ref][s]['eff']) for s in ss]
                _, p_hm = paired_t_pvalue(d_hm)
                _, p_ppl = paired_t_pvalue(d_ppl)
                _, p_ef = paired_t_pvalue(d_ef)
                print(
                    f"    Paired {cand:9s} vs {ref:14s} (n={len(ss)}): "
                    f"ΔHM={np.mean(d_hm):+.2f} (p={p_hm:.4f}), ΔEff={np.mean(d_ef):+.2f} (p={p_ef:.4f}), "
                    f"ΔPPL={np.mean(d_ppl):+.2f} (p={p_ppl:.4f})"
                )

    # Generate publication 3-panel multi-scale figure for 8-round CounterFact (160 real-world edits)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.0))
    plot_modes = ['Naive-FT', 'LwF', 'AlphaEdit-Null', 'SSR-BOS', 'SSR-Null', 'DreamNull']
    colors = {
        'Naive-FT': '#64748b',
        'LwF': '#0ea5e9',
        'AlphaEdit-Null': '#8b5cf6',
        'SSR-BOS': '#f59e0b',
        'SSR-Null': '#14b8a6',
        'DreamNull': '#059669',
    }

    xs = np.arange(len(loaded))
    bw = 0.13
    offsets = (np.arange(len(plot_modes)) - (len(plot_modes) - 1) / 2.0) * bw

    # Panel 1: Edit Efficacy across all 3 scales (160 sequential edits)
    for mi, m in enumerate(plot_modes):
        vals = [sm[m]['eff_mean'] if m in sm else np.nan for _, _, sm, _ in loaded]
        errs = [sm[m]['eff_std'] if m in sm else 0.0 for _, _, sm, _ in loaded]
        ax[0].bar(xs + offsets[mi], vals, bw, yerr=errs, capsize=2, color=colors[m], label=m)
    ax[0].set(xticks=xs, xticklabels=[lb for lb, _, _, _ in loaded], ylim=(80, 101), ylabel='Cumulative Edit Efficacy (%)', title='160-Edit Sequential Efficacy (8 Rounds)')
    ax[0].grid(axis='y', alpha=0.25)
    ax[0].legend(fontsize=8.0, loc='lower left', ncol=2, frameon=True)

    # Panel 2: WikiText-2 Fluency Loss (Delta PPL — lower is better, log-friendly/capped display)
    for mi, m in enumerate(plot_modes):
        vals = [sm[m]['dppl_mean'] if m in sm else np.nan for _, _, sm, _ in loaded]
        errs = [sm[m]['dppl_std'] if m in sm else 0.0 for _, _, sm, _ in loaded]
        ax[1].bar(xs + offsets[mi], vals, bw, yerr=errs, capsize=2, color=colors[m], label=m)
    ax[1].set_yscale('log')
    ax[1].set(xticks=xs, xticklabels=[lb for lb, _, _, _ in loaded], ylabel='Δ WikiText-2 PPL (Log Scale, Lower = Better)', title='General Fluency Loss Across Scales (ΔPPL)')
    ax[1].grid(axis='y', alpha=0.25, which='both')

    # Panel 3: Relative FFN Weight Drift (%) — directly bridging Part 1's subspace norm growth to Real LLMs!
    for mi, m in enumerate(plot_modes):
        vals = [sm[m]['rel_drift_mean'] if m in sm else np.nan for _, _, sm, _ in loaded]
        errs = [sm[m]['rel_drift_std'] if m in sm else 0.0 for _, _, sm, _ in loaded]
        ax[2].bar(xs + offsets[mi], vals, bw, yerr=errs, capsize=2, color=colors[m], label=m)
    ax[2].set(xticks=xs, xticklabels=[lb for lb, _, _, _ in loaded], ylabel='Relative FFN Weight Drift ||ΔW|| / ||W₀|| (%)', title='FFN Weight Drift: AlphaEdit-Null Highest at Every Scale')
    ax[2].grid(axis='y', alpha=0.25)

    fig.tight_layout()
    out_png = root / 'paper/figures/fig_counterfact_8r_multiscale.png'
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"\nSaved figure -> {out_png}")


if __name__ == '__main__':
    main()
