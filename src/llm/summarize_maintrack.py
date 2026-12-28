"""Main-Track Comprehensive Statistical Summary & Camera-Ready Figure Generator.
Computes exact mean +/- std and two-sided paired t-tests (scipy.stats.ttest_rel) across:
  1. 5-Scale, 3-Family CounterFact (160 edits, 8 rounds): SmolLM2-135M (5 seeds), Qwen2.5-0.5B (3 seeds),
     Qwen2.5-1.5B (3 seeds), Qwen2.5-3B (3 seeds), Meta-Llama-3-8B (3 seeds).
  2. 3-Scale Official ZsRE (160 edits, 8 rounds): SmolLM2-135M (3 seeds), Qwen2.5-0.5B (3 seeds),
     Qwen2.5-1.5B (3 seeds).
  3. 500-Edit Long-Horizon Stress Test (25 sequential rounds x 20 edits) on Qwen2.5-1.5B.
  4. Mid-Layer vs Upper-Layer Subject-Free Continual Fine-Tuning Ablation.
Generates 3 high-DPI (300 DPI) publication figures into paper/figures/.
"""
import csv
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'results'
FIG_DIR = ROOT / 'paper' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)


def read_csv_rows(path: Path):
    if not path.exists():
        return []
    with path.open('r', newline='') as f:
        return list(csv.DictReader(f))


def get_val(row, key, fallback_key=None):
    v = row.get(key)
    if v is None or v == '':
        v = row.get(fallback_key) if fallback_key else None
    return float(v) if v is not None and v != '' else float('nan')


def load_merged_phase(paths, target_phase=8, rename_map=None):
    """Load rows at target_phase across one or more CSV files into {mode: {seed: row}}."""
    data = defaultdict(dict)
    rename_map = rename_map or {}
    for p in paths:
        for r in read_csv_rows(p):
            ph = int(float(r['phase']))
            if ph != target_phase:
                continue
            mode = rename_map.get(r['mode'], r['mode'])
            seed = int(float(r['seed']))
            data[mode][seed] = r
    return data


def mean_std(vals):
    arr = np.array([v for v in vals if not math.isnan(v)], dtype=float)
    if len(arr) == 0:
        return float('nan'), float('nan')
    if len(arr) == 1:
        return float(arr[0]), 0.0
    return float(np.mean(arr)), float(np.std(arr, ddof=1))


def paired_ttest(d_a, d_b, metric, fallback=None):
    seeds = sorted(set(d_a.keys()) & set(d_b.keys()))
    if len(seeds) < 2:
        return float('nan'), float('nan'), 0, 0
    va = [get_val(d_a[s], metric, fallback) for s in seeds]
    vb = [get_val(d_b[s], metric, fallback) for s in seeds]
    diff = [a - b for a, b in zip(va, vb)]
    wins = sum(1 for x in diff if x > 0)
    _, pval = stats.ttest_rel(va, vb)
    return float(np.mean(diff)), float(pval), wins, len(seeds)


def print_scale_table(title, data, modes, base_ppl):
    print(f"\n{'=' * 96}\n{title} (base PPL = {base_ppl:.2f})\n{'=' * 96}")
    hdr = f"{'Mode':18s} | {'N':2s} | {'HM Score':14s} | {'Eff (%)':13s} | {'Para (%)':13s} | {'Spec/Loc':13s} | {'PPL':13s} | {'Drift%':7s}"
    print(hdr)
    print('-' * len(hdr))
    for m in modes:
        if m not in data or not data[m]:
            continue
        rows = list(data[m].values())
        n = len(rows)
        hm_m, hm_s = mean_std([get_val(r, 'hm_score', 'cf_score') for r in rows])
        ef_m, ef_s = mean_std([get_val(r, 'eff') for r in rows])
        pa_m, pa_s = mean_std([get_val(r, 'para') for r in rows])
        sp_m, sp_s = mean_std([get_val(r, 'spec') for r in rows])
        pp_m, pp_s = mean_std([get_val(r, 'wikitext_ppl') for r in rows])
        dr_m, _ = mean_std([get_val(r, 'rel_drift') * 100.0 for r in rows])
        print(
            f"{m:18s} | {n:2d} | {hm_m:6.2f} +/- {hm_s:4.2f} | "
            f"{ef_m:5.2f} +/- {ef_s:4.2f} | {pa_m:5.2f} +/- {pa_s:4.2f} | "
            f"{sp_m:5.2f} +/- {sp_s:4.2f} | {pp_m:6.2f} +/- {pp_s:4.2f} | {dr_m:6.2f}%"
        )


def print_paired_checks(label, data):
    pairs = [
        ('DreamNull-CF', 'NoCov-CF', 'hm_score'),
        ('DreamNull-CF', 'NoCov-CF', 'wikitext_ppl'),
        ('DreamNull-CF-Kp', 'AlphaEdit', 'hm_score'),
        ('DreamNull-CF', 'AlphaEdit', 'hm_score'),
        ('DreamNull-CF-Kp', 'MEMIT', 'hm_score'),
        ('DreamNull-CF', 'MEMIT', 'hm_score'),
        ('DreamNull-MidFT', 'Naive-FT', 'hm_score'),
        ('DreamNull-MidFT', 'Naive-FT', 'wikitext_ppl'),
        ('DreamNull-FT', 'AlphaEdit', 'hm_score'),
        ('DreamNull-FT', 'MEMIT', 'hm_score'),
    ]
    print(f"  [Paired t-tests: {label}]")
    for a, b, met in pairs:
        if a in data and b in data:
            md, pv, w, n = paired_ttest(data[a], data[b], met, 'cf_score' if met == 'hm_score' else None)
            if n >= 2:
                tag = 'lower=better' if met == 'wikitext_ppl' else 'higher=better'
                wins_good = (n - w) if met == 'wikitext_ppl' else w
                print(f"    {a:16s} vs {b:12s} ({met:12s}): diff={md:+7.2f}, p={pv:.4f}, wins={wins_good}/{n} ({tag})")


def set_pub_style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.titlesize': 11,
        'axes.titleweight': 'bold',
        'axes.labelsize': 10,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'legend.frameon': True,
        'legend.framealpha': 0.92,
        'legend.edgecolor': '#CCCCCC',
        'grid.alpha': 0.25,
        'grid.linestyle': '--',
    })


COLORS = {
    'DreamNull-CF-Kp': '#0072B2',   # Strong blue (Ours Zero-C0)
    'DreamNull-CF': '#009E73',      # Teal/Green (Ours Zero-C0 Zero-Kp)
    'AlphaEdit': '#E69F00',         # Amber (Oracle ICLR 2025)
    'MEMIT': '#CC79A7',             # Muted magenta (Oracle ICLR 2023)
    'NoCov-CF': '#D55E00',          # Vermilion red (Ablation collapse)
    'DreamNull-FT': '#56B4E9',      # Sky blue (Subject-Free FT)
    'DreamNull-MidFT': '#0072B2',
    'Naive-FT': '#7F7F7F',          # Neutral grey
    'SSR-BOS': '#9467BD',           # Purple
}


def make_fig_500edit():
    rows = read_csv_rows(RES / 'counterfact_500_qwen25_15b' / 'runs.csv')
    by_mode = defaultdict(list)
    for r in rows:
        by_mode[r['mode']].append((int(r['n_edits']), float(r['hm_score']), float(r['wikitext_ppl']), float(r['eff']), float(r['rel_drift']) * 100.0))
    for m in by_mode:
        by_mode[m].sort(key=lambda x: x[0])

    set_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=300)

    plot_spec = [
        ('DreamNull-CF-Kp', 'DreamNull-CF-Kp (Ours, Zero $C_0$)', '-o', 2.6, 6.5, 5),
        ('AlphaEdit', 'AlphaEdit (Oracle $C_0 + K_p$)', '--s', 2.0, 5.5, 4),
        ('DreamNull-CF', 'DreamNull-CF (Ours, Zero $C_0$, Zero $K_p$)', '-^', 2.5, 6.5, 4),
        ('MEMIT', 'MEMIT (Oracle $C_0$)', ':d', 2.0, 5.5, 3),
        ('NoCov-CF', 'NoCov-CF (No $C_0$, No $P_{\\mathrm{self}}$, No $K_p$)', '-.x', 2.1, 6.0, 3),
        ('DreamNull', 'DreamNull-FT (Subject-Free FT)', '--v', 1.9, 5.5, 2),
    ]

    for mode, label, fmt, lw, ms, zo in plot_spec:
        if mode not in by_mode or len(by_mode[mode]) < 3:
            continue
        pts = by_mode[mode]
        xs = [p[0] for p in pts]
        hms = [p[1] for p in pts]
        ppls = [p[2] for p in pts]
        col = COLORS.get(mode, COLORS['DreamNull-FT'])
        axes[0].plot(xs, hms, fmt, label=label, color=col, linewidth=lw, markersize=ms, zorder=zo)
        axes[1].plot(xs, ppls, fmt, label=label, color=col, linewidth=lw, markersize=ms, zorder=zo)

    # Panel (a): HM Score
    axes[0].set_title('(a) CounterFact Harmonic Mean (HM) vs. Sequential Edits')
    axes[0].set_xlabel('Cumulative Sequential Edits (20 edits / round)')
    axes[0].set_ylabel('Harmonic Mean (HM) ↑')
    axes[0].set_xticks([80, 160, 240, 320, 400, 500])
    axes[0].set_ylim(45, 93)
    axes[0].grid(True)
    bbox_w = dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.88)
    axes[0].annotate('86.95 (#1, Zero $C_0$)', xy=(500, 86.95), xytext=(315, 90.3),
                     fontsize=8.5, fontweight='bold', color=COLORS['DreamNull-CF-Kp'], bbox=bbox_w,
                     arrowprops=dict(arrowstyle='->', color=COLORS['DreamNull-CF-Kp'], lw=1.2))
    axes[0].annotate('77.00 (= MEMIT 77.04)', xy=(500, 77.00), xytext=(285, 71.0),
                     fontsize=8.3, fontweight='bold', color=COLORS['DreamNull-CF'], bbox=bbox_w,
                     arrowprops=dict(arrowstyle='->', color=COLORS['DreamNull-CF'], lw=1.1))
    axes[0].annotate('64.42 (collapse)', xy=(500, 64.42), xytext=(360, 54.5),
                     fontsize=8.3, fontweight='bold', color=COLORS['NoCov-CF'], bbox=bbox_w,
                     arrowprops=dict(arrowstyle='->', color=COLORS['NoCov-CF'], lw=1.1))

    # Panel (b): WikiText-2 Perplexity
    axes[1].axhline(18.05, color='#333333', linestyle=':', linewidth=1.2, label='Base Model PPL (18.05)')
    axes[1].set_title('(b) WikiText-2 Perplexity (Fluency) vs. Sequential Edits')
    axes[1].set_xlabel('Cumulative Sequential Edits (20 edits / round)')
    axes[1].set_ylabel('WikiText-2 Perplexity (PPL) ↓')
    axes[1].set_xticks([80, 160, 240, 320, 400, 500])
    axes[1].set_ylim(12, 108)
    axes[1].grid(True)
    axes[1].annotate('100.07 (5.5× explosion)', xy=(500, 100.07), xytext=(270, 93),
                     fontsize=8.5, fontweight='bold', color=COLORS['NoCov-CF'], bbox=bbox_w,
                     arrowprops=dict(arrowstyle='->', color=COLORS['NoCov-CF'], lw=1.2))
    axes[1].annotate('29.20 (3.4× lower)', xy=(500, 29.20), xytext=(255, 52),
                     fontsize=8.3, fontweight='bold', color=COLORS['DreamNull-CF'], bbox=bbox_w,
                     arrowprops=dict(arrowstyle='->', color=COLORS['DreamNull-CF'], lw=1.1))
    axes[1].annotate('19.24 (near base)', xy=(500, 19.24), xytext=(305, 13.0),
                     fontsize=8.3, fontweight='bold', color=COLORS['DreamNull-CF-Kp'], bbox=bbox_w,
                     arrowprops=dict(arrowstyle='->', color=COLORS['DreamNull-CF-Kp'], lw=1.1))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=8.5)
    fig.suptitle('500-Edit Long-Horizon Continual Editing Stress Test (Qwen2.5-1.5B, 25 Sequential Rounds)', fontsize=12, fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0, 0.11, 1, 0.95])
    out_p = FIG_DIR / 'fig_maintrack_500edit.png'
    plt.savefig(out_p, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[FIG] Saved {out_p}")


def make_fig_5scales_cf(scales_data):
    set_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=300)

    n8b = len(scales_data[4].get('DreamNull-CF-Kp', {}))
    scale_names = [
        'SmolLM2-135M\n(5 seeds)',
        'Qwen2.5-0.5B\n(3 seeds)',
        'Qwen2.5-1.5B\n(3 seeds)',
        'Qwen2.5-3B\n(3 seeds)',
        f'Llama-3-8B\n({n8b} seeds)',
    ]
    base_ppls = [34.62, 24.98, 18.05, 15.44, 16.10]
    bar_modes = [
        ('NoCov-CF', 'NoCov-CF (No $C_0$, No $P_{\\mathrm{self}}$)'),
        ('MEMIT', 'MEMIT (Oracle $C_0$)'),
        ('AlphaEdit', 'AlphaEdit (Oracle $C_0 + K_p$)'),
        ('DreamNull-CF', 'DreamNull-CF (Ours, Zero $C_0$, Zero $K_p$)'),
        ('DreamNull-CF-Kp', 'DreamNull-CF-Kp (Ours, Zero $C_0$)'),
    ]

    x = np.arange(len(scale_names))
    w = 0.155
    offsets = np.linspace(-2 * w, 2 * w, len(bar_modes))

    for idx, (m, lbl) in enumerate(bar_modes):
        hm_means, hm_stds, pr_means, pr_stds = [], [], [], []
        for s_idx, d in enumerate(scales_data):
            rows = list(d.get(m, {}).values())
            hm_m, hm_s = mean_std([get_val(r, 'hm_score', 'cf_score') for r in rows])
            pr_m, pr_s = mean_std([get_val(r, 'wikitext_ppl') / base_ppls[s_idx] for r in rows])
            hm_means.append(hm_m); hm_stds.append(hm_s)
            pr_means.append(pr_m); pr_stds.append(pr_s)

        col = COLORS[m]
        b1 = axes[0].bar(x + offsets[idx], hm_means, w, yerr=hm_stds, capsize=2.2, label=lbl, color=col, edgecolor='black', linewidth=0.5, alpha=0.92)
        axes[1].bar(x + offsets[idx], pr_means, w, yerr=pr_stds, capsize=2.2, label=lbl, color=col, edgecolor='black', linewidth=0.5, alpha=0.92)
        for rect, val, err in zip(b1, hm_means, hm_stds):
            if not math.isnan(val) and m in ('DreamNull-CF-Kp', 'DreamNull-CF', 'NoCov-CF'):
                top_y = val + (0.0 if math.isnan(err) else err) + 0.9
                axes[0].text(rect.get_x() + rect.get_width() / 2.0, top_y, f'{val:.1f}',
                             ha='center', va='bottom', fontsize=6.6, fontweight='bold' if 'DreamNull' in m else 'normal', rotation=90)

    axes[0].set_title('(a) CounterFact Harmonic Mean (160 Edits, 8 Rounds)')
    axes[0].set_xticks(x); axes[0].set_xticklabels(scale_names, fontsize=9)
    axes[0].set_ylabel('Harmonic Mean (HM) ↑')
    axes[0].set_ylim(58, 104)
    axes[0].grid(True, axis='y')

    axes[1].axhline(1.0, color='#333333', linestyle=':', linewidth=1.2)
    axes[1].set_title('(b) Relative WikiText-2 Perplexity Ratio (PPL / Base PPL)')
    axes[1].set_xticks(x); axes[1].set_xticklabels(scale_names, fontsize=9)
    axes[1].set_ylabel('PPL / Base PPL ↓ (1.0 = zero drift)')
    axes[1].set_ylim(0.85, 3.75)
    axes[1].grid(True, axis='y')
    # Annotate the 3 severe NoCov-CF collapse bars clearly
    for s_idx_a, (x_pos, d_s) in enumerate(zip(x + offsets[0], scales_data)):
        r_nc = list(d_s.get('NoCov-CF', {}).values())
        pm, ps = mean_std([get_val(r, 'wikitext_ppl') / base_ppls[s_idx_a] for r in r_nc])
        if pm >= 1.5:
            axes[1].text(x_pos, pm + ps + 0.08, f'{pm:.2f}×', ha='center', va='bottom',
                         fontsize=7.6, fontweight='bold', color=COLORS['NoCov-CF'])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=8.5)
    fig.suptitle('5-Scale, 3-Family Multi-Seed CounterFact Benchmark (135M → 8.03B Params): Ephemeral Nullspace Eliminates External $C_0$', fontsize=11.3, fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0, 0.11, 1, 0.94])
    out_p = FIG_DIR / 'fig_maintrack_5scales_cf.png'
    plt.savefig(out_p, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[FIG] Saved {out_p}")


def make_fig_zsre_and_midlayer(zsre_scales, mid_ablation):
    set_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=300, gridspec_kw={'width_ratios': [1.45, 1.0]})

    # Panel (a): Official ZsRE across 3 scales (135M, 0.5B, 1.5B)
    z_names = ['SmolLM2-135M\n(3 seeds)', 'Qwen2.5-0.5B\n(3 seeds)', 'Qwen2.5-1.5B\n(3 seeds)']
    z_modes = [
        ('NoCov-CF', 'NoCov-CF (No $C_0$, No $P_{\\mathrm{self}}$)'),
        ('MEMIT', 'MEMIT (Oracle $C_0$)'),
        ('AlphaEdit', 'AlphaEdit (Oracle $C_0+K_p$)'),
        ('DreamNull-CF', 'DreamNull-CF (Ours, Zero $C_0, K_p$)'),
        ('DreamNull-CF-Kp', 'DreamNull-CF-Kp (Ours, Zero $C_0$)'),
        ('DreamNull-FT', 'DreamNull-FT (Ours, Subject-Free)'),
    ]
    x = np.arange(len(z_names))
    w = 0.13
    offsets = np.linspace(-2.5 * w, 2.5 * w, len(z_modes))

    for idx, (m, lbl) in enumerate(z_modes):
        means, stds = [], []
        for d in zsre_scales:
            rows = list(d.get(m, {}).values())
            hm_m, hm_s = mean_std([get_val(r, 'hm_score', 'cf_score') for r in rows])
            means.append(hm_m); stds.append(hm_s)
        bars = axes[0].bar(x + offsets[idx], means, w, yerr=stds, capsize=2.0, label=lbl, color=COLORS[m], edgecolor='black', linewidth=0.5, alpha=0.92)
        for rect, val, err in zip(bars, means, stds):
            if not math.isnan(val) and m in ('DreamNull-CF-Kp', 'DreamNull-FT', 'NoCov-CF'):
                top_y = val + (0.0 if math.isnan(err) else err) + 1.0
                axes[0].text(rect.get_x() + rect.get_width() / 2.0, top_y, f'{val:.1f}',
                             ha='center', va='bottom', fontsize=6.8, fontweight='bold' if 'DreamNull' in m else 'normal', rotation=90)

    axes[0].set_title('(a) Official ZsRE (160 Edits, Multi-Token QA + NQ Locality)')
    axes[0].set_xticks(x); axes[0].set_xticklabels(z_names)
    axes[0].set_ylabel('Harmonic Mean (HM) ↑')
    axes[0].set_ylim(20, 106)
    axes[0].grid(True, axis='y')

    # Panel (b): Mid-Layer vs Upper-Layer Subject-Free Continual FT on Qwen2.5-1.5B (160 edits, 3 seeds!)
    metrics = ['Eff (%)', 'Para (%)', 'Spec (%)', 'HM Score']
    up_vals = mid_ablation['upper_means']
    up_stds = mid_ablation['upper_stds']
    md_vals = mid_ablation['mid_means']
    md_stds = mid_ablation['mid_stds']
    xm = np.arange(len(metrics))
    wm = 0.34
    b_up = axes[1].bar(xm - wm / 2, up_vals, wm, yerr=up_stds, capsize=3, label=f"Upper-Layer FT (L20–27, PPL={mid_ablation['upper_ppl']:.2f})", color='#CC79A7', edgecolor='black', linewidth=0.5)
    b_md = axes[1].bar(xm + wm / 2, md_vals, wm, yerr=md_stds, capsize=3, label=f"Mid-Layer DreamNull-FT (L4–11, PPL={mid_ablation['mid_ppl']:.2f})", color='#0072B2', edgecolor='black', linewidth=0.5)
    for rect, val, err in zip(b_up, up_vals, up_stds):
        top_y = val + (0.0 if math.isnan(err) else err) + 1.5
        axes[1].text(rect.get_x() + rect.get_width() / 2, top_y, f'{val:.1f}', ha='center', va='bottom', fontsize=8)
    for rect, val, err in zip(b_md, md_vals, md_stds):
        top_y = val + (0.0 if math.isnan(err) else err) + 1.5
        axes[1].text(rect.get_x() + rect.get_width() / 2, top_y, f'{val:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold', color='#005282')

    axes[1].set_title('(b) Subject-Free FT Layer Localization (Qwen2.5-1.5B, 160 Edits)')
    axes[1].set_xticks(xm); axes[1].set_xticklabels(metrics)
    axes[1].set_ylabel('Score (%) ↑')
    axes[1].set_ylim(0, 118)
    axes[1].grid(True, axis='y')
    axes[1].legend(loc='upper right', fontsize=8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(0.36, -0.02), fontsize=8.0)
    fig.suptitle('Cross-Dataset Generalization (Official ZsRE, 3 Scales) & Subject-Free Mid-Layer Localization', fontsize=11.5, fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0, 0.11, 1, 0.94])
    out_p = FIG_DIR / 'fig_maintrack_zsre_and_midlayer.png'
    plt.savefig(out_p, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[FIG] Saved {out_p}")


def make_fig_1000edit():
    p1000 = RES / 'counterfact_1000_qwen25_15b_3seed' / 'runs.csv'
    if not p1000.exists():
        p1000 = RES / 'counterfact_1000_qwen25_15b' / 'runs.csv'
    if not p1000.exists():
        return
    rows = read_csv_rows(p1000)
    by_mode_n = defaultdict(lambda: defaultdict(list))
    end_gen = defaultdict(list)
    base_mmlu = base_arc = None
    for r in rows:
        n_ed = int(r['n_edits'])
        by_mode_n[r['mode']][n_ed].append((float(r['hm_score']), float(r['wikitext_ppl'])))
        if n_ed == 1000 and r.get('mmlu_acc') and r['mmlu_acc'] not in ('nan', ''):
            end_gen[r['mode']].append((float(r['mmlu_acc']), float(r['arc_acc'])))
            if base_mmlu is None and r.get('base_mmlu'):
                base_mmlu, base_arc = float(r['base_mmlu']), float(r['base_arc'])

    set_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.25), dpi=300, gridspec_kw={'width_ratios': [1.05, 1.05, 0.95]})

    spec = [
        ('DreamNull-CF-Kp', 'DreamNull-CF-Kp (Zero $C_0$, Auto-$\\lambda$)', '-o', '#0072B2', 2.4, 5.8, 5),
        ('DreamNull-WNull', 'DreamNull-W (Zero $C_0$, Zero $K_p$)', '-^', '#009E73', 2.5, 6.0, 6),
        ('AlphaEdit', 'AlphaEdit (Oracle $C_0 + K_p$, Auto-$\\lambda$)', '--s', '#E69F00', 1.9, 5.2, 4),
        ('DreamNull-CF-Wide', 'DreamNull-CF-Wide (Zero $C_0, K_p, W_0$)', '-.v', '#56B4E9', 1.9, 5.4, 3),
        ('MEMIT', 'MEMIT (Oracle $C_0$, Zero $K_p$)', ':d', '#D55E00', 2.1, 5.4, 3),
    ]
    for mode, label, fmt, col, lw, ms, zo in spec:
        if mode not in by_mode_n:
            continue
        xs = sorted(by_mode_n[mode].keys())
        hm_m = np.array([np.mean([v[0] for v in by_mode_n[mode][x]]) for x in xs])
        hm_s = np.array([np.std([v[0] for v in by_mode_n[mode][x]], ddof=1) if len(by_mode_n[mode][x]) > 1 else 0.0 for x in xs])
        pp_m = np.array([np.mean([v[1] for v in by_mode_n[mode][x]]) for x in xs])
        axes[0].plot(xs, hm_m, fmt, label=label, color=col, linewidth=lw, markersize=ms, zorder=zo)
        axes[0].fill_between(xs, hm_m - hm_s, hm_m + hm_s, color=col, alpha=0.14, zorder=zo - 1)
        axes[1].plot(xs, pp_m, fmt, label=label, color=col, linewidth=lw, markersize=ms, zorder=zo)

    bbox_w = dict(boxstyle='round,pad=0.16', fc='white', ec='none', alpha=0.88)
    axes[0].set_title('(a) CounterFact HM (3 Seeds)')
    axes[0].set_xlabel('Cumulative Edits (50 rounds)')
    axes[0].set_ylabel('Harmonic Mean (HM) ↑')
    axes[0].set_xticks([160, 320, 500, 700, 1000])
    axes[0].set_ylim(44, 92)
    axes[0].grid(True)
    axes[0].annotate('83.87 (#1, Zero $C_0$)', xy=(1000, 83.87), xytext=(590, 88.8),
                     fontsize=7.8, fontweight='bold', color='#0072B2', bbox=bbox_w,
                     arrowprops=dict(arrowstyle='->', color='#0072B2', lw=1.0))
    axes[0].annotate('83.51 (Zero $C_0, K_p$)', xy=(1000, 83.51), xytext=(540, 74.2),
                     fontsize=7.8, fontweight='bold', color='#009E73', bbox=bbox_w,
                     arrowprops=dict(arrowstyle='->', color='#009E73', lw=1.0))
    axes[0].annotate('MEMIT: 50.53', xy=(1000, 50.53), xytext=(650, 45.8),
                     fontsize=7.8, fontweight='bold', color='#D55E00', bbox=bbox_w,
                     arrowprops=dict(arrowstyle='->', color='#D55E00', lw=1.0))

    axes[1].axhline(18.05, color='#333333', linestyle=':', linewidth=1.1)
    axes[1].set_yscale('log')
    axes[1].set_title('(b) WikiText-2 PPL (Log Scale)')
    axes[1].set_xlabel('Cumulative Edits (50 rounds)')
    axes[1].set_ylabel('WikiText-2 PPL (log) ↓')
    axes[1].set_xticks([160, 320, 500, 700, 1000])
    axes[1].set_ylim(12, 140000)
    axes[1].grid(True)
    axes[1].annotate('51,379 (MEMIT)', xy=(1000, 51379), xytext=(480, 45000),
                     fontsize=7.8, fontweight='bold', color='#D55E00', bbox=bbox_w,
                     arrowprops=dict(arrowstyle='->', color='#D55E00', lw=1.0))
    axes[1].annotate('5,103 (CF-Wide)', xy=(1000, 5103), xytext=(510, 3600),
                     fontsize=7.8, fontweight='bold', color='#0072B2', bbox=bbox_w,
                     arrowprops=dict(arrowstyle='->', color='#56B4E9', lw=1.0))
    axes[1].annotate('21.89 (DreamNull-W)', xy=(1000, 21.89), xytext=(410, 140),
                     fontsize=7.8, fontweight='bold', color='#009E73', bbox=bbox_w,
                     arrowprops=dict(arrowstyle='->', color='#009E73', lw=1.0))

    # Panel (c): Downstream General Capabilities (MMLU & ARC-Challenge) at 1,000 Edits
    bar_modes = [
        ('MEMIT', 'MEMIT', '#D55E00'),
        ('DreamNull-CF-Wide', 'CF-Wide', '#56B4E9'),
        ('AlphaEdit', 'AlphaEdit', '#E69F00'),
        ('DreamNull-WNull', 'DreamNull-W', '#009E73'),
        ('DreamNull-CF-Kp', 'CF-Kp', '#0072B2'),
    ]
    x_pos = np.arange(len(bar_modes))
    w = 0.36
    mmlu_m, mmlu_s, arc_m, arc_s = [], [], [], []
    for m, _, _ in bar_modes:
        vals = end_gen.get(m, [(0.0, 0.0)])
        mmlu_m.append(np.mean([v[0] for v in vals]))
        mmlu_s.append(np.std([v[0] for v in vals], ddof=1) if len(vals) > 1 else 0.0)
        arc_m.append(np.mean([v[1] for v in vals]))
        arc_s.append(np.std([v[1] for v in vals], ddof=1) if len(vals) > 1 else 0.0)

    b1 = axes[2].bar(x_pos - w / 2, mmlu_m, width=w, yerr=mmlu_s, capsize=2.5, color='#0072B2', alpha=0.88, label='MMLU (200)')
    b2 = axes[2].bar(x_pos + w / 2, arc_m, width=w, yerr=arc_s, capsize=2.5, color='#009E73', alpha=0.88, label='ARC-C (200)')
    if base_mmlu is not None:
        axes[2].axhline(base_mmlu, color='#0072B2', linestyle='--', linewidth=1.0, alpha=0.75)
        axes[2].axhline(base_arc, color='#009E73', linestyle=':', linewidth=1.1, alpha=0.75)
        axes[2].text(-0.42, base_mmlu + 1.5, f'Base MMLU ({base_mmlu:.1f}%)', fontsize=7.0, color='#0072B2', bbox=bbox_w)
        axes[2].text(-0.42, base_arc - 5.5, f'Base ARC ({base_arc:.1f}%)', fontsize=7.0, color='#009E73', bbox=bbox_w)
    for rect, val, sd in zip(b1, mmlu_m, mmlu_s):
        axes[2].text(rect.get_x() + rect.get_width() / 2, val + sd + 1.4, f'{val:.1f}', ha='center', va='bottom', fontsize=6.9, fontweight='bold', color='#005288')
    axes[2].set_title('(c) General Capabilities @ 1,000 Edits')
    axes[2].set_ylabel('0-Shot Accuracy (%) ↑')
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels([x[1] for x in bar_modes], fontsize=8.0, rotation=15, ha='right')
    axes[2].set_ylim(0, 74)
    axes[2].grid(True, axis='y')
    axes[2].legend(loc='lower right', fontsize=7.6, frameon=True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(0.45, -0.02), fontsize=8.1)
    fig.suptitle('3-Seed 1,000-Edit Stress Test & General Capability Preservation (Qwen2.5-1.5B, Auto-$\\lambda$=0.65)', fontsize=11.3, fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0, 0.11, 1, 0.94])
    out_p = FIG_DIR / 'fig_maintrack_1000edit.png'
    plt.savefig(out_p, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[FIG] Saved {out_p}")


def main():
    # --- 1. CounterFact 4 Scales (Phase 8 = 160 Edits) ---
    cf_135m = load_merged_phase(
        [RES / 'counterfact_8r_smollm2_135m' / 'runs.csv', RES / 'counterfact_8r_smollm2_135m_mt' / 'runs.csv'],
        target_phase=8,
        rename_map={'AlphaEdit-Null': 'AlphaEdit-Grad', 'DreamNull': 'DreamNull-FT'},
    )
    # Overwrite DreamNull-FT with unified DreamNull from _mt (Distinct-Token Gate!)
    mt_135 = load_merged_phase([RES / 'counterfact_8r_smollm2_135m_mt' / 'runs.csv'], target_phase=8)
    if 'DreamNull' in mt_135:
        cf_135m['DreamNull-FT'] = mt_135['DreamNull']

    cf_05b = load_merged_phase(
        [RES / 'counterfact_8r_qwen25_05b' / 'runs.csv'],
        target_phase=8,
        rename_map={'AlphaEdit-Null': 'AlphaEdit-Grad', 'DreamNull': 'DreamNull-FT'},
    )
    mt_05b = load_merged_phase([RES / 'counterfact_8r_qwen25_05b_mt' / 'runs.csv'], target_phase=8, rename_map={'DreamNull': 'DreamNull-MidFT'})
    for k, v in mt_05b.items():
        cf_05b[k] = v

    cf_15b = load_merged_phase(
        [RES / 'counterfact_8r_qwen25_15b' / 'runs.csv'],
        target_phase=8,
        rename_map={'AlphaEdit-Null': 'AlphaEdit-Grad', 'DreamNull': 'DreamNull-FT'},
    )
    # Merge Seed 42 CF/MidFT + Seeds 101, 202 CF/MidFT
    cf_15b_s42_cf = load_merged_phase([RES / 'counterfact_500_qwen25_15b' / 'runs.csv'], target_phase=8)
    for k in ('MEMIT', 'AlphaEdit', 'NoCov-CF', 'DreamNull-CF', 'DreamNull-CF-Kp'):
        if k in cf_15b_s42_cf:
            cf_15b[k].update(cf_15b_s42_cf[k])
    cf_15b_s42_mid = load_merged_phase([RES / 'cf_midft_qwen25_15b' / 'runs.csv'], target_phase=8, rename_map={'DreamNull': 'DreamNull-MidFT'})
    if 'DreamNull-MidFT' in cf_15b_s42_mid:
        cf_15b['DreamNull-MidFT'].update(cf_15b_s42_mid['DreamNull-MidFT'])
    cf_15b_rest = load_merged_phase([RES / 'counterfact_8r_qwen25_15b_mt' / 'runs.csv'], target_phase=8, rename_map={'DreamNull': 'DreamNull-MidFT'})
    for k, v in cf_15b_rest.items():
        cf_15b[k].update(v)

    cf_3b = load_merged_phase([RES / 'counterfact_8r_qwen25_3b' / 'runs.csv'], target_phase=8)
    cf_3b.pop('DreamNull', None)  # Drop under-tuned lr=2.5e-5 4-layer sanity row
    cf_3b_mid = load_merged_phase([RES / 'counterfact_8r_qwen25_3b' / 'midft_runs.csv'], target_phase=8, rename_map={'DreamNull': 'DreamNull-MidFT'})
    if 'DreamNull-MidFT' in cf_3b_mid:
        cf_3b['DreamNull-MidFT'].update(cf_3b_mid['DreamNull-MidFT'])

    cf_8b = load_merged_phase([RES / 'counterfact_8r_llama3_8b' / 'runs.csv'], target_phase=8)

    cf_modes_order = ['MEMIT', 'AlphaEdit', 'NoCov-CF', 'DreamNull-CF', 'DreamNull-CF-Kp', 'Naive-FT', 'LwF', 'AlphaEdit-Grad', 'SSR-BOS', 'DreamNull-FT', 'DreamNull-MidFT']
    print_scale_table('COUNTERFACT 160 EDITS — SmolLM2-135M (5 SEEDS)', cf_135m, cf_modes_order, 34.62)
    print_paired_checks('CF 135M', cf_135m)
    print_scale_table('COUNTERFACT 160 EDITS — Qwen2.5-0.5B (3 SEEDS)', cf_05b, cf_modes_order, 24.98)
    print_paired_checks('CF 0.5B', cf_05b)
    print_scale_table('COUNTERFACT 160 EDITS — Qwen2.5-1.5B (3 SEEDS)', cf_15b, cf_modes_order, 18.05)
    print_paired_checks('CF 1.5B', cf_15b)
    print_scale_table('COUNTERFACT 160 EDITS — Qwen2.5-3B (3 SEEDS)', cf_3b, cf_modes_order, 15.44)
    print_paired_checks('CF 3B', cf_3b)
    print_scale_table('COUNTERFACT 160 EDITS — Meta-Llama-3-8B (3 SEEDS)', cf_8b, cf_modes_order, 16.10)
    print_paired_checks('CF 8B', cf_8b)

    # --- 2. Official ZsRE 3 Scales (Phase 8 = 160 Edits) ---
    z_135m = load_merged_phase([RES / 'zsre_8r_smollm2_135m' / 'runs.csv'], target_phase=8, rename_map={'DreamNull': 'DreamNull-FT'})
    z_05b = load_merged_phase([RES / 'zsre_8r_qwen25_05b' / 'runs.csv'], target_phase=8, rename_map={'DreamNull': 'DreamNull-FT'})
    z_15b = load_merged_phase([RES / 'zsre_8r_qwen25_15b' / 'runs.csv'], target_phase=8, rename_map={'DreamNull': 'DreamNull-FT'})
    z_modes = ['MEMIT', 'AlphaEdit', 'NoCov-CF', 'DreamNull-CF', 'DreamNull-CF-Kp', 'Naive-FT', 'LwF', 'AlphaEdit-Grad', 'SSR-BOS', 'DreamNull-FT']
    print_scale_table('OFFICIAL ZSRE 160 EDITS — SmolLM2-135M (3 SEEDS)', z_135m, z_modes, 34.62)
    print_paired_checks('ZsRE 135M', z_135m)
    print_scale_table('OFFICIAL ZSRE 160 EDITS — Qwen2.5-0.5B (3 SEEDS)', z_05b, z_modes, 24.98)
    print_paired_checks('ZsRE 0.5B', z_05b)
    print_scale_table('OFFICIAL ZSRE 160 EDITS — Qwen2.5-1.5B (3 SEEDS)', z_15b, z_modes, 18.05)
    print_paired_checks('ZsRE 1.5B', z_15b)

    # --- 3. 500-Edit Stress Test Summary ---
    print(f"\n{'=' * 96}\n500-EDIT LONG-HORIZON STRESS TEST (Qwen2.5-1.5B, 25 Rounds x 20 Edits, Seed 42)\n{'=' * 96}")
    r500 = read_csv_rows(RES / 'counterfact_500_qwen25_15b' / 'runs.csv')
    for m in ['DreamNull-CF-Kp', 'AlphaEdit', 'MEMIT', 'DreamNull-CF', 'NoCov-CF', 'DreamNull']:
        mr = sorted([r for r in r500 if r['mode'] == m], key=lambda x: int(x['n_edits']))
        if not mr:
            continue
        traj = ' | '.join(f"{int(r['n_edits'])}:{float(r['hm_score']):.1f}(PPL {float(r['wikitext_ppl']):.1f})" for r in mr)
        print(f"  {m:16s} -> {traj}")

    # --- 4. Generate All Main-Track Figures ---
    make_fig_500edit()
    make_fig_1000edit()
    make_fig_5scales_cf([cf_135m, cf_05b, cf_15b, cf_3b, cf_8b])

    # Mid-layer vs Upper-layer ablation stats on Qwen2.5-1.5B
    up_rows = list(cf_15b.get('DreamNull-FT', {}).values())
    md_rows = list(cf_15b.get('DreamNull-MidFT', {}).values())
    def pack(rows):
        mets = [('eff', None), ('para', None), ('spec', None), ('hm_score', 'cf_score')]
        ms = [mean_std([get_val(r, k, fb) for r in rows]) for k, fb in mets]
        ppl_m, _ = mean_std([get_val(r, 'wikitext_ppl') for r in rows])
        return [x[0] for x in ms], [x[1] for x in ms], ppl_m
    up_m, up_s, up_ppl = pack(up_rows)
    md_m, md_s, md_ppl = pack(md_rows)
    make_fig_zsre_and_midlayer(
        [z_135m, z_05b, z_15b],
        dict(upper_means=up_m, upper_stds=up_s, upper_ppl=up_ppl, mid_means=md_m, mid_stds=md_s, mid_ppl=md_ppl),
    )


if __name__ == '__main__':
    main()
