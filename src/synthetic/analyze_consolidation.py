"""Aggregate all consolidation experiments, compute summary statistics, and render publication-quality plots."""
import csv, json, math, shutil
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('.')
OUT = ROOT / 'consolidation_summary'
OUT.mkdir(exist_ok=True)


def load_csvs(paths):
    rows = []
    for p in paths:
        if p.exists():
            with p.open() as f:
                for r in csv.DictReader(f):
                    rows.append(r)
    return rows


def agg_table(rows, phase_filter, metrics, mode_order):
    grouped = defaultdict(list)
    for r in rows:
        if int(r['phase']) == phase_filter:
            grouped[r['mode']].append(r)
    out_rows = []
    for m in mode_order:
        if m not in grouped:
            continue
        items = grouped[m]
        rec = {'mode': m, 'n': len(items)}
        for k in metrics:
            vals = [float(x[k]) for x in items if x.get(k) not in (None, '', 'nan', 'NaN')]
            rec[f'{k}_mean'] = float(np.mean(vals)) if vals else float('nan')
            rec[f'{k}_std'] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out_rows.append(rec)
    return out_rows


def save_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def print_summary(title, table, cols):
    print(f'\n=== {title} ===')
    hdr = f"{'Mode':28s} {'n':>2s} " + ' '.join(f"{c:>11s}" for c in cols)
    print(hdr)
    print('-' * len(hdr))
    for r in table:
        vals = ' '.join(f"{r[c+'_mean']:6.2f}±{r[c+'_std']:4.2f}" for c in cols)
        print(f"{r['mode']:28s} {r['n']:2d} {vals}")


LOCKED_ORDER = [
    'RoutedGate-Random',
    'Sub25-BroadProbe-KL2',
    'FullFFN-Fixed1024-KLMSE',
    'FullFFN-Partial4096-KLMSE',
    'FullFFN-Full-KLMSE',
    'FullFFN-Full-KL1',
]
COLORS = {
    'RoutedGate-Random': '#64748b',
    'Sub25-BroadProbe-KL2': '#d97706',
    'FullFFN-Fixed1024-KLMSE': '#7c3aed',
    'FullFFN-Partial4096-KLMSE': '#0284c7',
    'FullFFN-Full-KLMSE': '#059669',
    'FullFFN-Full-KL1': '#0d9488',
}
LABELS = {
    'RoutedGate-Random': 'Baseline (Sub25, 1k probes, KL T=2)',
    'Sub25-BroadProbe-KL2': 'Sub25 + BroadProbe (Full, KL T=2)',
    'FullFFN-Fixed1024-KLMSE': 'FullFFN + KL/MSE (Fixed 1k probes)',
    'FullFFN-Partial4096-KLMSE': 'FullFFN + KL/MSE (Partial 4k probes)',
    'FullFFN-Full-KLMSE': 'FullFFN + KL/MSE (Full probes)',
    'FullFFN-Full-KL1': 'FullFFN + KL(T=1) (Full probes)',
}

# 1. Load datasets
dev_locked = load_csvs([ROOT / f'validation_dev/s{s}/runs.csv' for s in [11, 22, 33]])
held_locked = load_csvs([ROOT / f'validation_heldout/s{s}/runs.csv' for s in [44, 55, 66, 77, 88]])
all_locked = dev_locked + held_locked
stress_rows = load_csvs([ROOT / f'stress_8cohort/s{s}/runs.csv' for s in [44, 55, 66]])

# Also load Round 1 & Round 2 ablations for full transparency
r1_rows = load_csvs([ROOT / f'consolidation_dev/s{s}/runs.csv' for s in [11, 22, 33]])
r2_rows = load_csvs([ROOT / f'consolidation_v2/s{s}/runs.csv' for s in [11, 22, 33]])
r3_rows = load_csvs([ROOT / f'consolidation_v3/s{s}/runs.csv' for s in [11, 22, 33]])

m4 = ['g0_seen', 'g1_seen', 'g2_seen', 'g3_seen', 'joint_seen', 'joint_held', 'min_old_seen', 'order_acc', 'ffn_wnorm', 'probe_old_hits', 'bake_error']
m8 = [f'g{i}_seen' for i in range(8)] + ['joint_seen', 'joint_held', 'min_old_seen', 'order_acc', 'ffn_wnorm', 'bake_error']

t_dev = agg_table(dev_locked, 3, m4, LOCKED_ORDER)
t_held = agg_table(held_locked, 3, m4, LOCKED_ORDER)
t_all = agg_table(all_locked, 3, m4, LOCKED_ORDER)
t_stress = agg_table(stress_rows, 7, m8, [m for m in LOCKED_ORDER if m != 'FullFFN-Fixed1024-KLMSE'])

save_csv(OUT / 'locked_4cohort_dev_seeds11_33.csv', t_dev)
save_csv(OUT / 'locked_4cohort_heldout_seeds44_88.csv', t_held)
save_csv(OUT / 'locked_4cohort_all8seeds.csv', t_all)
save_csv(OUT / 'stress_8cohort_unseen_seeds44_66.csv', t_stress)
save_csv(OUT / 'all_locked_runs.csv', all_locked)
save_csv(OUT / 'all_stress_8cohort_runs.csv', stress_rows)

# Save Round 1-3 exploratory ablation summary
ab_metrics = ['g0_seen', 'g1_seen', 'g2_seen', 'g3_seen', 'joint_seen', 'joint_held', 'min_old_seen', 'order_acc']
r1_modes = list(dict.fromkeys(r['mode'] for r in r1_rows))
r2_modes = list(dict.fromkeys(r['mode'] for r in r2_rows))
r3_modes = list(dict.fromkeys(r['mode'] for r in r3_rows))
save_csv(OUT / 'ablation_round1_dev.csv', agg_table(r1_rows, 3, ab_metrics, r1_modes))
save_csv(OUT / 'ablation_round2_dev.csv', agg_table(r2_rows, 3, ab_metrics, r2_modes))
save_csv(OUT / 'ablation_round3_dev.csv', agg_table(r3_rows, 3, ab_metrics, r3_modes))

print_summary('4-Cohort Dev Seeds (11, 22, 33)', t_dev, ['g0_seen', 'g1_seen', 'g2_seen', 'g3_seen', 'joint_seen', 'joint_held', 'order_acc', 'ffn_wnorm'])
print_summary('4-Cohort UNSEEN Held-Out Seeds (44, 55, 66, 77, 88)', t_held, ['g0_seen', 'g1_seen', 'g2_seen', 'g3_seen', 'joint_seen', 'joint_held', 'order_acc', 'ffn_wnorm'])
print_summary('4-Cohort ALL 8 Seeds Combined', t_all, ['g0_seen', 'g1_seen', 'g2_seen', 'g3_seen', 'joint_seen', 'joint_held', 'order_acc', 'ffn_wnorm'])
print_summary('8-Cohort Stress Test (2,048 Facts, Unseen Seeds 44, 55, 66)', t_stress, ['g0_seen', 'g1_seen', 'g4_seen', 'g7_seen', 'joint_seen', 'joint_held', 'min_old_seen', 'order_acc', 'ffn_wnorm'])

# Check max bake error across ALL locked + stress edits
all_bakes = [float(r['bake_error']) for r in (all_locked + stress_rows) if int(r['phase']) > 0]
print(f"\nTotal locked+stress sequential edits verified: {len(all_bakes)}, max bake_error = {max(all_bakes):.2e}")

# ---- PLOTS ----
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

# Fig 1: 4-Cohort trajectories on UNSEEN Held-Out Seeds (44-88)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8))
phases = [0, 1, 2, 3]
for m in LOCKED_ORDER:
    ys_m, ys_s, yh_m, yh_s = [], [], [], []
    for ph in phases:
        sub = [r for r in held_locked if r['mode'] == m and int(r['phase']) == ph]
        ys = [float(r['joint_seen']) for r in sub]
        yh = [float(r['joint_held']) for r in sub]
        ys_m.append(np.mean(ys)); ys_s.append(np.std(ys, ddof=1))
        yh_m.append(np.mean(yh)); yh_s.append(np.std(yh, ddof=1))
    ys_m, ys_s, yh_m, yh_s = map(np.array, (ys_m, ys_s, yh_m, yh_s))
    lw = 2.5 if 'FullFFN-Full' in m else 1.8
    ls = '--' if 'Fixed1024' in m or 'Partial4096' in m else '-'
    ax[0].plot(phases, ys_m, marker='o', lw=lw, ls=ls, color=COLORS[m], label=LABELS[m])
    ax[0].fill_between(phases, ys_m - ys_s, ys_m + ys_s, color=COLORS[m], alpha=0.10)
    ax[1].plot(phases, yh_m, marker='o', lw=lw, ls=ls, color=COLORS[m], label=LABELS[m])
    ax[1].fill_between(phases, yh_m - yh_s, yh_m + yh_s, color=COLORS[m], alpha=0.10)

for a, t in zip(ax, ['Cumulative Seen-Template Accuracy (5 Unseen Seeds)', 'Cumulative 4-Heldout Template Accuracy (5 Unseen Seeds)']):
    a.set(xticks=phases, xticklabels=['A\n(256)', 'A+B\n(512)', 'A+B+C\n(768)', 'A+B+C+D\n(1,024)'], ylim=(72, 101), ylabel='Accuracy (%)', title=t)
    a.grid(alpha=0.25)
ax[1].legend(fontsize=8.5, loc='lower left', frameon=True, framealpha=0.9)
fig.tight_layout()
fig.savefig(OUT / 'fig1_4cohort_heldout_curves.png', dpi=180)
plt.close(fig)

# Fig 2: Per-cohort retention heatmap after Phase 3 (5 Unseen Seeds)
fig, ax = plt.subplots(figsize=(9.5, 4.8))
mat = np.array([[r['g0_seen_mean'], r['g1_seen_mean'], r['g2_seen_mean'], r['g3_seen_mean'], r['joint_seen_mean'], r['order_acc_mean']] for r in t_held])
im = ax.imshow(mat, vmin=55, vmax=100, cmap='viridis', aspect='auto')
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat[i, j]
        ax.text(j, i, f'{v:.1f}%', ha='center', va='center', fontweight='bold' if j in (1, 4) else 'normal', color='black' if v > 80 else 'white')
ax.set(
    yticks=range(len(t_held)),
    yticklabels=[LABELS[r['mode']] for r in t_held],
    xticks=range(6),
    xticklabels=['Cohort A\n(Pretrain)', 'Cohort B\n(Edit 1)', 'Cohort C\n(Edit 2)', 'Cohort D\n(Edit 3)', 'Cumulative\n(1,024)', 'Order\nTask'],
    title='After 3 Sequential Weight Merges (1,024 Facts) — 5 Unseen Seeds (44–88)',
)
fig.colorbar(im, ax=ax, label='Accuracy (%)')
fig.tight_layout()
fig.savefig(OUT / 'fig2_4cohort_retention_heatmap.png', dpi=180)
plt.close(fig)

# Fig 3: 8-Cohort Stress Test (2,048 Facts, 7 Sequential Merges) + FFN Weight Norm
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8))
ph8 = list(range(8))
stress_modes = [m for m in LOCKED_ORDER if m != 'FullFFN-Fixed1024-KLMSE']
for m in stress_modes:
    acc_m, acc_s, wn_m = [], [], []
    for ph in ph8:
        sub = [r for r in stress_rows if r['mode'] == m and int(r['phase']) == ph]
        a_v = [float(r['joint_seen']) for r in sub]
        w_v = [float(r['ffn_wnorm']) for r in sub]
        acc_m.append(np.mean(a_v)); acc_s.append(np.std(a_v, ddof=1))
        wn_m.append(np.mean(w_v))
    acc_m, acc_s, wn_m = map(np.array, (acc_m, acc_s, wn_m))
    lw = 2.5 if 'FullFFN-Full' in m else 1.8
    ls = '--' if 'Partial4096' in m else '-'
    ax[0].plot(ph8, acc_m, marker='o', lw=lw, ls=ls, color=COLORS[m], label=LABELS[m])
    ax[0].fill_between(ph8, acc_m - acc_s, acc_m + acc_s, color=COLORS[m], alpha=0.10)
    ax[1].plot(ph8, wn_m, marker='s', lw=lw, ls=ls, color=COLORS[m], label=LABELS[m])

ax[0].set(xticks=ph8, xticklabels=[f'{(p+1)*256}' for p in ph8], ylim=(45, 101), xlabel='Cumulative Facts Stored (256/cohort)', ylabel='Cumulative Seen Accuracy (%)', title='8-Cohort Stress Test (7 Merges, 3 Unseen Seeds)')
ax[0].grid(alpha=0.25)
ax[0].legend(fontsize=8.3, loc='lower left', frameon=True, framealpha=0.9)
ax[1].set(xticks=ph8, xticklabels=[f'{(p+1)*256}' for p in ph8], xlabel='Cumulative Facts Stored (256/cohort)', ylabel='Total FFN Weight Norm ||W||_F', title='FFN Weight Norm Explosion vs Stability')
ax[1].grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / 'fig3_stress_8cohort.png', dpi=180)
plt.close(fig)

# Fig 4: Perturbation & Consolidation Mechanism Breakdown (Dev Seeds 11-33)
fig, ax = plt.subplots(figsize=(11.5, 5.2))
ab_picks = [
    ('RoutedGate-Random', r1_rows, 'Baseline\nSub25\n(1k probes)'),
    ('Perturb-Early-1024', r1_rows, 'Early Noise\nSub25\n(1k probes)'),
    ('Consolidate-Noise-1024', r1_rows, 'Late Noise\nSub25\n(1k probes)'),
    ('Sub25-Full-KL2', r2_rows, 'Sub25\nKL T=2\n(Full probes)'),
    ('Fixed1024-FullFFN-MSE', r3_rows, 'FullFFN\nKL+MSE\n(1k probes)'),
    ('Partial4096-FullFFN-MSE', r2_rows, 'FullFFN\nKL+MSE\n(4k probes)'),
    ('FullFFN-Full-LogitMSE', r2_rows, 'FullFFN\nKL+MSE\n(Full probes)'),
    ('FullFFN-KL1-Only', r3_rows, 'FullFFN\nKL T=1\n(Full probes)'),
]
xs = np.arange(len(ab_picks))
w = 0.36
joint_v, b_v, j_err, b_err = [], [], [], []
for mode, src, _ in ab_picks:
    sub = [r for r in src if r['mode'] == mode and int(r['phase']) == 3]
    jv = [float(r['joint_seen']) for r in sub]
    bv = [float(r['g1_seen']) for r in sub]
    joint_v.append(np.mean(jv)); j_err.append(np.std(jv, ddof=1))
    b_v.append(np.mean(bv)); b_err.append(np.std(bv, ddof=1))

bars1 = ax.bar(xs - w/2, joint_v, w, yerr=j_err, capsize=3, color='#0f766e', label='Cumulative All 4 Cohorts (1,024 facts)')
bars2 = ax.bar(xs + w/2, b_v, w, yerr=b_err, capsize=3, color='#f59e0b', label='Cohort B Retention (Edit 1)')
for b, e in zip(bars1, j_err):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + e + 0.8, f'{b.get_height():.1f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#0f766e')
for b, e in zip(bars2, b_err):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + e + 0.8, f'{b.get_height():.1f}', ha='center', va='bottom', fontsize=8.5, color='#b45309')
ax.set(xticks=xs, xticklabels=[lbl for _, _, lbl in ab_picks], ylim=(40, 108), ylabel='Seen-Template Accuracy (%)', title='Mechanistic Ablation on Dev Seeds (11, 22, 33): Cumulative vs Cohort B Retention')
ax.tick_params(axis='x', labelsize=9)
ax.grid(axis='y', alpha=0.25)
ax.legend(loc='upper left', frameon=True)
fig.tight_layout()
fig.savefig(OUT / 'fig4_mechanism_ablation.png', dpi=180)
plt.close(fig)

print('All plots and summary tables written to', OUT.resolve())
