import csv, shutil
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path('results/smollm2_135m')
rows = list(csv.DictReader((root / 'runs.csv').open()))

order = ['LoRA-Merge', 'Naive-FT', 'LwF', 'EWC', 'AlphaEdit-Null', 'SSR', 'TabuCDream']
metrics = ['c0_seen', 'c1_seen', 'c2_seen', 'c3_seen', 'joint_seen', 'joint_held', 'world_qa', 'wikitext_ppl', 'dreams', 'dream_exact', 'inf_ms', 'rel_drift']

summary = []
print(f"{'Method':16s} {'n':>2s} {'Joint%':>12s} {'Held%':>12s} {'WorldQA%':>12s} {'WikiPPL':>12s} {'Dreams':>10s} {'Inf(ms)':>10s}")
print('-' * 92)
for m in order:
    sub = [r for r in rows if r['mode'] == m and int(r['phase']) == 4]
    rec = {'mode': m, 'n': len(sub)}
    for k in metrics:
        vals = [float(r[k]) for r in sub if r.get(k) not in (None, '', 'nan', 'NaN')]
        rec[f'{k}_mean'] = float(np.mean(vals)) if vals else float('nan')
        rec[f'{k}_std'] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    summary.append(rec)
    print(
        f"{m:16s} {rec['n']:2d} "
        f"{rec['joint_seen_mean']:5.2f}±{rec['joint_seen_std']:4.2f}  "
        f"{rec['joint_held_mean']:5.2f}±{rec['joint_held_std']:4.2f}  "
        f"{rec['world_qa_mean']:5.2f}±{rec['world_qa_std']:4.2f}  "
        f"{rec['wikitext_ppl_mean']:5.2f}±{rec['wikitext_ppl_std']:4.2f}  "
        f"{rec['dreams_mean']:4.1f}±{rec['dreams_std']:3.1f}  "
        f"{rec['inf_ms_mean']:5.2f}±{rec['inf_ms_std']:3.2f}"
    )

with (root / 'summary_3seeds.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    w.writeheader()
    w.writerows(summary)

# Publication 3-panel figure
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
colors = {
    'LoRA-Merge': '#94a3b8',
    'Naive-FT': '#64748b',
    'LwF': '#0ea5e9',
    'EWC': '#f59e0b',
    'AlphaEdit-Null': '#8b5cf6',
    'SSR': '#14b8a6',
    'TabuCDream': '#059669',
}
fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.0))

# Panel 1: Cumulative Seen & Held-out bars (3-seed mean ± std)
xs = np.arange(len(summary))
bw = 0.37
jm = [r['joint_seen_mean'] for r in summary]; js = [r['joint_seen_std'] for r in summary]
hm = [r['joint_held_mean'] for r in summary]; hs = [r['joint_held_std'] for r in summary]
b1 = ax[0].bar(xs - bw/2, jm, bw, yerr=js, capsize=3, color='#059669', label='Cumulative Seen (80 facts)')
b2 = ax[0].bar(xs + bw/2, hm, bw, yerr=hs, capsize=3, color='#f59e0b', label='Unseen Paraphrase (H0/H1)')
for b, e in zip(b1, js):
    ax[0].text(b.get_x() + b.get_width()/2, b.get_height() + e + 1.0, f'{b.get_height():.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold', color='#065f46')
ax[0].set(xticks=xs, xticklabels=[r['mode'].replace('-', '\n') for r in summary], ylim=(40, 102), ylabel='Accuracy (%)', title='7-Method Comparison (SmolLM2-135M, 3 Seeds)')
ax[0].tick_params(axis='x', labelsize=8.5)
ax[0].grid(axis='y', alpha=0.25)
ax[0].legend(fontsize=8.5, loc='upper left')

# Panel 2: Pareto Frontier (Cumulative Retention vs WikiText-2 PPL)
for r in summary:
    m = r['mode']
    sz = 160 if m == 'TabuCDream' else 95
    mk = '*' if m == 'TabuCDream' else 'o'
    ax[1].scatter(r['wikitext_ppl_mean'], r['joint_seen_mean'], s=sz, color=colors[m], marker=mk, zorder=5, edgecolor='black', linewidth=0.7)
    dx = 1.2 if m not in ('TabuCDream', 'SSR') else 1.4
    dy = 1.2 if m != 'SSR' else -2.8
    ax[1].annotate(m, (r['wikitext_ppl_mean'] + dx, r['joint_seen_mean'] + dy), fontsize=8.5, fontweight='bold' if m == 'TabuCDream' else 'normal')
ax[1].axvline(34.62, color='#94a3b8', ls=':', lw=1.2, label='Base PPL (34.62)')
ax[1].set(xlim=(32, 96), ylim=(52, 95), xlabel='WikiText-2 Perplexity (Lower = Better)', ylabel='Cumulative Seen Accuracy (%)', title='Stability–Plasticity Pareto Frontier')
ax[1].grid(alpha=0.25)
ax[1].legend(fontsize=8.5, loc='lower left')

# Panel 3: Per-round trajectories (R1 -> R4, 3-seed mean)
for m in ['Naive-FT', 'EWC', 'LwF', 'AlphaEdit-Null', 'SSR', 'TabuCDream']:
    ym, ys = [], []
    for ph in [1, 2, 3, 4]:
        vals = [float(r['joint_seen']) for r in rows if r['mode'] == m and int(r['phase']) == ph]
        ym.append(np.mean(vals)); ys.append(np.std(vals, ddof=1))
    ym, ys = np.array(ym), np.array(ys)
    lw = 2.8 if m == 'TabuCDream' else 1.8
    ls = '--' if m in ('Naive-FT', 'EWC', 'LwF') else '-'
    ax[2].plot([1, 2, 3, 4], ym, marker='o', color=colors[m], lw=lw, ls=ls, label=m)
    ax[2].fill_between([1, 2, 3, 4], ym - ys, ym + ys, color=colors[m], alpha=0.10)
ax[2].set(xticks=[1, 2, 3, 4], xticklabels=['R1\n(20)', 'R2\n(40)', 'R3\n(60)', 'R4\n(80)'], ylim=(60, 103), xlabel='Sequential Edit Round', ylabel='Cumulative Seen Accuracy (%)', title='Sequential Retention Across 4 Merges (3 Seeds)')
ax[2].grid(alpha=0.25)
ax[2].legend(fontsize=8.2, loc='lower left', frameon=True)

fig.tight_layout()
out_png = Path('paper/figures/fig_paper_7methods_3seeds.png')
fig.savefig(out_png, dpi=180)
plt.close(fig)
print('Saved', out_png)
