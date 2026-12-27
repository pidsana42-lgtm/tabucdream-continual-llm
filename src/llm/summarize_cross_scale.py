import csv, shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base = Path('results')
smol_rows = list(csv.DictReader((base / 'smollm2_135m/runs.csv').open()))
qwen_rows = list(csv.DictReader((base / 'qwen25_05b/runs.csv').open()))
qwen_alpha_rows = list(csv.DictReader((base / 'qwen25_05b/alpha_sweep_runs.csv').open()))
# Use the verified optimal alpha=0.5 rows for TabuCDream on Qwen2.5-0.5B so Fig. 3 matches Table 3 exactly!
qwen_rows = [r for r in qwen_rows if r['mode'] != 'TabuCDream'] + [
    dict(r, mode='TabuCDream') for r in qwen_alpha_rows if r['mode'] == 'TabuCDream-a0.5'
]

modes4 = ['Naive-FT', 'LwF', 'SSR', 'TabuCDream']
metrics = ['c0_seen', 'c1_seen', 'c2_seen', 'c3_seen', 'joint_seen', 'joint_held', 'world_qa', 'wikitext_ppl', 'dreams', 'inf_ms']

def agg(rows, modes):
    out = []
    for m in modes:
        sub = [r for r in rows if r['mode'] == m and int(r['phase']) == 4]
        rec = {'mode': m, 'n': len(sub)}
        for k in metrics:
            vals = [float(r[k]) for r in sub if r.get(k) not in (None, '', 'nan', 'NaN')]
            rec[f'{k}_mean'] = float(np.mean(vals)) if vals else float('nan')
            rec[f'{k}_std'] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out.append(rec)
    return out

q_sum = agg(qwen_rows, modes4)
s_sum = agg(smol_rows, modes4)

with (base / 'qwen25_05b/summary_3seeds.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(q_sum[0].keys())); w.writeheader(); w.writerows(q_sum)

print("=== Qwen2.5-0.5B (494M, 3 Seeds: 42/101/202, Base PPL=24.98) ===")
for r in q_sum:
    print(f"{r['mode']:12s} | Joint={r['joint_seen_mean']:5.2f}±{r['joint_seen_std']:4.2f}% | Held={r['joint_held_mean']:5.2f}±{r['joint_held_std']:4.2f}% | wQA={r['world_qa_mean']:5.2f}±{r['world_qa_std']:4.2f}% | PPL={r['wikitext_ppl_mean']:5.2f}±{r['wikitext_ppl_std']:4.2f} | Dreams={r['dreams_mean']:4.1f}±{r['dreams_std']:3.1f} | Inf={r['inf_ms_mean']:5.2f}ms")

# Cross-scale 3-panel publication plot (SmolLM2-135M vs Qwen2.5-0.5B, both 3-seed mean ± std)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 3, figsize=(16.0, 4.9))
xs = np.arange(len(modes4)); bw = 0.36

# Panel 1: Cumulative Seen Retention
ax[0].bar(xs - bw/2, [r['joint_seen_mean'] for r in s_sum], bw, yerr=[r['joint_seen_std'] for r in s_sum], capsize=3, color='#0ea5e9', label='SmolLM2-135M (3 Seeds)')
ax[0].bar(xs + bw/2, [r['joint_seen_mean'] for r in q_sum], bw, yerr=[r['joint_seen_std'] for r in q_sum], capsize=3, color='#059669', label='Qwen2.5-0.5B (3 Seeds)')
for i, (rs, rq) in enumerate(zip(s_sum, q_sum)):
    ax[0].text(i - bw/2, rs['joint_seen_mean'] + rs['joint_seen_std'] + 1.0, f"{rs['joint_seen_mean']:.1f}", ha='center', fontsize=8.3, fontweight='bold', color='#0369a1')
    ax[0].text(i + bw/2, rq['joint_seen_mean'] + rq['joint_seen_std'] + 1.0, f"{rq['joint_seen_mean']:.1f}", ha='center', fontsize=8.3, fontweight='bold', color='#065f46')
ax[0].set(xticks=xs, xticklabels=['Naive-FT', 'LwF', 'SSR', 'TabuCDream\n(Opt. α)'], ylim=(40, 102), ylabel='Cumulative Seen Accuracy (%)', title='Cross-Scale Continual Retention (80 Facts)')
ax[0].grid(axis='y', alpha=0.25); ax[0].legend(fontsize=8.5, loc='upper left')

# Panel 2: Unseen Held-Out Paraphrase (H0/H1)
ax[1].bar(xs - bw/2, [r['joint_held_mean'] for r in s_sum], bw, yerr=[r['joint_held_std'] for r in s_sum], capsize=3, color='#0ea5e9', label='SmolLM2-135M (3 Seeds)')
ax[1].bar(xs + bw/2, [r['joint_held_mean'] for r in q_sum], bw, yerr=[r['joint_held_std'] for r in q_sum], capsize=3, color='#059669', label='Qwen2.5-0.5B (3 Seeds)')
for i, (rs, rq) in enumerate(zip(s_sum, q_sum)):
    ax[1].text(i - bw/2, rs['joint_held_mean'] + rs['joint_held_std'] + 1.0, f"{rs['joint_held_mean']:.1f}", ha='center', fontsize=8.3, color='#0369a1')
    ax[1].text(i + bw/2, rq['joint_held_mean'] + rq['joint_held_std'] + 1.0, f"{rq['joint_held_mean']:.1f}", ha='center', fontsize=8.3, color='#065f46')
ax[1].set(xticks=xs, xticklabels=['Naive-FT', 'LwF', 'SSR', 'TabuCDream\n(Opt. α)'], ylim=(40, 90), ylabel='Held-Out Paraphrase Accuracy (%)', title='Unseen Paraphrase Generalization (H0/H1)')
ax[1].grid(axis='y', alpha=0.25)

# Panel 3: WikiText-2 PPL Degradation (Delta PPL above each model's Base PPL — lower = better!)
s_dppl = [r['wikitext_ppl_mean'] - 34.62 for r in s_sum]
q_dppl = [r['wikitext_ppl_mean'] - 24.98 for r in q_sum]
ax[2].bar(xs - bw/2, s_dppl, bw, yerr=[r['wikitext_ppl_std'] for r in s_sum], capsize=3, color='#0ea5e9', label='SmolLM2-135M (Base 34.62)')
ax[2].bar(xs + bw/2, q_dppl, bw, yerr=[r['wikitext_ppl_std'] for r in q_sum], capsize=3, color='#059669', label='Qwen2.5-0.5B (Base 24.98)')
for i, (ds, dq) in enumerate(zip(s_dppl, q_dppl)):
    ax[2].text(i - bw/2, ds + 1.0, f"+{ds:.1f}", ha='center', fontsize=8.3, color='#0369a1')
    ax[2].text(i + bw/2, dq + 1.0, f"+{dq:.1f}", ha='center', fontsize=8.3, color='#065f46')
ax[2].set(xticks=xs, xticklabels=['Naive-FT', 'LwF', 'SSR', 'TabuCDream\n(Opt. α)'], ylim=(0, 34), ylabel='Delta WikiText-2 PPL (Lower = Better)', title='General Fluency Loss Across Scales (ΔPPL)')
ax[2].grid(axis='y', alpha=0.25); ax[2].legend(fontsize=8.5, loc='upper right')

fig.tight_layout()
out_png = Path('paper/figures/fig_cross_scale_135m_494m.png')
fig.savefig(out_png, dpi=180); plt.close(fig)
print('Saved', out_png)
