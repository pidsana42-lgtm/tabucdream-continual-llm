# Ephemeral Data-Free Nullspace & Self-Excavated Consolidation (`DreamNull` / `SSR-Null`)

**Data-Free, Zero-Cue, Zero-Archive Continual Knowledge Addition in Language Models with 0% Inference Overhead**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Anonymous codebase, multi-scale experimental CSVs, and compiled LaTeX manuscript (`paper/main.tex` & `paper/main.pdf`) for continual factual knowledge addition across controlled synthetic Transformers (276K params) and three pretrained LLM scales (**135M, 494M, and 1.54B parameters**).

---

## Key Highlights

1. **Part 1 — Mechanistic Subspace Diagnosis (`RoutedGate`, 276K params, 5 unseen seeds + 8-cohort stress test):**
   - Proves that static bottom-25% PCA subspace bottlenecks starve newly added facts (Cohort B) of activation energy (0.1%–0.8%), causing $3.2\times$–$4.5\times$ FFN weight-norm explosion and compounding margin erosion under $T=2$ KL distillation.
   - Margin-preserving full-FFN consolidation (`KL(T=1)` + centered logit MSE) lifts 4-cohort accuracy from **81.66% → 96.11%** (5 unseen seeds) and reaches **93.49%** across **8 cohorts (2,048 facts, 7 consecutive merges)** with exact `0.0` bake error across 249 verified merges.

2. **Part 2 — Ephemeral Data-Free Dream-Nullspace on 8-Round (160-Edit) Official `CounterFact` Across 3 Pretrained LLM Scales:**
   - **Zero historical data, zero stored old covariances, zero schema cues (`<BOS>`-only), zero offline base model $M_0$, and 0% inference overhead.**
   - Computes a fresh orthogonal FFN gradient nullspace on-the-fly via exact **Dual-Gram SVD** ($\mathcal{O}(M^2 d)$) from live general + self-excavated `<BOS>` dreams, paired with Top-$K$ margin-preserving distillation.
   - **`SmolLM2-135M` (5 seeds, 8 methods, 160 edits):** `SSR-Null` achieves **#1 Efficacy (`93.00%`, $p=0.0046$ vs. `AlphaEdit-Null`)**, **#1 Paraphrase (`67.25%` vs. `63.25%`)**, **+4.08 HM over `SSR-BOS` ($p=0.0010$, 5/5 seeds)**, and **lowest PPL (`37.52` vs. `41.31` `AlphaEdit-Null`, $p=0.0078$, 5/5 seeds)**.
   - **`Qwen2.5-0.5B` (3 seeds, 7 methods, 160 edits):** Stratified `DreamNull` achieves **#1 HM Score (`65.48`, 3/3 vs. `AlphaEdit-Null`)**, **#1 Efficacy (`93.12%`)**, **#1 Paraphrase (`80.21%`)**, **#1 Specificity (`44.27%`, 3/3 vs. `AlphaEdit-Null`)**, and **#1 PPL (`38.28` vs. `47.17` `AlphaEdit-Null` $p=0.015$, `82.80` `SSR-BOS` $p=0.022$, `99.53` `Naive-FT` $p=0.0027$)**.
   - **`Qwen2.5-1.5B` (3 seeds, 6 methods, 160 edits):** `SSR-Null` achieves **#1 Efficacy (`94.79%`, `R1 = 91.7%` after 7 subsequent rounds)**, while `DreamNull` achieves **#1 PPL (`21.68` vs. `23.49` `AlphaEdit-Null` $p=0.036$, `25.29` `SSR-BOS` $p=0.029$, `35.00` `Naive-FT` $p=0.013$)** with exact deployment latency (`107.7–108.0 ms`).
   - **Direct Mechanistic Bridge (11/11 Runs):** Persistent `AlphaEdit-Null` incurs the **highest relative FFN weight drift in 11/11 multi-seed runs across all three scales** (`0.94%` on 135M, `1.96%` on 0.5B, `1.71%` on 1.5B).

3. **Part 3 — Complementary Schema-Cued Novel-Entity Benchmark (`TabuCDream`, 3 seeds):**
   - Evaluates 7 baselines on `SmolLM2-135M` and $\alpha \in \{0.0, 0.5, 1.0, 1.5, 2.8\}$ scaling on `Qwen2.5-0.5B` (80 novel biographical facts).

---

## Repository Structure

```text
├── paper/
│   ├── main.tex                  # Complete anonymous LaTeX manuscript
│   ├── main.pdf                  # Compiled PDF (via tectonic)
│   ├── references.bib            # BibTeX bibliography
│   └── figures/                  # Publication figures (180-200 DPI)
├── src/
│   ├── synthetic/                # Part 1: RoutedGate 276K consolidation & 8-cohort stress test
│   └── llm/                      # Part 2-3: Multi-scale 8-round CounterFact (Dual-Gram SVD) & novel-bio benchmarks
├── results/
│   ├── synthetic/                # Part 1 ablations, 5 unseen seeds, 8-cohort stress test CSVs
│   ├── counterfact_8r_smollm2_135m/  # 5-seed x 8-method x 8-round (160-edit) CounterFact CSV
│   ├── counterfact_8r_qwen25_05b/    # 3-seed x 7-method x 8-round (160-edit) CounterFact CSV
│   ├── counterfact_8r_qwen25_15b/    # 3-seed x 6-method x 8-round (160-edit) CounterFact CSV
│   ├── smollm2_135m/             # Part 3: 7-baseline x 3-seed novel-entity CSVs
│   └── qwen25_05b/               # Part 3: 3-seed cross-scale + alpha sweep CSVs
└── requirements.txt
```

## Quick Reproduction

```bash
pip install -r requirements.txt

# 1. Synthetic RoutedGate (5 unseen held-out seeds)
python3 src/synthetic/validate_final.py --seeds 44 55 66 77 88 --out out_synthetic

# 2. Multi-scale 8-round (160-edit) official CounterFact benchmark (135M / 0.5B / 1.5B)
python3 src/llm/triedream_counterfact_benchmark.py --model HuggingFaceTB/SmolLM2-135M --seeds 42 101 202 303 404 --n_rounds 8 --lr 8e-5
python3 src/llm/triedream_counterfact_benchmark.py --model Qwen/Qwen2.5-0.5B --seeds 42 101 202 --n_rounds 8 --lr 2.5e-5 --bf16
python3 src/llm/triedream_counterfact_benchmark.py --model Qwen/Qwen2.5-1.5B --seeds 42 101 202 --n_rounds 8 --lr 3.0e-5 --layer_start 16 --bf16 --frozen_half

# 3. Summarize statistics (mean ± std, two-sided paired t-tests) & generate figures
python3 src/llm/summarize_counterfact_8r.py

# 4. Compile PDF
cd paper && tectonic main.tex
```

## Citation

```bibtex
@misc{anonymous2026dreamnull,
  title={Ephemeral Data-Free Nullspace and Self-Excavated Consolidation for Continual Knowledge Addition in Language Models},
  author={Anonymous Author(s)},
  year={2026}
}
```
