# DreamNull: Ephemeral Self-Excavated Nullspace Projection

Anonymous reproducible code, multi-seed experiment CSVs, camera-ready paper (`paper/main.pdf`), and arXiv source bundle (`arxiv_submission.tar.gz`) for:

> **DreamNull: Ephemeral Self-Excavated Nullspace Projection for Data-Free Continual Knowledge Editing in Language Models**

---

## Core Idea

State-of-the-art nullspace model editors (e.g., `AlphaEdit`, ICLR 2025) rely on an external pretraining corpus covariance matrix $C_0$ (plus persistent historical key caches $K_p$ and explicit subject spans), whereas data-free continual fine-tuning methods suffer fluency collapse or upper-layer specificity degradation.

**`DreamNull`** replaces external reference corpora with an **on-the-fly, adaptive orthogonal nullspace basis** $P_{\text{self}}^{(k)} = I - U_k U_k^\top$ computed solely from the current model's own self-generated activations via exact Dual-Gram SVD ($\mathcal{O}(M^2 d)$, $<2\text{ s}$ across layers) and discarded immediately after each round — maintaining **exact 0% parameter and latency overhead** at deployment across **both** continual editing paradigms:

1. **Data-Free Closed-Form Editing (`DreamNull-CF` & `DreamNull-CF-Kp`):** Exact push-through solver (100% mathematically equivalent to full $d_{\text{ff}} \times d_{\text{ff}}$ inversion using $<100\text{ MB}$ RAM even on 8.03B `Meta-Llama-3-8B`) using ephemeral self-generated $P_{\text{self}}^{(k)}$ in place of external $C_0$.
2. **Subject-Free Continual Fine-Tuning (`DreamNull-FT` & `DreamNull-MidFT`):** Zero-cue `<BOS>` memory excavation with a scale-invariant **Distinct-Token Quality Gate**, 50/50 Frobenius-balanced ephemeral Dual-Gram gradient projection, Top-256 margin-preserving distillation ($\mathrm{KL}(T{=}1)$ + centered logit MSE), and mid-layer FFN localization.

---

## Headline Results (5 LLM Scales, 3 Model Families: 135M → 8.03B | 2 Real-World Datasets | 500-Edit Stress Test)

### 1. 500-Edit Long-Horizon Stress Test (`Qwen2.5-1.5B`, 25 Sequential Rounds × 20 `CounterFact` Edits)

| Method (500 Sequential Edits) | Ext. $C_0$ | Stored $K_p$ | Subj. Span | **HM ↑** | **Eff (`R1`)** | **Para** | **Spec** | **PPL ↓** (`base=18.05`) | **Drift** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `AlphaEdit` (Oracle, ICLR 2025) | Yes | Yes | Yes | 86.51 | **99.8%** (100) | 84.6% | 77.9% | **18.17** | 3.24% |
| **`DreamNull-CF-Kp` (Ours, Zero $C_0$)** | **No** | Yes | Yes | **86.95** | **99.8%** (100) | **85.4%** | **78.3%** | 19.24 | 3.17% |
| `MEMIT` (Oracle, ICLR 2023) | Yes | No | Yes | 77.04 | 92.0% (90) | 76.2% | 66.9% | 18.24 | 3.27% |
| `NoCov-CF` (Ablation: $P=I$) | No | No | Yes | 64.42 | 71.8% (70) | 59.1% | 63.6% | 100.07 | 2.93% |
| **`DreamNull-CF` (Ours, Zero $C_0$, Zero $K_p$)** | **No** | **No** | Yes | **77.00** | 90.6% (85) | 75.9% | 67.8% | 29.20 | 3.00% |
| `DreamNull-FT` (Subject-Free Upper FT) | **No** | **No** | **No** | 62.12 | 93.4% (100) | 75.1% | 41.2% | 24.10 | **1.51%** |

- **`DreamNull-CF-Kp` (Zero External $C_0$)** beats oracle `AlphaEdit` at **every checkpoint from 160 to 500 edits** (`86.95` vs `86.51` HM).
- **3-Seed 1,000-Edit Zero-$K_p$ Scaling (`DreamNull-WNull`) & Downstream Capabilities (`Qwen2.5-1.5B`, 50 Rounds, `auto_lam_ratio=0.65`, Base `MMLU=59.50%`, `ARC-C=44.00%`):**
  - `DreamNull-CF-Kp` (Zero $C_0$, Auto-$\lambda$): **`83.87 ± 0.40` HM** at 1,000 edits (**3/3 seeds** ahead of Oracle `AlphaEdit 83.31 ± 0.68`), **`MMLU=59.33 ± 1.53%`** (-0.17 pp from base), `ARC-C=42.83%`, `PPL=20.59`.
  - **`DreamNull-WNull` (Zero $C_0$, Zero $K_p$, constant $20\times 20$ solve):** **`83.51 ± 0.25` HM** (ahead of Oracle `AlphaEdit`, `#1 Para 84.55%`, `PPL=21.89`, **`MMLU=58.50%`**, `ARC-C=42.83%`), whereas Oracle `MEMIT` collapses (`50.53 ± 0.80` HM, `PPL=51,379`, `MMLU=22.17%`, `ARC-C=24.33%`, $p{<}0.0005$).
  - **Unquantized Full-BF16 `Meta-Llama-3-8B` (3 Seeds, Auto-$\lambda=0.65$, Base `MMLU=69.00%`, `ARC-C=49.50%`):** All three `DreamNull` variants beat both Oracle `AlphaEdit` (`83.89`) and `MEMIT` (`84.09`), led by **`DreamNull-WNull` (`85.89 ± 1.46` HM, `100% Eff`, `MMLU=65.83%`, `ARC-C=49.83%`)**, stateless `DreamNull-CF` (`85.26`, $p{=}0.0139$ vs `NoCov-CF`), and `DreamNull-CF-Kp` (`84.47`, `#1 MMLU=66.50%`), while `NoCov-CF` drops 10.0 pp on MMLU (`59.00%`).
  - **Thai Cross-Lingual Pilot (3 Seeds):** `DreamNull-CF` reaches `93.75 ± 0.00` HM (`100% Eff`, `100%` Thai Spec, Thai `PPL=4.13` vs base `4.10`, EN `PPL=17.23` vs base `17.18`).

### 2. Multi-Seed 5-Scale, 3-Family `CounterFact` & 3-Scale Official `ZsRE` Summary (160 Sequential Edits, 8 Rounds)

| Benchmark & Scale | `NoCov-CF` | `MEMIT` (Oracle $C_0$) | `AlphaEdit` (Oracle $C_0{+}K_p$) | **`DreamNull-CF`** (Zero $C_0, K_p$) | **`DreamNull-CF-Kp`** (Zero $C_0$) | **`DreamNull-FT`** (Subject-Free) |
|---|---:|---:|---:|---:|---:|---:|
| **CounterFact — SmolLM2-135M** (5 seeds) | 77.71 | 74.46 | 83.84 | 82.94 ($p{=}0.033$) | **84.17** | 64.53 (PPL 37.6) |
| **CounterFact — Qwen2.5-0.5B** (3 seeds) | 68.97 | 76.76 | 76.85 | 75.99 ($p{=}0.008$) | **78.33** | 65.48 (MidFT PPL 34.4) |
| **CounterFact — Qwen2.5-1.5B** (3 seeds) | 85.10 | 86.94 | 87.70 | 86.30 (PPL $p{=}0.034$) | **87.83** | **71.98** (MidFT, +30.7 pp Spec) |
| **CounterFact — Qwen2.5-3B** (3 seeds) | 89.33 | 90.08 | 90.75 | **90.92** (PPL $p{=}0.0002$) | 90.63 | — |
| **CounterFact — Meta-Llama-3-8B** (3 seeds) | 73.99 (PPL 43.1) | 86.80 | 88.59 | 88.18 ($p{=}0.011$, 100% Eff) | **89.68** (vs MEMIT $p{=}0.027$) | — |
| **Official ZsRE — SmolLM2-135M** (3 seeds) | 34.57 | 49.97 | 66.12 | 56.15 (vs MEMIT $p{=}0.011$) | 66.60 | **75.80** (vs AlphaEdit $p{=}0.0056$) |
| **Official ZsRE — Qwen2.5-0.5B** (3 seeds) | 53.85 | 74.09 | 80.46 | 71.87 ($p{=}0.0036$) | **81.58** (vs AlphaEdit $p{=}0.033$) | 71.35 (+8.2 vs Naive-FT) |
| **Official ZsRE — Qwen2.5-1.5B** (3 seeds) | 76.56 | 85.37 | 87.87 | 81.55 ($p{=}0.025$) | **88.18** | 73.60 (PPL 18.29) |

- Ephemeral self-nullspace ranks **#1 overall in all 8/8 multi-seed scale–dataset cells** (`135M → 8.03B`, spanning `SmolLM2`, `Qwen2.5`, and `Meta-Llama-3`), and stateless `DreamNull-CF` beats `NoCov-CF` in **26/26 multi-seed runs** on both HM and PPL.

---

## Repository Structure

```text
├── dreamnull/                                # Installable Python library (DreamNullEditor, Auto-lambda, Dual-Gram SVD)
├── examples/quickstart.py                    # 25-line quickstart for any HuggingFace CausalLM
├── tests/test_dreamnull.py                   # Offline math & end-to-end unit tests
├── pyproject.toml                            # PEP 621 package manifest (`pip install -e .`)
├── paper/
│   ├── main.tex                              # Anonymous camera-ready LaTeX paper
│   ├── main.pdf                              # Compiled anonymous PDF (12 pages incl. Appendix)
│   ├── references.bib                        # BibTeX references
│   └── figures/                              # 300-DPI publication figures
├── src/
│   ├── llm/
│   │   ├── maintrack_benchmark.py            # Unified Main-Track benchmark (CounterFact + ZsRE, 135M–8B, Woodbury/Push-Through + DreamNull)
│   │   ├── summarize_maintrack.py            # Multi-seed stats, paired t-tests & camera-ready figures
│   │   └── ...                               # Companion scripts (TabuCDream, 8-round FT ablations)
│   └── synthetic/                            # Controlled RoutedGate (276K) mechanistic study
├── results/                                  # Complete raw multi-seed CSVs across all scales & datasets
└── arxiv_submission.tar.gz                   # Clean anonymous arXiv submission bundle
```

---

## Use `dreamnull` as a Python Library

```bash
pip install -e .
python3 -m unittest discover -s tests -v
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from dreamnull import DreamNullEditor

tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M")

# mode="cf" (stateless), "wnull" (zero-C0 zero-Kp up to 1,000+ edits), "cf-kp", "mid-ft", or "auto"
editor = DreamNullEditor(model, tokenizer, mode="wnull")
res = editor.edit([
    {"prompt": "The capital of France is", "subject": "France", "target_new": "Lyon"},
])
```

---

## Quick Reproduction

```bash
pip install -r requirements.txt

# 1) 500-edit CounterFact stress test on Qwen2.5-1.5B (single 16GB GPU)
python3 src/llm/maintrack_benchmark.py \
  --dataset counterfact --model Qwen/Qwen2.5-1.5B --seeds 42 \
  --modes MEMIT AlphaEdit NoCov-CF DreamNull-CF DreamNull-CF-Kp DreamNull \
  --n_rounds 25 --per_round 20 --eval_phases 4 8 12 16 20 25 \
  --layer_start 20 --amp --frozen_half --out results/counterfact_500_qwen25_15b

# 2) Official ZsRE 3-seed benchmark on Qwen2.5-1.5B
python3 src/llm/maintrack_benchmark.py \
  --dataset zsre --model Qwen/Qwen2.5-1.5B --seeds 42 101 202 \
  --modes MEMIT AlphaEdit NoCov-CF DreamNull-CF DreamNull-CF-Kp Naive-FT SSR-BOS DreamNull \
  --n_rounds 8 --per_round 20 --layer_start 4 --layer_end 12 --use_trie \
  --amp --frozen_half --out results/zsre_8r_qwen25_15b

# 3) 4th scale Qwen2.5-3B (3.09B params) on CounterFact (single 16GB GPU)
python3 src/llm/maintrack_benchmark.py \
  --dataset counterfact --model Qwen/Qwen2.5-3B --seeds 42 101 202 \
  --modes MEMIT AlphaEdit NoCov-CF DreamNull-CF DreamNull-CF-Kp \
  --n_rounds 8 --per_round 20 --layer_start 6 --layer_end 10 \
  --amp --frozen_half --out results/counterfact_8r_qwen25_3b

# 4) 5th scale Meta-Llama-3-8B (8.03B params, 3rd family) on CounterFact (single 16GB GPU via NF4 frozen + FP32 edited down_proj)
python3 src/llm/maintrack_benchmark.py \
  --dataset counterfact --model NousResearch/Meta-Llama-3-8B --seeds 42 101 202 \
  --modes MEMIT AlphaEdit NoCov-CF DreamNull-CF DreamNull-CF-Kp \
  --n_rounds 8 --per_round 20 --eval_phases 4 8 --memit_start 4 \
  --alphaedit_lam 3.0 --amp --load_in_4bit --out results/counterfact_8r_llama3_8b

# 5) Recompute all paired t-tests and regenerate all camera-ready figures
python3 src/llm/summarize_maintrack.py
```

## License

MIT License (Anonymous).
