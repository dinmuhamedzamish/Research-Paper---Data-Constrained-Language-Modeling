# Reproducibility Package — Data-Constrained Language Modeling

**Course:** Architecture of Computers — Student Research Challenge 2026/27 (Vistula University, Warsaw)  
**Author:** Dinmukhamed Zamish (Student ID: 77262)  

This repository contains the complete, deterministic, pure-NumPy codebase, raw experimental measurements, and figure generation pipeline accompanying the paper:  
*Data-Constrained Language Modeling: Controlled Empirical Comparison of Multi-Epoch Repetition Versus Synthetic Data Augmentation*.

---

## Folder Contents

- `run_experiment.py` — Complete self-contained script defining the deterministic Zipfian structured world (`GroundTruthWorld`), the 8,320-parameter autoregressive neural language model (`TinyNeuralLM`), all three controlled experimental suites (5 random seeds each), CSV logging, and Matplotlib figure generation.
- `requirements.txt` — Exact Python dependencies (`numpy`, `matplotlib`).
- `results_exp1_repetition.csv` — Raw per-seed metrics for compute-matched Multi-Epoch Repetition vs. Fresh-Data 1-Epoch Baseline (epochs 1–32).
- `results_exp1_sensitivity.csv` — Raw per-seed sensitivity sweep across unique corpus budgets (`U = 200, 400, 800`).
- `results_exp2_synthetic.csv` — Raw per-seed metrics across 8 recursive generations for all four 2×2 regimes: Synthetic Replacement (Q4), Raw Accumulation (Q2), Verified Replacement (Q3), and Verified Accumulation (Q1*), including exact candidate generation counts, verifier acceptance rates, and dense-matrix MFLOPs (`train_mflops_this_gen`, `infer_mflops_this_gen`, `total_mflops_this_gen`).
- `results_exp3_contamination.csv` — Raw per-seed contamination sweep (`0%, 1%, 5%, 20%, 50%, 100%` raw synthetic mix).
- `summary_metrics.json` — Aggregated Mean ± SD statistics reported directly in the manuscript tables and text.
- `../figures/figure1_taxonomy.svg` — Orthogonal 2×2 conceptual taxonomy diagram.
- `../figures/figure2_repetition_empirical.png` — Empirical repetition vs. fresh-baseline & sensitivity figure.
- `../figures/figure3_synthetic_empirical.png` — Empirical recursive synthetic perplexity & tail-retention figure.

---

## How to Reproduce All Results (~30–60 Seconds on CPU)

1. Install dependencies (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```
2. Run the full 5-seed experimental suite:
   ```bash
   python run_experiment.py
   ```
3. Verify outputs:
   - All four CSV files and `summary_metrics.json` are regenerated deterministically using fixed random seeds `[42, 101, 202, 303, 404]` and fixed world seed `2026`.
   - Both empirical figures are regenerated in `../figures/`.

---

## Experimental Controls & Limitations
- **Matched Compute:** All compared conditions inside each experiment use identical model architecture (`8,320` parameters), identical Adam optimizer hyperparameters (`lr = 0.012`, `batch_size = 64`, `weight_decay = 1e-4`), identical held-out test set (`1,500` fresh sequences = `7,500` token predictions), and identical total gradient step budgets.
- **Scope Limitation:** This controlled miniature benchmark isolates repetition, accumulation, replacement, and verification mechanisms cleanly on CPU, but does not replicate full billion-parameter transformer scale or open-ended natural language semantics.
