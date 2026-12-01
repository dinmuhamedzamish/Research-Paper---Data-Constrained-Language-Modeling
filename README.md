# Data-Constrained Language Modeling: Controlled Empirical Comparison of Multi-Epoch Repetition Versus Synthetic Data Augmentation

**Student Research Challenge 2026/27 — Architecture of Computers**  
Vistula University, Warsaw  
**Author:** Dinmukhamed Zamish (Student ID: 77262)  
**Supervisor / Lecturer:** Mr. Tariq Eldakruri · **Coordinator:** Tughanbulut Kurtulush  

---

## Overview
This repository contains the complete reproducibility package, pure-NumPy experimental code, raw 5-seed CSV measurements, figures, and manuscript files for our controlled empirical study comparing **multi-epoch repetition of human text** against **all four 2×2 factorial combinations of human data retention (retained vs. replaced) and external verification (verified vs. uncurated)** under matched per-run compute.

### Key Empirical Findings (5 Fixed Seeds, N = 8,320-Parameter Neural LM)
* **Multi-Epoch Repetition (Exp. 1):** Matches a fresh-data 1-epoch baseline through **4 epochs** (`2.404` vs. `2.319` test perplexity; `82.4%` vs. `81.2%` factual validity) before plateauing by **epoch 8** (`2.347` perplexity) as the train–test memorization gap widens past 2× (`+0.072 → +0.156` nats).
* **Full 2×2 Recursive Synthetic Regimes (Exp. 2, 8 Generations):**
  * **Q4 (Synthetic Replacement):** Unbounded collapse (`2.343 → 5.957` PPL, `66.3%` validity, `60.0%` tail coverage).
  * **Q3 (Verified Replacement):** *"High-Precision Mode Collapse"* — factual validity rises to **`98.0%`**, yet held-out perplexity still diverges to **`6.532`** and rare tail coverage crashes to **`30.0%`**.
  * **Q2 (Raw Accumulation):** Bounds perplexity (`2.560`) and preserves rare tails (`94.0%`), but factual validity erodes to **`74.6%`**.
  * **Q1\* (Verified Accumulation):** Best joint balance (**`2.503`** PPL, **`93.2%`** factual validity) at `+7.2%–14.1%` candidate-generation overhead, with moderate verifier survivorship narrowing (`76.0%` tail coverage).

---

## Repository Structure
```text
├── manuscript.md                      # Complete manuscript source
├── glossary.md                        # Companion terminology glossary
├── references.bib                     # Verified BibTeX bibliography (9 primary sources)
├── Dinmukhamed_Zamish-CV (1).pdf      #The Research Paper itself in .pdf format
├── figures/
│   ├── figure1_taxonomy.png / .svg    # Orthogonal 2×2 conceptual taxonomy
│   ├── figure2_repetition_empirical.png
│   └── figure3_synthetic_empirical.png
└── experiment/
    ├── run_experiment.py              # Self-contained deterministic 5-seed experiment (~56 s CPU)
    ├── requirements.txt               # numpy>=1.24.0, matplotlib>=3.8.0
    ├── README.md                      # Detailed experiment protocol & controls
    ├── results_exp1_repetition.csv    # Raw Exp. 1A per-seed logs (60 runs)
    ├── results_exp1_sensitivity.csv   # Raw Exp. 1B sensitivity logs (90 runs)
    ├── results_exp2_synthetic.csv     # Raw Exp. 2 full 2×2 factorial logs (180 runs)
    ├── results_exp3_contamination.csv # Raw Exp. 3 contamination sweep logs (30 runs)
    └── summary_metrics.json           # Aggregated Mean ± SD statistics & dense-matrix MFLOPs
```

---

## Quick Reproduction (~56 Seconds on Standard CPU)
```bash
pip install -r experiment/requirements.txt
python experiment/run_experiment.py
```
Running `run_experiment.py` deterministically regenerates all four CSV logs, `summary_metrics.json`, and Figures 2 & 3 using fixed random seeds `[42, 101, 202, 303, 404]` and `world_seed = 2026`.
