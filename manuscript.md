# Data-Constrained Language Modeling: Controlled Empirical Comparison of Multi-Epoch Repetition Versus Synthetic Data Augmentation

**Student Research Challenge 2026/27**  
*Architecture of Computers* — Vistula University, Warsaw  
**Author:** Dinmukhamed Zamish (Student ID: 77262)  
**Supervisor / Lecturer:** Mr. Tariq Eldakruri  
**Challenge Coordinator:** Tughanbulut Kurtulush  

---

## Abstract
Modern language models face a looming supply ceiling of high-quality public human text. When available computing power outstrips unique human data, standard single-epoch scaling rules break down, forcing engineers to choose between repeating existing human text across multiple epochs or augmenting datasets with AI-generated (synthetic) text. Prior studies examined these strategies separately across incompatible models and corpora, leaving their compute-matched trade-offs, full factorial interaction between data retention and verification, and inference compute overhead difficult to compare directly.

To address this gap, we organize prior failure modes into an orthogonal 2×2 taxonomy and conduct a reproducible, five-seed controlled experiment using an 8,320-parameter autoregressive neural language model on a deterministic Zipfian structured language with verifiable factual rules. Under identical training-step budgets, multi-epoch repetition closely tracks a fresh-data baseline through 4 epochs (test perplexity 2.404 vs. 2.319; factual validity 82.4% vs. 81.2%) before plateauing at epoch 8 (perplexity 2.347) as the train–test memorization gap nearly doubles (+0.072 to +0.138 nats) and exceeds 2× by epochs 16–32 (+0.153 to +0.156 nats). Across eight recursive synthetic generations, testing all four taxonomy quadrants reveals a striking decoupling of precision and coverage. Discarding real human data causes unbounded perplexity collapse whether unverified (Q4: perplexity 2.343 → 5.957; factual validity 66.3%) or externally verified (Q3: perplexity → 6.532; rare-entity coverage crashes from 92.0% to 30.0% even as factual validity climbs to 98.0%). Retaining the human anchor bounds perplexity in both uncurated accumulation (Q2: 2.560; tail coverage 94.0%, but validity erodes to 74.6%) and verified accumulation (Q1*: lowest synthetic perplexity 2.503; validity 93.2% at +7.2% to +14.1% candidate-generation overhead, with moderate tail narrowing to 76.0%).

---

## 1. Introduction and Problem Definition

Progress in large language models has been driven by empirical neural scaling laws (Kaplan et al., 2020; Hoffmann et al., 2022). DeepMind's Chinchilla study demonstrated that compute-optimal pre-training requires roughly 20 unique tokens per model parameter, scaling parameter count and training tokens at equal proportional rates (1:1 scaling exponents). Yet public human writing is finite. Villalobos et al. (2024) project that the open web's stock of high-quality human text could be largely exhausted within this decade—a ceiling widely termed the **"data wall."** When computing budgets (measured in floating-point operations, or FLOPs) exceed available unique human text, single-epoch training is no longer feasible.

Engineers currently rely on two primary workarounds:
1. **Multi-Epoch Repetition:** Re-running training over the capped human corpus across multiple passes (epochs).
2. **Synthetic Data Augmentation:** Generating artificial text with existing models to expand dataset size.

Prior landmark papers established crucial but separate insights: Muennighoff et al. (2023) quantified diminishing returns from multi-epoch repetition on web corpora; Shumailov et al. (2024) documented catastrophic "model collapse" under recursive synthetic replacement; Gerstgrasser et al. (2024) showed that accumulating real and synthetic data prevents unbounded divergence; and Dohmatob et al. (2025) demonstrated that even small uncurated synthetic fractions can stall power-law scaling. However, because these studies used different architectures, token budgets, datasets, and metrics, three practical questions remain unresolved in a unified head-to-head comparison: (a) how repetition compares against synthetic regimes under matched per-run compute, (b) how human data retention and external verification interact across a full 2×2 factorial design, and (c) what hidden inference FLOPs and diversity costs verification introduces.

This gap motivates our focused, testable research question:
> *Under matched per-run training compute and a fixed unique human token budget, how do multi-epoch repetition and all four combinations of human retention (retained vs. replaced) and external verification (verified vs. uncurated) compare on held-out perplexity, factual validity, and rare-tail knowledge retention?*

The remainder of this paper proceeds as follows. Section 2 reviews foundational scaling literature and presents an orthogonal 2×2 conceptual taxonomy. Section 3 details our controlled experimental methodology, model architecture, dense-matrix FLOPs accounting, and baselines. Section 4 reports quantitative five-seed results with uncertainty and sensitivity checks. Section 5 interprets findings, states explicit limitations, and outlines frontier solutions. Section 6 provides our AI-use declaration, reproducibility package documentation, and verified references.

---

## 2. Related Work and Conceptual Taxonomy

### 2.1 Single-Epoch Baselines and Multi-Epoch Repetition
Kaplan et al. (2020) initially argued that expanding compute budgets should favor parameter count over dataset size, assuming an unlimited single-epoch token supply. Hoffmann et al. (2022) revised this prescription through over 400 runs, showing that compute-optimal single-epoch training allocates roughly 20 unique tokens per parameter and scales both quantities proportionally.

Challenging the assumption that repeated text causes immediate overfitting, Muennighoff et al. (2023) trained over 400 decoder models across 1 to 1,500 epochs on web corpora (C4 and OSCAR) and evaluated downstream reasoning tasks (ARC, BoolQ, HellaSwag, and bAbI). Their experiments revealed three regimes: (1) up to 4 epochs yields nearly identical held-out loss and benchmark accuracy compared to fresh data; (2) between 4 and ~16 epochs, marginal returns decay rapidly; and (3) past ~16 epochs, additional passes add negligible generalization value while training loss keeps dropping—proving that training loss becomes deceptive due to flashcard-like memorization. They also showed that mixing up to 50% Python code (from The Stack) stretches text-constrained budgets without hurting English fluency while lifting structured reasoning on bAbI.

### 2.2 Recursive Synthetic Loops, Accumulation, and Strong Collapse
While curated synthetic data can train coherent small models in constrained domains (Eldan & Li, 2023), uncontrolled recursive generation degrades model quality. Shumailov et al. (2024) showed in *Nature* that training each new generation solely on its predecessor's outputs causes **model collapse**: sampling favors common words and prunes low-probability distribution tails, amplifying small generation errors until diversity collapses.

Gerstgrasser et al. (2024) resolved an apparent contradiction by distinguishing **replacement** (discarding real data) from **accumulation** (retaining original human text alongside synthetic text). Across language and generative benchmarks, accumulating real and synthetic data kept test error bounded below a finite ceiling. Nonetheless, stability does not guarantee continued scaling: Dohmatob et al. (2025) proved mathematically and empirically that mixing even small uncurated synthetic fractions into real training pools induces **Strong Model Collapse**, stalling power-law scaling against an irreducible error floor. Table 1 summarizes these foundational studies.

#### Table 1: Summary of Foundational Literature on Data-Constrained Scaling

| Study | Venue (Type) | Core Experimental / Analytical Setup | Key Finding |
| :--- | :--- | :--- | :--- |
| **Kaplan et al. (2020)** | arXiv (Preprint) | Unlimited unique tokens; 1 epoch | Proposed neural scaling laws favoring larger parameter growth. |
| **Hoffmann et al. (2022)** | NeurIPS 2022 (Peer-reviewed) | >400 runs; unlimited unique tokens; 1 epoch | Compute-optimal scaling requires ~20 tokens/parameter (1:1 exponents). |
| **Villalobos et al. (2024)** | ICML 2024 (Peer-reviewed) | Public web stock vs. compute growth | Projects exhaustion of high-quality public human text this decade. |
| **Eldan & Li (2023)** | arXiv (Preprint) | Curated synthetic TinyStories corpus | Curated domain-specific synthetic text trains coherent small LMs. |
| **Muennighoff et al. (2023)** | NeurIPS 2023 (Peer-reviewed) | >400 runs; 1–1,500 epochs (C4/OSCAR/code) | 4-epoch parity; returns fade past ~16 epochs; code mixing helps. |
| **Shumailov et al. (2024)** | *Nature* (Peer-reviewed) | Recursive synthetic replacement | Unbounded model collapse via tail erosion and error compounding. |
| **Gerstgrasser et al. (2024)** | COLM 2024 (Peer-reviewed) | Replacement vs. Real + Synthetic accumulation | Retaining real human anchor bounds test error across generations. |
| **Dohmatob et al. (2025)** | ICLR 2025 (Peer-reviewed) | Mixed real + uncurated synthetic pools | Even small uncurated synthetic fractions stall power-law scaling. |

### 2.3 Orthogonal 2×2 Taxonomy of Data-Constrained Regimes
To resolve conflicting claims across prior studies, we classify data-constrained pipelines along two strictly orthogonal design axes, illustrated in Figure 1:

1. **Human Data Retention Policy (Rows):** Whether the original human corpus is permanently preserved in the training pool (*Human Anchor Preserved*) or overwritten/discarded (*Human Anchor Replaced*).
2. **Data Expansion Quality / Verification Control (Columns):** Whether added tokens are grounded via fresh human collection, cross-domain code, or objective external verification (*Verified / Grounded Expansion*), or left raw and unfiltered (*Uncurated Expansion*).

![Figure 1: Taxonomy of Data-Constrained Language Model Regimes](figures/figure1_taxonomy.svg)

Crossing these two independent axes yields four clean operating quadrants (ordered left-to-right, top-to-bottom):
* **Q1 (Human Anchor Preserved + Verified/Grounded Expansion):** Single-epoch fresh scaling (Hoffmann et al., 2022), code-mixed repetition (Muennighoff et al., 2023), and verified synthetic accumulation. Preserves bounded perplexity and high factual accuracy; however, as our Experiment 2 demonstrates (**Q1***), naive rejection filtering still narrows rare-tail coverage unless paired with diversity-balanced sampling.
* **Q2 (Human Anchor Preserved + Uncurated Expansion — Bounded Degradation):** High-epoch repetition past its plateau (Muennighoff et al., 2023) and raw synthetic accumulation (Gerstgrasser et al., 2024; Dohmatob et al., 2025). The human anchor prevents unbounded divergence, but test loss hits a memorization plateau or error floor.
* **Q3 (Human Anchor Replaced + Verified/Grounded Expansion — High Precision, Narrow Mode Collapse):** Verified synthetic corpora trained without retaining original human text (cf. constrained synthetic domains such as Eldan & Li, 2023). Outputs achieve very high validity within verifier rules, yet severe tail-diversity collapse still drives full-distribution perplexity upward.
* **Q4 (Human Anchor Replaced + Uncurated Expansion — Unbounded Divergence):** Pure recursive replacement ("Curse of Recursion"; Shumailov et al., 2024). Sampling prunes rare tails and compounds errors until both factual validity and perplexity collapse.

---

## 3. Methodology

To test repetition and all four synthetic taxonomy quadrants under strictly controlled, reproducible compute budgets without confounding architectural or preprocessing differences, we built a deterministic pure-NumPy experimental testbed (`experiment/run_experiment.py`).

### 3.1 Controlled Zipfian Language Corpus and External Verifier
We construct a deterministic ground-truth structured language (`world_seed = 2026`, vocabulary size V = 64 tokens) capturing two core properties of natural language: (1) a heavy-tailed Zipfian entity distribution and (2) objectively verifiable factual rules. Each sequence has length 6 (`<BOS> Entity "is" Attribute Context <EOS>`), producing 5 next-token prediction targets per sequence. Twenty entities are divided into 10 high-frequency **head entities** and 10 low-frequency **rare tail entities** following rank probability proportional to rank^(-1.35), yielding an analytical Zipfian probability split of **89.39% head / 10.61% tail** (realized on our fixed held-out test set as **88.67% head / 11.33% tail**). Each entity maps validly to 2 specific attributes and 2 specific contexts (with a 75/25 stochastic preference so true entropy stays strictly positive) plus a realistic 3% human-corpus noise rate.

This yields an exact ground-truth factual validity ceiling of **94.73%** on our fixed, untouched **held-out test set of 1,500 fresh sequences (7,500 token predictions)**, paired with an objective rule verifier checking syntax and `(Entity, Attribute, Context)` validity. For all data-constrained runs, the unique human training set is capped at **U = 400 sequences (2,000 unique token transitions)**.

### 3.2 Model Architecture and Dense-Matrix FLOPs Accounting
All runs train an identical 3-token-context autoregressive neural language model: a 64 × 16 embedding table (1,024 parameters), a 48 × 64 tanh hidden layer with bias (3,136 parameters), and a 64 × 64 softmax output layer with bias (4,160 parameters), totaling **N = 8,320 trainable parameters**. Every model uses identical Adam hyperparameters (learning rate 0.012, batch size 64, weight decay 1e-4) minimizing cross-entropy loss (nats/token).

From a computer-architecture perspective, we account explicitly for dense matrix-multiplication (GEMM) FLOPs (excluding minor elementwise activation/optimizer overhead): one forward token pass requires **14,336 dense FLOPs** (`2 × [48×64 + 64×64]`), and one training token pass (forward + backward) requires **43,008 dense FLOPs** (`3×` inference). Our script logs `train_mflops` and autoregressive candidate-generation `infer_mflops` per generation directly to CSV and JSON.

### 3.3 Experimental Suites, Baselines, Controls, and Evaluation Metrics
Every condition runs across **five fixed random seeds (`42, 101, 202, 303, 404`)**, reporting Mean ± Standard Deviation (SD). Within each experiment, compared models receive identical gradient steps and evaluate on the same 1,500-sequence test set:

* **Experiment 1A (Compute-Matched Repetition vs. Fresh-Data Oracle):** Sweeps compute across 1, 2, 4, 8, 16, and 32 epoch-equivalents (31 to 1,000 gradient steps; 85.3 to 2,752.5 MFLOPs). Capped Multi-Epoch Repetition reuses the fixed U = 400 corpus, while the Fresh-Data Baseline receives `400 × E` unique fresh sequences for 1 epoch at identical gradient steps.
* **Experiment 1B (Corpus-Size Sensitivity):** Sweeps epochs 1–32 across U = 200, 400 (sharing exact Exp. 1A runs for consistency), and 800 unique sequences.
* **Experiment 2 (Full 2×2 Factorial Recursive Synthetic Regimes, g = 0 to 8):** Starting from a shared human-trained Generation 0 model (U = 400, 250 steps, 688.13 MFLOPs), each generation samples 400 synthetic sequences (temperature 1.0) and trains the next model for an identical 250-step budget (688.13 training MFLOPs/gen) across all four taxonomy quadrants: **Q4 (Synthetic Replacement)**, **Q2 (Raw Accumulation)**, **Q3 (Verified Replacement)**, and **Q1* (Verified Accumulation)**, tracking exact candidate generation counts and inference MFLOPs.
* **Experiment 3 (Contamination Fraction Sensitivity):** Trains a separate fixed human-data generator (U = 300 real sequences, 160 steps, `seed + 55`) per seed, mixes 0%, 1%, 5%, 20%, 50%, and 100% of its raw synthetic outputs into a 1,200-sequence dataset, and trains downstream models from paired initializations (`seed + 999`) for 400 steps to test small-fraction contamination sensitivity (Dohmatob et al., 2025).

We report five metrics: (1) **Held-out Test Loss (nats/token) & Perplexity (`exp(loss)`)**; (2) **Generalization Gap** (`Test Loss − Training Loss`); (3) **Factual Validity (%)** of 500 generated outputs; (4) **Rare Tail Coverage (%)** (fraction of the 10 rare tail entities generated); and (5) **Continuous Rare Tail Mass (%)** (share of generated sequences featuring any rare tail entity, ground-truth baseline 11.33%).

---

## 4. Experimental Results

The complete 5-seed experimental suite executed deterministically in 56.24 seconds on CPU, saving raw per-seed logs to `experiment/results_*.csv` and aggregated statistics to `experiment/summary_metrics.json`.

### 4.1 Multi-Epoch Repetition vs. Fresh-Data Baseline (Experiments 1A & 1B)
Table 2 and Figure 2 present compute-matched results for Capped Multi-Epoch Repetition (U = 400) versus the single-epoch Fresh-Data Baseline.

#### Table 2: Compute-Matched Multi-Epoch Repetition (U = 400) vs. Fresh-Data Baseline (Mean ± SD, n = 5 Seeds)

| Epochs (Train MFLOPs) | Fresh Test Loss (nats) | Fresh Test PPL | Rep. Train Loss (nats) | Rep. Test Loss (nats) | Rep. Test PPL | Rep. Gen. Gap (nats) | Rep. Factual Validity (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 (85.3)** | 1.102 ± 0.025 | 3.011 ± 0.075 | 1.029 ± 0.052 | 1.102 ± 0.029 | 3.010 ± 0.087 | +0.072 ± 0.072 | 45.6 ± 8.4% |
| **2 (170.7)** | 0.937 ± 0.017 | 2.551 ± 0.043 | 0.848 ± 0.032 | 0.952 ± 0.037 | 2.591 ± 0.095 | +0.104 ± 0.061 | 69.8 ± 6.2% |
| **4 (344.1)** | 0.841 ± 0.010 | 2.319 ± 0.024 | 0.751 ± 0.043 | 0.877 ± 0.016 | 2.404 ± 0.037 | +0.126 ± 0.052 | 82.4 ± 2.7% |
| **8 (688.1)** | 0.822 ± 0.009 | 2.274 ± 0.021 | 0.715 ± 0.032 | 0.853 ± 0.024 | 2.347 ± 0.057 | +0.138 ± 0.049 | 89.0 ± 1.7% |
| **16 (1376.3)** | 0.794 ± 0.005 | 2.213 ± 0.011 | 0.700 ± 0.036 | 0.853 ± 0.020 | 2.347 ± 0.047 | +0.153 ± 0.052 | 90.4 ± 1.7% |
| **32 (2752.5)** | 0.792 ± 0.012 | 2.208 ± 0.026 | 0.697 ± 0.034 | 0.854 ± 0.020 | 2.349 ± 0.048 | +0.156 ± 0.050 | 92.2 ± 1.2% |

![Figure 2: Multi-Epoch Repetition vs. Fresh Baseline and Dataset Size Sensitivity](figures/figure2_repetition_empirical.png)

Three empirical patterns stand out:
1. **Early Parity Through 4 Epochs:** Through 4 epochs (344.1 MFLOPs), capped repetition closely tracks fresh-data perplexity (2.404 ± 0.037 vs. 2.319 ± 0.024) and matches fresh-data factual validity (82.4 ± 2.7% vs. 81.2 ± 2.0%), aligning with Muennighoff et al.'s (2023) 4-epoch threshold.
2. **Memorization Plateau and Deceptive Training Loss:** By epoch 8 (688.1 MFLOPs), capped repetition reaches its test-loss floor (0.853 nats) and yields zero test improvement across epochs 16 (0.853) and 32 (0.854), while the Fresh-Data Baseline continues dropping to 0.792 nats (perplexity 2.208). Meanwhile, repetition's *training loss* drops steadily from 1.029 to 0.697 nats, pushing the generalization gap from +0.072 to +0.138 nats at epoch 8 (1.91×) and +0.156 nats at epoch 32 (2.17×—over 12× larger than the fresh baseline's +0.013 nats gap).
3. **Corpus-Size Sensitivity (Exp. 1B, Figure 2B):** Halving the unique corpus to U = 200 worsens test loss (plateauing around 0.928 ± 0.050 at epoch 16, with a slight upward drift to 0.939 ± 0.054 at epoch 32 within ±1 SD noise) and expands the generalization gap to +0.249 nats. Doubling to U = 800 compresses the gap to +0.067 nats and lowers test loss to 0.803 nats.

### 4.2 Full 2×2 Factorial Recursive Synthetic Regimes (Experiment 2)
Table 3 and Figure 3 report results across all four quadrants of Figure 1 over eight recursive generations (250 training steps = 688.13 train MFLOPs per generation).

#### Table 3: Full 2×2 Factorial Recursive Synthetic Regimes Across Generations (Mean ± SD, n = 5 Seeds)

| Regime (Quadrant) | Gen. | Test PPL (↓) | Factual Validity (%) (↑) | Tail Mass (%) | Tail Coverage (%) (↑) | Infer / Total MFLOPs (Accept %) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shared Baseline** | **0** | 2.343 ± 0.042 | 87.5 ± 4.0% | 13.4 ± 3.3% | 92.0 ± 13.0% | 0.0 / 688.1 (Human only) |
| **Synthetic Replacement (Q4)** | **2** | 2.946 ± 0.111 | 78.6 ± 3.2% | 13.3 ± 3.0% | 84.0 ± 13.4% | 28.7 / 716.8 (100%) |
| **Synthetic Replacement (Q4)** | **4** | 3.669 ± 0.224 | 75.2 ± 3.1% | 16.4 ± 7.6% | 72.0 ± 4.5% | 28.7 / 716.8 (100%) |
| **Synthetic Replacement (Q4)** | **8** | **5.957 ± 1.002** | **66.3 ± 6.6%** | **9.9 ± 2.1%** | **60.0 ± 12.2%** | 28.7 / 716.8 (100%) |
| **Verified Replacement (Q3)** | **2** | 3.107 ± 0.115 | 95.3 ± 1.2% | 11.6 ± 1.6% | 70.0 ± 7.1% | 30.5 / 718.6 (94.0%) |
| **Verified Replacement (Q3)** | **4** | 3.781 ± 0.286 | 96.3 ± 1.3% | 7.6 ± 1.9% | 48.0 ± 8.4% | 30.1 / 718.2 (95.4%) |
| **Verified Replacement (Q3)** | **8** | **6.532 ± 1.189** | **98.0 ± 0.8%** | **4.9 ± 3.6%** | **30.0 ± 14.1%** | 29.2 / 717.3 (98.3%) |
| **Raw Accumulation (Q2)** | **2** | 2.483 ± 0.110 | 84.3 ± 2.6% | 11.3 ± 2.2% | 92.0 ± 13.0% | 28.7 / 716.8 (100%) |
| **Raw Accumulation (Q2)** | **4** | 2.518 ± 0.064 | 76.6 ± 5.5% | 10.4 ± 5.0% | 88.0 ± 16.4% | 28.7 / 716.8 (100%) |
| **Raw Accumulation (Q2)** | **8** | **2.560 ± 0.085** | **74.6 ± 2.8%** | **10.2 ± 3.2%** | **94.0 ± 8.9%** | 28.7 / 716.8 (100%) |
| **Verified Accumulation (Q1*)** | **2** | 2.462 ± 0.031 | 91.2 ± 2.5% | 9.7 ± 2.3% | 84.0 ± 5.5% | 32.0 / 720.1 (89.8%) |
| **Verified Accumulation (Q1*)** | **4** | 2.464 ± 0.037 | 91.0 ± 3.3% | 9.5 ± 2.1% | 80.0 ± 12.2% | 31.4 / 719.6 (91.2%) |
| **Verified Accumulation (Q1*)** | **8** | **2.503 ± 0.030** | **93.2 ± 1.5%** | **8.4 ± 2.1%** | **76.0 ± 8.9%** | 30.9 / 719.0 (92.8%) |

![Figure 3: Full 2x2 Recursive Synthetic Perplexity, Factual Validity, and Tail Coverage](figures/figure3_synthetic_empirical.png)

Testing the full 2×2 factorial matrix reveals four decisive findings:
1. **Q4 (Synthetic Replacement) Collapses Across All Metrics:** Discarding human text drives held-out perplexity from 2.343 to 5.957 ± 1.002 by Gen 8, drops factual validity to 66.3 ± 6.6%, and cuts rare tail coverage from 92.0% to 60.0%, reproducing Shumailov et al. (2024).
2. **Q3 (Verified Replacement) Exposes "High-Precision Mode Collapse":** Crucially, adding a perfect rule verifier *without* retaining human data does **not** prevent collapse. Although factual validity climbs steadily to **98.0 ± 0.8%** (even exceeding the noisy 94.7% human corpus), **held-out test perplexity still diverges to 6.532 ± 1.189**, rare tail mass plunges by nearly two-thirds (13.4% → **4.9 ± 3.6%**), and rare tail coverage collapses to **30.0 ± 14.1%**—worse diversity collapse than unverified Q4! Because the verifier rejects harder rare-entity outputs more frequently, unanchored recursive verification rapidly concentrates probability mass onto a narrow subset of easy head facts.
3. **Q2 (Raw Accumulation) Preserves Tails but Erodes Precision:** Keeping the original 400 human sequences bounds perplexity at 2.560 ± 0.085 and maintains rare tail diversity (94.0 ± 8.9% coverage; 10.2 ± 3.2% tail mass), confirming Gerstgrasser et al. (2024), yet raw synthetic errors degrade factual validity by 12.9 percentage points (87.5% → 74.6%).
4. **Q1* (Verified Accumulation) Achieves the Best Joint Balance—With Mild Tail Narrowing:** Combining human retention and verification yields the **lowest synthetic perplexity (2.503 ± 0.030)** while lifting factual validity overall from 87.5% to **93.2 ± 1.5%** (with minor non-monotonic fluctuations at Gen 4 and Gen 7)—beating Raw Accumulation by **+18.6 percentage points**. Still, verifier survivorship bias reduces rare tail coverage to 76.0 ± 8.9% (tail mass 8.4 ± 2.1%) relative to Raw Accumulation (94.0% / 10.2%). Candidate-generation rejection adds **+7.2% to +14.1%** extra generation calls across Gens 1–8 (peaking at 456.2 candidates at Gen 1 [87.8% accept], dipping to 428.8 at Gen 6 [93.3% accept], and ending at 431.2 at Gen 8 [92.8% accept]), corresponding to **30.7–32.7 inference MFLOPs** (~4.5% of per-generation dense FLOPs, or only +0.3% to +0.6% above unverified generation's 28.7 MFLOPs because acceptance rates exceed 87%).

### 4.3 Contamination Sensitivity Sweep (Experiment 3)
Table 4 summarizes our paired-initialization contamination sweep across 0% to 100% raw synthetic data (1,200 sequences, 400 training steps).

#### Table 4: Synthetic Contamination Fraction Sweep (Mean ± SD, n = 5 Seeds)

| Uncurated Synthetic Share (%) | Held-Out Test Loss (nats) | Held-Out Test PPL (↓) | Factual Validity (%) (↑) |
| :---: | :---: | :---: | :---: |
| **0% (Pure Real)** | 0.809 ± 0.012 | 2.245 ± 0.026 | 89.3 ± 2.8% |
| **1%** | 0.806 ± 0.012 | 2.240 ± 0.027 | 89.3 ± 1.6% |
| **5%** | 0.811 ± 0.015 | 2.251 ± 0.035 | 88.7 ± 2.4% |
| **20%** | 0.823 ± 0.014 | 2.276 ± 0.033 | 86.9 ± 3.4% |
| **50%** | 0.845 ± 0.006 | 2.328 ± 0.014 | 83.6 ± 1.8% |
| **100% (Pure Synthetic)** | 0.971 ± 0.051 | 2.645 ± 0.135 | 82.3 ± 2.3% |

At 8,320 parameters, 1% contamination shows no measurable penalty (−0.005 PPL, well within ±0.027 SD), whereas consistent degradation emerges by 20% to 50% (+0.031 to +0.083 PPL; factual validity drops to 83.6 ± 1.8%) and spikes sharply at 100% (2.645 ± 0.135 PPL).

---

## 5. Discussion, Limitations, and Conclusion

### 5.1 Interpreting the Trade-Offs: Which Workaround Helps Most?
Synthesizing our full 2×2 empirical results with large-scale literature yields four concrete engineering insights:

1. **Before hitting the memorization plateau, Multi-Epoch Repetition outperforms uncurated synthetic augmentation at lower total FLOPs.** A single 8-epoch repetition run (250 steps, 688.1 MFLOPs total) reached **2.347 test perplexity, 89.0% factual validity, and 90.0% tail coverage** with zero inference generation cost. By comparison, even after spending 8× more cumulative training compute across 8 recursive generations (2,000 cumulative training steps plus 229.4 cumulative generation MFLOPs for Q2, and up to 251.7 MFLOPs across verified synthetic regimes), Raw Accumulation (Q2) ended worse on both perplexity (2.560) and factual validity (74.6%).
2. **Neither Human Retention nor Verification works alone.** Our 2×2 factorial experiment isolates why both axes of Figure 1 are indispensable: **Human Retention without Verification (Q2)** preserves tail diversity (94.0%) and bounds perplexity (2.560) but lets factual accuracy erode (−12.9 pp). Conversely, **Verification without Human Retention (Q3)** achieves 98.0% factual accuracy but triggers catastrophic mode collapse (30.0% tail coverage; 6.532 perplexity). Only combining both (**Q1***) simultaneously preserves bounded perplexity (2.503) and high factual validity (93.2%).
3. **Naive verification induces survivorship bias against rare knowledge.** Even with human data retained (**Q1***), rejection filtering narrowed rare tail coverage from 94.0% (Q2) to 76.0% (tail mass 10.2% → 8.4%) because harder rare facts failed verification more often. In real-world domains where verifier pass rates are far lower than our 88–93% (e.g., complex coding or formal math proofs), both inference FLOPs overhead and survivorship narrowing grow dramatically—requiring **diversity-aware or tail-stratified verified sampling**.
4. **Architectural pathways beyond the data wall:** Breaking past both the repetition plateau and synthetic ceilings motivates combining three complementary frontier strategies: cross-domain data mixing such as Python code (Muennighoff et al., 2023), diversity-balanced verifiable synthetic generation anchored in real human data, and shifting compute from pre-training token volume toward **test-time inference compute** (Snell et al., 2024).

### 5.2 Limitations
Four explicit boundaries govern how far these conclusions generalize:
1. **Model and Corpus Scale:** Our 8,320-parameter feedforward LM and 64-token Zipfian language isolate retention, repetition, and verification dynamics cleanly on CPU, but do not capture self-attention, in-context learning, or open-domain natural language semantics. Notably, Experiment 3 found 1% contamination indistinguishable from noise at 8.3K parameters, whereas Dohmatob et al. (2025) prove asymptotic scaling-exponent shifts at large scale.
2. **Oracle Verifier Idealization:** Our rule verifier had 100% precision on valid factual tuples and ~88–98% acceptance. Real automated verifiers (unit test suites or reward models) are imperfect, prone to reward hacking, and often incur far higher rejection FLOPs.
3. **Hyperparameter Scope:** We fixed architecture, learning rate, weight decay, and sampling temperature (T = 1.0); lower temperatures would accelerate variance collapse, while stronger regularization or deduplication could shift the memorization plateau.
4. **Non-Extrapolation of Absolute Cutoffs:** Specific numeric thresholds measured here (e.g., epoch-8 plateau for U = 400) reflect this benchmark scale rather than universal constants for billion-parameter LLMs; only the structural relationships and directional trade-offs generalize.

### 5.3 Conclusion
When unique human training data is capped, model quality is governed jointly by **human data retention** and **expansion verification**. Within its safe epoch budget, multi-epoch repetition of real human text outperforms raw synthetic loops in perplexity, factual validity, rare-tail retention, and total FLOPs efficiency. Beyond the repetition plateau, our full 2×2 factorial experiment proves that synthetic scaling requires **both** permanent human data retention (to prevent unbounded perplexity and tail collapse, as seen in Q3 and Q4) **and** objective external verification (to halt factual accuracy erosion, as seen in Q2)—paired with diversity-aware sampling to prevent verifier survivorship bias from erasing rare knowledge.

---

## 6. Declarations and Reproducibility

### Declaration of Generative AI and AI-Assisted Technologies
The author used **Google Gemini (Gemini 4 Neon via the Antigravity IDE assistant)** to brainstorm the controlled experimental design, draft and debug the pure-NumPy experiment and Matplotlib plotting scripts, refine clarity and academic prose, and check bibliographic metadata. The author independently verified every cited paper against its primary arXiv/publisher record, reviewed and executed the deterministic Python simulation (`experiment/run_experiment.py`), inspected all generated CSV outputs and figures, and verified every reported numerical statistic, table, and conclusion in this manuscript.

### Reproducibility Package and Audit Trail
All source code, raw experimental measurements, aggregated statistics, figures, and companion terminology definitions are packaged in the accompanying reproducibility folder (`experiment/` and `figures/`), ready for reviewer access via public GitHub repository: `[Insert GitHub Repository URL before Platon PDF upload — local package complete in experiment/]`.
* **Source Code & Dependencies:** `experiment/run_experiment.py` (deterministic 5-seed full 2×2 script, runtime ~56 s on standard CPU), `experiment/requirements.txt` (`numpy>=1.24.0`, `matplotlib>=3.8.0`), and `experiment/README.md`.
* **Raw Measurements & Aggregated Audit Files:** `experiment/results_exp1_repetition.csv`, `experiment/results_exp1_sensitivity.csv`, `experiment/results_exp2_synthetic.csv`, `experiment/results_exp3_contamination.csv`, and `experiment/summary_metrics.json` (all generations `0–8` and dense-matrix MFLOPs logged).
* **Figures & Companion Glossary:** `figures/figure1_taxonomy.svg`, `figures/figure2_repetition_empirical.png`, `figures/figure3_synthetic_empirical.png`, and `glossary.md`.

---

## References

Dohmatob, E., Feng, Y., Subramonian, A., & Kempe, J. (2025). Strong model collapse. In *The Thirteenth International Conference on Learning Representations (ICLR 2025)* [Spotlight; preprint arXiv:2410.04840]. https://arxiv.org/abs/2410.04840

Eldan, R., & Li, Y. (2023). TinyStories: How small can language models be and still speak coherent English? *arXiv preprint arXiv:2305.07759*. https://arxiv.org/abs/2305.07759

Gerstgrasser, M., Schaeffer, R., Dey, A., Rafailov, R., Sleight, H., Hughes, J., Korbak, T., Agrawal, R., Pai, D., Gromov, A., Roberts, D. A., Yang, D., Donoho, D. L., & Koyejo, S. (2024). Is model collapse inevitable? Breaking the curse of recursion by accumulating real and synthetic data. In *First Conference on Language Modeling (COLM 2024)* [arXiv:2404.01413]. https://arxiv.org/abs/2404.01413

Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., de Las Casas, D., Hendricks, L. A., Welbl, J., Clark, A., Hennigan, T., Noland, E., Millican, K., van den Driessche, G., Damoc, B., Guy, A., Osindero, S., Simonyan, K., Elsen, E., ... Sifre, L. (2022). An empirical analysis of compute-optimal large language model training. In *Advances in Neural Information Processing Systems (NeurIPS 2022)*, 35, 30016–30030. https://arxiv.org/abs/2203.15556

Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J., & Amodei, D. (2020). Scaling laws for neural language models. *arXiv preprint arXiv:2001.08361*. https://arxiv.org/abs/2001.08361

Muennighoff, N., Rush, A. M., Barak, B., Le Scao, T., Piktus, A., Tazi, N., Pyysalo, S., Wolf, T., & Raffel, C. (2023). Scaling data-constrained language models. In *Advances in Neural Information Processing Systems (NeurIPS 2023)*, 36. https://arxiv.org/abs/2305.16264

Shumailov, I., Shumaylov, Z., Zhao, Y., Papernot, N., Anderson, R., & Gal, Y. (2024). AI models collapse when trained on recursively generated data. *Nature*, 631, 755–759. https://doi.org/10.1038/s41586-024-07566-y

Snell, C., Lee, J., Xu, K., & Kumar, A. (2024). Scaling LLM test-time compute optimally can be more effective than scaling model parameters. *arXiv preprint arXiv:2408.03314*. https://arxiv.org/abs/2408.03314

Villalobos, P., Ho, A., Sevilla, J., Besiroglu, T., Heim, L., & Hobbhahn, M. (2024). Position: Will we run out of data? Limits of LLM scaling based on human-generated data. In *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*, *Proceedings of Machine Learning Research (PMLR)*, 235, 49523–49544. https://proceedings.mlr.press/v235/villalobos24a.html
