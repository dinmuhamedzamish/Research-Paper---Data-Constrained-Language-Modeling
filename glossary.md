# Glossary: Key Terminology & Definitions

This companion glossary establishes clear definitions for the core machine learning and experimental terms used in *Data-Constrained Language Modeling: Controlled Empirical Comparison of Multi-Epoch Repetition Versus Synthetic Data Augmentation* (Dinmukhamed Zamish, Student ID: 77262).

---

### 1. Training Regimes & Data Dynamics

* **Data-Constrained Regime (Data Scarcity):**  
  A training scenario where available computing power (FLOPs) exceeds the supply of unique, high-quality human text. In this regime, compute-optimal scaling rules (such as Chinchilla's guideline of roughly 20 unique tokens per model parameter, scaling parameters and tokens at equal 1:1 exponents) cannot be met using single-epoch human text alone.
* **Epoch:**  
  One complete pass through an entire training dataset. If a capped dataset contains 400 unique sequences, training for 1 epoch processes 400 sequences; training for 16 epochs processes 6,400 sequence updates (repeating the same 400 sequences 16 times).
* **Multi-Epoch Repetition:**  
  Re-running training over a fixed, capped human dataset across multiple epochs.

---

### 2. Synthetic Data Paradigms

* **Synthetic Data Augmentation:**  
  Expanding a limited dataset by sampling artificial text from an existing generative model.
* **Synthetic Data Accumulation (Real Data + Synthetic Data):**  
  A retraining policy that permanently keeps the original human dataset and appends successive generations of AI-generated text into one growing training pool.
* **Synthetic Data Replacement (Synthetic Only):**  
  A recursive retraining policy where each new model generation trains *exclusively* on outputs sampled from the previous model, discarding earlier human data.
* **Verified Synthetic Accumulation (Q1* — Execution / Rule Filtering with Anchor):**  
  An accumulation workflow where an objective external verifier (e.g., a compiler, unit test, proof checker, or ground-truth grammar checker) discards invalid AI outputs before appending valid ones alongside the permanent human corpus.
* **Verified Synthetic Replacement (Q3 — Filtered Replacement Without Anchor):**  
  A recursive workflow that applies an external verifier to discard invalid synthetic outputs but discards the original human dataset, yielding high factual validity alongside severe rare-tail diversity collapse ("High-Precision Mode Collapse").

---

### 3. Model Failure Modes & Evaluation Metrics

* **Model Collapse (Unbounded Divergence):**  
  A degenerative spiral occurring under recursive synthetic replacement where sampling noise compounds across generations, erasing rare tail knowledge and causing held-out test perplexity to diverge.
* **Bounded Degradation (Error Ceiling / Plateau):**  
  A regime where held-out test error stops improving and flattens at a finite limit (either due to rote memorization in high-epoch repetition or Strong Model Collapse under uncurated synthetic accumulation), while outputs remain broadly fluent.
* **Cross-Entropy Loss & Perplexity:**  
  *Loss* (measured in nats per token) is an error score where lower values mean more accurate next-token predictions. *Perplexity* equals exp(loss): a perplexity of 1.0 indicates perfect certainty, while higher values indicate greater prediction error.
* **Training Loss vs. Held-Out Test Loss (Generalization Gap):**  
  *Training loss* measures error on data the model already studied; *held-out test loss* measures error on a separate, untouched test set. Their difference (`Test Loss − Training Loss`) is the **generalization gap**—a direct quantitative indicator of flashcard-like memorization.
* **Tail Coverage & Tail Mass (%):**  
  Measures what percentage of rare, low-frequency facts ("tail entities") from the true Zipfian language distribution still appear in a model's generated outputs.
* **FLOPs (Floating-Point Operations):**  
  A hardware-independent measure of total arithmetic computation used during training (forward + backward passes) and synthetic data generation (autoregressive inference passes).
