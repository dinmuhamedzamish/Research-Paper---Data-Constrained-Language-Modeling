"""
Controlled Data-Constrained Neural Language Model Experiment
==========================================================
Student Research Challenge 2026/27 — Architecture of Computers (Vistula University)
Author: Dinmukhamed Zamish (Student ID: 77262)

Reproducible pure-NumPy experiment comparing:
  1. Multi-epoch repetition of capped human text vs. compute-matched fresh-data baseline
     (including sensitivity across unique dataset budgets U = 200, 400, 800).
  2. Full 2x2 factorial test of recursive synthetic regimes across 8 generations
     under identical per-generation training compute (250 gradient steps / gen):
     - Q4: Synthetic Replacement (Uncurated, Human Discarded — Shumailov et al., 2024)
     - Q2: Raw Synthetic Accumulation (Uncurated, Human Retained — Gerstgrasser et al., 2024)
     - Q3: Verified Synthetic Replacement (Verifier-Filtered, Human Discarded)
     - Q1*: Verified Synthetic Accumulation (Verifier-Filtered, Human Retained)
  3. Contamination sensitivity sweep (0%, 1%, 5%, 20%, 50%, 100% uncurated synthetic mix).

Outputs:
  - experiment/results_exp1_repetition.csv
  - experiment/results_exp1_sensitivity.csv
  - experiment/results_exp2_synthetic.csv
  - experiment/results_exp3_contamination.csv
  - experiment/summary_metrics.json
  - figures/figure2_repetition_empirical.png
  - figures/figure3_synthetic_empirical.png
"""

from __future__ import annotations

import csv
import json
import os
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# 1. Deterministic Zipfian Structured Language (Ground-Truth World)
# ---------------------------------------------------------------------------
# Vocabulary layout (V = 64 tokens):
#   0: <PAD>, 1: <BOS>, 2: <EOS>, 3: "is"
#   4..23:  20 Entities   (4..13 = 10 Head Entities, 14..23 = 10 Rare Tail Entities)
#   24..43: 20 Attributes (each entity validly maps to 2 specific attributes)
#   44..63: 20 Contexts   (each entity validly maps to 2 specific contexts)
# Sequence format (length 6): [<BOS>, Entity, "is", Attribute, Context, <EOS>]

VOCAB_SIZE = 64
PAD_ID, BOS_ID, EOS_ID, IS_ID = 0, 1, 2, 3
ENT_START, ENT_COUNT = 4, 20
ATTR_START, ATTR_COUNT = 24, 20
CTX_START, CTX_COUNT = 44, 20
HEAD_ENT_IDS = np.arange(ENT_START, ENT_START + 10)
TAIL_ENT_IDS = np.arange(ENT_START + 10, ENT_START + 20)

# Dense-matrix FLOPs per token pass (GEMM operations only: 2*M*N per multiply-add)
# Forward: 2 * (48*64 + 64*64) = 14,336 FLOPs/token
# Train (forward + backward): 3 * forward = 43,008 FLOPs/token
DENSE_FWD_FLOPS_PER_TOKEN = 2 * (48 * 64 + 64 * 64)
DENSE_TRAIN_FLOPS_PER_TOKEN = 3 * DENSE_FWD_FLOPS_PER_TOKEN


class GroundTruthWorld:
    """Controlled Zipfian language with verifiable factual rules and known tail distribution."""

    def __init__(self, world_seed: int = 2026):
        rng = np.random.default_rng(world_seed)
        # Analytical Zipfian entity probabilities (exponent 1.35): ~89.4% head mass / ~10.6% tail mass
        ranks = np.arange(1, ENT_COUNT + 1, dtype=np.float64)
        raw_probs = 1.0 / (ranks ** 1.35)
        self.ent_probs = raw_probs / raw_probs.sum()
        self.analytical_head_mass_pct = 100.0 * float(self.ent_probs[:10].sum())
        self.analytical_tail_mass_pct = 100.0 * float(self.ent_probs[10:].sum())

        self.valid_attrs: Dict[int, Tuple[int, int]] = {}
        self.valid_ctxs: Dict[int, Tuple[int, int]] = {}
        perm_a = rng.permutation(ATTR_COUNT)
        perm_c = rng.permutation(CTX_COUNT)
        for idx in range(ENT_COUNT):
            e_id = ENT_START + idx
            a1 = ATTR_START + int(perm_a[idx])
            a2 = ATTR_START + int(perm_a[(idx + 1) % ATTR_COUNT])
            c1 = CTX_START + int(perm_c[idx])
            c2 = CTX_START + int(perm_c[(idx + 3) % CTX_COUNT])
            self.valid_attrs[e_id] = (a1, a2)
            self.valid_ctxs[e_id] = (c1, c2)

        self.noise_rate = 0.03

    def sample_sequences(self, n: int, rng: np.random.Generator) -> np.ndarray:
        seqs = np.empty((n, 6), dtype=np.int32)
        seqs[:, 0] = BOS_ID
        seqs[:, 2] = IS_ID
        seqs[:, 5] = EOS_ID

        ent_choices = rng.choice(ENT_COUNT, size=n, p=self.ent_probs) + ENT_START
        seqs[:, 1] = ent_choices

        u_a = rng.random(n)
        u_c = rng.random(n)
        u_noise_a = rng.random(n)
        u_noise_c = rng.random(n)
        rand_a = rng.integers(ATTR_START, ATTR_START + ATTR_COUNT, size=n)
        rand_c = rng.integers(CTX_START, CTX_START + CTX_COUNT, size=n)

        for i in range(n):
            e = int(ent_choices[i])
            a1, a2 = self.valid_attrs[e]
            c1, c2 = self.valid_ctxs[e]
            seqs[i, 3] = rand_a[i] if u_noise_a[i] < self.noise_rate else (a1 if u_a[i] < 0.75 else a2)
            seqs[i, 4] = rand_c[i] if u_noise_c[i] < self.noise_rate else (c1 if u_c[i] < 0.75 else c2)
        return seqs

    def is_valid_sequence(self, seq: np.ndarray) -> bool:
        if seq[0] != BOS_ID or seq[2] != IS_ID or seq[5] != EOS_ID:
            return False
        e, a, c = int(seq[1]), int(seq[3]), int(seq[4])
        if e not in self.valid_attrs:
            return False
        return (a in self.valid_attrs[e]) and (c in self.valid_ctxs[e])

    def evaluate_samples(self, seqs: np.ndarray) -> Tuple[float, float, float]:
        valid = sum(1 for s in seqs if self.is_valid_sequence(s))
        validity_pct = 100.0 * valid / len(seqs)
        ents = seqs[:, 1]
        tail_mask = (ents >= ENT_START + 10) & (ents < ENT_START + 20)
        tail_mass_pct = 100.0 * float(np.mean(tail_mask))
        unique_tails = len(set(int(x) for x in ents[tail_mask]))
        tail_cov_pct = 100.0 * unique_tails / len(TAIL_ENT_IDS)
        return validity_pct, tail_mass_pct, tail_cov_pct


def sequences_to_xy(seqs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    padded = np.pad(seqs, ((0, 0), (2, 0)), constant_values=PAD_ID)
    xs, ys = [], []
    for t in range(1, 6):
        xs.append(padded[:, t - 1 : t + 2])
        ys.append(seqs[:, t])
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


# ---------------------------------------------------------------------------
# 2. Pure-NumPy Autoregressive Neural Language Model (N = 8,320 params)
# ---------------------------------------------------------------------------
class TinyNeuralLM:
    def __init__(self, seed: int, emb_dim: int = 16, hidden_dim: int = 64, lr: float = 0.012, weight_decay: float = 1e-4):
        rng = np.random.default_rng(seed)
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.weight_decay = weight_decay

        self.E = rng.normal(0.0, 0.15, size=(VOCAB_SIZE, emb_dim))
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / (3 * emb_dim)), size=(3 * emb_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, VOCAB_SIZE))
        self.b2 = np.zeros(VOCAB_SIZE)

        self.params = ["E", "W1", "b1", "W2", "b2"]
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.step_count = 0
        self.train_tokens_processed = 0
        self.infer_tokens_processed = 0

    @property
    def num_params(self) -> int:
        return sum(getattr(self, k).size for k in self.params)

    def _forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        emb = self.E[X].reshape(X.shape[0], -1)
        h = np.tanh(emb @ self.W1 + self.b1)
        logits = h @ self.W2 + self.b2
        return emb, h, logits

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def cross_entropy_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        _, _, logits = self._forward(X)
        probs = self._softmax(logits)
        nll = -np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0))
        return float(np.mean(nll))

    def train_step(self, X_batch: np.ndarray, y_batch: np.ndarray) -> float:
        B = len(y_batch)
        emb, h, logits = self._forward(X_batch)
        probs = self._softmax(logits)
        loss = float(np.mean(-np.log(np.clip(probs[np.arange(B), y_batch], 1e-12, 1.0))))

        dlogits = probs
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B

        dW2 = h.T @ dlogits + self.weight_decay * self.W2
        db2 = np.sum(dlogits, axis=0)
        dh = dlogits @ self.W2.T
        dz1 = dh * (1.0 - h * h)
        dW1 = emb.T @ dz1 + self.weight_decay * self.W1
        db1 = np.sum(dz1, axis=0)

        demb = (dz1 @ self.W1.T).reshape(B, 3, self.emb_dim)
        dE = np.zeros_like(self.E)
        np.add.at(dE, X_batch, demb)
        dE += self.weight_decay * self.E

        grads = {"E": dE, "W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
        self.step_count += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - beta1 ** self.step_count
        bc2 = 1.0 - beta2 ** self.step_count
        for k in self.params:
            g = grads[k]
            self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (g * g)
            setattr(self, k, getattr(self, k) - self.lr * (self.m[k] / bc1) / (np.sqrt(self.v[k] / bc2) + eps))

        self.train_tokens_processed += B
        return loss

    def fit_steps(self, X: np.ndarray, y: np.ndarray, total_steps: int, batch_size: int, rng: np.random.Generator) -> None:
        n = len(y)
        order = rng.permutation(n)
        ptr = 0
        for _ in range(total_steps):
            if ptr + batch_size > n:
                order = rng.permutation(n)
                ptr = 0
            idx = order[ptr : ptr + batch_size]
            ptr += batch_size
            self.train_step(X[idx], y[idx])

    def generate_sequences(self, n: int, rng: np.random.Generator, temperature: float = 1.0) -> np.ndarray:
        seqs = np.zeros((n, 6), dtype=np.int32)
        seqs[:, 0] = BOS_ID
        for t in range(1, 6):
            ctx = np.zeros((n, 3), dtype=np.int32)
            for k in range(3):
                src_pos = t - 3 + k
                ctx[:, k] = seqs[:, src_pos] if src_pos >= 0 else PAD_ID
            _, _, logits = self._forward(ctx)
            probs = self._softmax(logits / temperature)
            cdf = np.cumsum(probs, axis=1)
            cdf[:, -1] = 1.0
            sampled = (rng.random((n, 1)) < cdf).argmax(axis=1)
            seqs[:, t] = sampled
            self.infer_tokens_processed += n
        return seqs


# ---------------------------------------------------------------------------
# 3. Experiment Runners
# ---------------------------------------------------------------------------
def run_experiment_1(world: GroundTruthWorld, X_test: np.ndarray, y_test: np.ndarray, seeds: List[int]) -> Tuple[List[dict], List[dict]]:
    budgets = [1, 2, 4, 8, 16, 32]
    batch_size = 64
    u_main = 400
    rows_1a = []
    rows_1b = []

    print("[Exp 1A] Running Compute-Matched Repetition vs. Fresh-Data Baseline (5 seeds)...")
    for seed in seeds:
        capped_seqs = world.sample_sequences(u_main, np.random.default_rng(seed * 17 + 1))
        X_cap, y_cap = sequences_to_xy(capped_seqs)

        for E in budgets:
            total_steps = max(1, (u_main * 5 * E) // batch_size)

            m_rep = TinyNeuralLM(seed=seed)
            m_rep.fit_steps(X_cap, y_cap, total_steps=total_steps, batch_size=batch_size, rng=np.random.default_rng(seed + E))
            tr_loss_rep = m_rep.cross_entropy_loss(X_cap, y_cap)
            te_loss_rep = m_rep.cross_entropy_loss(X_test, y_test)
            samp_rep = m_rep.generate_sequences(500, rng=np.random.default_rng(seed * 100 + E))
            val_rep, tail_m_rep, tail_c_rep = world.evaluate_samples(samp_rep)
            train_mflops = (m_rep.train_tokens_processed * DENSE_TRAIN_FLOPS_PER_TOKEN) / 1e6

            rows_1a.append({
                "seed": seed,
                "regime": "multi_epoch_repetition",
                "unique_seqs": u_main,
                "epochs_equiv": E,
                "gradient_steps": total_steps,
                "train_mflops": round(train_mflops, 2),
                "train_loss": tr_loss_rep,
                "test_loss": te_loss_rep,
                "test_ppl": float(np.exp(te_loss_rep)),
                "gen_gap": te_loss_rep - tr_loss_rep,
                "factual_validity_pct": val_rep,
                "tail_mass_pct": tail_m_rep,
                "tail_coverage_pct": tail_c_rep,
            })

            # Reuse exact U=400 results in Exp 1B so Exp 1A and 1B are 100% consistent
            rows_1b.append({
                "seed": seed,
                "unique_seqs": u_main,
                "epochs": E,
                "gradient_steps": total_steps,
                "train_loss": tr_loss_rep,
                "test_loss": te_loss_rep,
                "test_ppl": float(np.exp(te_loss_rep)),
                "gen_gap": te_loss_rep - tr_loss_rep,
            })

            # Condition B: Fresh-Data 1-Epoch Oracle
            fresh_seqs = world.sample_sequences(u_main * E, np.random.default_rng(seed * 31 + E))
            X_fr, y_fr = sequences_to_xy(fresh_seqs)
            m_fr = TinyNeuralLM(seed=seed)
            m_fr.fit_steps(X_fr, y_fr, total_steps=total_steps, batch_size=batch_size, rng=np.random.default_rng(seed + E))
            X_fr_eval, y_fr_eval = sequences_to_xy(fresh_seqs[:400])
            tr_loss_fr = m_fr.cross_entropy_loss(X_fr_eval, y_fr_eval)
            te_loss_fr = m_fr.cross_entropy_loss(X_test, y_test)
            samp_fr = m_fr.generate_sequences(500, rng=np.random.default_rng(seed * 200 + E))
            val_fr, tail_m_fr, tail_c_fr = world.evaluate_samples(samp_fr)
            train_mflops_fr = (m_fr.train_tokens_processed * DENSE_TRAIN_FLOPS_PER_TOKEN) / 1e6

            rows_1a.append({
                "seed": seed,
                "regime": "fresh_data_baseline",
                "unique_seqs": u_main * E,
                "epochs_equiv": E,
                "gradient_steps": total_steps,
                "train_mflops": round(train_mflops_fr, 2),
                "train_loss": tr_loss_fr,
                "test_loss": te_loss_fr,
                "test_ppl": float(np.exp(te_loss_fr)),
                "gen_gap": te_loss_fr - tr_loss_fr,
                "factual_validity_pct": val_fr,
                "tail_mass_pct": tail_m_fr,
                "tail_coverage_pct": tail_c_fr,
            })

    print("[Exp 1B] Running Unique Dataset Size Sensitivity (U = 200, 800; U = 400 shared with Exp 1A)...")
    for u_size in [200, 800]:
        for seed in seeds:
            capped = world.sample_sequences(u_size, np.random.default_rng(seed * 19 + u_size))
            Xc, yc = sequences_to_xy(capped)
            for E in budgets:
                steps = max(1, (u_size * 5 * E) // batch_size)
                m = TinyNeuralLM(seed=seed)
                m.fit_steps(Xc, yc, total_steps=steps, batch_size=batch_size, rng=np.random.default_rng(seed + E))
                tr_l = m.cross_entropy_loss(Xc, yc)
                te_l = m.cross_entropy_loss(X_test, y_test)
                rows_1b.append({
                    "seed": seed,
                    "unique_seqs": u_size,
                    "epochs": E,
                    "gradient_steps": steps,
                    "train_loss": tr_l,
                    "test_loss": te_l,
                    "test_ppl": float(np.exp(te_l)),
                    "gen_gap": te_l - tr_l,
                })

    return rows_1a, rows_1b


def run_experiment_2(world: GroundTruthWorld, X_test: np.ndarray, y_test: np.ndarray, seeds: List[int]) -> List[dict]:
    """
    Exp 2: Complete 2x2 factorial test of recursive synthetic regimes across 8 generations (g = 0..8):
      1. synthetic_replacement  (Q4: Human Replaced + Uncurated)
      2. synthetic_accumulation (Q2: Human Preserved + Uncurated)
      3. verified_replacement   (Q3: Human Replaced + Verified)
      4. verified_accumulation  (Q1*: Human Preserved + Verified)
    """
    print("[Exp 2] Running Full 2x2 Recursive Synthetic Regimes across 8 generations (5 seeds)...")
    u_real = 400
    gen_per_round = 400
    n_gens = 8
    batch_size = 64
    steps_per_gen = (u_real * 5 * 8) // batch_size  # 250 steps/gen
    regimes = ["synthetic_replacement", "synthetic_accumulation", "verified_replacement", "verified_accumulation"]
    rows = []

    for seed in seeds:
        real_seqs = world.sample_sequences(u_real, np.random.default_rng(seed * 23 + 7))
        X_real, y_real = sequences_to_xy(real_seqs)

        m0 = TinyNeuralLM(seed=seed)
        m0.fit_steps(X_real, y_real, total_steps=steps_per_gen, batch_size=batch_size, rng=np.random.default_rng(seed))
        te0 = m0.cross_entropy_loss(X_test, y_test)
        s0 = m0.generate_sequences(500, rng=np.random.default_rng(seed * 500))
        val0, tm0, tc0 = world.evaluate_samples(s0)
        gen0_train_mflops = (m0.train_tokens_processed * DENSE_TRAIN_FLOPS_PER_TOKEN) / 1e6

        for regime in regimes:
            rows.append({
                "seed": seed,
                "regime": regime,
                "generation": 0,
                "pool_size": u_real,
                "train_steps": steps_per_gen,
                "gen_candidates_needed": 0,
                "verifier_accept_rate_pct": 100.0,
                "train_mflops_this_gen": round(gen0_train_mflops, 2),
                "infer_mflops_this_gen": 0.0,
                "total_mflops_this_gen": round(gen0_train_mflops, 2),
                "test_loss": te0,
                "test_ppl": float(np.exp(te0)),
                "factual_validity_pct": val0,
                "tail_mass_pct": tm0,
                "tail_coverage_pct": tc0,
            })

            prev_model = m0
            pool_seqs = real_seqs.copy()

            for g in range(1, n_gens + 1):
                rng_g = np.random.default_rng(seed * 1000 + g * 13 + len(regime) * 7)

                if regime in ("synthetic_replacement", "synthetic_accumulation"):
                    synth = prev_model.generate_sequences(gen_per_round, rng=rng_g)
                    candidates_used = gen_per_round
                    accept_rate = 100.0
                    if regime == "synthetic_replacement":
                        train_seqs = synth
                    else:
                        pool_seqs = np.concatenate([pool_seqs, synth], axis=0)
                        train_seqs = pool_seqs
                else:
                    accepted = []
                    candidates_used = 0
                    while len(accepted) < gen_per_round and candidates_used < gen_per_round * 6:
                        batch_cand = prev_model.generate_sequences(gen_per_round, rng=rng_g)
                        for seq in batch_cand:
                            candidates_used += 1
                            if world.is_valid_sequence(seq):
                                accepted.append(seq)
                                if len(accepted) == gen_per_round:
                                    break
                    accept_rate = 100.0 * len(accepted) / max(1, candidates_used)
                    synth_ver = np.stack(accepted, axis=0) if accepted else prev_model.generate_sequences(gen_per_round, rng=rng_g)
                    if regime == "verified_replacement":
                        train_seqs = synth_ver
                    else:
                        pool_seqs = np.concatenate([pool_seqs, synth_ver], axis=0)
                        train_seqs = pool_seqs

                Xg, yg = sequences_to_xy(train_seqs)
                mg = TinyNeuralLM(seed=seed + g * 101)
                mg.fit_steps(Xg, yg, total_steps=steps_per_gen, batch_size=batch_size, rng=rng_g)
                teg = mg.cross_entropy_loss(X_test, y_test)
                sg = mg.generate_sequences(500, rng=np.random.default_rng(seed * 700 + g))
                valg, tmg, tcg = world.evaluate_samples(sg)

                tr_mflops = (mg.train_tokens_processed * DENSE_TRAIN_FLOPS_PER_TOKEN) / 1e6
                inf_mflops = (candidates_used * 5 * DENSE_FWD_FLOPS_PER_TOKEN) / 1e6

                rows.append({
                    "seed": seed,
                    "regime": regime,
                    "generation": g,
                    "pool_size": len(train_seqs),
                    "train_steps": steps_per_gen,
                    "gen_candidates_needed": candidates_used,
                    "verifier_accept_rate_pct": accept_rate,
                    "train_mflops_this_gen": round(tr_mflops, 2),
                    "infer_mflops_this_gen": round(inf_mflops, 2),
                    "total_mflops_this_gen": round(tr_mflops + inf_mflops, 2),
                    "test_loss": teg,
                    "test_ppl": float(np.exp(teg)),
                    "factual_validity_pct": valg,
                    "tail_mass_pct": tmg,
                    "tail_coverage_pct": tcg,
                })
                prev_model = mg

    return rows


def run_experiment_3(world: GroundTruthWorld, X_test: np.ndarray, y_test: np.ndarray, seeds: List[int]) -> List[dict]:
    """
    Exp 3: Contamination Fraction Sensitivity Sweep (0% -> 100% raw synthetic).
    Paired model initialization per seed across all fractions p for tighter variance control.
    """
    print("[Exp 3] Running Synthetic Contamination Sensitivity Sweep (0% -> 100%, 5 seeds)...")
    total_n = 1200
    fracs = [0.0, 0.01, 0.05, 0.20, 0.50, 1.00]
    batch_size = 64
    steps = 400
    rows = []

    for seed in seeds:
        gen_train = world.sample_sequences(300, np.random.default_rng(seed * 41))
        Xg, yg = sequences_to_xy(gen_train)
        generator = TinyNeuralLM(seed=seed + 55)
        generator.fit_steps(Xg, yg, total_steps=160, batch_size=batch_size, rng=np.random.default_rng(seed + 55))

        fresh_pool = world.sample_sequences(total_n, np.random.default_rng(seed * 43))
        synth_pool = generator.generate_sequences(total_n, rng=np.random.default_rng(seed * 47))

        for p in fracs:
            n_synth = int(round(total_n * p))
            n_real = total_n - n_synth
            if n_synth == 0:
                mix = fresh_pool
            elif n_real == 0:
                mix = synth_pool
            else:
                mix = np.concatenate([fresh_pool[:n_real], synth_pool[:n_synth]], axis=0)

            Xm, ym = sequences_to_xy(mix)
            # Paired initialization seed across all p within each seed
            m = TinyNeuralLM(seed=seed + 999)
            m.fit_steps(Xm, ym, total_steps=steps, batch_size=batch_size, rng=np.random.default_rng(seed + 999))
            te = m.cross_entropy_loss(X_test, y_test)
            sm = m.generate_sequences(500, rng=np.random.default_rng(seed * 800 + int(p * 100)))
            val, tm, tc = world.evaluate_samples(sm)
            rows.append({
                "seed": seed,
                "synth_fraction_pct": p * 100.0,
                "test_loss": te,
                "test_ppl": float(np.exp(te)),
                "factual_validity_pct": val,
                "tail_mass_pct": tm,
                "tail_coverage_pct": tc,
            })

    return rows


# ---------------------------------------------------------------------------
# 4. Aggregation & Publication-Grade Plotting
# ---------------------------------------------------------------------------
def save_csv(path: str, rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def group_mean_std(rows: List[dict], filter_fn, x_key: str, y_key: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    buckets: Dict[float, List[float]] = {}
    for r in rows:
        if filter_fn(r):
            buckets.setdefault(r[x_key], []).append(r[y_key])
    xs = sorted(buckets.keys())
    means = [float(np.mean(buckets[x])) for x in xs]
    stds = [float(np.std(buckets[x], ddof=1)) if len(buckets[x]) > 1 else 0.0 for x in xs]
    return np.array(xs), np.array(means), np.array(stds)


def make_plots(rows_1a: List[dict], rows_1b: List[dict], rows_2: List[dict], fig_dir: str) -> None:
    os.makedirs(fig_dir, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # --- Figure 2: Multi-Epoch Repetition vs. Fresh-Data Baseline + Dataset Size Sensitivity ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=220)

    x_rep, tr_m, tr_s = group_mean_std(rows_1a, lambda r: r["regime"] == "multi_epoch_repetition", "epochs_equiv", "train_loss")
    _, te_m, te_s = group_mean_std(rows_1a, lambda r: r["regime"] == "multi_epoch_repetition", "epochs_equiv", "test_loss")
    x_fr, fr_m, fr_s = group_mean_std(rows_1a, lambda r: r["regime"] == "fresh_data_baseline", "epochs_equiv", "test_loss")

    ax1.plot(x_fr, fr_m, "-o", color="#16a34a", lw=2.2, label="Fresh Data Baseline (1 Epoch, Test Loss)")
    ax1.fill_between(x_fr, fr_m - fr_s, fr_m + fr_s, color="#16a34a", alpha=0.15)

    ax1.plot(x_rep, te_m, "-s", color="#dc2626", lw=2.2, label="Capped Repetition U=400 (Held-Out Test Loss)")
    ax1.fill_between(x_rep, te_m - te_s, te_m + te_s, color="#dc2626", alpha=0.15)

    ax1.plot(x_rep, tr_m, "--^", color="#2563eb", lw=1.9, label="Capped Repetition U=400 (Training Loss)")
    ax1.fill_between(x_rep, tr_m - tr_s, tr_m + tr_s, color="#2563eb", alpha=0.12)

    ax1.set_xscale("log", base=2)
    ax1.set_xticks([1, 2, 4, 8, 16, 32])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Matched Compute Budget (Epoch Equivalents)")
    ax1.set_ylabel("Cross-Entropy Loss (nats / token)")
    ax1.set_title("A. Deceptive Training Loss vs. Test Loss (Mean ± SD, n=5)")
    ax1.legend(frameon=True, fontsize=8.3, loc="upper right")

    colors = {200: "#ea580c", 400: "#dc2626", 800: "#7c3aed"}
    for u_sz in [200, 400, 800]:
        xs, ym, ys = group_mean_std(rows_1b, lambda r, u=u_sz: r["unique_seqs"] == u, "epochs", "test_loss")
        ax2.plot(xs, ym, "-o", color=colors[u_sz], lw=2.1, label=f"Unique Corpus U = {u_sz} seqs")
        ax2.fill_between(xs, ym - ys, ym + ys, color=colors[u_sz], alpha=0.14)

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([1, 2, 4, 8, 16, 32])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel("Training Epochs Over Fixed Corpus")
    ax2.set_ylabel("Held-Out Test Loss (nats / token)")
    ax2.set_title("B. Sensitivity to Unique Corpus Size U (Mean ± SD, n=5)")
    ax2.legend(frameon=True, fontsize=8.5, loc="upper right")

    fig.tight_layout(pad=1.8)
    fig.savefig(os.path.join(fig_dir, "figure2_repetition_empirical.png"), dpi=220)
    plt.close(fig)

    # --- Figure 3: Full 2x2 Recursive Synthetic Regimes (Perplexity, Factual Validity, Tail Retention) ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.8, 4.5), dpi=220)

    styles = {
        "synthetic_replacement": ("Q4: Synthetic Replacement", "#dc2626", "-o"),
        "verified_replacement": ("Q3: Verified Replacement", "#d97706", "--d"),
        "synthetic_accumulation": ("Q2: Raw Accumulation", "#2563eb", "-s"),
        "verified_accumulation": ("Q1*: Verified Accumulation", "#16a34a", "-^"),
    }
    for reg, (lbl, col, fmt) in styles.items():
        xg, ym, ys = group_mean_std(rows_2, lambda r, k=reg: r["regime"] == k, "generation", "test_ppl")
        ax1.plot(xg, ym, fmt, color=col, lw=2.0, label=lbl)
        ax1.fill_between(xg, np.clip(ym - ys, 1.0, None), ym + ys, color=col, alpha=0.12)
    ax1.set_xticks(range(0, 9))
    ax1.set_xlabel("Recursive Generation (g)")
    ax1.set_ylabel("Held-Out Test Perplexity (↓ better)")
    ax1.set_title("A. Test Perplexity (Mean ± SD, n=5)")
    ax1.legend(frameon=True, fontsize=7.8, loc="upper left")

    for reg, (lbl, col, fmt) in styles.items():
        xg, ym, ys = group_mean_std(rows_2, lambda r, k=reg: r["regime"] == k, "generation", "factual_validity_pct")
        ax2.plot(xg, ym, fmt, color=col, lw=2.0, label=lbl)
        ax2.fill_between(xg, np.clip(ym - ys, 0, 100), np.clip(ym + ys, 0, 100), color=col, alpha=0.12)
    ax2.axhline(94.73, color="#64748b", ls=":", lw=1.4, label="Ground-Truth Ceiling (94.7%)")
    ax2.set_xticks(range(0, 9))
    ax2.set_ylim(25, 102)
    ax2.set_xlabel("Recursive Generation (g)")
    ax2.set_ylabel("Factual Validity (%) (↑ better)")
    ax2.set_title("B. Factual Accuracy (Mean ± SD, n=5)")
    ax2.legend(frameon=True, fontsize=7.5, loc="lower left")

    for reg, (lbl, col, fmt) in styles.items():
        xg, ym, ys = group_mean_std(rows_2, lambda r, k=reg: r["regime"] == k, "generation", "tail_coverage_pct")
        ax3.plot(xg, ym, fmt, color=col, lw=2.0, label=lbl)
        # Physically clip percentage error bands to [0, 100]
        ax3.fill_between(xg, np.clip(ym - ys, 0, 100), np.clip(ym + ys, 0, 100), color=col, alpha=0.12)
    ax3.set_xticks(range(0, 9))
    ax3.set_ylim(0, 105)
    ax3.set_xlabel("Recursive Generation (g)")
    ax3.set_ylabel("Rare Tail Entities Retained (%)")
    ax3.set_title("C. Tail Coverage (Mean ± SD clipped, n=5)")
    ax3.legend(frameon=True, fontsize=7.8, loc="lower left")

    fig.tight_layout(pad=1.6)
    fig.savefig(os.path.join(fig_dir, "figure3_synthetic_empirical.png"), dpi=220)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(os.path.dirname(base_dir), "figures")
    seeds = [42, 101, 202, 303, 404]

    world = GroundTruthWorld(world_seed=2026)
    test_seqs = world.sample_sequences(1500, np.random.default_rng(99999))
    X_test, y_test = sequences_to_xy(test_seqs)
    gt_val, gt_tail_mass, gt_tail_cov = world.evaluate_samples(test_seqs)

    rows_1a, rows_1b = run_experiment_1(world, X_test, y_test, seeds)
    rows_2 = run_experiment_2(world, X_test, y_test, seeds)
    rows_3 = run_experiment_3(world, X_test, y_test, seeds)

    save_csv(os.path.join(base_dir, "results_exp1_repetition.csv"), rows_1a)
    save_csv(os.path.join(base_dir, "results_exp1_sensitivity.csv"), rows_1b)
    save_csv(os.path.join(base_dir, "results_exp2_synthetic.csv"), rows_2)
    save_csv(os.path.join(base_dir, "results_exp3_contamination.csv"), rows_3)

    make_plots(rows_1a, rows_1b, rows_2, fig_dir)

    summary = {
        "runtime_sec": round(time.time() - t0, 2),
        "model_params": TinyNeuralLM(seed=0).num_params,
        "dense_fwd_flops_per_token": DENSE_FWD_FLOPS_PER_TOKEN,
        "dense_train_flops_per_token": DENSE_TRAIN_FLOPS_PER_TOKEN,
        "analytical_zipf_head_mass_pct": round(world.analytical_head_mass_pct, 2),
        "analytical_zipf_tail_mass_pct": round(world.analytical_tail_mass_pct, 2),
        "seeds": seeds,
        "test_set_seqs": int(len(test_seqs)),
        "ground_truth_test_stats": {
            "factual_validity_pct": round(gt_val, 2),
            "tail_mass_pct": round(gt_tail_mass, 2),
            "tail_coverage_pct": round(gt_tail_cov, 2),
        },
        "exp1_repetition": {},
        "exp1_sensitivity": {},
        "exp2_synthetic": {},
        "exp3_contamination": {},
    }

    for reg in ["fresh_data_baseline", "multi_epoch_repetition"]:
        summary["exp1_repetition"][reg] = {}
        for E in [1, 2, 4, 8, 16, 32]:
            sub = [r for r in rows_1a if r["regime"] == reg and r["epochs_equiv"] == E]
            summary["exp1_repetition"][reg][str(E)] = {
                "train_mflops": round(float(np.mean([r["train_mflops"] for r in sub])), 2),
                "train_loss_mean": round(float(np.mean([r["train_loss"] for r in sub])), 4),
                "train_loss_sd": round(float(np.std([r["train_loss"] for r in sub], ddof=1)), 4),
                "test_loss_mean": round(float(np.mean([r["test_loss"] for r in sub])), 4),
                "test_loss_sd": round(float(np.std([r["test_loss"] for r in sub], ddof=1)), 4),
                "test_ppl_mean": round(float(np.mean([r["test_ppl"] for r in sub])), 3),
                "test_ppl_sd": round(float(np.std([r["test_ppl"] for r in sub], ddof=1)), 3),
                "gen_gap_mean": round(float(np.mean([r["gen_gap"] for r in sub])), 4),
                "gen_gap_sd": round(float(np.std([r["gen_gap"] for r in sub], ddof=1)), 4),
                "factual_validity_mean": round(float(np.mean([r["factual_validity_pct"] for r in sub])), 2),
                "factual_validity_sd": round(float(np.std([r["factual_validity_pct"] for r in sub], ddof=1)), 2),
                "tail_mass_mean": round(float(np.mean([r["tail_mass_pct"] for r in sub])), 2),
                "tail_cov_mean": round(float(np.mean([r["tail_coverage_pct"] for r in sub])), 1),
            }

    for u_sz in [200, 400, 800]:
        summary["exp1_sensitivity"][str(u_sz)] = {}
        for E in [1, 2, 4, 8, 16, 32]:
            sub = [r for r in rows_1b if r["unique_seqs"] == u_sz and r["epochs"] == E]
            summary["exp1_sensitivity"][str(u_sz)][str(E)] = {
                "test_loss_mean": round(float(np.mean([r["test_loss"] for r in sub])), 4),
                "test_loss_sd": round(float(np.std([r["test_loss"] for r in sub], ddof=1)), 4),
                "gen_gap_mean": round(float(np.mean([r["gen_gap"] for r in sub])), 4),
            }

    for reg in ["synthetic_replacement", "synthetic_accumulation", "verified_replacement", "verified_accumulation"]:
        summary["exp2_synthetic"][reg] = {}
        for g in range(0, 9):
            sub = [r for r in rows_2 if r["regime"] == reg and r["generation"] == g]
            summary["exp2_synthetic"][reg][str(g)] = {
                "train_mflops": round(float(np.mean([r["train_mflops_this_gen"] for r in sub])), 2),
                "infer_mflops": round(float(np.mean([r["infer_mflops_this_gen"] for r in sub])), 2),
                "total_mflops": round(float(np.mean([r["total_mflops_this_gen"] for r in sub])), 2),
                "test_loss_mean": round(float(np.mean([r["test_loss"] for r in sub])), 4),
                "test_loss_sd": round(float(np.std([r["test_loss"] for r in sub], ddof=1)), 4),
                "test_ppl_mean": round(float(np.mean([r["test_ppl"] for r in sub])), 3),
                "test_ppl_sd": round(float(np.std([r["test_ppl"] for r in sub], ddof=1)), 3),
                "factual_validity_mean": round(float(np.mean([r["factual_validity_pct"] for r in sub])), 2),
                "factual_validity_sd": round(float(np.std([r["factual_validity_pct"] for r in sub], ddof=1)), 2),
                "tail_mass_mean": round(float(np.mean([r["tail_mass_pct"] for r in sub])), 2),
                "tail_mass_sd": round(float(np.std([r["tail_mass_pct"] for r in sub], ddof=1)), 2),
                "tail_cov_mean": round(float(np.mean([r["tail_coverage_pct"] for r in sub])), 1),
                "tail_cov_sd": round(float(np.std([r["tail_coverage_pct"] for r in sub], ddof=1)), 1),
                "accept_rate_mean": round(float(np.mean([r["verifier_accept_rate_pct"] for r in sub])), 1),
                "candidates_mean": round(float(np.mean([r["gen_candidates_needed"] for r in sub])), 1),
            }

    for p in [0.0, 1.0, 5.0, 20.0, 50.0, 100.0]:
        sub = [r for r in rows_3 if abs(r["synth_fraction_pct"] - p) < 1e-6]
        summary["exp3_contamination"][str(int(p))] = {
            "test_loss_mean": round(float(np.mean([r["test_loss"] for r in sub])), 4),
            "test_loss_sd": round(float(np.std([r["test_loss"] for r in sub], ddof=1)), 4),
            "test_ppl_mean": round(float(np.mean([r["test_ppl"] for r in sub])), 3),
            "test_ppl_sd": round(float(np.std([r["test_ppl"] for r in sub], ddof=1)), 3),
            "factual_validity_mean": round(float(np.mean([r["factual_validity_pct"] for r in sub])), 2),
            "factual_validity_sd": round(float(np.std([r["factual_validity_pct"] for r in sub], ddof=1)), 2),
        }

    with open(os.path.join(base_dir, "summary_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[DONE] Completed full 2x2 factorial experiments in {summary['runtime_sec']}s.")


if __name__ == "__main__":
    main()
