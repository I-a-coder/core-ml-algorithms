"""
Q2_naive_bayes.py
Student : Sadia Shafeeq  |  Roll: BSAI23009  |  Seed: 9
Question 2 – Gaussian Naive Bayes (from scratch)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from dataset_generator import (
    make_nb_correlated,
    make_nb_well,
    make_nb_fail,
    SEED,
)

# ══════════════════════════════════════════════════════════════
# PART A  –  Gaussian Naive Bayes Implementation
# ══════════════════════════════════════════════════════════════

class GaussianNaiveBayes:
    """
    Gaussian Naïve Bayes classifier implemented from scratch.
    Uses log-probabilities throughout for numerical stability.
    var_smoothing: Laplace-style additive constant to variance
                   prevents log(0) when a feature has zero variance.
    """

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing
        self.classes_ = None
        self.log_priors_ = None    # shape: (n_classes,)
        self.means_ = None         # shape: (n_classes, n_features)
        self.vars_ = None          # shape: (n_classes, n_features)

    # ── training ────────────────────────────────────────────
    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]

        self.means_ = np.zeros((n_classes, n_features))
        self.vars_  = np.zeros((n_classes, n_features))
        self.log_priors_ = np.zeros(n_classes)

        for i, c in enumerate(self.classes_):
            X_c = X[y == c]
            # prior  P(y=c)
            self.log_priors_[i] = np.log(len(X_c) / len(X))
            # likelihood parameters
            self.means_[i] = X_c.mean(axis=0)
            # biased variance + smoothing  (numerical stability)
            self.vars_[i]  = X_c.var(axis=0) + self.var_smoothing
        return self

    # ── log-likelihood under Gaussian ───────────────────────
    def _log_likelihood(self, X):
        """
        Returns array of shape (n_samples, n_classes).
        log P(X | y=c) = sum_j  log N(x_j; mu_{cj}, sigma^2_{cj})
                       = -0.5 * sum_j [ log(2pi*var) + (x-mu)^2/var ]
        """
        n = X.shape[0]
        k = len(self.classes_)
        log_lik = np.zeros((n, k))

        for i in range(k):
            mu  = self.means_[i]           # (d,)
            var = self.vars_[i]            # (d,)
            # Gaussian log-pdf (vectorised over samples and features)
            log_lik[:, i] = -0.5 * np.sum(
                np.log(2 * np.pi * var) + ((X - mu) ** 2) / var,
                axis=1
            )
        return log_lik

    # ── posterior ────────────────────────────────────────────
    def _log_posterior(self, X):
        """log P(y=c|X) ∝ log P(X|y=c) + log P(y=c)  (unnormalised)"""
        return self._log_likelihood(X) + self.log_priors_   # (n, k)

    def predict(self, X):
        X = np.array(X, dtype=float)
        lp = self._log_posterior(X)
        return self.classes_[np.argmax(lp, axis=1)]

    def predict_proba(self, X):
        """Calibrated probabilities via log-sum-exp normalisation."""
        X = np.array(X, dtype=float)
        lp = self._log_posterior(X)                  # (n, k)
        # log-sum-exp trick for numerical stability
        lp_max = lp.max(axis=1, keepdims=True)
        log_sum = lp_max + np.log(np.exp(lp - lp_max).sum(axis=1, keepdims=True))
        return np.exp(lp - log_sum)                  # (n, k)

    def predict_log_proba(self, X):
        X = np.array(X, dtype=float)
        lp = self._log_posterior(X)
        lp_max = lp.max(axis=1, keepdims=True)
        log_sum = lp_max + np.log(np.exp(lp - lp_max).sum(axis=1, keepdims=True))
        return lp - log_sum


# ══════════════════════════════════════════════════════════════
# PART B  –  Correlated Features Experiment
# ══════════════════════════════════════════════════════════════

def part_b():
    print("\n" + "=" * 60)
    print("PART B – Correlated Features Experiment")
    print("=" * 60)

    X, y = make_nb_correlated(n=2000)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3,
                                           random_state=SEED, stratify=y)
    gnb = GaussianNaiveBayes().fit(Xtr, ytr)
    y_pred = gnb.predict(Xte)
    proba  = gnb.predict_log_proba(Xte)   # log probabilities

    acc = accuracy_score(yte, y_pred)
    print(f"\n  Test accuracy : {acc:.4f}")
    print(f"\n  Classification report:\n")
    print(classification_report(yte, y_pred))

    # Confidence analysis
    max_logprob = proba.max(axis=1)
    wrong_mask  = (y_pred != yte)
    mean_correct   = max_logprob[~wrong_mask].mean() if (~wrong_mask).any() else float('nan')
    mean_incorrect = max_logprob[wrong_mask].mean()  if wrong_mask.any()    else float('nan')
    print(f"  Mean log-confidence (correct)   : {mean_correct:.3f}")
    print(f"  Mean log-confidence (incorrect) : {mean_incorrect:.3f}"
          + ("  (no incorrect predictions on this dataset)" if np.isnan(mean_incorrect) else ""))
    print(f"\n  Miscalibration Analysis:")
    print("  Because X1 and X2 are ~perfectly correlated, NB counts their")
    print("  evidence TWICE as if independent → P(y|X) is overcounted →")
    print("  model is over-confident (extreme log-probabilities even when wrong).")

    # Plot confidence histogram
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    ax = axes[0]
    ax.hist(max_logprob[~wrong_mask], bins=40, color='steelblue',
            alpha=0.7, label='Correct')
    ax.hist(max_logprob[wrong_mask],  bins=40, color='salmon',
            alpha=0.7, label='Incorrect')
    ax.set_title('Log-Confidence Distribution (Correlated Features)', fontsize=10)
    ax.set_xlabel('Max log P(y|X)'); ax.set_ylabel('Count')
    ax.legend()

    ax = axes[1]
    # scatter: feature 0 vs feature 1 (the correlated pair)
    sc = ax.scatter(Xte[:, 0], Xte[:, 1], c=yte, cmap='bwr', s=8, alpha=0.5)
    ax.set_title('Correlated Features (X0 vs X1)', fontsize=10)
    ax.set_xlabel('X0'); ax.set_ylabel('X1')
    plt.colorbar(sc, ax=ax, label='True label')

    plt.tight_layout()
    plt.savefig('q2_partB_correlated.png', dpi=120)
    plt.show()
    print("\n  [Figure saved: q2_partB_correlated.png]")


# ══════════════════════════════════════════════════════════════
# PART C  –  Counterexample Challenge
# ══════════════════════════════════════════════════════════════

def part_c():
    print("\n" + "=" * 60)
    print("PART C – Counterexample Challenge")
    print("=" * 60)

    gnb = GaussianNaiveBayes()

    # C1: NB works despite violated assumptions
    print("\n  [C1] NB works well (independent Gaussians, large separation)")
    X, y = make_nb_well(n=2000)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3,
                                           random_state=SEED, stratify=y)
    gnb.fit(Xtr, ytr)
    acc = accuracy_score(yte, gnb.predict(Xte))
    print(f"    Accuracy : {acc:.4f}")
    print("    Even with imperfect assumptions, if class means are well-separated")
    print("    the Gaussian approximation captures enough signal to classify correctly.")

    # C2: NB completely fails
    print("\n  [C2] NB fails (XOR boundary – non-linear)")
    X, y = make_nb_fail(n=2000)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3,
                                           random_state=SEED, stratify=y)
    gnb.fit(Xtr, ytr)
    acc = accuracy_score(yte, gnb.predict(Xte))
    print(f"    Accuracy : {acc:.4f}  (random ≈ 0.50)")
    print("    NB fits class-conditional Gaussians. In an XOR layout both classes")
    print("    have identical mean (0,0) → NB cannot separate them.")
    print("    Decision boundary is a linear hyperplane; XOR requires non-linear boundary.")

    # Combined figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (X_, y_, title_) in zip(
        axes,
        [(make_nb_well()[0], make_nb_well()[1], 'NB Succeeds\n(Independent Gaussians)'),
         (make_nb_fail()[0], make_nb_fail()[1], 'NB Fails\n(XOR boundary)')]):
        gnb_tmp = GaussianNaiveBayes().fit(X_, y_)
        pred = gnb_tmp.predict(X_)
        correct = pred == y_
        ax.scatter(X_[correct,  0], X_[correct,  1], s=6, c='steelblue',
                   alpha=0.4, label='Correct')
        ax.scatter(X_[~correct, 0], X_[~correct, 1], s=6, c='red',
                   alpha=0.4, label='Wrong')
        ax.set_title(title_, fontsize=10)
        ax.set_xlabel('Feature 0'); ax.set_ylabel('Feature 1')
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig('q2_partC_counterexample.png', dpi=120)
    plt.show()
    print("\n  [Figure saved: q2_partC_counterexample.png]")


# ══════════════════════════════════════════════════════════════
# PART D  –  Conceptual Analysis
# ══════════════════════════════════════════════════════════════

def part_d():
    print("\n" + "=" * 60)
    print("PART D – Conceptual Analysis")
    print("=" * 60)

    print("""
  (a) Why can NB outperform sophisticated models on SMALL datasets?
  ─────────────────────────────────────────────────────────────────
  NB has very low variance: it estimates only (2×k×d) parameters
  (means and variances per class per feature) independently,
  regardless of feature interactions.  On small n, complex models
  (SVM, trees, neural nets) over-fit to noise because they have
  many more free parameters.  NB's strong inductive bias (independence)
  acts as regularisation, trading some bias for a large variance
  reduction → lower total generalisation error (bias-variance tradeoff).

  (b) Why do correlated features lead to over-confident predictions?
  ──────────────────────────────────────────────────────────────────
  NB computes:
      log P(y=c | x) ∝ log P(y=c) + Σ_j log P(x_j | y=c)

  When X1 ≈ X2 (ρ ≈ 1), both terms log P(x1|c) and log P(x2|c)
  carry nearly identical information.  NB adds them AS IF independent,
  effectively doubling the log-likelihood contribution of that signal:

      log P(x1|c) + log P(x2|c) ≈ 2 · log P(x1|c)

  This inflates the posterior log-odds beyond its true value, pushing
  the predicted probability towards 0 or 1 (over-confidence), and
  makes the model systematically miscalibrated.
""")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("╔══════════════════════════════════════════════╗")
    print("║  Q2 – Gaussian Naive Bayes (from scratch)    ║")
    print("╚══════════════════════════════════════════════╝")
    part_b()
    part_c()
    part_d()
    print("\n✓ Q2 complete.")
