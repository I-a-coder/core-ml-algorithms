"""
dataset_generator.py
Student: Sadia Shafeeq
Roll No: BSAI23009
Seed: 9  (last 3 digits → 009 → integer 9)
"""

import numpy as np
import pandas as pd

SEED = 9  # last 3 digits of BSAI23009


# ─────────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────────
def add_noisy_features(X, n_noisy, rng):
    noise = rng.normal(0, 1, (X.shape[0], n_noisy))
    return np.hstack([X, noise])


# ═══════════════════════════════════════════════════════════════════
# Q1  –  k-Means Datasets
# ═══════════════════════════════════════════════════════════════════

def make_kmeans_friendly(n=1500, n_features=15, n_clusters=3):
    """
    Low-noise, well-separated spherical Gaussian clusters.
    Satisfies:  spherical shape, balanced sizes, clear separation.
    Violates :  nothing (ideal for k-Means).
    """
    rng = np.random.RandomState(SEED)
    centers = np.array([[0, 0], [10, 0], [5, 8]])          # 2 informative dims
    samples_per = n // n_clusters

    parts, labels = [], []
    for i, c in enumerate(centers):
        core = rng.normal(loc=c, scale=0.6, size=(samples_per, 2))
        extra = rng.normal(0, 1, (samples_per, 8))           # 8 more informative
        noisy = rng.normal(0, 1, (samples_per, 5))           # 5 noisy
        parts.append(np.hstack([core, extra, noisy]))
        labels.extend([i] * samples_per)

    X = np.vstack(parts)
    y = np.array(labels)
    return X, y


def make_kmeans_adversarial(n=1500):
    """
    Two crescent / ring shapes – visually separable but non-convex.
    Violates the spherical / convex cluster assumption of k-Means.
    """
    rng = np.random.RandomState(SEED)
    t1 = rng.uniform(0, np.pi, n // 2)
    t2 = rng.uniform(np.pi, 2 * np.pi, n // 2)

    r = 5
    c1 = np.column_stack([r * np.cos(t1), r * np.sin(t1)])
    c2 = np.column_stack([r * np.cos(t2) + 1, r * np.sin(t2) - 1])

    core = np.vstack([c1, c2])
    noise_inf = rng.normal(0, 0.3, (n, 8))   # informative noise around shape
    noise_irr = rng.normal(0, 1,   (n, 5))   # irrelevant features
    X = np.hstack([core, noise_inf, noise_irr])
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    return X, y


# ═══════════════════════════════════════════════════════════════════
# Q2  –  Naive Bayes Datasets
# ═══════════════════════════════════════════════════════════════════

def make_nb_correlated(n=2000):
    """
    High-noise / correlated-feature dataset.
    X1, X2 highly correlated  → violates NB independence assumption.
    X3 is redundant.
    Has ≥15 features total (5 informative + 5 noisy + correlated trio).
    """
    rng = np.random.RandomState(SEED)
    n_pos = n // 2

    # Class 0
    x1_0 = rng.normal(0, 1, n_pos)
    x2_0 = x1_0 + rng.normal(0, 0.1, n_pos)       # highly correlated with x1
    x3_0 = x1_0.copy()                              # redundant
    rest_0 = rng.normal(0, 1, (n_pos, 7))           # 5 informative + 2 extra
    noisy_0 = rng.normal(0, 1, (n_pos, 5))

    # Class 1
    x1_1 = rng.normal(3, 1, n_pos)
    x2_1 = x1_1 + rng.normal(0, 0.1, n_pos)
    x3_1 = x1_1.copy()
    rest_1 = rng.normal(3, 1, (n_pos, 7))
    noisy_1 = rng.normal(0, 1, (n_pos, 5))

    X0 = np.column_stack([x1_0, x2_0, x3_0, rest_0, noisy_0])
    X1 = np.column_stack([x1_1, x2_1, x3_1, rest_1, noisy_1])
    X = np.vstack([X0, X1])
    y = np.array([0] * n_pos + [1] * n_pos)
    return X, y


def make_nb_well(n=2000):
    """
    Low-noise dataset where NB assumptions hold well.
    All features independent Gaussians, clear class separation.
    """
    rng = np.random.RandomState(SEED)
    n_per = n // 2
    X0 = rng.normal(0, 1, (n_per, 15))
    X1 = rng.normal(4, 1, (n_per, 15))
    X = np.vstack([X0, X1])
    y = np.array([0] * n_per + [1] * n_per)
    return X, y


def make_nb_fail(n=2000):
    """
    Dataset with XOR-like non-linear boundary – NB completely fails.
    """
    rng = np.random.RandomState(SEED)
    n_per = n // 4
    # Four quadrants; label = XOR of sign(x1), sign(x2)
    parts, labels = [], []
    configs = [(2, 2, 0), (-2, 2, 1), (2, -2, 1), (-2, -2, 0)]
    for cx, cy, lbl in configs:
        core = rng.normal([cx, cy], 0.5, (n_per, 2))
        extra = rng.normal(0, 1, (n_per, 8))
        noisy = rng.normal(0, 1, (n_per, 5))
        parts.append(np.hstack([core, extra, noisy]))
        labels.extend([lbl] * n_per)
    X = np.vstack(parts)
    y = np.array(labels)
    return X, y


# ═══════════════════════════════════════════════════════════════════
# Q3  –  Decision Tree Datasets
# ═══════════════════════════════════════════════════════════════════

def make_tree_low_noise(n=1000):
    """
    Low-noise dataset with clear axis-aligned decision boundaries.
    Easy for decision trees to learn.
    """
    rng = np.random.RandomState(SEED)
    X_inf = rng.normal(0, 1, (n, 5))
    X_noi = rng.normal(0, 1, (n, 10))
    X = np.hstack([X_inf, X_noi])
    # simple rule: y = 1 if x0 > 0 and x1 > 0, else 0
    y = ((X[:, 0] > 0) & (X[:, 1] > 0)).astype(int)
    return X, y


def make_tree_high_noise(n=1000):
    """
    High-noise dataset – label noise added intentionally.
    Tests tree stability and overfitting.
    """
    rng = np.random.RandomState(SEED)
    X_inf = rng.normal(0, 1, (n, 5))
    X_noi = rng.normal(0, 5, (n, 10))   # high-variance noise
    X = np.hstack([X_inf, X_noi])
    y = ((X[:, 0] > 0) & (X[:, 1] > 0)).astype(int)
    # flip 20 % of labels
    flip_idx = rng.choice(n, size=int(0.20 * n), replace=False)
    y[flip_idx] = 1 - y[flip_idx]
    return X, y


def make_tree_high_dimensional(n=5000):
    """
    High-dimensional dataset: 10 informative + 50 noisy = 60 features.
    Satisfies n ≥ 5000  and  d ≥ 50 requirements.
    """
    rng = np.random.RandomState(SEED)
    informative = rng.normal(0, 1, (n, 10))
    noisy = rng.normal(0, 1, (n, 50))
    X = np.hstack([informative, noisy])
    # label depends only on first 3 informative features
    y = ((informative[:, 0] > 0) &
         (informative[:, 1] > 0) &
         (informative[:, 2] > 0)).astype(int)
    return X, y


def make_greedy_counterexample(n=1200):
    """
    Dataset where greedy best-split misleads the tree.
    A single high-cardinality feature has perfect IG on training
    but zero generalisation value (like a near-unique ID).
    """
    rng = np.random.RandomState(SEED)
    # true signal: x0 threshold
    x0 = rng.normal(0, 1, n)
    true_label = (x0 > 0).astype(int)
    # 'trap' feature: near-unique noisy index that spuriously correlates
    trap = np.arange(n) + rng.normal(0, 0.01, n)
    extra = rng.normal(0, 1, (n, 13))
    X = np.column_stack([x0, trap, extra])
    y = true_label
    return X, y


# ─────────────────────────────────────────────
# Convenience: return all datasets as a dict
# ─────────────────────────────────────────────
def get_all_datasets():
    return {
        # k-Means
        "kmeans_friendly":    make_kmeans_friendly(),
        "kmeans_adversarial": make_kmeans_adversarial(),
        # Naive Bayes
        "nb_correlated":      make_nb_correlated(),
        "nb_well":            make_nb_well(),
        "nb_fail":            make_nb_fail(),
        # Decision Tree
        "tree_low_noise":         make_tree_low_noise(),
        "tree_high_noise":        make_tree_high_noise(),
        "tree_high_dimensional":  make_tree_high_dimensional(),
        "tree_greedy_counter":    make_greedy_counterexample(),
    }


if __name__ == "__main__":
    datasets = get_all_datasets()
    print("=" * 50)
    print(f"{'Dataset':<30} {'Shape':>12}  Labels")
    print("=" * 50)
    for name, (X, y) in datasets.items():
        print(f"{name:<30} {str(X.shape):>12}  {np.unique(y)}")
    print("=" * 50)
    print("All datasets generated successfully with seed =", SEED)
