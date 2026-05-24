"""
Q1_kmeans.py
Student : Sadia Shafeeq  |  Roll: BSAI23009  |  Seed: 9
Question 1 – k-Means Clustering (from scratch, vectorised)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score, silhouette_score
from dataset_generator import (
    make_kmeans_friendly,
    make_kmeans_adversarial,
    SEED,
)

# ══════════════════════════════════════════════════════════════
# PART A  –  k-Means Implementation
# ══════════════════════════════════════════════════════════════

class KMeans:
    """
    k-Means clustering implemented entirely from scratch.
    All distance / assignment operations are vectorised (no sample-level loops).
    """

    def __init__(self, k=3, max_iter=300, tol=1e-4, random_state=None):
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        self.centroids_ = None
        self.labels_ = None
        self.inertia_ = None
        self.inertia_history_ = []
        self.n_iter_ = 0

    # ── initialisation ──────────────────────────────────────
    def _init_centroids(self, X):
        rng = np.random.RandomState(self.random_state)
        idx = rng.choice(len(X), size=self.k, replace=False)
        return X[idx].copy()

    # ── euclidean distances (vectorised) ────────────────────
    @staticmethod
    def _compute_distances(X, centroids):
        """
        Returns matrix D of shape (n_samples, k).
        D[i, j] = ||X[i] - centroids[j]||^2  (squared Euclidean).
        Uses broadcasting; NO per-sample loop.
        """
        # X        : (n, d)   →  (n, 1, d)
        # centroids: (k, d)   →  (1, k, d)
        diff = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]  # (n, k, d)
        return np.sum(diff ** 2, axis=2)                           # (n, k)

    # ── single iteration ────────────────────────────────────
    def _assign(self, X):
        D = self._compute_distances(X, self.centroids_)
        return np.argmin(D, axis=1)                    # (n,)

    def _update_centroids(self, X, labels):
        new_c = np.zeros_like(self.centroids_)
        for j in range(self.k):
            mask = labels == j
            if mask.sum() > 0:
                new_c[j] = X[mask].mean(axis=0)
            else:                                       # empty cluster: reinit
                rng = np.random.RandomState(self.random_state)
                new_c[j] = X[rng.randint(len(X))]
        return new_c

    def _inertia(self, X, labels):
        D = self._compute_distances(X, self.centroids_)
        return float(D[np.arange(len(X)), labels].sum())

    # ── main fit ────────────────────────────────────────────
    def fit(self, X):
        X = np.array(X, dtype=float)
        self.centroids_ = self._init_centroids(X)
        self.inertia_history_ = []

        for i in range(self.max_iter):
            labels = self._assign(X)
            new_centroids = self._update_centroids(X, labels)

            # convergence check
            shift = np.linalg.norm(new_centroids - self.centroids_)
            self.centroids_ = new_centroids
            inertia = self._inertia(X, labels)
            self.inertia_history_.append(inertia)

            if shift < self.tol:
                self.n_iter_ = i + 1
                break
        else:
            self.n_iter_ = self.max_iter

        self.labels_ = labels
        self.inertia_ = self.inertia_history_[-1]
        return self

    def predict(self, X):
        X = np.array(X, dtype=float)
        return self._assign(X)


# ══════════════════════════════════════════════════════════════
# PART B  –  Adversarial Dataset Analysis
# ══════════════════════════════════════════════════════════════

def part_b():
    print("\n" + "=" * 60)
    print("PART B – Adversarial Dataset Construction")
    print("=" * 60)

    # ── B1: friendly dataset ────────────────────────────────
    X_good, y_good = make_kmeans_friendly(n=1500)
    km_good = KMeans(k=3, random_state=SEED).fit(X_good)
    ari_good = adjusted_rand_score(y_good, km_good.labels_)
    sil_good = silhouette_score(X_good, km_good.labels_, sample_size=500,
                                random_state=SEED)
    print(f"\n[Friendly dataset]")
    print(f"  ARI            : {ari_good:.4f}  (1.0 = perfect)")
    print(f"  Silhouette     : {sil_good:.4f}")
    print(f"  Inertia        : {km_good.inertia_:.2f}")
    print(f"  Converged in   : {km_good.n_iter_} iterations")

    # ── B2: adversarial dataset ─────────────────────────────
    X_bad, y_bad = make_kmeans_adversarial(n=1500)
    km_bad = KMeans(k=2, random_state=SEED).fit(X_bad)
    ari_bad = adjusted_rand_score(y_bad, km_bad.labels_)
    sil_bad = silhouette_score(X_bad, km_bad.labels_, sample_size=500,
                               random_state=SEED)
    print(f"\n[Adversarial dataset  –  crescent / non-convex shapes]")
    print(f"  ARI            : {ari_bad:.4f}  (expected ~0 or negative)")
    print(f"  Silhouette     : {sil_bad:.4f}")
    print(f"  Inertia        : {km_bad.inertia_:.2f}")
    print(f"\n  Why failure occurs:")
    print("  k-Means minimises within-cluster sum of squared Euclidean distances,")
    print("  which implicitly assumes CONVEX, SPHERICAL clusters of similar size.")
    print("  Crescent/ring shapes are non-convex → the Voronoi boundaries cut")
    print("  through the true clusters regardless of how well centroids are placed.")

    # ── B3: effect of feature scaling ──────────────────────
    from sklearn.preprocessing import StandardScaler
    X_scaled = StandardScaler().fit_transform(X_bad)
    km_scaled = KMeans(k=2, random_state=SEED).fit(X_scaled)
    ari_scaled = adjusted_rand_score(y_bad, km_scaled.labels_)
    print(f"\n  ARI after StandardScaler : {ari_scaled:.4f}")
    print("  Scaling cannot fix non-convexity; it only helps when cluster")
    print("  separation is obscured by feature scale differences.")

    # ── plot ────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    colors_g = ['tab:blue', 'tab:orange', 'tab:green']
    for c in range(3):
        mask = km_good.labels_ == c
        ax.scatter(X_good[mask, 0], X_good[mask, 1], s=10,
                   color=colors_g[c], alpha=0.5, label=f'Cluster {c}')
    ax.scatter(km_good.centroids_[:, 0], km_good.centroids_[:, 1],
               marker='X', s=200, c='red', zorder=5, label='Centroids')
    ax.set_title(f'Friendly Dataset  (ARI={ari_good:.3f})', fontsize=12)
    ax.set_xlabel('Feature 0'); ax.set_ylabel('Feature 1')
    ax.legend(fontsize=8)

    ax = axes[1]
    colors_b = ['tab:purple', 'tab:cyan']
    for c in range(2):
        mask = km_bad.labels_ == c
        ax.scatter(X_bad[mask, 0], X_bad[mask, 1], s=10,
                   color=colors_b[c], alpha=0.5, label=f'Predicted {c}')
    # draw true clusters with marker style
    for c in range(2):
        mask = y_bad == c
        ax.scatter(X_bad[mask, 0], X_bad[mask, 1], s=4,
                   marker='+', alpha=0.3, label=f'True {c}')
    ax.scatter(km_bad.centroids_[:, 0], km_bad.centroids_[:, 1],
               marker='X', s=200, c='red', zorder=5, label='Centroids')
    ax.set_title(f'Adversarial Dataset  (ARI={ari_bad:.3f})', fontsize=12)
    ax.set_xlabel('Feature 0'); ax.set_ylabel('Feature 1')
    ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig('q1_partB_clusters.png', dpi=120)
    plt.show()
    print("\n  [Figure saved: q1_partB_clusters.png]")


# ══════════════════════════════════════════════════════════════
# PART C  –  Initialisation Sensitivity  (20 runs)
# ══════════════════════════════════════════════════════════════

def part_c():
    print("\n" + "=" * 60)
    print("PART C – Initialisation Sensitivity (20 runs)")
    print("=" * 60)

    X, y = make_kmeans_friendly(n=1500)
    n_runs = 20
    all_inertias = []
    all_histories = []
    best_model = None
    best_inertia = np.inf

    rng = np.random.RandomState(SEED)
    seeds = rng.randint(0, 10_000, size=n_runs)

    for s in seeds:
        km = KMeans(k=3, max_iter=300, random_state=int(s)).fit(X)
        all_inertias.append(km.inertia_)
        all_histories.append(km.inertia_history_)
        if km.inertia_ < best_inertia:
            best_inertia = km.inertia_
            best_model = km

    all_inertias = np.array(all_inertias)
    print(f"  Best  inertia : {all_inertias.min():.2f}")
    print(f"  Worst inertia : {all_inertias.max():.2f}")
    print(f"  Std   inertia : {all_inertias.std():.2f}")
    print(f"  Range         : {all_inertias.max() - all_inertias.min():.2f}")
    print(f"\n  Explanation:")
    print("  k-Means is a non-convex optimisation; different random initialisations")
    print("  place centroids in different basins of attraction, leading to different")
    print("  local minima.  The algorithm is guaranteed to converge but NOT to the")
    print("  global optimum.  This is why k-Means++ or multiple restarts are used.")

    # ── Plot ────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Convergence curves
    ax = axes[0]
    for i, hist in enumerate(all_histories):
        ax.plot(hist, color='steelblue', alpha=0.35, linewidth=1)
    ax.set_title('Convergence Curves (20 random initialisations)', fontsize=11)
    ax.set_xlabel('Iteration'); ax.set_ylabel('Inertia (WCSS)')

    # Final inertia comparison (bar chart)
    ax = axes[1]
    colors_bar = ['tab:green' if v == all_inertias.min()
                  else 'tab:red' if v == all_inertias.max()
                  else 'steelblue'
                  for v in all_inertias]
    ax.bar(range(n_runs), all_inertias, color=colors_bar)
    ax.axhline(all_inertias.min(), color='green', linestyle='--',
               linewidth=1, label='Best')
    ax.axhline(all_inertias.mean(), color='orange', linestyle='--',
               linewidth=1, label='Mean')
    ax.set_title('Final Inertia per Run', fontsize=11)
    ax.set_xlabel('Run index'); ax.set_ylabel('Final Inertia')
    ax.legend()

    plt.tight_layout()
    plt.savefig('q1_partC_sensitivity.png', dpi=120)
    plt.show()
    print("\n  [Figure saved: q1_partC_sensitivity.png]")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("╔══════════════════════════════════════════╗")
    print("║  Q1 – k-Means Clustering (from scratch)  ║")
    print("╚══════════════════════════════════════════╝")
    part_b()
    part_c()
    print("\n✓ Q1 complete.")
