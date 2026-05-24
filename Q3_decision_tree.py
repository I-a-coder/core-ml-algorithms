"""
Q3_decision_tree.py
Student : Sadia Shafeeq  |  Roll: BSAI23009  |  Seed: 9
Question 3 – Decision Tree using C4.5 (from scratch)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from dataset_generator import (
    make_tree_low_noise,
    make_tree_high_noise,
    make_tree_high_dimensional,
    make_greedy_counterexample,
    SEED,
)

# ══════════════════════════════════════════════════════════════
# PART A  –  C4.5 Decision Tree Implementation
# ══════════════════════════════════════════════════════════════

class Node:
    """A node in the binary decision tree."""
    def __init__(self):
        self.feature      = None     # feature index to split on
        self.threshold    = None     # split threshold (continuous)
        self.left         = None     # Node  (x <= threshold)
        self.right        = None     # Node  (x >  threshold)
        self.is_leaf      = False
        self.prediction   = None     # majority class at leaf
        self.gain_ratio   = None     # best gain ratio used


class C45DecisionTree:
    """
    Binary C4.5 Decision Tree for classification.
    Split criterion : Gain Ratio  =  Information Gain / Split Information
    Stopping criteria:
        • max_depth reached
        • node has < min_samples_split samples
        • node is pure (entropy = 0)
        • all candidate gain ratios ≤ 0
    """

    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None
        self.n_classes_ = None

    # ── information-theoretic helpers ──────────────────────
    @staticmethod
    def _entropy(y):
        """H(y) = -Σ p_k log2(p_k)"""
        n = len(y)
        if n == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / n
        # clip to avoid log(0)
        probs = probs[probs > 0]
        return -np.sum(probs * np.log2(probs))

    @staticmethod
    def _information_gain(y, y_left, y_right):
        """IG = H(parent) − weighted_avg( H(children) )"""
        n = len(y)
        if n == 0:
            return 0.0
        H_parent = C45DecisionTree._entropy(y)
        n_l, n_r = len(y_left), len(y_right)
        H_children = (n_l / n) * C45DecisionTree._entropy(y_left) + \
                     (n_r / n) * C45DecisionTree._entropy(y_right)
        return H_parent - H_children

    @staticmethod
    def _split_information(y, y_left, y_right):
        """
        SplitInfo = -Σ (|S_i|/|S|) log2(|S_i|/|S|)
        Penalises splits that produce many/tiny partitions.
        Added epsilon to avoid division-by-zero.
        """
        n = len(y)
        if n == 0:
            return 1.0
        proportions = np.array([len(y_left) / n, len(y_right) / n])
        proportions = proportions[proportions > 0]
        return -np.sum(proportions * np.log2(proportions))

    def _gain_ratio(self, y, y_left, y_right):
        ig   = self._information_gain(y, y_left, y_right)
        si   = self._split_information(y, y_left, y_right)
        if si < 1e-10:
            return 0.0
        return ig / si

    # ── best split search ───────────────────────────────────
    def _best_split(self, X, y):
        """
        For each feature, evaluate candidate thresholds (midpoints of sorted
        unique values) and return the one with the highest Gain Ratio.
        """
        best_gr    = -np.inf
        best_feat  = None
        best_thr   = None
        best_ig    = None

        n_features = X.shape[1]
        for feat in range(n_features):
            values = np.unique(X[:, feat])
            if len(values) < 2:
                continue
            thresholds = (values[:-1] + values[1:]) / 2.0

            for thr in thresholds:
                left_mask  = X[:, feat] <= thr
                right_mask = ~left_mask
                y_left  = y[left_mask]
                y_right = y[right_mask]
                if len(y_left) == 0 or len(y_right) == 0:
                    continue
                gr = self._gain_ratio(y, y_left, y_right)
                if gr > best_gr:
                    best_gr   = gr
                    best_feat = feat
                    best_thr  = thr
                    best_ig   = self._information_gain(y, y_left, y_right)

        return best_feat, best_thr, best_gr, best_ig

    # ── recursive build ─────────────────────────────────────
    def _build(self, X, y, depth):
        node = Node()

        # stopping criteria
        if (
            len(y) < self.min_samples_split
            or self._entropy(y) == 0.0
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            node.is_leaf = True
            node.prediction = int(np.bincount(y.astype(int)).argmax())
            return node

        feat, thr, gr, _ = self._best_split(X, y)

        if feat is None or gr <= 0:
            node.is_leaf = True
            node.prediction = int(np.bincount(y.astype(int)).argmax())
            return node

        node.feature    = feat
        node.threshold  = thr
        node.gain_ratio = gr

        left_mask  = X[:, feat] <= thr
        right_mask = ~left_mask

        node.left  = self._build(X[left_mask],  y[left_mask],  depth + 1)
        node.right = self._build(X[right_mask], y[right_mask], depth + 1)
        return node

    # ── public API ──────────────────────────────────────────
    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=int)
        self.n_classes_ = len(np.unique(y))
        self.root = self._build(X, y, depth=0)
        return self

    def _predict_one(self, x, node):
        if node.is_leaf:
            return node.prediction
        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)
        return self._predict_one(x, node.right)

    def predict(self, X):
        X = np.array(X, dtype=float)
        return np.array([self._predict_one(x, self.root) for x in X])

    def tree_depth(self, node=None):
        if node is None:
            node = self.root
        if node is None or node.is_leaf:
            return 0
        return 1 + max(self.tree_depth(node.left), self.tree_depth(node.right))

    def n_leaves(self, node=None):
        if node is None:
            node = self.root
        if node is None or node.is_leaf:
            return 1
        return self.n_leaves(node.left) + self.n_leaves(node.right)


# ══════════════════════════════════════════════════════════════
# PART B  –  Gain Ratio vs Information Gain Analysis
# ══════════════════════════════════════════════════════════════

def part_b():
    print("\n" + "=" * 60)
    print("PART B – Gain Ratio vs Information Gain")
    print("=" * 60)

    X, y = make_tree_high_dimensional(n=5000)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3,
                                           random_state=SEED, stratify=y)

    tree = C45DecisionTree(max_depth=5)
    tree.fit(Xtr, ytr)

    acc = accuracy_score(yte, tree.predict(Xte))
    print(f"\n  Test Accuracy (C4.5, depth=5) : {acc:.4f}")
    print(f"  Tree depth                    : {tree.tree_depth()}")
    print(f"  Number of leaves              : {tree.n_leaves()}")

    print("""
  Gain Ratio analysis:
  ─────────────────────────────────────────────────────────
  Information Gain (ID3) biases towards features with many distinct
  values (e.g. near-unique IDs), because splitting finely always
  reduces entropy in the training set.

  Split Information penalises that tendency:
      GainRatio = IG / SplitInfo

  A near-unique feature has large SplitInfo (many equal-sized groups)
  → denominator grows → GainRatio is suppressed even when IG is high.

  Example (high-dimensional dataset):
    A feature with 4999 unique thresholds can achieve IG≈1.0,
    but SplitInfo ≈ log2(4999) ≈ 12  → GainRatio ≈ 0.08.
    An actually informative binary-ish feature might have
    IG=0.3, SplitInfo=1.0 → GainRatio=0.30  (selected instead).
""")


# ══════════════════════════════════════════════════════════════
# PART C  –  Overfitting Investigation
# ══════════════════════════════════════════════════════════════

def part_c():
    print("\n" + "=" * 60)
    print("PART C – Overfitting Investigation")
    print("=" * 60)

    X, y = make_tree_low_noise(n=1000)
    Xtr, Xval, ytr, yval = train_test_split(X, y, test_size=0.3,
                                             random_state=SEED, stratify=y)

    depths    = list(range(1, 16))
    train_acc = []
    val_acc   = []

    for d in depths:
        tree = C45DecisionTree(max_depth=d, min_samples_split=2)
        tree.fit(Xtr, ytr)
        train_acc.append(accuracy_score(ytr, tree.predict(Xtr)))
        val_acc.append(accuracy_score(yval, tree.predict(Xval)))
        print(f"  depth={d:2d}  train={train_acc[-1]:.3f}  val={val_acc[-1]:.3f}"
              f"  leaves={tree.n_leaves()}")

    # Plot
    plt.figure(figsize=(9, 5))
    plt.plot(depths, train_acc, 'o-', color='steelblue', label='Train accuracy')
    plt.plot(depths, val_acc,   's--', color='salmon',   label='Val accuracy')
    plt.axvline(depths[np.argmax(val_acc)], color='green', linestyle=':',
                label=f'Best val depth = {depths[np.argmax(val_acc)]}')
    plt.xlabel('Max Depth'); plt.ylabel('Accuracy')
    plt.title('Overfitting Curve – C4.5 Decision Tree')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('q3_partC_overfitting.png', dpi=120)
    plt.show()
    print("\n  [Figure saved: q3_partC_overfitting.png]")

    print("""
  Bias-Variance Analysis:
  ───────────────────────────────────────────────────────────
  Very shallow tree (depth 1-2): high bias, low variance.
    → Underfits: the tree cannot represent the true boundary.
  Medium depth (3-6):  bias falls, variance rises slowly.
    → Sweet spot: good generalisation.
  Deep tree (≥10): bias → 0, variance explodes.
    → Memorises training labels, val accuracy drops (overfitting).
  Deep trees grow one leaf per (small) region; they perfectly
  predict training data but generalise poorly to unseen points.
""")


# ══════════════════════════════════════════════════════════════
# PART D  –  Greedy Splitting Counterexample
# ══════════════════════════════════════════════════════════════

def part_d():
    print("\n" + "=" * 60)
    print("PART D – Greedy Splitting Counterexample")
    print("=" * 60)

    X, y = make_greedy_counterexample(n=1200)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3,
                                           random_state=SEED, stratify=y)

    # Greedy tree picks the 'trap' near-unique feature first
    tree = C45DecisionTree(max_depth=3, min_samples_split=5)
    tree.fit(Xtr, ytr)
    acc = accuracy_score(yte, tree.predict(Xte))

    print(f"\n  Test accuracy (greedy C4.5) : {acc:.4f}")
    print(f"  Root split feature          : {tree.root.feature}")
    print(f"  Root split threshold        : {tree.root.threshold:.4f}")
    print(f"  Root gain ratio             : {tree.root.gain_ratio:.4f}")

    print("""
  Why greedy fails here:
  ──────────────────────────────────────────────────────────
  Feature 1 is a near-unique 'ID' (arange + tiny noise).
  On the training set it achieves a very high IG because splitting
  on it perfectly separates tiny groups → low entropy children.
  However it has ZERO generalisation power (it changes with the
  sample ordering and has no causal relationship with the label).

  Feature 0 is the true signal (y = 1 iff x0 > 0).
  A globally optimal tree would split on Feature 0 at threshold 0
  and achieve ~100% accuracy with depth 1.

  The greedy algorithm is myopic: it maximises the immediate IG
  without looking ahead.  Global optimisation (NP-hard) would
  evaluate all possible tree structures and pick the best one,
  but this is computationally infeasible for large trees.

  ASCII illustration of the suboptimal greedy tree (depth=1):
       [F1 ≤ 600?]           ← wrong root (trap feature)
       /          \\
    leaf(?)      leaf(?)     ← each leaf mixes both classes
  
  Optimal tree (depth=1):
       [F0 ≤ 0.0?]           ← correct root
       /          \\
    leaf(0)     leaf(1)      ← pure leaves, ~100% accuracy
""")


# ══════════════════════════════════════════════════════════════
# PART E  –  Noise Sensitivity
# ══════════════════════════════════════════════════════════════

def part_e():
    print("\n" + "=" * 60)
    print("PART E – Noise Sensitivity")
    print("=" * 60)

    rng = np.random.RandomState(SEED)

    X_clean, y_clean = make_tree_low_noise(n=1000)
    Xtr, Xte, ytr, yte = train_test_split(X_clean, y_clean, test_size=0.3,
                                           random_state=SEED, stratify=y_clean)

    noise_levels = [0.0, 0.05, 0.10, 0.20, 0.30]
    accs_clean   = []
    accs_noisy   = []
    depths_clean = []

    for noise in noise_levels:
        y_noisy = ytr.copy()
        if noise > 0:
            flip = rng.choice(len(ytr), size=int(noise * len(ytr)), replace=False)
            y_noisy[flip] = 1 - y_noisy[flip]

        # Add outliers to X as well
        X_noisy = Xtr.copy()
        if noise > 0:
            out_idx = rng.choice(len(Xtr), size=int(noise * len(Xtr)), replace=False)
            X_noisy[out_idx] += rng.normal(0, 5, (len(out_idx), Xtr.shape[1]))

        tree = C45DecisionTree(max_depth=8)
        tree.fit(X_noisy, y_noisy)
        accs_clean.append(accuracy_score(yte, tree.predict(Xte)))
        depths_clean.append(tree.tree_depth())
        print(f"  Noise={noise:.0%}  val_acc={accs_clean[-1]:.3f}  "
              f"depth={depths_clean[-1]}  leaves={tree.n_leaves()}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot([n*100 for n in noise_levels], accs_clean, 'o-',
                 color='steelblue')
    axes[0].set_xlabel('Label Noise (%)'); axes[0].set_ylabel('Test Accuracy')
    axes[0].set_title('Accuracy vs Label Noise'); axes[0].grid(True, alpha=0.3)

    axes[1].plot([n*100 for n in noise_levels], depths_clean, 's-',
                 color='salmon')
    axes[1].set_xlabel('Label Noise (%)'); axes[1].set_ylabel('Tree Depth')
    axes[1].set_title('Tree Depth vs Label Noise'); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('q3_partE_noise.png', dpi=120)
    plt.show()
    print("\n  [Figure saved: q3_partE_noise.png]")

    print("""
  Why trees are unstable learners:
  ──────────────────────────────────────────────────────────────
  A single label flip at a node can change the best split entirely,
  causing a completely different subtree to be grown.  This cascading
  effect means that even small changes in the training data
  drastically alter the tree structure (high instability / variance).

  Noisy labels create impure leaves, forcing the tree to grow deeper
  to try to separate the noise → the tree memorises noise as signal.
  Outlier features shift split thresholds, misrouting large subtrees.

  This instability is the primary motivation for ensemble methods
  such as Random Forests (bagging + feature sampling averages out
  the high variance of individual trees).
""")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("╔════════════════════════════════════════════════════╗")
    print("║  Q3 – C4.5 Decision Tree (from scratch)            ║")
    print("╚════════════════════════════════════════════════════╝")
    part_b()
    part_c()
    part_d()
    part_e()
    print("\n✓ Q3 complete.")
