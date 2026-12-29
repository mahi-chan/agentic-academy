---
title: "Gradient boosting from scratch"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Derive the residual and the Newton leaf value that boosting uses for log loss"
  - "Implement a gradient-boosted tree classifier on top of scikit-learn regression trees"
  - "Check the result against scikit-learn's HistGradientBoostingClassifier"
resources:
  - title: "XGBoost: A Scalable Tree Boosting System"
    url: "https://arxiv.org/abs/1603.02754"
    type: paper
    source: "Chen and Guestrin, KDD 2016"
    note: "Section 2 derives the same second-order leaf value with L2 regularisation that you code here."
videos:
  - youtubeId: "3CC4N4z3GJc"
    title: "Gradient Boost Part 1 (of 4): Regression Main Ideas"
    channel: "StatQuest with Josh Starmer"
    note: "Fitting trees to residuals, step by step, for regression."
  - youtubeId: "jxuNLH5dXCs"
    title: "Gradient Boost Part 3 (of 4): Classification"
    channel: "StatQuest with Josh Starmer"
    note: "The classification version: log-odds, residuals y - p and the leaf formula used in this lesson."
exercises:
  - title: "Why the Newton step matters"
    prompt: |
      Subclass GradientBoostedTrees so that each leaf keeps the tree's own value, the mean residual,
      instead of the Newton step. Train both versions for 300 trees at learning rate 0.1 and depth 3
      without early stopping, and print the best validation log loss and the round it was reached.
    hint: "For a fitted DecisionTreeRegressor, tree.tree_.value[:, 0, 0] holds the mean target of every node."
    solution: |
      ```python title="plain_vs_newton.py"
      import numpy as np
      from boost import GradientBoostedTrees
      from data import load, split_by_time, to_matrix

      class PlainGradientTrees(GradientBoostedTrees):
          """Same booster, but each leaf keeps the tree's own value: the mean residual (no Newton step)."""
          def fit(self, X, y, X_valid=None, y_valid=None, early_stopping_rounds=None):
              from boost import log_loss, sigmoid
              from sklearn.tree import DecisionTreeRegressor
              y = np.asarray(y, dtype=float)
              self.base_score_ = np.log(y.mean() / (1 - y.mean()))
              f, f_valid = np.full(len(y), self.base_score_), np.full(len(X_valid), self.base_score_)
              self.trees_, self.valid_loss_ = [], []
              for m in range(self.n_trees):
                  tree = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                                               random_state=0).fit(X, y - sigmoid(f))
                  values = tree.tree_.value[:, 0, 0].copy()          # mean residual in each leaf
                  self.trees_.append((tree, values))
                  f += self.learning_rate * values[tree.apply(X)]
                  f_valid += self.learning_rate * values[tree.apply(X_valid)]
                  self.valid_loss_.append(log_loss(y_valid, f_valid))
              return self

      train, valid, _ = split_by_time(load())
      X_train, y_train = to_matrix(train), train["default"].to_numpy()
      X_valid, y_valid = to_matrix(valid), valid["default"].to_numpy()
      for cls in (GradientBoostedTrees, PlainGradientTrees):
          model = cls(n_trees=300, learning_rate=0.1, max_depth=3).fit(X_train, y_train, X_valid, y_valid)
          best = int(np.argmin(model.valid_loss_))
          print(f"{cls.__name__:<22} best valid log loss {model.valid_loss_[best]:.4f} after {best + 1} trees")
      ```

      ```text title="output"
      GradientBoostedTrees   best valid log loss 0.2000 after 132 trees
      PlainGradientTrees     best valid log loss 0.2110 after 300 trees
      ```

      The plain version is still improving after 300 trees and is far behind. Residuals y - p are
      small numbers between -1 and 1, but one unit of log-odds is a large change when p is near 7%.
      Dividing by p(1 - p) converts a residual into the right step in log-odds, so each tree does far
      more useful work.
quiz:
  - question: "For log loss, what does each new tree in gradient boosting fit?"
    options:
      - "The residuals y - p, which are the negative gradient of the loss with respect to the log-odds"
      - "The original labels y"
      - "The predicted probabilities p"
    answer: 0
    explanation: "The derivative of log loss with respect to the raw score f is p - y. Fitting a tree to y - p moves every prediction downhill on the loss."
  - question: "In the leaf formula sum(y - p) / (sum(p(1 - p)) + l2), what does l2 do?"
    options:
      - "It shrinks leaf values towards zero, most strongly in leaves with few rows or confident predictions"
      - "It sets the learning rate"
      - "It removes leaves with negative values"
    answer: 0
    explanation: "When the hessian sum is small, a few residuals could produce a huge step. Adding l2 to the denominator caps that, exactly like L2 regularisation in XGBoost's reg_lambda."
---

Every boosting library hides the same short loop. Writing it yourself, in about sixty lines,
turns parameters like `learning_rate`, `max_depth`, `min_child_weight` and `reg_lambda` from
names to tune into ideas you understand. That is what this lesson does, on the CreditLens loans.

## The model is a sum in log-odds

A boosted classifier predicts a raw score `f(x)` in log-odds and turns it into a probability with
the sigmoid, `p = 1 / (1 + exp(-f))`. The score is a sum:

`f(x) = f0 + η · (tree_1(x) + tree_2(x) + ... + tree_M(x))`

`f0` is the starting point: the log-odds of the training default rate, `log(0.073 / 0.927)`, about
-2.5. Each tree adds a small correction, scaled by the learning rate `η`. Working in log-odds is
what lets a sum of trees produce valid probabilities: any real number maps to a probability
between 0 and 1.

## What each tree fits

For one loan with label `y` (0 or 1) and current probability `p`, the log loss is
`-[y log p + (1 - y) log(1 - p)]`. Its derivative with respect to the score `f` is remarkably
simple:

- gradient: `g = p - y`
- second derivative (hessian): `h = p (1 - p)`

To lower the loss, move each score against its gradient, in the direction `y - p`. That is the
**residual**: positive for a defaulter the model thinks is safe, negative for a good loan the model
thinks is risky. Gradient boosting fits a regression tree to these residuals. The tree groups loans
whose scores should move the same way, using splits on the features, so the correction carries
over to new loans with similar features.

## How far each leaf should move

The tree decides which loans share a leaf. How far to move them is a separate question. A second-order
(Newton) approximation of the loss around the current scores gives the best single step for a leaf:

`leaf value = Σ (y - p) / (Σ p(1 - p) + λ)`

The sums run over the training loans in that leaf. The numerator is how wrong the leaf is; the
denominator is how sharply the loss curves. When probabilities are near 0 or 1, `p(1 - p)` is tiny
and the same residual justifies a bigger step in log-odds. `λ` is L2 regularisation: it shrinks
leaves with little evidence. XGBoost and LightGBM compute exactly this, and call `λ` `reg_lambda`.
XGBoost's `min_child_weight` is a minimum on `Σ p(1 - p)` in a leaf.

## Write boost.py

The class follows the steps above. It uses scikit-learn's `DecisionTreeRegressor` only to choose
the splits, then replaces each leaf's value with the Newton step. It also records the validation
loss after every tree and supports early stopping, which the next lesson uses.

```python title="boost.py"
"""Gradient boosting for default prediction, written from scratch on top of scikit-learn trees."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeRegressor

from data import load, split_by_time, to_matrix
from metrics import report


def sigmoid(f):
    return 1.0 / (1.0 + np.exp(-f))


def log_loss(y, f):
    p = np.clip(sigmoid(f), 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


class GradientBoostedTrees:
    """Each tree fits the residuals y - p; each leaf then takes one Newton step on the log loss."""

    def __init__(self, n_trees=300, learning_rate=0.1, max_depth=3, min_samples_leaf=50,
                 subsample=1.0, l2=1.0, random_state=0):
        self.n_trees, self.learning_rate, self.max_depth = n_trees, learning_rate, max_depth
        self.min_samples_leaf, self.subsample, self.l2 = min_samples_leaf, subsample, l2
        self.random_state = random_state

    def fit(self, X, y, X_valid=None, y_valid=None, early_stopping_rounds=None):
        rng = np.random.default_rng(self.random_state)
        y = np.asarray(y, dtype=float)
        self.base_score_ = np.log(y.mean() / (1 - y.mean()))      # start from the base rate, in log-odds
        f = np.full(len(y), self.base_score_)
        f_valid = None if X_valid is None else np.full(len(X_valid), self.base_score_)
        self.trees_, self.valid_loss_ = [], []
        best, best_round = np.inf, 0
        for m in range(self.n_trees):
            p = sigmoid(f)
            grad, hess = y - p, p * (1 - p)                          # residual and its curvature
            rows = rng.random(len(y)) < self.subsample              # stochastic boosting
            tree = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                                         random_state=self.random_state).fit(X[rows], grad[rows])
            leaf = tree.apply(X[rows])
            values = np.zeros(tree.tree_.node_count)
            # Newton step per leaf: sum of residuals / (sum of p(1-p) + l2)
            np.add.at(values, leaf, grad[rows])
            denom = np.full(tree.tree_.node_count, self.l2)
            np.add.at(denom, leaf, hess[rows])
            values = np.divide(values, denom, out=np.zeros_like(values), where=denom > 0)
            self.trees_.append((tree, values))
            f += self.learning_rate * values[tree.apply(X)]
            if f_valid is not None:
                f_valid += self.learning_rate * values[tree.apply(X_valid)]
                self.valid_loss_.append(log_loss(y_valid, f_valid))
                if self.valid_loss_[-1] < best:
                    best, best_round = self.valid_loss_[-1], m + 1
                elif early_stopping_rounds and m + 1 - best_round >= early_stopping_rounds:
                    break
        if early_stopping_rounds and f_valid is not None:
            self.trees_ = self.trees_[:best_round]                  # keep the best round only
        self.best_iteration_ = len(self.trees_)
        return self

    def decision_function(self, X):
        f = np.full(len(X), self.base_score_)
        for tree, values in self.trees_:
            f += self.learning_rate * values[tree.apply(X)]
        return f

    def predict_proba(self, X):
        p = sigmoid(self.decision_function(X))
        return np.column_stack([1 - p, p])


def main():
    train, valid, _ = split_by_time(load())
    X_train, y_train = to_matrix(train), train["default"].to_numpy()
    X_valid, y_valid = to_matrix(valid), valid["default"].to_numpy()

    model = GradientBoostedTrees(n_trees=300, learning_rate=0.1, max_depth=3)
    model.fit(X_train, y_train, X_valid, y_valid)
    for m in (1, 10, 50, 100, 200, 300):
        print(f"  after {m:>3} trees: valid log loss {model.valid_loss_[m - 1]:.4f}")
    report("from scratch", y_valid, model.predict_proba(X_valid)[:, 1])

    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_depth=3,
                                         min_samples_leaf=50, l2_regularization=1.0,
                                         early_stopping=False, random_state=0)
    hgb.fit(X_train, y_train)
    report("scikit-learn HGB", y_valid, hgb.predict_proba(X_valid)[:, 1])


if __name__ == "__main__":
    main()
```

A few details are worth reading slowly.

- **Leaf values by node id.** `tree.apply(X)` returns the id of the leaf each row lands in.
  `np.add.at` sums residuals and hessians per leaf id, so `values[leaf_id]` is the Newton step and
  `values[tree.apply(X)]` gives every row its correction. Internal nodes keep zero; rows never land
  there.
- **Subsampling.** With `subsample < 1`, each tree is grown on a random share of rows. Friedman
  called this stochastic gradient boosting; it adds noise that reduces overfitting.
- **Missing values.** scikit-learn trees accept `NaN` and learn which side missing values go, so
  `employment_years` needs no imputation. Categories enter as integer codes, which a tree can split
  but only as if they were ordered. Module 3 does better.
- **Early stopping.** The loop tracks the best validation round and, if asked, stops once that many
  rounds pass without improvement and keeps only the trees up to the best round.

## Run it

```bash title="terminal"
python boost.py
```

```text title="output"
  after   1 trees: valid log loss 0.2467
  after  10 trees: valid log loss 0.2213
  after  50 trees: valid log loss 0.2047
  after 100 trees: valid log loss 0.2008
  after 200 trees: valid log loss 0.2003
  after 300 trees: valid log loss 0.2007
from scratch           AUC 0.8201  PR-AUC 0.3802  log loss 0.2007  Brier 0.0539
scikit-learn HGB       AUC 0.8174  PR-AUC 0.3881  log loss 0.2010  Brier 0.0538
```

It takes under a minute on a laptop. The first tree alone cuts the log loss from the base rate's
0.258 to 0.247. Most of the gain comes in the first hundred trees; by 300 the loss has started to
creep up again, the first sign of overfitting.

Sixty lines of NumPy reach an AUC of 0.820 and a log loss of 0.2007, already ahead of logistic
regression's 0.808 and 0.2079 from the last lesson. scikit-learn's `HistGradientBoostingClassifier`
with matching settings lands in the same place. It differs in details: it bins every feature into
at most 255 histogram bins before training, grows trees with its own split finder, and handles the
categories as numbers here too. Agreement to the third decimal is what you should expect from two
correct implementations of the same algorithm.

## How this maps to the libraries

| Your code | XGBoost | LightGBM | CatBoost |
|---|---|---|---|
| `n_trees` | `n_estimators` | `n_estimators` | `iterations` |
| `learning_rate` | `learning_rate` | `learning_rate` | `learning_rate` |
| `max_depth` | `max_depth` | `max_depth`, mostly `num_leaves` | `depth` |
| `min_samples_leaf` | `min_child_weight` (on hessians) | `min_child_samples` | `min_data_in_leaf` |
| `l2` | `reg_lambda` | `reg_lambda` | `l2_leaf_reg` |
| `subsample` | `subsample` | `subsample` with `subsample_freq=1` | `subsample` |
| `base_score_` | `base_score` | `init_score`, `boost_from_average` | automatic |

The libraries add speed (histograms, parallel split search, GPU), more regularisation, native
categorical handling and column sampling, but the core loop is the one you just wrote.

## Pitfalls

- **Fitting trees to labels instead of residuals.** The ensemble then learns the same thing again
  and again. Every tree after the first must see the current errors.
- **Forgetting the starting score.** Starting from 0 log-odds means p = 0.5 for everyone, and the
  first dozen trees are wasted moving towards 7%.
- **Using the mean residual as the leaf value.** It works for squared error, where the hessian is
  1, but not for log loss. The exercise shows how much slower it is.

### Key takeaways

- A boosted classifier is a sum of trees in log-odds, started at the base rate.
- Each tree fits the residuals y - p; each leaf takes a Newton step Σ(y - p) / (Σp(1 - p) + λ).
- The learning rate scales every step; λ shrinks leaves with little evidence.
- Your from-scratch model beats logistic regression and matches scikit-learn's implementation.
