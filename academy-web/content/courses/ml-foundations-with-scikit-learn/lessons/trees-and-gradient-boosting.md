---
title: "Trees, random forests and gradient boosting"
type: handsOn
estimatedMinutes: 65
objectives:
  - "Explain how a decision tree splits data, and why a deep tree overfits"
  - "Describe how random forests average many trees and gradient boosting adds them in sequence"
  - "Compare linear and tree models fairly with the same pipeline and cross-validation"
resources:
  - title: "Ensembles: Gradient boosting, random forests, bagging, voting, stacking"
    url: "https://scikit-learn.org/stable/modules/ensemble.html"
    type: documentation
    source: "scikit-learn"
    note: "How HistGradientBoostingClassifier and RandomForestClassifier work, and their parameters."
  - title: "Why do tree-based models still outperform deep learning on tabular data?"
    url: "https://arxiv.org/abs/2207.08815"
    type: paper
    source: "Grinsztajn, Oyallon and Varoquaux, NeurIPS 2022"
    note: "Benchmarks showing why boosted trees are the default for tables."
videos:
  - youtubeId: "3CC4N4z3GJc"
    title: "Gradient Boost Part 1 (of 4): Regression Main Ideas"
    channel: "StatQuest with Josh Starmer"
  - youtubeId: "J4Wdy0Wc_xQ"
    title: "StatQuest: Random Forests Part 1 - Building, Using and Evaluating"
    channel: "StatQuest with Josh Starmer"
exercises:
  - title: "Watch a tree overfit"
    prompt: |
      Fit `DecisionTreeClassifier` inside `build_pipeline(..., scale=False)` with
      `max_depth` of 2, 4, 8 and None. For each, print training accuracy, test accuracy
      and cross-validated average precision. At which depth is the gap between training
      and test accuracy largest?
    hint: "Call `.score()` on both the training and the test set after fitting."
    solution: |
      ```python
      from sklearn.tree import DecisionTreeClassifier
      for depth in [2, 4, 8, None]:
          pipe = build_pipeline(DecisionTreeClassifier(max_depth=depth, random_state=42), scale=False)
          ap = cv_report(pipe, X_train, y_train)["average_precision"][0]
          pipe.fit(X_train, y_train)
          print(depth, round(pipe.score(X_train, y_train), 3), round(pipe.score(X_test, y_test), 3), round(ap, 3))
      ```
      Depth 4 gives the best average precision (0.573). With no depth limit the tree
      scores 1.000 on training data and only 0.680 on the test set, worse than always
      predicting "stays": it has memorised the training customers.
quiz:
  - question: "Why does a random forest usually generalise better than one deep tree?"
    options:
      - "Each tree is trained on all the data with all the columns"
      - "Averaging many trees trained on different bootstrap samples and column subsets cancels out much of each tree's noise"
      - "Forests use logistic regression at each leaf"
    answer: 1
    explanation: "Individual deep trees have high variance. Bagging plus random feature choice makes their errors less correlated, and the average is far more stable."
  - question: "Gradient boosting with default-ish settings scored lower than logistic regression on ChurnGuard. What is the most sensible next step?"
    options:
      - "Conclude boosting is bad for churn"
      - "Tune its learning rate, tree size and regularisation with cross-validation before drawing conclusions"
      - "Evaluate it on the training set instead"
    answer: 1
    explanation: "Boosting is sensitive to its settings. A fair comparison tunes each model family, which module 5 does."
---

Trees are the other great family of tabular models. They need no scaling, handle
interactions and non-linear effects by themselves, and, combined into ensembles, win
most tabular competitions. In this lesson you add three tree models to the comparison
and find out whether they beat the linear reference on ChurnGuard.

## How one tree decides

A decision tree asks a sequence of yes/no questions. The first split might be "is the
contract month-to-month?", then, on that side, "is tenure 6 months or less?", and so
on, until each leaf holds customers with a similar churn rate. To grow, the tree tries
every column and every cut point and picks the split that makes the two groups purest.

That greedy search is what makes trees powerful and fragile. Given enough depth a tree
can carve out a leaf for every training customer and score 100% on them while learning
nothing that generalises. You control this with `max_depth`, `min_samples_leaf` and
similar limits. On ChurnGuard the best single tree has depth 4 and an average precision
of 0.573, well below the linear model's 0.660. One tree is too blunt when shallow and
too noisy when deep.

## Forests: many trees, averaged

A **random forest** trains hundreds of deep trees, each on a bootstrap sample of the rows
and choosing among a random subset of columns at each split. Each tree overfits in its
own way; averaging their votes cancels much of that noise. Forests are hard to break:
the defaults work, more trees never hurt accuracy, and `min_samples_leaf` of a few
rows is usually the only setting worth touching.

## Boosting: trees in sequence

**Gradient boosting** builds small trees one after another. Each new tree fits the errors
the current ensemble still makes, and is added with a small weight, the learning rate.
After a few hundred rounds the ensemble can model subtle effects that forests miss. The
price is sensitivity: too many rounds or too large trees and it overfits; too small a
learning rate and it underfits. scikit-learn's `HistGradientBoostingClassifier` bins
numbers into histograms, which makes it fast on large data, and it supports early
stopping and missing values natively. XGBoost, LightGBM and CatBoost are popular
alternatives with the same idea.

## Write compare.py

Every candidate goes through the same `build_pipeline` and the same `cv_report`, so the
comparison is fair. Scaling is switched off for trees because they only care about the
order of values.

```python title="compare.py"
"""Milestone 4: compare linear models, random forests and gradient boosting."""
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from evaluate import cv_report, print_report, split
from prepare import build_pipeline, make_logistic

CANDIDATES = {
    "logistic alpha=1": build_pipeline(make_logistic(1.0)),
    "logistic alpha=20": build_pipeline(make_logistic(20.0)),
    "decision tree depth 4": build_pipeline(
        DecisionTreeClassifier(max_depth=4, random_state=42), scale=False),
    "random forest": build_pipeline(
        RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1),
        scale=False),
    "hist gradient boosting": build_pipeline(
        HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, random_state=42),
        scale=False),
}

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = split()
    for name, pipe in CANDIDATES.items():
        print_report(name, cv_report(pipe, X_train, y_train))
```

```text title="output"
logistic alpha=1       roc_auc 0.800±0.022  average_precision 0.660±0.046  ...
logistic alpha=20      roc_auc 0.800±0.023  average_precision 0.660±0.047  ...
decision tree depth 4  roc_auc 0.761±0.019  average_precision 0.573±0.039  ...
random forest          roc_auc 0.798±0.020  average_precision 0.655±0.042  ...
hist gradient boosting roc_auc 0.774±0.019  average_precision 0.622±0.026  ...
```

## Read the comparison

The random forest ties the logistic model within the noise (0.655 against 0.660, with
standard deviations around 0.04). Gradient boosting, with the settings chosen here,
does worse. That surprises many people who have heard that boosting always wins.

Two things explain it. First, the true churn rule in `make_data.py` is mostly additive
in log-odds, which is exactly the shape logistic regression assumes, plus a couple of
non-linear effects. Second, these boosting settings (300 rounds at learning rate 0.05
with default tree size) let it fit noise on 4,000 rows. Boosting is not bad here; it is
untuned.

That is the honest state of the comparison at the end of module 4: one simple model and
one robust ensemble are level, and the most flexible model needs tuning before it can be
judged. Module 5 tunes it with a randomised search and adds features that hand the
linear model the non-linear effects it cannot learn alone. Then you can decide on
evidence which model ChurnGuard ships.

## Practical defaults

For a new tabular problem, train a logistic regression and a gradient boosting model
with early stopping, through the same pipeline, and compare with cross-validation. Add a
random forest if you want a robust second opinion. Spend tuning effort on the boosting
model, and keep the logistic one as the reference that any complexity has to beat.
