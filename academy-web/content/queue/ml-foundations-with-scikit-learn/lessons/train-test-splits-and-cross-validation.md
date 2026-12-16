---
title: "Train, test and cross-validation"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Explain why a model must be scored on data it never saw, and what goes wrong otherwise"
  - "Use stratified k-fold cross-validation to estimate performance and its spread"
  - "Keep a final test set untouched until the very end of model selection"
resources:
  - title: "Cross-validation: evaluating estimator performance"
    url: "https://scikit-learn.org/stable/modules/cross_validation.html"
    type: documentation
    source: "scikit-learn"
    note: "All the splitters, cross_validate and the diagrams in this lesson's spirit."
  - title: "An Introduction to Statistical Learning, chapter 5"
    url: "https://www.statlearning.com"
    type: course
    source: "James, Witten, Hastie, Tibshirani and Taylor"
    note: "Free book. Chapter 5 covers resampling methods with clear pictures."
exercises:
  - title: "How much does the split matter?"
    prompt: |
      Train the logistic pipeline five times with `train_test_split(..., random_state=s)`
      for `s` from 0 to 4 and print the test accuracy each time. Then run 5-fold
      cross-validation on the training set. Compare the spread of the five single-split
      scores with the standard deviation that cross-validation reports.
    hint: "Loop over seeds and call `build_pipeline(make_logistic()).fit(...).score(...)`."
    solution: |
      ```python
      for s in range(5):
          a, b, c, d = train_test_split(X, y, test_size=0.2, stratify=y, random_state=s)
          print(s, round(build_pipeline(make_logistic()).fit(a, c).score(b, d), 3))
      ```
      The five single-split accuracies range from about 0.749 to 0.765. Five-fold
      cross-validation on the training set gives 0.765 ± 0.015. One split can easily
      move the score by a point or two, which is the size of many "improvements" people
      report. Cross-validation shows you that noise.
quiz:
  - question: "You try 40 model settings and pick the one with the best test-set score. What is wrong?"
    options:
      - "Nothing, that is what the test set is for"
      - "The test set has been used to choose, so its score is now optimistic; selection should use cross-validation on the training set"
      - "40 settings is too few"
    answer: 1
    explanation: "Every choice made by looking at a set leaks a little of it into the model. Keep the test set for one final check after all choices are made."
  - question: "Why StratifiedKFold rather than plain KFold for churn?"
    options:
      - "It is faster"
      - "Each fold keeps the overall churn rate, so fold scores are comparable"
      - "It shuffles the columns"
    answer: 1
    explanation: "Without stratification a fold can have noticeably more or fewer churners, which adds noise to the scores for no reason."
---

You now have a pipeline that takes raw customers and returns predictions. Before you try
other models, you need a measuring stick you can trust. This lesson is about how to
estimate, honestly, how well a model will do on customers it has never seen.

## The three-way picture

Think of your data as having three jobs.

- **Training data** is what `fit` learns from.
- **Validation data** is what you use to compare models and settings.
- **Test data** is a final exam, used once, after every decision is made.

If the same rows do two jobs, the score lies. A model scored on its own training rows
looks better than it is because it has partly memorised them. A model chosen by its
test score looks better than it is because you picked the luckiest of many tries. Both
mistakes are common, and both produce numbers that collapse in production.

## Cross-validation instead of one validation split

With 4,000 training rows you could cut off 1,000 for validation, but then you train on
less data and your comparison rests on one random cut. **K-fold cross-validation** uses
the data better. It splits the training set into k folds, trains k times, each time
holding out a different fold, and reports the k scores. Every row is used for
validation exactly once, and you get a spread as well as an average.

For classification use `StratifiedKFold`, which keeps the churn rate the same in every
fold, and set `shuffle=True` with a fixed `random_state` so the folds are random but
repeatable. Five folds is a good default; ten gives slightly better estimates at twice
the cost.

Because the whole pipeline is passed to cross-validation, the imputer, scaler and
encoder are refitted on each training fold. This is the payoff from the previous lesson:
no information from the held-out fold leaks into preprocessing.

## Write evaluate.py

`evaluate.py` holds the fixed split and a reusable cross-validation report. Every model
in modules 4 to 6 is compared with `cv_report`, and the test set from `split()` is only
used at the end.

```python title="evaluate.py"
"""Milestone 3: honest evaluation with a held-out test set and cross-validation."""
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from prepare import build_pipeline, load_data, make_logistic

SCORING = ["roc_auc", "average_precision", "precision", "recall", "f1"]


def split():
    X, y = load_data()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def cv_report(pipeline, X, y, folds: int = 5) -> dict:
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=SCORING)
    return {m: (scores[f"test_{m}"].mean(), scores[f"test_{m}"].std()) for m in SCORING}


def print_report(name: str, report: dict) -> None:
    cells = "  ".join(f"{m} {mean:.3f}±{std:.3f}" for m, (mean, std) in report.items())
    print(f"{name:<22} {cells}")


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = split()
    pipe = build_pipeline(make_logistic())
    print_report("logistic (5-fold CV)", cv_report(pipe, X_train, y_train))
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    print(confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, digits=3))
```

```bash title="terminal"
uv run evaluate.py
```

```text title="output"
logistic (5-fold CV)   roc_auc 0.800±0.022  average_precision 0.660±0.046  precision 0.679±0.044  recall 0.496±0.033  f1 0.572±0.023
[[598  85]
 [173 144]]
              precision    recall  f1-score   support

           0      0.776     0.876     0.823       683
           1      0.629     0.454     0.527       317

    accuracy                          0.742      1000
```

Do not worry yet about what all five metrics mean; that is the next lesson. Focus on the
`±` numbers. A standard deviation of 0.02 on ROC AUC across folds tells you that two
models whose averages differ by 0.005 are not meaningfully different. Without the spread
you would happily declare a winner.

## How noisy is one split?

Run the exercise below and you will see test accuracy for the same model move between
about 0.749 and 0.765 depending only on which customers land in the test set. That
spread is as large as the gain from many tuning tricks. This is why the course never
reports a single split's score as evidence that one model beats another.

## When the rows are not independent

K-fold assumes rows are independent and that the future looks like the past. Two common
cases break that.

- **Time.** If you predict next month's churn, train on earlier months and validate on
  later ones. Shuffled folds let the model peek at the future. scikit-learn's
  `TimeSeriesSplit` handles this.
- **Groups.** If one customer appears in several rows (one per month, say), all of their
  rows must be on the same side of the split. Use `GroupKFold` with the customer id as
  the group.

ChurnGuard has one row per customer and no time column, so stratified k-fold is right.
Keep the two exceptions in mind for the capstone, where real data often has both.

## The rule to remember

Choose with cross-validation on the training set. Confirm once on the test set. If the
test score disappoints, resist the urge to go back and tweak until it looks better;
doing that turns the test set into a validation set and you lose your only unbiased
estimate.
