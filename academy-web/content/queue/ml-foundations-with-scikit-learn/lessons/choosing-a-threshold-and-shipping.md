---
title: "Choosing a threshold and shipping the model"
type: handsOn
estimatedMinutes: 65
objectives:
  - "Turn business costs into a profit function and choose the decision threshold that maximises it"
  - "Save a fitted pipeline with joblib and score new customers from a CSV"
  - "Plan what to monitor once the model is in use"
resources:
  - title: "Tuning the decision threshold for class prediction"
    url: "https://scikit-learn.org/stable/modules/classification_threshold.html"
    type: documentation
    source: "scikit-learn"
    note: "TunedThresholdClassifierCV and cost-sensitive learning."
  - title: "Model persistence"
    url: "https://scikit-learn.org/stable/model_persistence.html"
    type: documentation
    source: "scikit-learn"
    note: "joblib, skops and ONNX, and the security warning about loading pickles."
exercises:
  - title: "What if the offer gets more expensive?"
    prompt: |
      Change `OFFER_COST` in `costs.py` from 10 to 30 dollars and retrain. How does the
      chosen threshold move, how many of the 200 sample customers get an offer, and why?
    hint: "Each flagged non-churner now costs three times as much."
    solution: |
      With a 30-dollar offer, a false positive costs more and a true positive earns less
      (0.4 × 120 - 30 = 18 dollars instead of 38), so the profit-maximising threshold
      rises from 0.20 to 0.64 and only 26 of the 200 sample customers get an offer,
      instead of 106. The model's probabilities do not change at
      all; only the decision rule does. This is why the threshold belongs to the
      business, and the model's job is to rank and calibrate well.
quiz:
  - question: "Why choose the threshold with cross-validation on the training set rather than on the test set?"
    options:
      - "It is faster"
      - "The threshold is a modelling choice; choosing it on the test set would make the test profit optimistic"
      - "The test set has no labels"
    answer: 1
    explanation: "Like any hyperparameter, the threshold must be chosen without looking at the data used for the final check."
  - question: "Which is the most important thing to monitor first after launch?"
    options:
      - "The number of lines of code"
      - "Whether input data still looks like training data (missing rates, category mix, ranges) and how the score distribution moves"
      - "The training time"
    answer: 1
    explanation: "Labels arrive late (you only learn who churned next month), so input and score drift are your early warning."
---

ChurnGuard now ranks customers well. A ranking is not yet a decision: someone has to
decide who gets a retention offer. In this final lesson you choose that cut-off from the
money involved, save the whole pipeline as one file, score new customers from a CSV, and
plan how to keep the model honest after launch.

## From costs to a threshold

Module 3 wrote down what mistakes cost. Make it precise:

- Each flagged customer gets an offer that costs **10 dollars**.
- A churner who is not flagged costs about **120 dollars** of revenue.
- The offer keeps about **40%** of the churners who receive it.

So a true positive is worth 0.4 × 120 - 10 = 38 dollars, a false positive costs 10, and
the other two cells cost nothing extra compared with doing nothing. The profit of a set
of decisions is `38 × TP - 10 × FP`. scikit-learn's `TunedThresholdClassifierCV` takes a
scorer, tries many thresholds with cross-validation on the training set, and keeps the
one with the best score. The model's probabilities are unchanged; only the cut-off moves.

## Write predict.py

The costs live in their own small module, `costs.py`. That is not just tidiness: the saved
model stores a reference to `profit`, and `joblib.load` must be able to import it by name.
A function defined in the script you happen to run is stored as `__main__.profit`, which
breaks as soon as another program loads the model. `predict.py` has two modes: with no
argument it trains, chooses the threshold and saves the model; with a CSV path it loads
the model and scores those customers.

```python title="costs.py"
"""Business costs for ChurnGuard decisions. Kept in its own module so a saved model can find profit()."""
from sklearn.metrics import confusion_matrix

OFFER_COST = 10      # a retention discount we give each flagged customer
CHURN_LOSS = 120     # revenue lost when a customer we didn't flag leaves
SAVE_RATE = 0.4      # share of flagged would-be churners the offer keeps


def profit(y_true, y_pred) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return tp * (SAVE_RATE * CHURN_LOSS - OFFER_COST) - fp * OFFER_COST
```

```python title="predict.py"
"""Milestone 6b: pick a decision threshold from business costs, save the model, score customers."""
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer
from sklearn.model_selection import TunedThresholdClassifierCV

from costs import profit
from evaluate import split
from prepare import make_logistic
from tune import with_features


def train_and_save(path: str = "churnguard.joblib") -> None:
    X_train, X_test, y_train, y_test = split()
    tuned = TunedThresholdClassifierCV(
        with_features(make_logistic()), scoring=make_scorer(profit), cv=5, random_state=42
    ).fit(X_train, y_train)
    default_pred = (tuned.estimator_.predict_proba(X_test)[:, 1] >= 0.5).astype(int)
    print(f"Chosen threshold: {tuned.best_threshold_:.2f}")
    print(f"Test profit at 0.50:   ${profit(y_test, default_pred):,.0f}")
    print(f"Test profit at {tuned.best_threshold_:.2f}:   ${profit(y_test, tuned.predict(X_test)):,.0f}")
    joblib.dump(tuned, path)
    print(f"Saved {path}")


def score(csv_path: str, model_path: str = "churnguard.joblib") -> None:
    model = joblib.load(model_path)
    customers = pd.read_csv(csv_path)
    proba = model.estimator_.predict_proba(customers)[:, 1]
    out = customers[["customer_id"]].assign(
        churn_probability=np.round(proba, 3),
        send_offer=model.predict(customers).astype(bool),
    ).sort_values("churn_probability", ascending=False)
    print(out.head(10).to_string(index=False))
    print(f"{out.send_offer.sum()} of {len(out)} customers get an offer")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        score(sys.argv[1])
    else:
        train_and_save()
```

```bash title="terminal"
uv run predict.py
head -201 data/customers.csv > data/new_customers.csv   # 200 customers to score
uv run predict.py data/new_customers.csv
```

```text title="output"
Chosen threshold: 0.20
Test profit at 0.50:   $5,026
Test profit at 0.20:   $7,034
Saved churnguard.joblib
customer_id  churn_probability  send_offer
     C00102              0.976        True
     C00137              0.940        True
     ...
106 of 200 customers get an offer
```

(In real use the file to score would not contain a `churned` column; here it does,
because we reuse training rows to keep the example short, and the pipeline ignores it.)

## Read the result

The chosen threshold is 0.20, far below 0.5, because a missed churner costs much more
than a wasted offer. On the untouched test set it earns 7,034 dollars against 5,026 at
the default threshold: about 40% more from the same model, just by deciding differently.
This is often the single most valuable step in a real project, and it needs nothing but
a conversation with the people who own the budget.

The test set has now been used once, for this final check. That is the number to report.

## One file, one pipeline

`joblib.dump` saves the whole fitted object: the feature step, imputer medians, scaler
statistics, encoder categories, coefficients and threshold. Loading it gives back
exactly the model you evaluated, which removes the most common production bug, where
training and serving prepare data differently. Two rules come with it. Load the file with
the same scikit-learn version that saved it, and never load a joblib or pickle file from a
source you do not trust, because loading can run code. For sharing across teams,
look at `skops` or ONNX.

## After launch

A model starts going stale the day you ship it. Customers, prices and competitors change.
Plan three kinds of checks before launch:

1. **Input drift**: missing-value rates, category mixes (a new payment method?) and value
   ranges compared with the training data. These need no labels and catch broken data
   feeds within a day.
2. **Score drift**: the share of customers above the threshold and the average probability.
   A sudden jump means the inputs or the world changed.
3. **Outcome checks**: once you learn who actually churned, a month later, recompute average
   precision and profit on that month. Retrain on recent data when they fall, and keep the
   old model's numbers to compare.

Also measure the thing that matters: did the offers keep customers? Hold back a random
group of flagged customers who get no offer, and compare their churn with those who did.
That small experiment tells you the real value of ChurnGuard, which no offline metric
can.

## Where you are now

You have built the full workflow: framed the problem, explored and prepared the data,
evaluated honestly, compared model families, tuned and engineered features without
leakage, explained the model, chosen a threshold from business costs and shipped a single
file that scores new customers. The capstone asks you to do it all again on real data,
where nobody hands you the true rule.
