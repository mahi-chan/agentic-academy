---
title: "Feature engineering and data leakage"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Turn findings from exploration into features a model can use, inside the pipeline"
  - "Recognise target leakage and train-test contamination, and the warning signs of each"
  - "Check that every feature is available at prediction time"
resources:
  - title: "FunctionTransformer"
    url: "https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.FunctionTransformer.html"
    type: documentation
    source: "scikit-learn"
    note: "Wrap any function of a DataFrame as a pipeline step."
  - title: "Leakage in data mining: formulation, detection, and avoidance"
    url: "https://dl.acm.org/doi/10.1145/2020408.2020496"
    type: paper
    source: "Kaufman, Rosset and Perlich, KDD 2011"
    note: "The classic paper on leakage, with real competition examples."
exercises:
  - title: "Which feature helps?"
    prompt: |
      Add the three engineered features one at a time to the logistic pipeline (edit
      `add_features` or pass a smaller list to the numeric columns) and record the
      cross-validated average precision for each. Which feature gives most of the gain,
      and why does that match what you saw in module 2?
    hint: "Start with is_new_customer alone, then fiber_with_many_calls alone, then charge_per_product alone."
    solution: |
      Alone, `is_new_customer` gives 0.675, `fiber_with_many_calls` 0.667 and
      `charge_per_product` 0.660 (no change), against 0.660 with none.
      `is_new_customer` gives the largest single gain because the true churn
      rule has a jump for tenure of six months or less that a straight-line tenure effect
      cannot express. `fiber_with_many_calls` adds a smaller gain by encoding the
      interaction. `charge_per_product` adds roughly nothing: monthly charges already
      carry that information and the true rule does not use the ratio. Keep features that
      earn their place and drop the rest.
quiz:
  - question: "A column 'retention_call' (did the retention team call this customer?) lifts average precision from 0.66 to 0.93. What should you suspect first?"
    options:
      - "A great feature"
      - "Target leakage: the call happens after the customer asks to cancel, so it is not known when the prediction is needed"
      - "Overfitting from too many columns"
    answer: 1
    explanation: "A sudden huge jump from one column is the classic sign of leakage. Ask when the value is recorded relative to the moment you predict."
  - question: "Why put add_features inside the pipeline with FunctionTransformer instead of adding columns to the CSV once?"
    options:
      - "It runs faster"
      - "The same code then runs on new customers at prediction time, so training and serving cannot drift apart"
      - "scikit-learn requires it"
    answer: 1
    explanation: "Feature code that lives in the pipeline is saved with the model. New raw rows go in, and the features are computed the same way every time."
videos:
  - youtubeId: "dWhdWxgt5SU"
    title: "Yuriy Guts. TARGET LEAKAGE IN MACHINE LEARNING"
    channel: "AI Ukraine Conference"
---

Feature engineering means giving the model information in a form it can use. The best
features come straight from understanding the problem, and on ChurnGuard you already
have two hypotheses from module 2: new customers churn far more than a straight line
predicts, and support calls matter much more for fiber customers. This lesson turns them
into features, measures the gain, and then shows the trap that makes feature engineering
dangerous: leakage.

## From hypothesis to feature

A linear model gives tenure one slope. A 0/1 column `is_new_customer` (tenure of six
months or less) lets it add a separate jump for the first months. A 0/1 column
`fiber_with_many_calls` lets it give the fiber-and-many-calls combination its own weight.
A third idea, charge per product, tests whether price relative to what you get matters.

```python title="features.py"
"""Milestone 5b: feature engineering that a linear model can't do on its own."""
import pandas as pd
from sklearn.preprocessing import FunctionTransformer


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["is_new_customer"] = (X["tenure_months"] <= 6).astype(int)
    X["fiber_with_many_calls"] = (
        (X["internet"] == "fiber") & (X["support_calls"] >= 3)
    ).astype(int)
    X["charge_per_product"] = X["monthly_charges"] / X["num_products"]
    return X


FEATURE_STEP = FunctionTransformer(add_features)
EXTRA_NUMERIC = ["is_new_customer", "fiber_with_many_calls", "charge_per_product"]
```

`FunctionTransformer` wraps the function as a pipeline step. `tune.py` from the previous
lesson builds the full pipeline as features, then preprocessing, then the model, and
adds the three new columns to the numeric list. Because the feature code is a step,
it runs on new customers at prediction time exactly as it ran in training.

## Measure the gain

Running `tune.py` gives the logistic model with features an average precision of 0.680
against 0.660 without, and ROC AUC 0.810 against 0.800. That is the largest single
improvement in the course so far, bigger than tuning gave boosting, and it came from two
lines of domain knowledge. Tuned boosting gains nothing from the same features (0.672
both ways), because trees can already find a tenure cut point and an interaction on their
own. That contrast is the general lesson: engineered features matter most for models
that cannot discover structure themselves.

Do the exercise to see which feature earns its place. Not every idea helps, and a
feature that adds nothing still costs you complexity and maintenance.

## Leakage: when a feature knows the answer

**Target leakage** happens when a feature contains information that would not be
available at the moment you make the prediction. The model learns to read the answer
from it, scores brilliantly in cross-validation, and fails in production.

Here is a realistic example. Suppose the CRM has a column `retention_call`, set when the
retention team phones a customer. The team mostly phones customers who have already
asked to cancel. Add it to the data and watch:

```python title="leak_demo.py"
"""What leakage looks like: a column that is only filled in after a customer decides to leave."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from evaluate import cv_report, print_report, split
from prepare import CATEGORICAL, NUMERIC, make_logistic


def pipeline_for(numeric: list[str]) -> Pipeline:
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", make_logistic())])


X_train, X_test, y_train, y_test = split()
rng = np.random.default_rng(0)
# The retention team calls most customers after they have asked to cancel.
called = (y_train == 1) & (rng.random(len(y_train)) < 0.7)
X_leaky = X_train.assign(retention_call=called.astype(int))

print_report("with retention_call", cv_report(pipeline_for(NUMERIC + ["retention_call"]), X_leaky, y_train))
print_report("without it", cv_report(pipeline_for(NUMERIC), X_train, y_train))
```

```text title="output"
with retention_call    roc_auc 0.945±0.005  average_precision 0.929±0.008  precision 0.973±0.015  ...
without it             roc_auc 0.800±0.022  average_precision 0.660±0.046  precision 0.679±0.044  ...
```

Average precision jumps from 0.66 to 0.93 because the column is recorded after the
decision to leave. In production, when you score customers at the start of the month,
nobody has been called yet, and the feature is zero for everyone.

Warning signs of leakage:

- **One column produces a huge jump**, or the model becomes almost perfect.
- **Feature importance is dominated by a single, oddly specific column**.
- **The column's meaning involves the outcome**: cancellation reasons, final bills,
  "account closed" flags, refunds, exit survey answers.
- **Timestamps after the prediction date**: anything updated when the customer left.

The fix is a question you ask of every column: *would I know this value at the moment I
need the prediction?* If not, drop it, or rebuild it as of that moment.

## Train-test contamination

The second kind of leakage comes from the workflow, not the data. Computing statistics
on all rows before splitting (scaling, imputing, target encoding, selecting features by
their correlation with the target) lets test information into training. Duplicate
customers on both sides of the split do the same. Pipelines, which you have used since
module 2, prevent the first kind: every statistic is learned inside the training fold.
For duplicates and repeated customers, deduplicate or use `GroupKFold`.

## A feature checklist

Before a feature goes into ChurnGuard, it must pass four checks: it is available at
prediction time, it is computed inside the pipeline, it improves cross-validated average
precision by more than the noise, and you can explain why it should help. The first two
are non-negotiable; the last two keep the model simple.
