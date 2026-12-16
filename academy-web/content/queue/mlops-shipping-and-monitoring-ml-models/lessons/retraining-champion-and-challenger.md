---
title: "Retraining: champion and challenger"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Choose a retraining window that reflects the world the model will serve"
  - "Compare a challenger with the champion on the same recent holdout, with rules fixed in advance"
  - "Promote through registry aliases and keep the old version ready"
resources:
  - title: "MLflow Model Registry: aliases"
    url: "https://mlflow.org/docs/latest/ml/model-registry/"
    type: documentation
    source: "MLflow"
    note: "Moving aliases between versions, which is how promotion and rollback work here."
  - title: "Rules of Machine Learning"
    url: "https://developers.google.com/machine-learning/guides/rules-of-ml"
    type: article
    source: "Google for Developers"
    note: "Rules on freshness, retraining and checking a model before export."
  - title: "Learning under concept drift: a review"
    url: "https://arxiv.org/abs/2004.05785"
    type: paper
    source: "arXiv"
    note: "A survey of ways to detect drift and adapt models, including window-based retraining."
quiz:
  - question: "Why does retrain.py train the challenger only on weeks 5 to 7 instead of all history plus the new weeks?"
    options:
      - "Because older rows describe prices and customers that no longer exist, and would pull the model back towards the old churn rate"
      - "Because more data always makes models worse"
      - "Because MLflow limits the size of a run"
    answer: 0
    explanation: "After concept drift, old data teaches the old relationship. A window that starts at the change teaches the current one, at the cost of fewer rows."
  - question: "Both models are scored on week 8. Why must the champion and challenger share the same holdout?"
    options:
      - "So the comparison measures the models, not differences between test sets"
      - "Because MLflow requires it"
      - "Because week 8 is the largest week"
    answer: 0
    explanation: "Average precision depends on the base rate. Comparing a champion scored on June with a challenger scored on week 8 would mostly measure the difference between June and week 8."
exercises:
  - title: "Try a wider window"
    prompt: |
      Change the challenger's training data to the last three months of history plus weeks 1 to 7,
      and run retrain.py on a fresh copy of the registry. Is the challenger still promoted? What
      happens to its calibration gap?
    hint: "Use history[history.snapshot >= '2026-04'] and concatenate weeks 1 to 7."
    solution: |
      With 10,200 rows from April onwards plus weeks 1 to 7, the challenger reaches about 0.506
      average precision on week 8 against the champion's 0.497, with a calibration gap of +5.8%.
      The gain is below the 0.01 rule and the gap is above 5 points, so it is not promoted. Most of
      its training rows come from before the price change, so it still under-predicts. More data
      is not better when most of it describes a world that has gone.
---

## When to retrain

Module 5 ended with a clear signal: from week 6 the model's probabilities are about ten points too low,
because basic customers now churn more after a price rise. Monitoring told you something changed; now
you need a model that knows about it.

There are two common triggers for retraining:

- **On a schedule**, for example every month. Simple and predictable, but it can retrain when nothing
  changed and wait too long when something did.
- **On an alert**, when monitoring shows a quality problem. More efficient, but only as good as your
  monitoring.

Many teams do both: a regular retrain, plus an early one when an alert fires. Either way, retraining is
not the same as deploying. A new model has to prove it is better before it replaces the current one.

## Choosing the training window

The most important decision in a retrain is which data to use. After concept drift, old data teaches
the old relationship. The monitoring table showed the change starting in week 5 (the campaign) and week
6 (the price rise), so the challenger trains only on weeks 5 to 7, the most recent weeks whose outcomes
are known. Week 8 is held out as the test.

That is just 1,800 rows, far fewer than the 10,000 the champion learned from. The exercise shows what
happens if you add the old history back: the model is pulled towards the old churn rate and stays
miscalibrated. When the world has changed, recent and relevant beats large.

## The retraining script

```python title="retrain.py"
"""Train a challenger on recent labelled data and promote it only if it beats the champion."""
import os

import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import average_precision_score, roc_auc_score

from features import FEATURES, TARGET
from train import CONFIG, build_pipeline

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("freshbox-churn")
MODEL_NAME = "freshbox-churn"
MIN_GAIN = 0.01             # the challenger must win by at least this much average precision
MAX_GAP = 0.05              # ...and its mean predicted risk must be within 5 points of reality
DRIFT_STARTED = 5           # monitoring raised its first alert in week 5

history = pd.read_csv("data/history.csv")
weeks = {w: pd.read_csv(f"data/live/week_{w:02d}.csv") for w in range(1, 9)}
# Labels up to week 8 have arrived. Hold out the newest week, and train only on the weeks
# since the drift began: older rows describe customers and prices that no longer exist.
holdout = weeks[8]
train_df = pd.concat([weeks[w] for w in range(DRIFT_STARTED, 8)])


def score(model, df: pd.DataFrame) -> dict:
    p = model.predict_proba(df[FEATURES])[:, 1]
    return {"roc_auc": round(roc_auc_score(df[TARGET], p), 4),
            "avg_precision": round(average_precision_score(df[TARGET], p), 4),
            "calibration_gap": round(float(df[TARGET].mean() - p.mean()), 4)}


client = MlflowClient()
champion_version = client.get_model_version_by_alias(MODEL_NAME, "champion").version
champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
champ_scores = score(champion, holdout)

with mlflow.start_run(run_name="challenger") as run:
    challenger = build_pipeline(CONFIG["model"], CONFIG["params"], CONFIG["seed"])
    challenger.fit(train_df[FEATURES], train_df[TARGET])
    chall_scores = score(challenger, holdout)
    mlflow.log_params({"train_rows": len(train_df), "trained_on": f"weeks {DRIFT_STARTED}-7",
                       "holdout": "live week 8"})
    mlflow.log_metrics({f"holdout_{k}": v for k, v in chall_scores.items()})
    mlflow.sklearn.log_model(sk_model=challenger, name="model")

print(f"champion   v{champion_version}: {champ_scores}")
print(f"challenger      : {chall_scores}")

new = mlflow.register_model(f"runs:/{run.info.run_id}/model", MODEL_NAME)
client.set_registered_model_alias(MODEL_NAME, "challenger", new.version)
wins = chall_scores["avg_precision"] >= champ_scores["avg_precision"] + MIN_GAIN
calibrated = abs(chall_scores["calibration_gap"]) <= MAX_GAP
if wins and calibrated:
    client.set_registered_model_alias(MODEL_NAME, "previous", champion_version)
    client.set_registered_model_alias(MODEL_NAME, "champion", new.version)
    print(f"promoted v{new.version} to champion; v{champion_version} kept as 'previous'")
else:
    print(f"kept v{champion_version} as champion; v{new.version} stays a challenger")
```

```bash title="terminal"
python retrain.py
```

```text title="output"
champion   v1: {'roc_auc': 0.7498, 'avg_precision': 0.4968, 'calibration_gap': 0.0798}
challenger      : {'roc_auc': 0.769, 'avg_precision': 0.5339, 'calibration_gap': 0.0169}
promoted v2 to champion; v1 kept as 'previous'
```

## Reading the comparison

Both models are scored on the same week 8 data, so differences come from the models, not the test set.

- **Average precision:** the challenger scores 0.534 against the champion's 0.497, a gain of 0.037.
- **ROC AUC:** 0.769 against 0.750, so it ranks a little better too.
- **Calibration gap:** +1.7% against +8.0%. The champion still under-predicts by eight points on this
  week; the challenger is close to reality.

Notice that both average precision numbers are much higher than the 0.315 the champion scored in June.
That does not mean either model got better: week 8's churn rate is 25%, more than double June's, and
average precision rises with the base rate. Comparing a metric across different test sets misleads;
comparing two models on the same test set does not.

## Rules fixed in advance

The script promotes only if both conditions hold:

1. The challenger's average precision beats the champion's by at least 0.01.
2. Its mean prediction is within five points of the real churn rate.

Write these rules before you look at results, and keep them in code. Otherwise every retrain turns into
an argument, and a model that is "a bit better on the metric I like today" slips through. The minimum gain
stops promotions that are just noise; the calibration rule stops a model that ranks well but would give
the business wrong numbers.

## Promotion is an alias change

When the challenger wins, three alias moves happen in the registry:

- The new version gets **challenger** as soon as it is registered.
- The old champion's version gets **previous**.
- The new version gets **champion**.

```bash title="terminal"
python registry.py
```

```text title="output"
v1  run=logreg-1.0  aliases=previous               avg_precision=0.3151
v2  run=challenger  aliases=challenger, champion   avg_precision=0.5339
```

Nothing was deleted and no version number changed. Version 1 is still there, with its run, parameters
and metrics, marked as the one to go back to. Any code that loads `models:/freshbox-churn@champion` now
gets version 2.

## Automating it safely

In a real system this script would run in a scheduled job or a workflow triggered by an alert. Two
safeguards are worth adding before you let it run on its own:

- **Keep a person in the loop for promotion at first.** Have the job open a pull request or post a
  message with the comparison table, and promote only when someone approves. Remove the approval once
  you trust the rules.
- **Run the module 3 tests on the challenger too,** including the behaviour tests. A model trained on a
  small recent window is more likely to learn something odd.

## What you have now

A challenger trained on the weeks after the change, a comparison on the same holdout with rules fixed in
advance, and a registry where version 2 is the champion and version 1 waits as previous. The last lesson
is about getting the new model in front of real traffic without risk, and getting it out again quickly
if something goes wrong.
