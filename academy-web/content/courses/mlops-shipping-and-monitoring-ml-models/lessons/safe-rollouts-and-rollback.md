---
title: "Safe rollouts and rollback"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Run a new model in shadow mode next to the live one and compare their decisions on real traffic"
  - "Choose between shadow, canary and blue-green rollouts"
  - "Roll back to the previous model in seconds with an alias change"
resources:
  - title: "Canary release"
    url: "https://martinfowler.com/bliki/CanaryRelease.html"
    type: article
    source: "martinfowler.com"
    note: "The canary pattern: send a small share of traffic to the new version first."
  - title: "Blue-green deployment"
    url: "https://martinfowler.com/bliki/BlueGreenDeployment.html"
    type: article
    source: "martinfowler.com"
    note: "Keeping two production environments so a switch and a switch back are instant."
  - title: "Continuous Delivery for Machine Learning"
    url: "https://martinfowler.com/articles/cd4ml.html"
    type: article
    source: "martinfowler.com"
    note: "How shadow and canary deployments fit into a delivery pipeline for models."
videos:
  - youtubeId: "1NUshG4ahoU"
    title: "Shadow Deployment in Machine Learning Explained in 60 Seconds | Safe Model Rollouts"
    channel: "1 Minute Glossary - AI ML"
quiz:
  - question: "In shadow mode, which model's answer does the caller receive?"
    options:
      - "Only the live model's; the shadow's score is logged for comparison and never returned"
      - "The average of both"
      - "The shadow's, if it is higher"
    answer: 0
    explanation: "Shadow mode changes nothing for users. It shows how the new model would have behaved on real requests before anyone depends on it."
  - question: "What does rollback.py change?"
    options:
      - "Only the champion and previous aliases; no model is retrained, copied or deleted"
      - "It deletes version 2"
      - "It retrains version 1 on new data"
    answer: 0
    explanation: "Because promotion was an alias move, rollback is the reverse move. Exporting and redeploying then puts the old model back in service."
exercises:
  - title: "Add a canary"
    prompt: |
      Change serve.py so that, when CANARY_SHARE is set (for example 0.1), that share of requests is
      answered by the second model instead of only being logged. Make the choice stable per customer,
      so the same customer always gets the same model, and log which model answered.
    hint: "Hash the customer id with hashlib and compare the result, scaled to 0 to 1, with the share."
    solution: |
      ```python
      import hashlib

      CANARY_SHARE = float(os.environ.get("CANARY_SHARE", "0"))

      def in_canary(customer_id: int) -> bool:
          digest = hashlib.sha256(str(customer_id).encode()).digest()
          return int.from_bytes(digest[:4], "big") / 2**32 < CANARY_SHARE

      # inside predict(), after building row:
      use_new = shadow is not None and in_canary(customer.customer_id)
      chosen = shadow if use_new else model
      p = round(float(chosen.predict_proba(row)[0, 1]), 4)
      version = "canary" if use_new else MODEL_VERSION
      ```

      Report `version` in the response and the log. Hashing the id, rather than picking at random
      per request, keeps each customer's experience consistent and makes the two groups easy to
      compare later.
---

## Offline wins are not enough

The challenger beat the champion on week 8, but a holdout is still a test. Real traffic can differ in
ways the holdout does not show: customers the new window never saw, a feature that behaves differently
online, or simply a bug in how the new model was exported. Safe rollouts put a new model in front of real
traffic gradually, and keep the way back short.

## Three rollout patterns

- **Shadow:** the new model scores every request, but only the old model's answer is returned. The
  shadow's scores are logged and compared. Users are never affected. Use it first, always, when the
  model's input is just the request.
- **Canary:** a small share of requests, say 5 or 10%, gets the new model's answer. You watch errors and
  business numbers for that group and raise the share step by step. Use it once shadow results look good.
- **Blue-green:** two complete environments run side by side, and traffic switches from one to the
  other all at once. Switching back is just as fast. Useful when the change is bigger than a model, such
  as new code and a new model together.

## Shadow mode in the FreshBox API

The API already supports a shadow model. When `SHADOW_MODEL_DIR` is set, it loads a second model and,
for every request, adds `shadow_probability` to the log line. The response does not change. These are
the relevant lines of `serve.py`:

```python title="serve.py (shadow parts)"
SHADOW_DIR = os.environ.get("SHADOW_MODEL_DIR")    # optional second model, scored silently
shadow = joblib.load(Path(SHADOW_DIR) / "model.joblib") if SHADOW_DIR else None

    if shadow is not None:   # logged for comparison, never returned to the caller
        record["shadow_probability"] = round(float(shadow.predict_proba(row)[0, 1]), 4)
```

Export the challenger next to the champion and start the API with both:

```bash title="terminal"
python export_model.py challenger models_challenger
SHADOW_MODEL_DIR=models_challenger uvicorn serve:app --port 8000 &
python replay.py http://localhost:8000 data/live/week_08.csv
```

```text title="output"
sent 600 requests: 600 ok, 0 failed
```

## Compare the two models' decisions

```python title="compare_shadow.py"
"""Compare the live model with the shadow model from the prediction log."""
import pandas as pd

from serve import risk_band

log = pd.read_json("logs/predictions.jsonl", lines=True).dropna(subset=["shadow_probability"])
live, shadow = log.churn_probability, log.shadow_probability
bands_live, bands_shadow = live.map(risk_band), shadow.map(risk_band)
print(f"requests compared:        {len(log)}")
print(f"mean live probability:    {live.mean():.3f}")
print(f"mean shadow probability:  {shadow.mean():.3f}")
print(f"same risk band:           {(bands_live == bands_shadow).mean():.1%}")
print(f"moved up to 'high':       {((bands_shadow == 'high') & (bands_live != 'high')).sum()}")
print(pd.crosstab(bands_live, bands_shadow, rownames=["live"], colnames=["shadow"]))
```

```text title="output"
requests compared:        600
mean live probability:    0.174
mean shadow probability:  0.236
same risk band:           71.5%
moved up to 'high':       59
shadow  high  low  medium
live                     
high      68    0       0
low        0  224     111
medium    59    1     137
```

This is the comparison the retention team cares about. The challenger raises the average predicted risk
from 17.4% to 23.6%, close to week 8's real churn rate of 25.3%. Seven in ten customers keep the same
risk band. The changes are all in one direction: 59 customers move from medium to high, and 111 from low
to medium. Only one moves down.

That tells the team what switching would mean in practice: about 60 more customers a week would be
flagged as high risk, which is more calls to make. Whether that is right is a business decision, and
shadow mode lets you make it with real numbers before anything changes for customers.

## Switch, then keep the way back short

When the shadow results are accepted, put the champion in service: export it and build a new image.

```bash title="terminal"
python export_model.py champion models
docker build -t freshbox-churn:2 .
```

If something goes wrong after the switch, roll back. Because promotion was only an alias move, rollback
is the reverse move:

```python title="rollback.py"
"""Point 'champion' back at the version tagged 'previous'. Nothing is retrained or deleted."""
from mlflow import MlflowClient
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
MODEL_NAME = "freshbox-churn"
client = MlflowClient()
current = client.get_model_version_by_alias(MODEL_NAME, "champion").version
previous = client.get_model_version_by_alias(MODEL_NAME, "previous").version
client.set_registered_model_alias(MODEL_NAME, "champion", previous)
client.set_registered_model_alias(MODEL_NAME, "previous", current)
print(f"champion: v{current} -> v{previous}")
```

```text title="output"
champion: v2 -> v1
```

```text title="output"
v1  run=logreg-1.0  aliases=champion               avg_precision=0.3151
v2  run=challenger  aliases=challenger, previous   avg_precision=0.5339
```

Version 1 is the champion again and version 2 is previous, ready to come back once the problem is
understood. Then export the champion and redeploy, or simply redeploy the previous image,
`freshbox-churn:1`, which you kept for exactly this reason. Either takes minutes, and neither requires
retraining anything.

## A rollout checklist

1. The challenger passed the same tests and quality gate as any model in CI.
2. It beat the champion on the same recent holdout, by rules written in advance.
3. Shadow mode on real traffic showed no errors and decisions the business accepts.
4. A canary, if you use one, showed no rise in errors or complaints.
5. The previous model and image are kept, and someone knows the rollback command.
6. Monitoring is updated: its reference data now comes from the new model's training window.

## What you built

Across six modules you built a complete, small MLOps system: a reproducible training pipeline, tracked
experiments and a model registry with aliases, a validated and logged prediction API, tests with a
quality gate, a container image and a CI workflow, monitoring that caught both data drift and concept
drift, and a retraining and rollout process that can promote a better model and undo it in seconds.
The tools will change over the years; the habits behind them will not.
