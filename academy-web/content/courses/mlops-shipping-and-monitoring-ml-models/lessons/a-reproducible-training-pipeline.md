---
title: "A reproducible training pipeline"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Generate the FreshBox dataset and split it by time, not at random"
  - "Put preprocessing and the model into one scikit-learn Pipeline so serving cannot drift from training"
  - "Save the model with metadata that says exactly how it was made"
resources:
  - title: "Pipelines and composite estimators"
    url: "https://scikit-learn.org/stable/modules/compose.html"
    type: documentation
    source: "scikit-learn"
    note: "Pipeline and ColumnTransformer, the two pieces that keep preprocessing with the model."
  - title: "Model evaluation: precision, recall and average precision"
    url: "https://scikit-learn.org/stable/modules/model_evaluation.html"
    type: documentation
    source: "scikit-learn"
    note: "What ROC AUC, average precision and the Brier score measure."
  - title: "Model persistence"
    url: "https://scikit-learn.org/stable/model_persistence.html"
    type: documentation
    source: "scikit-learn"
    note: "Ways to save models, and why version pinning matters when you load them."
quiz:
  - question: "Why does train.py validate on the latest month instead of a random 20% of rows?"
    options:
      - "Because in production the model always predicts the future from the past, and the split should copy that"
      - "Because random splits are slower"
      - "Because scikit-learn cannot split at random"
    answer: 0
    explanation: "A random split lets the model learn from months that come after some of the rows it is tested on. A time split measures what you will actually get."
  - question: "The scaler is fitted inside the Pipeline rather than once on the whole dataset. What does that prevent?"
    options:
      - "Leaking information from the validation rows into training, and serving with different scaling than training"
      - "Overfitting caused by too many features"
      - "The need to save the model"
    answer: 0
    explanation: "Fitting on the training rows only keeps validation honest, and saving the fitted Pipeline means the API applies exactly the same transforms."
exercises:
  - title: "See what a random split reports"
    prompt: |
      Copy train.py's evaluation and train the same pipeline on a random split instead: 2,000 rows
      held out with `train_test_split(..., random_state=42, stratify=...)`. Compare the metrics with
      the time split. Why is the gap small on this data, and when would it be large?
    hint: "Look at how the six history months were generated: did anything change between them?"
    solution: |
      ```python
      from sklearn.model_selection import train_test_split
      tr, va = train_test_split(df, test_size=2000, random_state=42, stratify=df[TARGET])
      pipe = build_pipeline("logreg", {"alpha": 1.0}, 42).fit(tr[FEATURES], tr[TARGET])
      print(evaluate(pipe, va))
      # {'roc_auc': 0.7649, 'avg_precision': 0.3342, 'brier': 0.0891, 'recall_at_top10': 0.3202}
      ```

      The random split looks slightly better on ROC AUC and average precision. The gap is small
      because the six history months come from the same process, so the past looks like the future.
      In a business where customers, prices or campaigns change from month to month, a random split
      would mix future rows into training and report a score you will never see in production.
---

## Set up the project

Make one folder for the whole course and keep every file in it. These are the exact versions the
course was tested with; pinning them is the first step to a model you can rebuild.

```text title="requirements.txt"
fastapi==0.168.1
uvicorn==0.57.0
scikit-learn==1.10.0
pandas==3.1.2
numpy==2.5.5
joblib==1.6.0
pydantic==2.14.4
```

```text title="requirements-dev.txt"
-r requirements.txt
pytest==9.2.0
httpx==0.29.0
mlflow==3.18.1
scipy==1.18.1
```

```bash title="terminal"
mkdir freshbox && cd freshbox
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

`requirements.txt` holds only what the API needs to run. `requirements-dev.txt` adds the tools for
training, tracking and testing. Keeping them apart keeps the production image small.

## The data

FreshBox's data comes from a script with a fixed random seed, so your numbers match the course. It
writes six monthly snapshots of 2,000 customers each for training, and eight weeks of "live" traffic
that you will use later for monitoring. Two things change in the live weeks: from week 5 a campaign
brings in many new, heavily discounted customers, and from week 6 the basic plan gets more
expensive, which makes basic customers likelier to leave.

```python title="make_data.py"
"""Generate FreshBox, a meal-kit subscription business: training history and eight weeks of live traffic."""
from pathlib import Path

import numpy as np
import pandas as pd

PLANS = ["basic", "family", "premium"]
REGIONS = ["north", "south", "east", "west"]


def customers(rng, n, first_id, *, new_customer_share=0.15, discount_boost=0.0, basic_price_rise=0.0):
    new = rng.random(n) < new_customer_share
    tenure = np.where(new, rng.integers(1, 4, n), rng.gamma(2.2, 7.0, n).round() + 1).astype(int)
    plan = rng.choice(PLANS, n, p=[0.5, 0.35, 0.15])
    orders = rng.poisson(np.where(plan == "family", 5.0, 3.5) + 0.04 * np.minimum(tenure, 24))
    basket = rng.normal(np.select([plan == "basic", plan == "family"], [38, 61], 85), 9).round(2)
    discount = np.clip(rng.beta(2, 7, n) + discount_boost + np.where(new, 0.15, 0), 0, 1).round(3)
    tickets = rng.poisson(0.35, n)
    days_since = np.clip(rng.exponential(np.where(orders == 0, 30, 6)), 0, 90).round().astype(int)
    app = rng.random(n) < 0.62
    region = rng.choice(REGIONS, n)

    logit = (-1.1 - 0.05 * np.minimum(tenure, 30) - 0.32 * orders + 2.4 * discount + 0.45 * tickets
             + 0.045 * days_since - 0.35 * app + np.where(plan == "premium", -0.4, 0)
             + np.where(plan == "basic", basic_price_rise, 0))
    churned = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame({
        "customer_id": np.arange(first_id, first_id + n), "tenure_months": tenure, "plan": plan,
        "region": region, "orders_30d": orders, "avg_basket": basket, "discount_share": discount,
        "support_tickets": tickets, "days_since_last_order": days_since, "uses_app": app,
        "churned": churned.astype(int),
    })


def main(root: Path = Path("data")) -> None:
    rng = np.random.default_rng(7)
    (root / "live").mkdir(parents=True, exist_ok=True)
    frames, next_id = [], 100_000
    for month in range(1, 7):
        df = customers(rng, 2_000, next_id)
        df.insert(1, "snapshot", f"2026-{month:02d}")
        frames.append(df)
        next_id += 2_000
    history = pd.concat(frames, ignore_index=True)
    history.to_csv(root / "history.csv", index=False)
    print(f"history: {len(history):,} rows, churn rate {history.churned.mean():.1%}")

    for week in range(1, 9):
        drift = week >= 5
        df = customers(rng, 600, next_id,
                       new_customer_share=0.40 if drift else 0.15,
                       discount_boost=0.12 if drift else 0.0,
                       basic_price_rise=0.9 if week >= 6 else 0.0)
        df.insert(1, "week", week)
        df.to_csv(root / "live" / f"week_{week:02d}.csv", index=False)
        next_id += 600
        print(f"live week {week}: {len(df)} rows, churn rate {df.churned.mean():.1%}")


if __name__ == "__main__":
    main()
```

```text title="output"
history: 12,000 rows, churn rate 11.4%
live week 1: 600 rows, churn rate 11.3%
live week 2: 600 rows, churn rate 13.0%
live week 3: 600 rows, churn rate 11.5%
live week 4: 600 rows, churn rate 11.7%
live week 5: 600 rows, churn rate 19.3%
live week 6: 600 rows, churn rate 27.2%
live week 7: 600 rows, churn rate 25.2%
live week 8: 600 rows, churn rate 25.3%
```

About one customer in nine churns in the history. That base rate matters: a model that guessed at
random would get an average precision of about 0.11, so that is the bar any real model has to clear.

## One list of features

Training, serving and monitoring all need to agree on which columns the model uses. Put that list
in one small module and import it everywhere.

```python title="features.py"
"""One place that defines the model's inputs, shared by training, serving and monitoring."""
NUMERIC = ["tenure_months", "orders_30d", "avg_basket", "discount_share", "support_tickets",
           "days_since_last_order"]
CATEGORICAL = ["plan", "region"]
BOOLEAN = ["uses_app"]
FEATURES = NUMERIC + CATEGORICAL + BOOLEAN
TARGET = "churned"
```

If the API built its own list, someone would one day add a feature to training and forget the API.
With one module, that mistake cannot happen.

## The training script

```python title="train.py"
"""Train the FreshBox churn model reproducibly and save it with its metadata."""
import hashlib
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import BOOLEAN, CATEGORICAL, FEATURES, NUMERIC, TARGET

CONFIG = {
    "data": "data/history.csv",
    "valid_snapshot": "2026-06",       # train on earlier months, validate on the latest one
    "model": "logreg",                 # "logreg" or "hgb"
    "params": {"alpha": 1.0},          # alpha = 1/C, the regularisation strength
    "seed": 42,
}


def build_pipeline(model: str, params: dict, seed: int) -> Pipeline:
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("bool", "passthrough", BOOLEAN),
    ])
    if model == "logreg":
        clf = LogisticRegression(max_iter=1000, random_state=seed, **params)
    elif model == "hgb":
        clf = HistGradientBoostingClassifier(random_state=seed, **params)
    else:
        raise ValueError(f"unknown model {model!r}")
    return Pipeline([("prep", prep), ("clf", clf)])


def evaluate(pipe: Pipeline, df: pd.DataFrame) -> dict:
    p = pipe.predict_proba(df[FEATURES])[:, 1]
    y = df[TARGET]
    top = df.assign(p=p).nlargest(len(df) // 10, "p")
    return {
        "roc_auc": round(roc_auc_score(y, p), 4),
        "avg_precision": round(average_precision_score(y, p), 4),
        "brier": round(brier_score_loss(y, p), 4),
        "recall_at_top10": round(float(top[TARGET].sum() / y.sum()), 4),
    }


def file_sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def train(config: dict, out_dir: Path = Path("models")) -> dict:
    df = pd.read_csv(config["data"])
    train_df = df[df.snapshot < config["valid_snapshot"]]
    valid_df = df[df.snapshot == config["valid_snapshot"]]
    pipe = build_pipeline(config["model"], config["params"], config["seed"])
    pipe.fit(train_df[FEATURES], train_df[TARGET])
    metrics = evaluate(pipe, valid_df)

    out_dir.mkdir(exist_ok=True)
    joblib.dump(pipe, out_dir / "model.joblib")
    meta = {
        "model_version": f"{config['model']}-{file_sha256(config['data'])[:8]}",
        "config": config, "metrics": metrics, "features": FEATURES,
        "train_rows": len(train_df), "valid_rows": len(valid_df),
        "data_sha256": file_sha256(config["data"]),
        "python": sys.version.split()[0], "sklearn": sklearn.__version__,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


if __name__ == "__main__":
    meta = train(CONFIG)
    print(f"trained {meta['config']['model']} on {meta['train_rows']:,} rows, "
          f"validated on {meta['valid_rows']:,}")
    print("metrics:", meta["metrics"])
    print("data sha256:", meta["data_sha256"])
```

Run it twice and compare:

```bash title="terminal"
python train.py
python train.py
```

```text title="output"
trained logreg on 10,000 rows, validated on 2,000
metrics: {'roc_auc': 0.7538, 'avg_precision': 0.3151, 'brier': 0.0825, 'recall_at_top10': 0.3447}
data sha256: 09f8192e6d491a48
```

Both runs print the same numbers. That is the point of fixing `seed`, pinning versions and reading
data from a file whose hash is recorded.

## What the script gets right

**It splits by time.** The model trains on January to May and is tested on June. In production you
always predict the future from the past, so the test copies that. A random split would let the model
peek at months that come after some test rows.

**Preprocessing lives inside the model.** `ColumnTransformer` scales the numbers and one-hot encodes
`plan` and `region`, and the whole `Pipeline` is fitted and saved as one object. The API loads that
object and calls `predict_proba` on raw customer fields, so it cannot scale or encode differently from
training. `handle_unknown="ignore"` means a region the model never saw becomes all zeros instead of
an error.

**It reports metrics that fit the problem.** Accuracy would be useless here: predicting "nobody
churns" is 89% accurate. Instead:

- **ROC AUC** (0.754) says how well the model ranks a churner above a non-churner.
- **Average precision** (0.315) summarises precision across thresholds and is much better than the
  0.11 base rate.
- **Brier score** (0.083) is the mean squared error of the probabilities, so it rewards honest
  probabilities, not just good ranking. That matters because the API returns probabilities that
  people act on.
- **Recall in the top 10%** (0.345): if the retention team can call one customer in ten, they reach
  about a third of the customers who would have left.

**It writes metadata next to the model.** `models/metadata.json` records the configuration, the
metrics, the feature list, the row counts, a hash of the data and the Python and scikit-learn
versions. Six months from now, anyone can answer "what is this file and how was it made?" without
asking you.

```json title="models/metadata.json (start)"
{
  "model_version": "logreg-09f8192e",
  "config": {
    "data": "data/history.csv",
    "valid_snapshot": "2026-06",
    "model": "logreg",
    "params": {
      "alpha": 1.0
    },
    "seed": 42
  },
  "metrics": {
    "roc_auc": 0.7538,
    "avg_precision": 0.3151,
    "brier": 0.0825,
    "recall_at_top10": 0.3447
  },
```

## A note on the scikit-learn version

The script sets `alpha` on `LogisticRegression`. In scikit-learn 1.10 the old `C` parameter is
deprecated in favour of `alpha`, which is simply `1 / C`. If you are on an older version, use
`{"C": 1.0}` instead; the model is the same. This kind of small API change is exactly why the
requirements files pin versions, and why the metadata records them.

The next module stops you from keeping these runs in your head: every run goes into MLflow, and the
best one gets a name and a version.
