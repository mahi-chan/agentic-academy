---
title: "Tracking experiments with MLflow"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Log parameters, metrics, tags, files and the model itself for every training run"
  - "Compare runs in the MLflow UI instead of in your memory or a spreadsheet"
  - "Understand why MLflow refuses to save some models, and how to allow types you trust"
resources:
  - title: "MLflow Tracking"
    url: "https://mlflow.org/docs/latest/ml/tracking/"
    type: documentation
    source: "MLflow"
    note: "Runs, experiments, the tracking store and the UI."
  - title: "MLflow scikit-learn flavor"
    url: "https://mlflow.org/docs/latest/ml/traditional-ml/sklearn/"
    type: documentation
    source: "MLflow"
    note: "How MLflow saves and loads scikit-learn models."
  - title: "skops: secure persistence"
    url: "https://skops.readthedocs.io/en/stable/persistence.html"
    type: documentation
    source: "skops"
    note: "Why a safer format than pickle is used for scikit-learn models, and how trusted types work."
videos:
  - youtubeId: "Z4unUK0vn4k"
    title: "Track Your ML Experiments with MLflow | Quick Tutorial"
    channel: "MLWorks"
quiz:
  - question: "Why does track.py set the tracking URI to sqlite:///mlflow.db instead of using the default?"
    options:
      - "So runs and the model registry are stored in one database file that the registry features need"
      - "Because MLflow cannot write plain files"
      - "To send runs to a remote server"
    answer: 0
    explanation: "A database-backed store supports the model registry and aliases used in the next lesson, and keeps everything in one file you can back up."
  - question: "MLflow refused to save the gradient boosting model until you passed skops_trusted_types. Why?"
    options:
      - "Loading an untrusted model file can run harmful code or crash, so MLflow only loads types it can check unless you say you trust them"
      - "Gradient boosting models are too large for MLflow"
      - "skops only supports linear models"
    answer: 0
    explanation: "Pickle files can run any code when loaded. skops refuses unknown types by default; you list only types you created yourself and trust."
exercises:
  - title: "Add a fourth candidate"
    prompt: |
      Add a fourth entry to CANDIDATES: gradient boosting with max_depth 2 and learning_rate 0.1.
      Run track.py again (delete mlflow.db first) and check in the UI whether the winner changes.
    hint: "Each candidate is a dictionary with model and params; the params go straight to HistGradientBoostingClassifier."
    solution: |
      ```python
      CANDIDATES.append({"model": "hgb", "params": {"max_depth": 2, "learning_rate": 0.1}})
      ```

      The run name uses the first parameter value, so it appears as `hgb-2`. Sort the runs by
      avg_precision in the UI. Whichever candidate wins, the script registers the run with the best
      average precision, so the registry always follows the numbers rather than your guess.
---

## Why track runs at all

In the last lesson you trained one model and wrote its metadata to a file. Real work is never one
run. You try a stronger regularisation, a different model, another validation month. A week later
someone asks which settings produced the model in production, and the answer is somewhere in a
notebook cell you have since overwritten.

Experiment tracking fixes that. Every run records what went in (parameters, data, code version) and
what came out (metrics, files, the model). MLflow is the most widely used open-source tool for this.
It runs locally with no server, stores everything in a file or database you choose, and has a web UI
for comparing runs.

## The sweep

`track.py` reuses `train()` from `train.py` and tries three candidates: logistic regression with two
regularisation strengths, and a small gradient boosting model. Each candidate becomes an MLflow run.

```python title="track.py"
"""Run a small sweep, log every run to MLflow, register the best model as 'champion'."""
import os

import joblib
import mlflow
from mlflow import MlflowClient

from train import CONFIG, train

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("freshbox-churn")
MODEL_NAME = "freshbox-churn"
TRUSTED = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]

CANDIDATES = [
    {"model": "logreg", "params": {"alpha": 1.0}},
    {"model": "logreg", "params": {"alpha": 10.0}},
    {"model": "hgb", "params": {"max_depth": 3, "learning_rate": 0.05, "max_iter": 200}},
]

results = []
for cand in CANDIDATES:
    config = {**CONFIG, **cand}
    with mlflow.start_run(run_name=f"{cand['model']}-{list(cand['params'].values())[0]}") as run:
        meta = train(config)
        mlflow.log_params({"model": cand["model"], **cand["params"],
                           "valid_snapshot": config["valid_snapshot"],
                           "train_rows": meta["train_rows"]})
        mlflow.log_metrics(meta["metrics"])
        mlflow.set_tag("data_sha256", meta["data_sha256"])
        mlflow.log_artifact("models/metadata.json")
        # MLflow saves scikit-learn models with skops, which refuses types it can't
        # check. We trained this model ourselves, so we trust the tree predictor.
        mlflow.sklearn.log_model(
            sk_model=joblib.load("models/model.joblib"), name="model",
            skops_trusted_types=TRUSTED if cand["model"] == "hgb" else None)
        results.append((meta["metrics"]["avg_precision"], run.info.run_id, run.info.run_name))
        print(f"{run.info.run_name:<12} {meta['metrics']}")

best_ap, best_run, best_name = max(results)
version = mlflow.register_model(f"runs:/{best_run}/model", MODEL_NAME)
client = MlflowClient()
client.set_registered_model_alias(MODEL_NAME, "champion", version.version)
print(f"registered {MODEL_NAME} v{version.version} from {best_name} (avg precision {best_ap})")
print("champion ->", client.get_model_version_by_alias(MODEL_NAME, "champion").version)

print("next: python export_model.py champion models")
```

```bash title="terminal"
python track.py
```

```text title="output"
logreg-1.0   {'roc_auc': 0.7538, 'avg_precision': 0.3151, 'brier': 0.0825, 'recall_at_top10': 0.3447}
logreg-10.0  {'roc_auc': 0.7535, 'avg_precision': 0.315, 'brier': 0.0825, 'recall_at_top10': 0.3447}
hgb-3        {'roc_auc': 0.7415, 'avg_precision': 0.3051, 'brier': 0.0834, 'recall_at_top10': 0.3058}
registered freshbox-churn v1 from logreg-1.0 (avg precision 0.3151)
champion -> 1
next: python export_model.py champion models
```

The two logistic regressions are almost identical, and the gradient boosting model is slightly worse
on every metric. On this data the relationship between the features and churn is close to linear,
so a linear model is enough. That is a useful result in itself: the simpler model is faster, smaller
and easier to explain.

## What each line records

- `mlflow.set_tracking_uri("sqlite:///mlflow.db")` stores runs in a SQLite database next to your code.
  A database-backed store is what the model registry in the next lesson needs.
- `mlflow.set_experiment("freshbox-churn")` groups related runs. Use one experiment per problem, not
  per day.
- `log_params` records the inputs: the model type, its settings, the validation month and the number
  of training rows.
- `log_metrics` records the outputs. Metrics are numbers you will sort and plot.
- `set_tag("data_sha256", ...)` records which exact data file was used. If someone regenerates the
  data with a different seed, the hash changes and you can see it.
- `log_artifact` stores `metadata.json` with the run.
- `mlflow.sklearn.log_model` saves the fitted pipeline in MLflow's model format, with its Python
  dependencies, so it can be loaded later by name.

## Open the UI

```bash title="terminal"
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open http://localhost:5000, pick the freshbox-churn experiment, tick the three runs and press
Compare. You get a table of parameters and metrics side by side and can plot any metric against any
parameter. Click a run to see its files, including `metadata.json` and the saved model folder with an
`MLmodel` file describing how to load it.

## When MLflow refuses to save a model

The first time this script ran, the gradient boosting run failed with an error like this:

```text title="error (shortened)"
MlflowException: The saved sklearn model references untrusted types. ...
Untrusted types found in the file: ['sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor'].
```

Recent MLflow versions save scikit-learn models with skops instead of plain pickle. Pickle can run any
code when a file is loaded, so loading a model someone sent you is like running their script. skops
only loads types it knows are safe, and refuses others unless you list them. The tree predictor inside
gradient boosting stores raw node indices, and a tampered file could make prediction read memory it
should not, so skops does not trust it by default.

The right fix is narrow. We trained this model ourselves in the same script, so we pass exactly that
one type in `skops_trusted_types`, and only for the gradient boosting candidate. Do not pass every
type the error lists just to make it go away, and never trust types in a model file that came from
somewhere you do not control.

## Good habits

**Log the things you would need to rebuild the run.** Parameters, data hash, and the code version
(in a git repository MLflow records the commit automatically).

**Name runs so a list is readable.** `logreg-10.0` says more than a random id.

**Decide the selection metric before you look.** The script picks the run with the best average
precision because that is what the retention team cares about: precision among the customers they
call. Choosing the metric after seeing results is an easy way to fool yourself.

**Keep the database out of the image.** The tracking store is for people and pipelines, not for the
API. The API gets one exported model, as you will see in the next lesson.

## What you have now

Three recorded runs with their settings, metrics, data hash and saved models, and a UI to compare
them. The best run is known, but "the best run" is still just a run id. The next lesson gives it a
name, a version number and an alias that says it is the one in production.
