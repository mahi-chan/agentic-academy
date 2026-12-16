---
title: "The model registry and versioning"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Register a model version and point an alias such as champion at it"
  - "Load a model by alias so code never hard-codes a version number"
  - "Export the champion into a folder the API can serve, with metadata that names its version"
resources:
  - title: "MLflow Model Registry"
    url: "https://mlflow.org/docs/latest/ml/model-registry/"
    type: documentation
    source: "MLflow"
    note: "Registered models, versions, aliases and tags."
  - title: "MLflow Python API: MlflowClient"
    url: "https://mlflow.org/docs/latest/api_reference/python_api/mlflow.client.html"
    type: documentation
    source: "MLflow"
    note: "set_registered_model_alias, get_model_version_by_alias and the rest of the client."
videos:
  - youtubeId: "bDflB17YUNc"
    title: "MLflow Crash Course - Model Registry and Model Deployment"
    channel: "DagsHub"
quiz:
  - question: "Why does the course use an alias called champion instead of telling the API to load version 1?"
    options:
      - "So promoting or rolling back a model is one alias change, with no code change"
      - "Because version numbers can change after registration"
      - "Because aliases make models load faster"
    answer: 0
    explanation: "Version numbers never change, but which version is live does. Code that asks for @champion keeps working through every promotion and rollback."
  - question: "Why does the API load an exported folder rather than connecting to the MLflow database at start-up?"
    options:
      - "So the API has no dependency on the tracking database and starts with a fixed, known model"
      - "Because MLflow models cannot be loaded from Python"
      - "Because the database is too slow for one model"
    answer: 0
    explanation: "Exporting makes the serving image self-contained. The registry decides what to ship; the image carries exactly that model."
---

## From best run to named model

After the sweep you know the best run, but only by its id. A model registry gives models a stable
name and numbered versions, and lets you attach labels to versions. In MLflow those labels are
**aliases**. An alias points at exactly one version of a model, and you can move it at any time.

This course uses three aliases:

- **champion**: the version that should be serving traffic.
- **challenger**: a new version being evaluated.
- **previous**: the version the champion replaced, kept ready for a rollback.

The end of `track.py`, which you have already run, registered the winning run and pointed
champion at it:

```python title="track.py (end)"
best_ap, best_run, best_name = max(results)
version = mlflow.register_model(f"runs:/{best_run}/model", MODEL_NAME)
client = MlflowClient()
client.set_registered_model_alias(MODEL_NAME, "champion", version.version)
```

`register_model` creates the registered model `freshbox-churn` the first time and adds version 1. The
next registration of the same name becomes version 2, and so on. Version numbers never change and are
never reused, which is what makes them good for an audit trail.

## See what is registered

This small script lists every version with its aliases and its key metric. You will run it again
after retraining and after a rollback, so keep it.

```python title="registry.py"
"""Print every registered version of the churn model, its aliases and its key metric."""
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")
MODEL_NAME = "freshbox-churn"
client = MlflowClient()
for v in sorted(client.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda v: int(v.version)):
    v = client.get_model_version(MODEL_NAME, v.version)   # search results omit aliases
    run = client.get_run(v.run_id)
    aliases = ", ".join(v.aliases) or "-"
    ap = run.data.metrics.get("avg_precision", run.data.metrics.get("holdout_avg_precision"))
    print(f"v{v.version}  run={run.info.run_name:<11} aliases={aliases:<22} avg_precision={ap}")
```

```text title="output"
v1  run=logreg-1.0  aliases=champion               avg_precision=0.3151
```

One detail in the script is worth knowing: `search_model_versions` returns versions without their
aliases filled in, so the script fetches each version again with `get_model_version` to read them.

## Load by alias, never by number

Anywhere you need "the production model", ask for it by alias:

```python title="python"
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/freshbox-churn@champion")
```

When a new version is promoted, this line loads the new one without any change. When you roll back,
it loads the old one again. Code that says `models:/freshbox-churn/1` would need editing and
redeploying each time.

## Export the champion for serving

The API should not need MLflow or the tracking database at all. It needs a model file and a little
metadata. `export_model.py` copies any aliased version into a plain folder:

```python title="export_model.py"
"""Copy a registered model into a folder the API can serve: python export_model.py ALIAS DIR"""
import json
import sys
from pathlib import Path

import joblib
import mlflow
from mlflow import MlflowClient

from features import FEATURES

mlflow.set_tracking_uri("sqlite:///mlflow.db")
MODEL_NAME = "freshbox-churn"

alias, out = sys.argv[1], Path(sys.argv[2])
client = MlflowClient()
version = client.get_model_version_by_alias(MODEL_NAME, alias)
run = client.get_run(version.run_id)

out.mkdir(parents=True, exist_ok=True)
joblib.dump(mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{alias}"), out / "model.joblib")
(out / "metadata.json").write_text(json.dumps({
    "model_version": f"{MODEL_NAME}-v{version.version}",
    "alias": alias, "run_id": version.run_id,
    "metrics": run.data.metrics, "train_rows": int(run.data.params.get("train_rows", 0)),
    "features": FEATURES,
}, indent=2) + "\n")
print(f"exported {MODEL_NAME} v{version.version} ({alias}) to {out}/")
```

```bash title="terminal"
python export_model.py champion models
```

```text title="output"
exported freshbox-churn v1 (champion) to models/
```

The folder now holds `model.joblib`, the fitted pipeline, and a new `metadata.json` whose
`model_version` is `freshbox-churn-v1`. That string is what the API will report on every prediction,
so a log line can always be traced back to a registry version and from there to its run, parameters
and data.

## Why export instead of loading from the registry

There are two common ways to serve a registered model. The service can connect to the registry at
start-up and load `@champion`, or a build step can export the model and bake it into the service
image. This course uses the second:

- **The image is self-contained.** It starts without network access to a tracking server, and the
  same image always serves the same model.
- **Deployments are explicit.** A new model means a new image with a new tag, built and tested by CI,
  exactly like a code change.
- **Rollback is two steps you can see.** Move the alias, export, build. Or simply redeploy the
  previous image.

The first approach is fine too, especially with a managed registry; the important thing is that only
one place decides which version is live, and that is the alias.

## Things a registry does not do for you

It does not decide whether a model is good. It records what you tell it. The quality gate in module 3
and the champion and challenger comparison in module 6 are what make promotion safe. It also does not
back itself up: `mlflow.db` and the `mlruns` folder are now important files. In a team you would run
an MLflow server with a proper database and artifact store, and point every script at it with the same
`set_tracking_uri` call.

## What you have now

A registered model with a version, a champion alias, a way to list versions and aliases, and an
exported folder ready to serve. Next you put an API in front of it.
