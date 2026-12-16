---
title: "Serving predictions with FastAPI"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Build a prediction API that validates every field before the model sees it"
  - "Return a probability, a risk band and the model version on every response"
  - "Log every prediction with its inputs so it can be monitored and audited later"
resources:
  - title: "FastAPI tutorial"
    url: "https://fastapi.tiangolo.com/tutorial/"
    type: documentation
    source: "FastAPI"
    note: "Path operations, request bodies, response models and validation errors."
  - title: "Pydantic: fields and constraints"
    url: "https://pydantic.dev/docs/validation/latest/concepts/fields/"
    type: documentation
    source: "Pydantic"
    note: "Field limits such as ge, le and gt, and how they become validation errors."
  - title: "Uvicorn"
    url: "https://www.uvicorn.org"
    type: tool
    source: "Uvicorn"
    note: "The server that runs the FastAPI app."
videos:
  - youtubeId: "x57vAQdBohQ"
    title: "Deploy Machine Learning Models with FastAPI & Docker | Full Tutorial"
    channel: "Analytics Vidhya"
quiz:
  - question: "A client sends plan: \"gold\". What does the API do?"
    options:
      - "Returns HTTP 422 with a message listing the allowed plans, without calling the model"
      - "Scores the customer with plan treated as unknown"
      - "Returns HTTP 500"
    answer: 0
    explanation: "The Literal type rejects the value during validation. The model never sees bad input, and the caller learns exactly what was wrong."
  - question: "Why does every response include model_version?"
    options:
      - "So any prediction can be traced to the registry version, and from there to its run and data"
      - "Because FastAPI requires it"
      - "So clients can choose which model to call"
    answer: 0
    explanation: "When someone asks why a customer was flagged, the version in the log tells you exactly which model made that call."
exercises:
  - title: "Add a batch endpoint"
    prompt: |
      Add POST /predict/batch that accepts a list of up to 500 customers and returns a list of
      predictions. Score them in one predict_proba call rather than one at a time, and log each
      prediction like /predict does.
    hint: "Use list[Customer] with Field(max_length=500) in an Annotated type, build one DataFrame from all of them, and zip the probabilities back."
    solution: |
      ```python
      from typing import Annotated

      @app.post("/predict/batch", response_model=list[Prediction])
      def predict_batch(customers: Annotated[list[Customer], Field(max_length=500)]) -> list[Prediction]:
          rows = pd.DataFrame([c.model_dump() for c in customers])[FEATURES]
          probs = model.predict_proba(rows)[:, 1]
          out = []
          for c, p in zip(customers, probs):
              p = round(float(p), 4)
              pred = Prediction(request_id=uuid.uuid4().hex[:12], customer_id=c.customer_id,
                                churn_probability=p, risk=risk_band(p), model_version=MODEL_VERSION)
              log_prediction({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                              **pred.model_dump(), "features": c.model_dump()})
              out.append(pred)
          return out
      ```

      Scoring 500 rows in one call is far faster than 500 calls, because the pipeline's work is
      done on whole arrays at once.
---

## What the API has to do

The retention team's tool will send one customer at a time and needs an answer in well under a
second. The API has four jobs:

1. **Refuse bad input** before it reaches the model, with a message that says what is wrong.
2. **Score** the customer with the exported champion.
3. **Answer** with a probability, a simple risk band people can act on, and the model version.
4. **Log** the prediction and its inputs, because monitoring and audits depend on it.

FastAPI does most of the first and third jobs for you: you describe the input and output as pydantic
models, and it validates requests, rejects bad ones with a clear 422 response, and documents the API.

## The app

```python title="serve.py"
"""FreshBox churn API: validates input, scores it, and logs every prediction."""
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from features import FEATURES

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "models"))
LOG_PATH = Path(os.environ.get("PREDICTION_LOG", "logs/predictions.jsonl"))

SHADOW_DIR = os.environ.get("SHADOW_MODEL_DIR")    # optional second model, scored silently

model = joblib.load(MODEL_DIR / "model.joblib")
metadata = json.loads((MODEL_DIR / "metadata.json").read_text())
MODEL_VERSION = metadata["model_version"]
shadow = joblib.load(Path(SHADOW_DIR) / "model.joblib") if SHADOW_DIR else None
started = time.time()

app = FastAPI(title="FreshBox churn API")


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")   # unknown fields are an error, not ignored

    customer_id: int
    tenure_months: int = Field(ge=0, le=240)
    plan: Literal["basic", "family", "premium"]
    region: Literal["north", "south", "east", "west"]
    orders_30d: int = Field(ge=0, le=100)
    avg_basket: float = Field(gt=0, le=1000)
    discount_share: float = Field(ge=0, le=1)
    support_tickets: int = Field(ge=0, le=50)
    days_since_last_order: int = Field(ge=0, le=365)
    uses_app: bool


class Prediction(BaseModel):
    request_id: str
    customer_id: int
    churn_probability: float
    risk: Literal["low", "medium", "high"]
    model_version: str


def risk_band(p: float) -> str:
    return "high" if p >= 0.35 else "medium" if p >= 0.15 else "low"


def log_prediction(record: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(record) + "\n")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "uptime_seconds": round(time.time() - started, 1)}


@app.get("/version")
def version() -> dict:
    return {"model_version": MODEL_VERSION, "metrics": metadata["metrics"],
            "trained_on_rows": metadata["train_rows"], "shadow": shadow is not None}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer) -> Prediction:
    row = pd.DataFrame([customer.model_dump()])[FEATURES]
    p = round(float(model.predict_proba(row)[0, 1]), 4)
    result = Prediction(request_id=uuid.uuid4().hex[:12], customer_id=customer.customer_id,
                        churn_probability=p, risk=risk_band(p), model_version=MODEL_VERSION)
    record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              **result.model_dump(), "features": customer.model_dump()}
    if shadow is not None:   # logged for comparison, never returned to the caller
        record["shadow_probability"] = round(float(shadow.predict_proba(row)[0, 1]), 4)
    log_prediction(record)
    return result
```

Run it:

```bash title="terminal"
uvicorn serve:app --port 8000
```

Then call it from a second terminal. `examples/at_risk.json` is a new basic customer who orders
rarely, buys mostly on discount and has not ordered for 40 days; `examples/bad.json` has an unknown
plan and a negative order count.

```bash title="terminal"
curl localhost:8000/health
curl localhost:8000/version
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d @examples/at_risk.json
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d @examples/bad.json
```

```text title="output"
$ curl localhost:8000/health
{"status":"ok","uptime_seconds":2.4}
$ curl localhost:8000/version
{"model_version":"freshbox-churn-v1","metrics":{"roc_auc":0.7538,"avg_precision":0.3151,"brier":0.0825,"recall_at_top10":0.3447},"trained_on_rows":10000,"shadow":false}
$ curl -X POST localhost:8000/predict ... (new basic customer)
{"request_id":"76ce4835e08d","customer_id":100001,"churn_probability":0.9455,"risk":"high","model_version":"freshbox-churn-v1"}
$ curl -X POST localhost:8000/predict ... (plan "gold", orders_30d -1)
{"detail":[{"type":"literal_error","loc":["body","plan"],"msg":"Input should be 'basic', 'family' or 'premium'","input":"gold","ctx":{"expected":"'basic', 'family' or 'premium'"}},{"type":"greater_than_equal","loc":["body","orders_30d"],"msg":"Input should be greater than or equal to 0","input":-1,"ctx":{"ge":0}}]}
HTTP 422
```

FastAPI also serves interactive documentation at http://localhost:8000/docs, built from the same
pydantic models. You can send test requests from the browser.

## Validation is part of the model

Look at the `Customer` class. Every field has a type, and most have limits: tenure between 0 and 240
months, discount share between 0 and 1, plan one of three names. `extra="forbid"` makes an unknown
field an error instead of silently ignoring it, which catches clients that misspell a field name and
would otherwise send a default.

These limits are not decoration. A scikit-learn pipeline will happily score a discount share of 7 or
a negative order count and return a confident probability. The API is the last place you can stop that.
The bad request above got back both problems at once, with the field, the rule and the value, and the
model was never called.

Choose the limits from what is possible in the business, not from the training data. Tenure in the
training data never went above 86 months, but a 100-month customer is real and should be scored.
Spotting customers outside the training range is monitoring's job, covered in module 5.

## The response

The response model fixes the output shape. Clients get:

- `churn_probability`, rounded to four places.
- `risk`, a band from fixed thresholds: high from 0.35, medium from 0.15. The retention team works
  from bands; the thresholds are a business decision written in one function, easy to find and change.
- `model_version`, read from the exported metadata.
- `request_id`, so a person reporting a strange answer can quote it and you can find the exact log line.

## The prediction log

Every successful prediction appends one JSON line to `logs/predictions.jsonl`:

```text title="output"
{"ts": "2026-12-16T06:09:03+00:00", "request_id": "76ce4835e08d", "customer_id": 100001, "churn_probability": 0.9455, "risk": "high", "model_version": "freshbox-churn-v1", "features": {"customer_id": 100001, "tenure_months": 2, "plan": "basic", "region": "north", "orders_30d": 1, "avg_basket": 31.5, "discount_share": 0.6, "support_tickets": 2, "days_since_last_order": 40, "uses_app": false}}
```

This file is how the system remembers what it did. In module 5 you join these predictions with the
real outcomes when they arrive, and compare the inputs with the training data. JSON Lines is a good
format for this: one object per line, easy to append, easy to read with pandas or ship to a log
service.

Two cautions. First, the log contains customer data, so treat it like any other customer data: limit
who can read it and how long you keep it. Second, writing to a local file is fine for one process. With
several workers or containers, send each line to standard output or a log service instead, so lines
from different processes are not mixed or lost.

## Small choices that matter

**Load the model once.** The model and metadata are loaded when the module is imported, not per
request. Loading a model per request would add tens of milliseconds and a lot of disk reads.

**Use plain def, not async def, for the endpoint.** `predict_proba` is ordinary blocking code. FastAPI
runs plain functions in a thread pool, so a slow prediction does not freeze the server. Marking it
async would run it on the event loop and block every other request while it works.

**Keep a health endpoint cheap.** `/health` does not touch the model. Container platforms call it
every few seconds to decide whether to restart the service, so it should answer even when the service
is busy.

**Read settings from the environment.** `MODEL_DIR` and `PREDICTION_LOG` let tests and containers
point the app at different folders without code changes. The optional `SHADOW_MODEL_DIR` is used in
module 6.

The API works by hand. Next you make sure it keeps working, with tests that run on every change.
