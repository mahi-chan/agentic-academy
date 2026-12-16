---
title: "Testing the model and the API"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Test the API in-process with FastAPI's TestClient, including the requests it must reject"
  - "Write data tests and behaviour tests that catch problems accuracy alone would miss"
  - "Add a quality gate that fails the build when a model is not good enough to ship"
resources:
  - title: "FastAPI: testing"
    url: "https://fastapi.tiangolo.com/tutorial/testing/"
    type: documentation
    source: "FastAPI"
    note: "TestClient and how to call the app without running a server."
  - title: "pytest: parametrizing tests"
    url: "https://docs.pytest.org/en/stable/how-to/parametrize.html"
    type: documentation
    source: "pytest"
    note: "Run one test over many inputs, as the bad-input test does."
  - title: "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList"
    url: "https://aclanthology.org/2020.acl-main.442/"
    type: paper
    source: "ACL 2020"
    note: "The idea behind behaviour tests: check that predictions move the way they should."
quiz:
  - question: "What does test_risk_goes_up_for_a_disengaged_customer protect against?"
    options:
      - "A model that scores well overall but has learned a relationship backwards"
      - "A slow API"
      - "Missing values in the data"
    answer: 0
    explanation: "A behaviour test checks a direction you are sure of. A model with a sign flipped by a bug in feature code can still have a decent overall score."
  - question: "Why does the quality gate compare against 0.28 rather than the current model's 0.315?"
    options:
      - "It is a floor for what is acceptable to ship, with room for normal variation between retrains"
      - "Because 0.315 is impossible to reach twice"
      - "Because average precision always drops in CI"
    answer: 0
    explanation: "A gate set exactly at today's score fails on harmless noise. Set it at the lowest score you would still accept, well above the 0.11 of guessing."
exercises:
  - title: "Test that /version matches the exported model"
    prompt: |
      Add a test that calls /version and checks that model_version equals the model_version in
      models/metadata.json, and that the reported metrics include avg_precision.
    hint: "Read the metadata file with json in the test and compare it with the response from the client fixture."
    solution: |
      ```python
      import json
      from pathlib import Path

      def test_version_matches_metadata(client):
          c, _ = client
          meta = json.loads((Path(__file__).resolve().parents[1] / "models/metadata.json").read_text())
          body = c.get("/version").json()
          assert body["model_version"] == meta["model_version"]
          assert "avg_precision" in body["metrics"]
      ```
---

## What to test in an ML service

An ML service can break in more ways than ordinary code, so it needs more kinds of test:

- **API tests**: the endpoints answer, return the right shape, reject bad input and log what they
  should. These are ordinary software tests.
- **Data tests**: the training data has the columns, types and ranges the code expects. A broken
  export upstream should fail here, not show up as a strange model next week.
- **Behaviour tests**: predictions move in directions you are sure of. More disengagement should mean
  more risk.
- **A quality gate**: the model meets a minimum score on held-out data. Below that, it does not ship.

All of them run in a couple of seconds, so they can run on every change.

## Test layout

Put the tests in a `tests/` folder. A tiny `conftest.py` makes the project folder importable, so
tests can `import serve` and `from features import FEATURES`.

```python title="tests/conftest.py"
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
```

## API tests

```python title="tests/test_api.py"
"""API tests: run the real app in-process with FastAPI's TestClient."""
import json

import pytest
from fastapi.testclient import TestClient

GOOD = {"customer_id": 1, "tenure_months": 30, "plan": "family", "region": "east",
        "orders_30d": 6, "avg_basket": 60.0, "discount_share": 0.1, "support_tickets": 0,
        "days_since_last_order": 3, "uses_app": True}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "pred.jsonl"))
    import importlib
    import serve
    importlib.reload(serve)          # pick up the log path set above
    return TestClient(serve.app), tmp_path / "pred.jsonl"


def test_health(client):
    c, _ = client
    assert c.get("/health").json()["status"] == "ok"


def test_predict_returns_probability_and_logs(client):
    c, log = client
    r = c.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk"] in {"low", "medium", "high"}
    record = json.loads(log.read_text().splitlines()[-1])
    assert record["request_id"] == body["request_id"]
    assert record["features"]["plan"] == "family"


@pytest.mark.parametrize("field,value", [("plan", "gold"), ("discount_share", 1.5),
                                         ("orders_30d", -1), ("surprise", 1)])
def test_bad_input_is_rejected(client, field, value):
    c, log = client
    r = c.post("/predict", json={**GOOD, field: value})
    assert r.status_code == 422
    assert not log.exists()           # rejected requests are not scored or logged


def test_risk_goes_up_for_a_disengaged_customer(client):
    c, _ = client
    loyal = c.post("/predict", json=GOOD).json()["churn_probability"]
    drifting = c.post("/predict", json={**GOOD, "days_since_last_order": 60,
                                        "orders_30d": 0, "support_tickets": 3}).json()
    assert drifting["churn_probability"] > loyal
```

`TestClient` calls the FastAPI app directly in the same process, with no server and no port. The
fixture points the prediction log at pytest's temporary folder, then reloads `serve` so it picks up
that setting. Every test therefore gets an empty log, and no test writes into your real `logs/`
folder.

The bad-input test is parametrized over four cases: an unknown plan, a discount share above 1, a
negative order count and an unexpected field. For each it checks two things: the status is 422, and
the log file was never created. That second check is what proves bad requests never reach the model.

`test_predict_returns_probability_and_logs` checks the log too: the last line has the same request id
as the response. If someone breaks logging, monitoring would silently go blind, so it deserves a test.

## Data and model tests

```python title="tests/test_model.py"
"""Data and model tests: the checks that stop a bad model before it ships."""
import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from features import FEATURES, TARGET

ROOT = Path(__file__).resolve().parents[1]
MIN_AVG_PRECISION = 0.28     # the quality gate: well above the 0.11 a random model gets


@pytest.fixture(scope="module")
def history():
    return pd.read_csv(ROOT / "data/history.csv")


def test_schema_and_ranges(history):
    assert set(FEATURES + [TARGET]) <= set(history.columns)
    assert history[FEATURES].notna().all().all()
    assert history.discount_share.between(0, 1).all()
    assert set(history.plan) <= {"basic", "family", "premium"}
    assert history[TARGET].isin([0, 1]).all()


def test_no_customer_repeats_within_a_snapshot(history):
    assert not history.duplicated(["customer_id", "snapshot"]).any()


def test_metadata_matches_the_features():
    meta = json.loads((ROOT / "models/metadata.json").read_text())
    assert meta["features"] == FEATURES


def test_quality_gate(history):
    model = joblib.load(ROOT / "models/model.joblib")
    valid = history[history.snapshot == history.snapshot.max()]
    ap = average_precision_score(valid[TARGET], model.predict_proba(valid[FEATURES])[:, 1])
    assert ap >= MIN_AVG_PRECISION, f"average precision {ap:.3f} is below the gate"
```

**Schema and ranges.** Every feature column exists, nothing is missing, discount share stays in [0, 1],
plans are known names and the label is 0 or 1.

**No duplicate customers in a snapshot.** Duplicates would let the same customer count twice and can
leak into both training and validation.

**Metadata matches the code.** If someone adds a feature to `features.py` but serves an old model, this
test fails before the API ever starts with mismatched columns.

**The quality gate.** The exported model must reach an average precision of at least 0.28 on the
validation month. Guessing gets about 0.11 and the current model gets 0.315, so 0.28 is a floor with
room for normal variation between retrains. A gate set exactly at today's score would fail on noise
and soon be ignored.

## Run everything

```bash title="terminal"
pytest -v tests
```

```text title="output"
tests/test_api.py::test_health PASSED
tests/test_api.py::test_predict_returns_probability_and_logs PASSED
tests/test_api.py::test_bad_input_is_rejected[plan-gold] PASSED
tests/test_api.py::test_bad_input_is_rejected[discount_share-1.5] PASSED
tests/test_api.py::test_bad_input_is_rejected[orders_30d--1] PASSED
tests/test_api.py::test_bad_input_is_rejected[surprise-1] PASSED
tests/test_api.py::test_risk_goes_up_for_a_disengaged_customer PASSED
tests/test_model.py::test_schema_and_ranges PASSED
tests/test_model.py::test_no_customer_repeats_within_a_snapshot PASSED
tests/test_model.py::test_metadata_matches_the_features PASSED
tests/test_model.py::test_quality_gate PASSED
```

```text title="output"
11 passed in 1.74s
```

The same steps were also run in a brand-new virtual environment built only from
`requirements-dev.txt`: generate the data, train, test. The model got exactly the same metrics and all
eleven tests passed, which is the reproducibility you set up in module 1 paying off.

That fresh environment printed one warning from Starlette, the library under FastAPI, saying that
using `httpx` with its test client is deprecated in favour of a package called `httpx2`. It does not
affect the results. Warnings like this are worth reading when you upgrade, because today's warning is
next year's error.

## The behaviour test

`test_risk_goes_up_for_a_disengaged_customer` takes a healthy family customer and changes three things:
no orders in 30 days, 60 days since the last order and three support tickets. The churn probability
must go up.

This may look too obvious to test. The point is that the test is about the whole path from JSON to
probability, not about the model alone. If a refactor swaps two columns, or a feature is computed with
the wrong sign, the overall score can stay deceptively decent while individual predictions become
nonsense. A handful of behaviour tests on cases you are sure of catches that quickly.

Pick behaviour tests carefully. Only test directions that domain experts agree on. "Premium customers
churn less" may be true today and false after a price change, and a test that encodes it would block a
correct retrain.

## What you have now

Eleven tests that cover the API, the data, the model's behaviour and a minimum quality. Next you
package the service in a container and run these tests automatically on every change.
