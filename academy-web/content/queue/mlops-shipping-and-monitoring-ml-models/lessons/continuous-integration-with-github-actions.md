---
title: "Continuous integration with GitHub Actions"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Write a workflow that trains, tests, builds and smoke-tests the service on every pull request"
  - "Understand why CI retrains from the script instead of trusting a committed model file"
  - "Decide what CI should block and what should only warn"
resources:
  - title: "Building and testing Python"
    url: "https://docs.github.com/en/actions/tutorials/build-and-test-code/python"
    type: documentation
    source: "GitHub Docs"
    note: "Setting up Python, caching pip and running tests in GitHub Actions."
  - title: "actions/setup-python"
    url: "https://github.com/actions/setup-python"
    type: repository
    source: "GitHub"
    note: "The action that installs Python, including the cache input."
  - title: "Continuous Delivery for Machine Learning"
    url: "https://martinfowler.com/articles/cd4ml.html"
    type: article
    source: "martinfowler.com"
    note: "How code, data and models move through one automated pipeline."
videos:
  - youtubeId: "ZhufbyZtF78"
    title: "MLOps Tutorial #6: Behavioral tests for models with GitHub Actions"
    channel: "DVCorg"
quiz:
  - question: "Why does the workflow run make_data.py and train.py instead of testing a model file committed to the repository?"
    options:
      - "So every pull request proves the model can be rebuilt from code and data, and tests the model the code actually produces"
      - "Because GitHub cannot store binary files"
      - "Because training is faster than downloading a file"
    answer: 0
    explanation: "A committed model can drift away from the code that supposedly made it. Rebuilding it in CI checks reproducibility and the quality gate together."
  - question: "What does the smoke-test step catch that the pytest step does not?"
    options:
      - "A Dockerfile or image problem, such as a missing file or a server that does not start inside the container"
      - "A wrong risk threshold"
      - "Bad training data"
    answer: 0
    explanation: "pytest runs the app in the CI machine's Python. The smoke test runs the real image, so it catches problems that only exist in the container."
---

## What CI is for

Continuous integration runs a fixed set of checks every time someone proposes a change. If any check
fails, the change is marked red and should not be merged. For an ML service the checks have to cover
more than code: the data still looks right, the model can still be trained and still meets the quality
gate, the API still works, and the container still builds and starts.

You have already written every one of those checks. CI just runs them the same way every time, on a
clean machine, so "it works on my laptop" stops being an argument.

## The workflow

Save this as `.github/workflows/ci.yml` in the project's repository. If your default branch is called
`master` rather than `main`, change the branch name.

```yaml title=".github/workflows/ci.yml"
name: ci
on:
  pull_request:
  push:
    branches: [main]

jobs:
  test-and-build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.13"
          cache: pip
      - run: pip install -r requirements-dev.txt
      - name: Build the data and train the model
        run: |
          python make_data.py
          python train.py
      - name: Tests and quality gate
        run: pytest -q tests
      - name: Build the image
        run: docker build -t freshbox-churn:${{ github.sha }} .
      - name: Smoke-test the image
        run: |
          docker run -d --name api -p 8000:8000 freshbox-churn:${{ github.sha }}
          for i in $(seq 1 20); do curl -fs localhost:8000/health && break; sleep 1; done
          curl -fs -X POST localhost:8000/predict -H 'content-type: application/json' \
            -d '{"customer_id":1,"tenure_months":12,"plan":"basic","region":"north","orders_30d":2,"avg_basket":35,"discount_share":0.2,"support_tickets":1,"days_since_last_order":10,"uses_app":true}'
```

## Step by step

**Triggers.** The workflow runs on every pull request and on every push to the main branch. Pull
requests are where it matters most: problems are caught before they are merged.

**Set up Python with a pip cache.** `actions/setup-python` installs Python 3.13. `cache: pip` saves
downloaded packages between runs, keyed on the requirements files, so later runs skip most of the
downloads.

**Install the pinned development requirements.** The same file you used locally, so CI and your
machine run the same versions.

**Build the data and train the model.** CI does not trust a model file someone committed. It runs
the scripts and produces the model the current code actually makes. That proves two things on every
change: the pipeline still runs from scratch, and the result is the same one you validated. The
dataset here is generated, so this takes seconds. With real data, CI would usually pull a fixed,
versioned sample from storage instead.

**Tests and the quality gate.** `pytest -q tests` runs all eleven tests from module 3. If the model's
average precision falls below 0.28, `test_quality_gate` fails and the pull request goes red. That is
the most important line in the file for an ML service: a change to feature code that quietly hurts
the model gets blocked the same way a crash would.

**Build the image.** The tag is the commit hash, `${{ github.sha }}`, so every image can be traced to
the exact code that built it.

**Smoke-test the image.** Start the container, wait up to twenty seconds for `/health`, then send one
real prediction. `curl -f` makes curl fail on any HTTP error, so a 422 or a 500 fails the step. This
catches problems pytest cannot see: a file missing from the image, a package that is not in
`requirements.txt`, a server that starts but listens on the wrong address.

## Run the same steps locally first

Before you rely on a workflow, run its commands yourself in a clean environment. For this course they
were run in a brand-new virtual environment built only from `requirements-dev.txt`:

```bash title="terminal"
python -m venv /tmp/ci/.venv && source /tmp/ci/.venv/bin/activate
pip install -r requirements-dev.txt
python make_data.py
python train.py
pytest -q tests
```

```text title="output (last lines)"
trained logreg on 10,000 rows, validated on 2,000
metrics: {'roc_auc': 0.7538, 'avg_precision': 0.3151, 'brier': 0.0825, 'recall_at_top10': 0.3447}
data sha256: 09f8192e6d491a48
11 passed, 1 warning in 1.44s
```

Same data hash, same metrics, same tests passing: the pipeline is reproducible from the files alone.
The image build and smoke test were run with the commands from the previous lesson.

## What should block and what should warn

Not every check deserves to block a merge. A useful rule:

- **Block** on anything that means the service is broken or worse than the floor you agreed:
  failing tests, a model below the quality gate, an image that does not build or start.
- **Report but do not block** on things that need a person's judgement: a metric that moved a little,
  a slower training run, a new deprecation warning. Print them in the job log or post them on the pull
  request.

If you block on noise, people learn to rerun or bypass CI, and then it protects nothing.

## Where this goes next

This workflow stops at a tested image. A delivery pipeline would add a job that pushes the image to a
registry after merges to the main branch and deploys it, often to a staging environment first. Model
retraining can live in a separate scheduled workflow that runs `retrain.py` and opens a pull request
with the new champion's metrics, so a person reviews the promotion like any other change. Module 6
covers how that promotion decision is made.

## What you have now

A workflow that rebuilds the data and model, runs the tests and the quality gate, builds the image and
checks that it really serves predictions, on every pull request. The service is ready to ship. The
next module is about what happens after it ships.
