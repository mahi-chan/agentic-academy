---
title: "Packaging the service with Docker"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Write a Dockerfile that builds a small, cacheable image for the API and its model"
  - "Run the container as a non-root user with a health check"
  - "Know what belongs in the image and what must stay out"
resources:
  - title: "Docker build best practices"
    url: "https://docs.docker.com/build/building/best-practices/"
    type: documentation
    source: "Docker"
    note: "Layer caching, small base images, .dockerignore and non-root users."
  - title: "FastAPI in containers"
    url: "https://fastapi.tiangolo.com/deployment/docker/"
    type: documentation
    source: "FastAPI"
    note: "How FastAPI recommends building images, including layer order."
  - title: "Dockerfile reference: HEALTHCHECK"
    url: "https://docs.docker.com/reference/dockerfile/#healthcheck"
    type: documentation
    source: "Docker"
    note: "How the health check decides whether a container is healthy."
videos:
  - youtubeId: "j3TxbUUt_h4"
    title: "End-to-End ML Model Training and Deployment in Docker"
    channel: "Cumulus Cycles"
quiz:
  - question: "Why does the Dockerfile copy requirements.txt and install packages before copying serve.py?"
    options:
      - "So the slow install layer is cached and reused when only the code or model changes"
      - "Because pip needs serve.py to be missing"
      - "Because Docker copies files in alphabetical order"
    answer: 0
    explanation: "Docker reuses a layer until something it depends on changes. Installing first means a code change rebuilds in seconds."
  - question: "Which of these should not be in the serving image?"
    options:
      - "The training data and the MLflow database"
      - "model.joblib"
      - "features.py"
    answer: 0
    explanation: "The image needs the code that serves and the one model it serves. Data and the tracking store make it big and leak information it never uses."
exercises:
  - title: "Make a code change and watch the cache"
    prompt: |
      Build the image, then change the risk thresholds in serve.py and build again. Which steps
      show CACHED in the second build, and which run again? Now add a package to requirements.txt
      and build a third time. What changes?
    hint: "Each instruction is a layer; a layer and everything after it rebuild when its inputs change."
    solution: |
      After changing serve.py, the base image, the requirements copy and the pip install are all
      cached; only the COPY of the code and the steps after it run again, so the build takes a few
      seconds. After changing requirements.txt, the pip install runs again and so does everything
      after it. That is why dependencies are installed before the code is copied.
---

## Why a container

The API runs on your laptop because your laptop has Python 3.13, the right package versions and the
model file in the right place. A server, a colleague's machine or a cloud platform has none of that.
A container image bundles the operating system libraries, Python, the pinned packages, the code and
the model into one artifact. If the image runs on your machine, the same image runs anywhere Docker
runs.

For ML this solves a specific problem. A model saved with one version of scikit-learn may not load,
or may predict slightly differently, with another. The image fixes the versions the model was tested
with.

## The Dockerfile

```dockerfile title="Dockerfile"
# Small, reproducible image for the churn API.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first: this layer is cached until requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Then the code and the model it serves.
COPY features.py serve.py ./
COPY models/model.joblib models/metadata.json ./models/

# Don't run as root inside the container.
RUN useradd --create-home app && mkdir -p logs && chown app logs
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
```

And the list of things Docker should never send to the build:

```text title=".dockerignore"
data/
mlruns/
mlflow.db
logs/
tests/
__pycache__/
*.txt
!requirements.txt
```

## Line by line

**`FROM python:3.13-slim`.** The slim image is Debian with Python and little else, about 178 MB. The
full `python:3.13` image is several times bigger and includes compilers you do not need, since every
package here installs from a prebuilt wheel.

**Two environment variables.** `PYTHONDONTWRITEBYTECODE` stops Python writing `.pyc` files into the
image; `PYTHONUNBUFFERED` makes logs appear immediately instead of sitting in a buffer when the
container crashes.

**Dependencies before code.** Docker builds an image as a stack of layers and reuses a layer until
something it depends on changes. Copying only `requirements.txt` and installing first means the slow
`pip install` layer is rebuilt only when the requirements change. A change to `serve.py`, or a new
model, rebuilds in seconds. `--no-cache-dir` keeps pip's download cache out of the image.

**Only what serving needs.** The image gets `features.py`, `serve.py` and the two files in `models/`.
It does not get the training data, the MLflow database, the tests or the training scripts. They would
make the image bigger and slower to ship, and the data is customer information that a serving image
has no reason to carry. `.dockerignore` is the safety net that keeps those folders out of the build
even if someone later writes `COPY . .`.

**A non-root user.** By default a container runs as root. If someone found a way to make the app run
commands, they would have root inside the container. `useradd` and `USER app` remove that for one line.
The `logs` folder is created and handed to that user so the prediction log can still be written.

**A health check.** `HEALTHCHECK` calls `/health` every 30 seconds. Docker marks the container
healthy or unhealthy, and orchestrators use that to restart a stuck service or hold traffic until a new
one is ready. The check uses Python's standard library, because the slim image does not include curl.

**The command.** `--host 0.0.0.0` makes uvicorn listen on the container's network interface, not just
inside it. Forgetting this is the most common reason a containerised API "runs but cannot be reached".

## Build and run

Export the champion first, so the image carries the right model:

```bash title="terminal"
python export_model.py champion models
docker build -t freshbox-churn:1 .
docker run -d --name fb -p 8000:8000 freshbox-churn:1
```

After about forty seconds, the first health check has passed:

```text title="output"
$ docker ps --filter name=fb --format '{{.Names}} {{.Status}}'
fb Up 40 seconds (healthy)
$ curl localhost:8000/version
{"model_version":"freshbox-churn-v1","metrics":{"roc_auc":0.7538,"avg_precision":0.3151,"brier":0.0825,"recall_at_top10":0.3447},"trained_on_rows":10000,"shadow":false}
$ curl -X POST localhost:8000/predict -H 'content-type: application/json' -d @examples/at_risk.json
{"request_id":"f732e72a52d1","customer_id":100001,"churn_probability":0.9455,"risk":"high","model_version":"freshbox-churn-v1"}
$ docker exec fb whoami
app
$ docker image ls --format '{{.Repository}}:{{.Tag}} {{.Size}}'
freshbox-churn:1 670MB
python:3.13-slim 178MB
```

The container gives exactly the same probability as the local API, because it has the same model and
the same package versions. It runs as `app`, not root.

Most of the other 490 MB is the scientific Python stack: NumPy, pandas, SciPy and scikit-learn.
That is normal for a scikit-learn service. If size matters, the biggest win is usually dropping
pandas from serving and building the input array directly, not fiddling with base images.

## Tag images with what is inside

`freshbox-churn:1` is fine on a laptop. In a real pipeline, tag each image with something that ties it
to a commit and a model, such as the git commit hash, and record the model version in the image too.
CI in the next lesson tags images with the commit hash. Never deploy `latest` to production: it changes
under you, and you cannot tell which model it holds.

## If the build cannot reach the package index

On a company network with a proxy, `pip install` inside the build may fail to download packages even
though pip works on your machine. The build runs in its own small network. Pass your proxy settings
with `--build-arg HTTPS_PROXY=...` and, if your company inspects TLS traffic, add its certificate to
the image before the install step. Ask whoever runs your network for the right values rather than
turning off certificate checks.

## What you have now

A small, cacheable image that runs as a normal user, reports its health and serves the exported
champion. Next, CI builds and tests this image automatically on every change.
