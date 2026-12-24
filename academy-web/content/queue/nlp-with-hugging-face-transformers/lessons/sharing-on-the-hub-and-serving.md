---
title: "Sharing on the Hub and serving TicketSense"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Publish the classifier and the tagger to the Hugging Face Hub as private repos with model cards"
  - "Serve classification, extraction and similar-ticket search behind one FastAPI endpoint that loads models once"
  - "Pin model revisions, test the service, and list what to monitor once it is live"
resources:
  - title: "LLM Course: Sharing pretrained models"
    url: "https://huggingface.co/learn/llm-course/en/chapter4/3?fw=pt"
    type: course
    source: "Hugging Face"
    note: "push_to_hub, repos and the Hub's git-based versioning."
  - title: "Model Cards"
    url: "https://huggingface.co/docs/hub/model-cards"
    type: documentation
    source: "Hugging Face Hub"
    note: "What a model card should say and which metadata fields the Hub reads."
  - title: "Lifespan Dependencies"
    url: "https://fastapi.tiangolo.com/advanced/lifespan/"
    type: documentation
    source: "FastAPI"
    note: "Loading models once at start-up with a lifespan context manager."
videos:
  - youtubeId: "Zh0FfmVrKX0"
    title: "The Push to Hub API (PyTorch)"
    channel: "Hugging Face"
    note: "Pushing a model and tokenizer from Python."
  - youtubeId: "9yY3RB_GSPM"
    title: "Managing a repo on the Model Hub"
    channel: "Hugging Face"
    note: "Creating repos, uploading files and editing the model card in the browser."
exercises:
  - title: "Serve a pinned revision from the Hub"
    prompt: |
      After publishing, copy the commit hash of your classifier repo from its "Files and versions"
      tab. Change app.py so it reads TICKETSENSE_CLASSIFIER_REVISION from the environment and passes
      it to pipeline(..., revision=...). Start the service with your Hub repo id and the hash, and
      check that /triage still works.
    hint: "pipeline() takes revision=; os.environ.get returns None when the variable is unset, which means the latest version."
    solution: |
      ```python
      CLASSIFIER_REVISION = os.environ.get("TICKETSENSE_CLASSIFIER_REVISION")   # None = latest

      # in lifespan():
      models["classifier"] = pipeline("text-classification", model=CLASSIFIER, revision=CLASSIFIER_REVISION)
      ```
      ```bash
      TICKETSENSE_CLASSIFIER=your-name/ticketsense-classifier \
      TICKETSENSE_CLASSIFIER_REVISION=<commit hash> uvicorn app:app --port 8000
      ```
      Pinning means a later push to the repo cannot change what production serves until you
      choose to move the pin.
  - title: "A batch endpoint"
    prompt: |
      Add POST /triage/batch that takes {"texts": [...]} with up to 64 tickets and returns one result
      per ticket. Time 64 tickets through the batch endpoint and through 64 single calls.
    hint: "Pipelines and find_similar accept lists; pass batch_size to the classifier pipeline."
quiz:
  - question: "Why load the models in the lifespan function and not inside the request handler?"
    options:
      - "FastAPI does not allow imports inside handlers"
      - "Loading takes seconds and memory; doing it once at start-up makes each request only run the models"
      - "Models loaded at start-up are more accurate"
    answer: 1
    explanation: "A model load reads hundreds of megabytes. Code before yield in the lifespan runs once when the server starts, and every request reuses the loaded objects."
  - question: "What does passing a commit hash as revision protect you from?"
    options:
      - "Slow downloads"
      - "A later push to the same repo silently changing the model your service runs"
      - "Unauthorised access to the repo"
    answer: 1
    explanation: "Without a revision you get the latest commit on main. A pinned hash always refers to the same files, so model changes reach production only when you move the pin."
  - question: "Which of these belongs in a model card?"
    options:
      - "Only the license"
      - "What the model does, its labels, training data, evaluation results, intended use and limits"
      - "The access token used to upload it"
    answer: 1
    explanation: "The card is the documentation people read before trusting the model. Never put tokens or secrets in it, or anywhere in a repo."
---

TicketSense works on your machine. In this lesson you put the two fine-tuned models on the Hugging
Face Hub, where your team can find, version and load them, and you wrap everything in a small web
service that the support tool calls for each new ticket.

## Logging in

Create an access token at huggingface.co under Settings, Access Tokens. A fine-grained token with
write access to your own repos is enough. Then, in the terminal:

```bash title="terminal"
hf auth login        # paste the token when asked; it is stored in your Hugging Face cache folder
hf auth whoami       # prints your user name
```

The `hf` command comes with `huggingface_hub`, which Transformers installs; it replaced the older
`huggingface-cli` you will see in older guides. Never paste a token into code, a notebook you share
or a model card. On servers, set the `HF_TOKEN` environment variable instead of logging in.

## Publishing with a model card

```python title="publish.py"
"""Publish the TicketSense classifier and tagger to the Hugging Face Hub, each with a model card."""
import sys

from huggingface_hub import ModelCard, ModelCardData, whoami
from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer

from data import ENTITY_TYPES, LABELS

CARD = """---
{metadata}
---

# {title}

{summary}

## Labels

{labels}

## Training data

Synthetic support tickets for a fictional smart-home company, made by `make_data.py` in the
TicketSense project (2,100 train, 450 validation, 450 test tickets). A few percent of the labels are
deliberately wrong, as in real queues.

## Evaluation

{metrics}

## Intended use and limits

Routing English support tickets into queues for a human team to check. It has only seen short,
templated tickets: expect lower scores on long or multi-issue messages, and do not use it for
decisions about customers without a person reviewing them.
"""


def model_card(title, summary, base_model, pipeline_tag, labels, metrics):
    data = ModelCardData(language="en", license="apache-2.0", library_name="transformers",
                         base_model=base_model, pipeline_tag=pipeline_tag, tags=["ticketsense", "customer-support"])
    return ModelCard(CARD.format(metadata=data.to_yaml(), title=title, summary=summary,
                                 labels=", ".join(f"`{x}`" for x in labels), metrics=metrics))


def publish(local_dir, repo_id, model_cls, card, private=True):
    model = model_cls.from_pretrained(local_dir)
    tokenizer = AutoTokenizer.from_pretrained(local_dir)
    model.push_to_hub(repo_id, private=private, commit_message="Upload TicketSense model")
    tokenizer.push_to_hub(repo_id, private=private)
    card.push_to_hub(repo_id)
    print(f"published https://huggingface.co/{repo_id}")


def main():
    user = whoami()["name"]              # fails with a clear message if you have not run `hf auth login`
    clf_metrics = sys.argv[1] if len(sys.argv) > 1 else "Macro F1 on the test split: see reports/."
    publish("models/ticket-classifier", f"{user}/ticketsense-classifier", AutoModelForSequenceClassification,
            model_card("TicketSense classifier", "Sorts a support ticket into one of six queues.",
                       "distilbert/distilbert-base-uncased", "text-classification", LABELS, clf_metrics))
    publish("models/ticket-ner", f"{user}/ticketsense-ner", AutoModelForTokenClassification,
            model_card("TicketSense entity tagger", "Finds products, order ids, plans and error codes in a ticket.",
                       "distilbert/distilbert-base-cased", "token-classification", ENTITY_TYPES,
                       "Entity-level F1 (seqeval) on the test split: see the course notes."))


if __name__ == "__main__":
    main()
```

`publish` loads each saved folder and calls `push_to_hub` on the model and the tokenizer. That
creates the repo if needed (`private=True` keeps it visible only to you and your organisation) and
uploads `config.json`, the safetensors weights and the tokenizer files as a commit. Then it pushes a
model card.

A **model card** is the repo's `README.md`: a YAML metadata block followed by Markdown. The metadata
is not decoration. The Hub reads `pipeline_tag` to show the right inference widget and to list the
model under its task, `base_model` to link it to DistilBERT, `library_name` so the "Use this model"
button shows Transformers code, and `license` so people know whether they may use it. The text
explains the labels, the data, the evaluation and, most important, the limits. Write the limits
honestly: a reader deciding whether to route real customers with your model needs to know it has only
seen short, synthetic tickets.

Run `python publish.py "Macro F1 0.9.. on the test split (450 tickets)"` with your own number from
`eval_classifier.py`. It prints two links. Open them: the card renders, the files are listed, and
"Files and versions" shows a commit history.

## Loading from the Hub

Anything that took a folder now takes the repo id:

```python title="load_from_hub.py"
from transformers import pipeline

classifier = pipeline("text-classification", model="your-name/ticketsense-classifier")
print(classifier("Where is order LM-48213? It was due last week"))
```

Files are downloaded once and cached. For production, pin a **revision**, a commit hash, with
`revision="..."`. Without it you get whatever is newest on `main`, so a colleague's experimental push
would change production the next time the service restarts.

## The service

```python title="app.py"
"""TicketSense as a web service: one POST /triage call classifies, extracts and finds similar tickets."""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from transformers import pipeline

from extract import extract_entities
from similar import EMBED_MODEL, find_similar, load_index

# Local folders by default; set these to Hub repo ids (e.g. "your-name/ticketsense-classifier") to serve from the Hub
CLASSIFIER = os.environ.get("TICKETSENSE_CLASSIFIER", "models/ticket-classifier")
NER = os.environ.get("TICKETSENSE_NER", "models/ticket-ner")
AUTO_ROUTE_AT = float(os.environ.get("TICKETSENSE_AUTO_ROUTE_AT", "0.9"))

models = {}


@asynccontextmanager
async def lifespan(app):
    # Load every model once at start-up, not on each request
    models["classifier"] = pipeline("text-classification", model=CLASSIFIER)
    models["ner"] = pipeline("token-classification", model=NER, aggregation_strategy="simple")
    models["embedder"] = SentenceTransformer(EMBED_MODEL)
    models["index"], models["tickets"] = load_index()
    yield
    models.clear()


app = FastAPI(title="TicketSense", lifespan=lifespan)


class Ticket(BaseModel):
    text: str = Field(min_length=3, max_length=5000)


def triage(text, top_k=3):
    pred = models["classifier"](text, truncation=True)[0]
    hits = find_similar([text], models["embedder"], models["index"], top_k=top_k)[0]
    return {
        "category": pred["label"],
        "confidence": round(float(pred["score"]), 3),
        "route": "auto" if pred["score"] >= AUTO_ROUTE_AT else "human_review",
        "entities": extract_entities(text, models["ner"]),
        "similar": [{"id": models["tickets"][h["corpus_id"]]["id"], "text": models["tickets"][h["corpus_id"]]["text"],
                     "score": round(float(h["score"]), 3)} for h in hits],
    }


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": len(models) == 5}


@app.post("/triage")
def triage_endpoint(ticket: Ticket):
    return triage(ticket.text)
```

How it fits together:

- **Configuration from the environment.** Model locations default to the local folders and can be
  set to Hub repo ids. The auto-route threshold is configurable too, because it is a business
  decision that changes more often than code.
- **`lifespan`** loads the classifier, the tagger, the embedding model and the saved index once,
  before the first request, and clears them at shutdown. Newer FastAPI versions also offer lifespan
  dependencies for the same purpose; the context-manager form shown here works in all current
  versions.
- **`Ticket`** is a Pydantic model, so FastAPI validates input: a text shorter than 3 characters gets
  a 422 error before any model runs.
- **`triage`** calls the three parts and returns one JSON object: queue, confidence, a routing
  decision, entities with exact character offsets, and the three most similar past tickets.

The handlers are plain `def`, not `async def`. Model inference is CPU-bound and blocking; FastAPI runs
plain functions in a thread pool, so one slow request does not freeze the server.

Start it and call it:

```bash title="terminal"
uvicorn app:app --port 8000
curl -s -X POST localhost:8000/triage -H "Content-Type: application/json" \
     -d '{"text": "Order LM-12345 arrived but the Glow Strip is cracked."}'
```

```json title="response (shape)"
{
  "category": "shipping",
  "confidence": 0.9..,
  "route": "auto",
  "entities": [
    {"type": "ORDER_ID", "text": "LM-12345", "start": 6, "end": 14, "score": 0.99..},
    {"type": "PRODUCT", "text": "Glow Strip", "start": 31, "end": 41, "score": 0.99..}
  ],
  "similar": [
    {"id": "T0....", "text": "...a damaged-delivery ticket...", "score": 0.8..},
    ...
  ]
}
```

FastAPI also serves interactive documentation at `/docs`, where you can try the endpoint in the
browser. For automated tests, `fastapi.testclient.TestClient` runs the app in-process: using it in a
`with` block runs the lifespan, so models load exactly as in production.

## Making it fast enough

On a laptop CPU a single triage call takes tens of milliseconds, dominated by three encoder passes.
If you need more:

- **Batch.** Process tickets in groups; per-ticket cost falls sharply (see the exercise).
- **Use a GPU** for heavy traffic, or quantise models for CPUs with tools such as Optimum and ONNX
  Runtime.
- **Run several workers** (`uvicorn app:app --workers 2`), remembering that each loads its own copy
  of the models.
- **Managed hosting.** Hugging Face Inference Endpoints and Spaces can host the models or the whole
  app if you would rather not run servers.

## What to watch once it is live

A model that was 97% accurate on test can drift without any error message. Log, for every request,
the predicted queue, its confidence, the route and later the queue an agent actually chose. Then
watch three numbers each week: the share auto-routed, the agent override rate on auto-routed tickets,
and the queue mix. A rising override rate or a sudden shift in the mix means the tickets changed, for
example after a product launch, and it is time to label new examples and retrain. That retraining
loop is the subject of the capstone.

## Testing the service

A service that loads three models is easy to break with a small change, for example a new label name
that the support tool does not know. A short test file catches that before it reaches production:

```python title="test_app.py"
from fastapi.testclient import TestClient

from app import app
from data import LABELS


def test_triage():
    with TestClient(app) as client:          # runs the lifespan, so the real models load
        assert client.get("/health").json()["models_loaded"]
        body = client.post("/triage", json={"text": "Where is order LM-48213? It was due last week"}).json()
        assert body["category"] in LABELS
        assert any(e["type"] == "ORDER_ID" and e["text"] == "LM-48213" for e in body["entities"])
        assert len(body["similar"]) == 3
        assert client.post("/triage", json={"text": "x"}).status_code == 422
```

Install pytest with `pip install pytest` and run `pytest -q`. The test checks behaviour that matters
to the callers: a valid queue name, an exact order id with its original characters, three similar
tickets and a clear error for bad input. It does not check exact scores, which change with every
retrain.

Tickets are personal data. Before you log requests for monitoring, decide what you keep and for how
long, and consider storing ticket ids and predictions rather than full texts.

### Key takeaways

- `hf auth login`, then `push_to_hub` with `private=True` publishes model and tokenizer as a commit.
- A model card with correct metadata and honest limits is part of the model.
- Load models once in a FastAPI lifespan and validate input with Pydantic.
- Pin revisions in production and monitor confidence, overrides and the queue mix.
