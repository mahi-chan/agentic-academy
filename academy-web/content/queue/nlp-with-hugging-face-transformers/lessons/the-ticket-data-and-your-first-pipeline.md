---
title: "The ticket data and your first pipeline"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Set up the TicketSense project, generate the ticket data and load it as a DatasetDict"
  - "Run ready-made models with the pipeline API and read their outputs"
  - "Measure a zero-shot baseline that every later model has to beat"
resources:
  - title: "LLM Course: Transformers, what can they do?"
    url: "https://huggingface.co/learn/llm-course/en/chapter1/3?fw=pt"
    type: course
    source: "Hugging Face"
    note: "A tour of the pipeline tasks with runnable examples."
  - title: "Pipelines reference"
    url: "https://huggingface.co/docs/transformers/main_classes/pipelines"
    type: documentation
    source: "Hugging Face Transformers"
    note: "Every pipeline task and argument, including device and dtype."
  - title: "deberta-v3-base-zeroshot-v2.0 model card"
    url: "https://huggingface.co/MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
    type: documentation
    source: "Hugging Face Hub"
    note: "The zero-shot model used here, with advice on hypothesis templates."
videos:
  - youtubeId: "tiZFewofSLM"
    title: "The pipeline function"
    channel: "Hugging Face"
    note: "What happens inside pipeline(): preprocessing, the model and postprocessing."
exercises:
  - title: "Better category descriptions"
    prompt: |
      The zero-shot model only knows your categories through the text in DESCRIPTIONS and the
      hypothesis template. Write two other versions of DESCRIPTIONS (for example shorter, or listing
      typical words such as "invoice, charge, card") and one other template, and compare macro F1 on
      the same 200 validation tickets. Keep the best version for module 6.
    hint: "Change one thing at a time and keep the sample fixed, or you cannot tell what helped."
    solution: |
      ```python
      from transformers import pipeline
      from sklearn.metrics import f1_score

      import baseline_zero_shot as zs
      from data import load_tickets

      sample = load_tickets()["validation"].select(range(200))
      texts = list(sample["text"])
      clf = pipeline("zero-shot-classification", model=zs.ZERO_SHOT_MODEL)
      variants = {
          "original": zs.DESCRIPTIONS,
          "keywords": {"billing": "billing: invoice, charge, price, card",
                       "account_access": "account: login, password, 2FA, sharing, deleting",
                       "shipping": "shipping: delivery, tracking, damaged or wrong item, address",
                       "technical_issue": "technical problem: device offline, error code, pairing, battery",
                       "refund_return": "refund or return of a product or subscription",
                       "feature_request": "a suggestion or a new feature"},
      }
      for name, desc in variants.items():
          zs.DESCRIPTIONS = desc
          preds = zs.zero_shot_predict(texts, clf)
          print(name, round(f1_score(sample["label"], preds, average="macro"), 3))
      ```
      Descriptions that use the customers' own words usually help more than template changes.
quiz:
  - question: "What does pipeline() do for you that calling the model directly does not?"
    options:
      - "It trains the model on your data"
      - "It runs the tokenizer, the model and the task's postprocessing, such as softmax and label names, in one call"
      - "It makes the model more accurate"
    answer: 1
    explanation: "A pipeline wraps preprocessing, the forward pass and postprocessing. The model is the same; you just write less code."
  - question: "How does a zero-shot NLI classifier pick a category without any training on your labels?"
    options:
      - "It asks, for each category, whether the ticket entails a sentence like 'This support ticket is about {category}' and picks the most likely"
      - "It searches the Hub for a model trained on your categories"
      - "It clusters the tickets and names the clusters"
    answer: 0
    explanation: "The model was trained on natural language inference. Each candidate label becomes a hypothesis, and the entailment scores are compared across labels."
---

In this lesson you set up the project you will grow for the rest of the course. TicketSense is a
triage service for Lumio, a made-up company that sells smart lamps, sensors and cameras with a
subscription app. Every day its support team gets hundreds of tickets, and a person reads each one to
decide the queue, copy the order id into the system and look for earlier tickets about the same
problem. By the end of the course a single API call does all three.

## Project setup

Make one folder for the whole course and keep every file in it. Every later script imports from the
earlier ones.

```bash title="terminal"
mkdir ticketsense && cd ticketsense
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python make_data.py
```

```text title="requirements.txt"
torch>=2.10
transformers>=5.20
datasets>=5.0
accelerate>=1.10
sentence-transformers>=6.0
scikit-learn>=1.8
seqeval>=1.2.2
pandas>=3.0
fastapi>=0.160
uvicorn>=0.50
```

These are lower bounds, not pins: the code was checked with Transformers 5.27, Datasets 5.2,
sentence-transformers 6.3 and PyTorch 2.16 on Python 3.13. Transformers 5 changed some argument names
compared with older tutorials you will find online, and the lessons point these out where they
matter. A CPU is enough for every script; a GPU makes fine-tuning several times faster.

## The data

Real support tickets are private, so the course generates its own with a fixed seed. Each ticket
comes from one of 23 underlying **issues** (for example "hub keeps disconnecting from wifi"), each
issue has several phrasings, and slots are filled with products, order ids, plans and error codes.
Typos, greetings and sign-offs make the text messier, and about one ticket in forty was filed under
the wrong queue, just as tired agents do. Because the generator knows the true issue of every ticket,
you can later check things you never could on real data, such as how many of the labels your model
"gets wrong" were actually wrong labels.

```python title="make_data.py"
"""Generate the TicketSense data: support tickets with a category, entity tags and an issue id."""
import json
import random
import re
from pathlib import Path

SEED = 7
N_TICKETS = 3000
OUT = Path("data")

PRODUCTS = ["Lumio Hub", "Lumio Hub Mini", "Glow Strip", "Glow Bulb", "Motion Sensor",
            "Door Sensor", "Smart Plug", "Lumio Cam", "Lumio app"]
PLANS = ["Free plan", "Plus plan", "Pro plan", "Family plan"]

# Each issue is one real-world problem; its templates are different ways customers describe it.
# Slots: {product} {order} {plan} {code}
ISSUES = {
    "billing": [
        ["I was charged twice for my {plan} this month", "Double charge on my card for the {plan}, please fix",
         "why are there two payments for {plan} on my statement"],
        ["My {plan} renewal price went up without any notice", "The {plan} costs more than last month, was there a price change?",
         "I got billed more for {plan} than the price on your website"],
        ["How do I change the card on file for my {plan}?", "I need to update my payment method before the {plan} renews",
         "where can I edit billing details for the {plan}"],
        ["Can I get an invoice with my company name for order {order}?", "Please send a VAT invoice for {order}",
         "I need a receipt for order {order} for my expenses"],
    ],
    "account_access": [
        ["I can't log in to the {product}, it says wrong password but I just reset it",
         "Password reset email never arrives so I am locked out", "Locked out of my account after the reset link expired"],
        ["Two-factor code is not working on the {product}", "My 2FA codes are rejected every time I sign in",
         "The verification code from the {product} is always invalid"],
        ["How do I share access with my partner on the {plan}?", "I want to invite a family member to my home in the {product}",
         "can a second person control the lights on my {plan}"],
        ["Please delete my account and all my data", "I want to close my account permanently",
         "How do I remove my account and everything you store about me"],
    ],
    "shipping": [
        ["My order {order} has not arrived yet", "Where is order {order}? It was due last week",
         "Tracking for {order} hasn't moved in five days"],
        ["The {product} in order {order} arrived damaged", "Box for {order} was crushed and the {product} is cracked",
         "Received a broken {product} today"],
        ["I received the wrong item, I ordered a {product}", "Order {order} came with a different product than I paid for",
         "You sent me a {product} instead of what I ordered"],
        ["Can I change the delivery address for {order}?", "I moved, please ship {order} to my new address",
         "need to update shipping address on order {order} before it ships"],
    ],
    "technical_issue": [
        ["My {product} keeps disconnecting from wifi", "The {product} drops offline every few hours",
         "{product} loses connection to the network all the time"],
        ["After the latest update the {product} shows error {code}", "Getting error {code} on the {product} since yesterday",
         "{product} is stuck with code {code} and won't start"],
        ["The {product} does not respond to the app anymore", "Commands from the app take forever to reach the {product}",
         "{product} ignores me when I tap the button in the app"],
        ["Pairing the {product} with the {product2} fails every time", "I can't add the {product} to my hub, pairing times out",
         "Setup of the new {product} fails at the pairing step with {code}"],
        ["The {product} battery drains in two days", "Battery on my {product} dies way too fast",
         "{product} needs new batteries every week, is that normal?"],
    ],
    "refund_return": [
        ["I want to return the {product} from order {order}", "How do I send back the {product}? It's not what I expected",
         "Please start a return for order {order}"],
        ["I cancelled my {plan} but was still charged, I want a refund", "Refund please, I cancelled the {plan} before renewal",
         "You billed me after I cancelled the {plan}, I need my money back"],
        ["When will I get my refund for {order}?", "Return for {order} was received two weeks ago but no refund yet",
         "Still waiting on the refund for order {order}"],
    ],
    "feature_request": [
        ["It would be great if the {product} worked with Apple Home", "Please add Matter support to the {product}",
         "Any plans to support Google Home on the {product}?"],
        ["Please add a dark mode to the {product}", "Can you add schedules by sunset in the {product}?",
         "Feature idea for the {product}: group lights by room"],
        ["Will the {plan} ever include more cloud video history?", "I'd pay more for the {plan} if it had longer video history",
         "Suggestion: let the {plan} keep 30 days of camera clips"],
    ],
}
LABELS = list(ISSUES)

# Hand-written search queries in words the templates avoid, two per issue, to test similar-ticket search
SEARCH_QUERIES = {
    "billing/0": ["my bank shows the subscription taken out of my account two times", "duplicate payment this month"],
    "billing/1": ["the subscription is suddenly more expensive", "you raised what I pay without telling me"],
    "billing/2": ["new credit card, where do I put it", "my card expired, how do I swap it"],
    "billing/3": ["need paperwork for my accountant for a purchase", "company bill with tax number please"],
    "account_access/0": ["cannot get into my profile even after resetting", "sign in keeps failing, the reset mail is missing"],
    "account_access/1": ["the six digit security number does not work", "authentication app codes get refused"],
    "account_access/2": ["let my wife use the lights too", "add another user to our house"],
    "account_access/3": ["erase everything you have on me", "I'm done, remove my profile for good"],
    "shipping/0": ["package still not here", "parcel seems lost, courier shows no movement"],
    "shipping/1": ["it came smashed", "device was cracked when I opened the parcel"],
    "shipping/2": ["the box had something I never bought", "you mixed up my purchase"],
    "shipping/3": ["deliver it to my office instead", "send my parcel somewhere else"],
    "technical_issue/0": ["my bulb keeps going offline at night", "the router and the lamp keep losing each other"],
    "technical_issue/1": ["the device shows a fault number after upgrading firmware", "an error message appeared after updating"],
    "technical_issue/2": ["tapping in the app does nothing to the lamp", "huge lag between the phone and the light"],
    "technical_issue/3": ["the new sensor won't link to the base station", "can't connect the two devices together"],
    "technical_issue/4": ["the sensor eats batteries", "power runs out after a couple of days"],
    "refund_return/0": ["I'd like to send it back", "how do I ship the item back to you"],
    "refund_return/1": ["took money after I ended my subscription", "I stopped the subscription but you still charged me, money back please"],
    "refund_return/2": ["you got the item back but where is my money", "the money for my return hasn't come back"],
    "feature_request/0": ["will it work with Alexa or Siri", "integration with other smart home systems please"],
    "feature_request/1": ["idea: turn lamps on when the sun goes down", "would love a night theme in the app"],
    "feature_request/2": ["keep camera recordings for longer", "more days of saved video would be worth paying for"],
}
OPENERS = ["", "", "", "Hi, ", "Hello, ", "Hey team, ", "Urgent: ", "Not happy. "]
CLOSERS = ["", "", "", " Thanks.", " Please help.", " Thanks in advance!", " This is the second time I ask.", " Any update?"]
TOKEN = re.compile(r"\w+(?:[-']\w+)*|[^\w\s]")


def typo(word, rng):
    """Swap two neighbouring letters, as people do when they type fast."""
    if len(word) < 5 or not word.isalpha():
        return word
    i = rng.randrange(1, len(word) - 2)
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


def fill(template, rng):
    """Fill the slots and remember the character span and type of each entity."""
    values = {
        "product": rng.choice(PRODUCTS), "product2": rng.choice(PRODUCTS),
        "order": f"LM-{rng.randint(10000, 99999)}", "plan": rng.choice(PLANS),
        "code": f"E-{rng.randint(100, 999)}",
    }
    types = {"product": "PRODUCT", "product2": "PRODUCT", "order": "ORDER_ID", "plan": "PLAN", "code": "ERROR_CODE"}
    text, spans, pos = "", [], 0
    for m in re.finditer(r"\{(\w+)\}", template):
        plain = " ".join(typo(w, rng) if rng.random() < 0.04 else w for w in template[pos:m.start()].split(" "))
        text += plain
        start = len(text)
        text += values[m.group(1)]
        spans.append((start, len(text), types[m.group(1)]))
        pos = m.end()
    text += template[pos:]
    return text, spans


def bio_tags(text, spans):
    """Split into words and give each word a BIO tag from the entity spans."""
    tokens, tags = [], []
    for m in TOKEN.finditer(text):
        tag = "O"
        for start, end, kind in spans:
            if start <= m.start() < end:
                tag = ("B-" if m.start() == start else "I-") + kind
        tokens.append(m.group())
        tags.append(tag)
    return tokens, tags


def main():
    rng = random.Random(SEED)
    OUT.mkdir(exist_ok=True)
    issues = [(label, i) for label in LABELS for i in range(len(ISSUES[label]))]
    weights = [{"technical_issue": 3, "shipping": 2.5, "billing": 2, "account_access": 2,
                "refund_return": 1.5, "feature_request": 1}[label] for label, _ in issues]
    rows = []
    for n in range(N_TICKETS):
        label, i = rng.choices(issues, weights)[0]
        body, spans = fill(rng.choice(ISSUES[label][i]), rng)
        opener = rng.choice(OPENERS)
        starts_with_name = bool(spans) and spans[0][0] == 0
        if opener and not starts_with_name and not body.startswith(("I ", "I'")):
            body = body[0].lower() + body[1:]
        text = opener + body
        shift = len(opener)
        closer = rng.choice(CLOSERS)
        if closer and text[-1] not in ".?!":
            text += "."
        text += closer
        spans = [(s + shift, e + shift, k) for s, e, k in spans]
        tokens, tags = bio_tags(text, spans)
        noisy = rng.random() < 0.03  # a few tickets were filed under the wrong queue by a tired agent
        rows.append({"id": f"T{n:05d}", "text": text,
                     "label": rng.choice(LABELS) if noisy else label,
                     "issue": f"{label}/{i}", "tokens": tokens, "ner_tags": tags})
    rng.shuffle(rows)
    splits = {"train": rows[:2100], "validation": rows[2100:2550], "test": rows[2550:]}
    for name, part in splits.items():
        with open(OUT / f"{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps(r) + "\n")
    with open(OUT / "search_queries.jsonl", "w") as f:
        for issue, texts in SEARCH_QUERIES.items():
            for text in texts:
                f.write(json.dumps({"text": text, "issue": issue}) + "\n")
    counts = {label: sum(r["label"] == label for r in rows) for label in LABELS}
    print(f"tickets {len(rows):,}  train {len(splits['train']):,}  validation {len(splits['validation']):,}  test {len(splits['test']):,}")
    print("tickets per category:", ", ".join(f"{k} {v}" for k, v in counts.items()))
    ents = sum(t.startswith("B-") for r in rows for t in r["ner_tags"])
    print(f"entities {ents:,}  distinct issues {len(issues)}  search queries {sum(map(len, SEARCH_QUERIES.values()))}")
    print("example:", rows[0]["text"])


if __name__ == "__main__":
    main()
```

Running it prints:

```text title="output"
tickets 3,000  train 2,100  validation 450  test 450
tickets per category: billing 486, account_access 519, shipping 621, technical_issue 917, refund_return 256, feature_request 201
entities 3,130  distinct issues 23  search queries 46
example: Please start a return for order LM-61773
```

Each line of `data/train.jsonl` holds one ticket: its `text`, the queue `label`, the `issue` it came
from, and the same text split into `tokens` with one BIO tag each in `ner_tags` (module 4 explains
those). `data/search_queries.jsonl` holds 46 hand-written queries for the similar-ticket search in
module 5. Note the imbalance: technical issues are almost five times as common as feature requests,
which is why you will report macro F1 and not only accuracy.

## Loading it with Datasets

The `datasets` library loads JSON lines into a `DatasetDict`, one `Dataset` per split, stored in
Apache Arrow so it maps and batches quickly. Casting the label columns to `ClassLabel` keeps the
names next to the integer ids.

```python title="data.py"
"""Load the TicketSense splits as a Hugging Face DatasetDict, with the label maps every script shares."""
from datasets import ClassLabel, List, load_dataset

LABELS = ["billing", "account_access", "shipping", "technical_issue", "refund_return", "feature_request"]
ENTITY_TYPES = ["PRODUCT", "ORDER_ID", "PLAN", "ERROR_CODE"]
NER_LABELS = ["O"] + [f"{p}-{t}" for t in ENTITY_TYPES for p in ("B", "I")]

label2id = {name: i for i, name in enumerate(LABELS)}
id2label = {i: name for name, i in label2id.items()}
ner_label2id = {name: i for i, name in enumerate(NER_LABELS)}
ner_id2label = {i: name for name, i in ner_label2id.items()}


def load_tickets():
    """Train, validation and test splits with `label` and `ner_tags` stored as integer class ids."""
    ds = load_dataset("json", data_files={s: f"data/{s}.jsonl" for s in ("train", "validation", "test")})
    ds = ds.cast_column("label", ClassLabel(names=LABELS))
    ds = ds.cast_column("ner_tags", List(ClassLabel(names=NER_LABELS)))
    return ds


if __name__ == "__main__":
    ds = load_tickets()
    print(ds)
    row = ds["train"][0]
    print(row["text"])
    print("label:", id2label[row["label"]])
    print(list(zip(row["tokens"], [ner_id2label[t] for t in row["ner_tags"]])))
```

`python data.py` prints the three splits and the first ticket:

```text title="output"
DatasetDict({
    train: Dataset({
        features: ['id', 'text', 'label', 'issue', 'tokens', 'ner_tags'],
        num_rows: 2100
    })
    validation: Dataset({ ... num_rows: 450 })
    test: Dataset({ ... num_rows: 450 })
})
Please start a return for order LM-61773
label: refund_return
[('Please', 'O'), ('start', 'O'), ('a', 'O'), ('return', 'O'), ('for', 'O'), ('order', 'O'), ('LM-61773', 'B-ORDER_ID')]
```

Two details that trip people up with Datasets 4 and later. `ds["train"]["text"]` returns a lazy
`Column`, not a list: call `list(...)` before you hand it to a pipeline, which expects a real list.
And the feature type for a list column is now `List`; older code that imports `Sequence` still runs
but is the old name.

## The pipeline API

`pipeline()` is the fastest way to run a model from the Hub. It loads the tokenizer and model,
tokenizes your input, runs the forward pass and turns logits into readable output:

```python title="pipelines_tour.py"
from transformers import pipeline

sentiment = pipeline("text-classification", model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")
print(sentiment(["The new hub is fantastic", "Still no refund after two weeks"]))

ner = pipeline("token-classification", model="dslim/bert-base-NER", aggregation_strategy="simple")
print(ner("Hi, I'm Dana from Berlin and I bought a Lumio Hub on Amazon."))
```

The sentiment model returns one `{"label", "score"}` dict per text. The NER model finds people,
places and organisations, because that is what it was trained on: it knows nothing about order ids or
error codes. That gap is the reason you fine-tune your own tagger in module 4. Pipelines pick a GPU
automatically when one is present; pass `device="cpu"` to force the CPU, or `dtype="auto"` to load
weights in the precision they were saved in (`dtype` replaced the older `torch_dtype` name).

## A zero-shot baseline

Before training anything, find out how far you get with no training at all. A **zero-shot**
classifier built on natural language inference (NLI) takes any list of candidate labels. For each
one it builds a hypothesis such as "This support ticket is about delivery of an order." and asks the
model whether the ticket entails it. The label with the highest entailment score wins.

```python title="baseline_zero_shot.py"
"""A zero-shot baseline: no training, just category names and an NLI model."""
import time

from sklearn.metrics import accuracy_score, f1_score
from transformers import pipeline

from data import LABELS, id2label, load_tickets

ZERO_SHOT_MODEL = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
# Plain-English descriptions work better than snake_case ids
DESCRIPTIONS = {
    "billing": "billing, charges or payment methods",
    "account_access": "logging in, passwords or account settings",
    "shipping": "delivery of an order",
    "technical_issue": "a device or app not working",
    "refund_return": "a refund or returning a product",
    "feature_request": "a request for a new feature",
}


def zero_shot_predict(texts, classifier, batch_size=16):
    """Return one category id per text."""
    candidates = [DESCRIPTIONS[name] for name in LABELS]
    outputs = classifier(texts, candidates, hypothesis_template="This support ticket is about {}.",
                         multi_label=False, batch_size=batch_size)
    return [candidates.index(out["labels"][0]) for out in outputs]


def main():
    ds = load_tickets()
    sample = ds["validation"].select(range(200))
    classifier = pipeline("zero-shot-classification", model=ZERO_SHOT_MODEL)
    start = time.perf_counter()
    texts = list(sample["text"])   # a datasets Column is lazy; pipelines want a real list
    preds = zero_shot_predict(texts, classifier)
    seconds = time.perf_counter() - start
    print(f"zero-shot on {len(sample)} validation tickets: accuracy {accuracy_score(sample['label'], preds):.3f}  "
          f"macro F1 {f1_score(sample['label'], preds, average='macro'):.3f}  {1000 * seconds / len(sample):.0f} ms per ticket")
    for text, gold, pred in list(zip(texts, sample["label"], preds))[:5]:
        print(f"  {id2label[gold]:<16} -> {id2label[pred]:<16} {text[:60]}")


if __name__ == "__main__":
    main()
```

Three choices matter. The candidates are plain-English descriptions, not ids like `refund_return`,
because the NLI model reads them as sentences. The template says "support ticket", which puts the
model in the right frame. And `multi_label=False` makes the scores compete, so exactly one label
wins. The first run downloads several hundred megabytes of weights.

Expect a result far from perfect: the line shows accuracy, macro F1 and milliseconds per ticket,
then five examples. Zero-shot usually handles distinctive queues such as shipping and feature
requests well and mixes up close neighbours such as billing and refund_return. Write the numbers
down: this is the bar for everything you train.

## What a pipeline does inside

A pipeline is convenient, but you should know what it hides, because the training and evaluation
scripts later do these steps themselves. Here is the sentiment example without the pipeline:

```python title="pipeline_by_hand.py"
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

name = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name)

texts = ["The new hub is fantastic", "Still no refund after two weeks"]
batch = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")   # 1. preprocess
model.eval()
with torch.no_grad():
    logits = model(**batch).logits                                              # 2. forward pass
probs = logits.softmax(dim=-1)                                                  # 3. postprocess
for text, p in zip(texts, probs):
    print(f"{model.config.id2label[int(p.argmax())]:<9} {float(p.max()):.3f}  {text}")
```

The three numbered steps are the whole story. The model returns **logits**, one unnormalised score
per label; softmax turns them into probabilities that sum to 1; the config's `id2label` turns the
winning index into a name. The pipeline adds batching, device placement and a consistent output
format for every task, which is why the course uses it for inference and the explicit version for
evaluation, where you want the full probability matrix.

## Why start with a baseline

It is tempting to jump straight to fine-tuning. Resist it. A baseline tells you three things you
need later. It tells you whether the task is hard: if zero-shot already reaches 0.9 macro F1, a
fine-tuned model has little room to show its value. It gives you a number to report next to your
model, so "0.96 macro F1" can be read as "up from 0.6 without training". And it is a fallback you can
ship on day one, while labelled data is still being collected. Keep `baseline_zero_shot.py` as it
is; module 6 brings it back for a fair comparison with everything you train.

### Key takeaways

- One folder, one data generator with a fixed seed, and one `data.py` that every script imports.
- `pipeline()` gives you tokenization, the model and postprocessing in one call.
- Zero-shot NLI needs no training data and gives an honest first baseline in an afternoon.
- Datasets columns are lazy: convert them to lists before passing them to a pipeline.
