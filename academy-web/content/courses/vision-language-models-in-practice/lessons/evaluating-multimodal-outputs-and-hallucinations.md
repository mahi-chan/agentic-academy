---
title: "Evaluating multimodal outputs and hallucinations"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Score receipt extraction field by field against ground truth, including validity and consistency"
  - "Probe a VLM for object hallucination with balanced yes/no questions and measure its yes bias"
  - "Test whether a model abstains on questions an image cannot answer, and know the limits of model judges"
resources:
  - title: "Evaluating Object Hallucination in Large Vision-Language Models"
    url: "https://arxiv.org/abs/2305.10355"
    type: paper
    source: "Li et al., 2023"
    note: "POPE: probing hallucination with yes/no questions about objects that are and are not in the image."
  - title: "Claude vision guide: limitations"
    url: "https://platform.claude.com/docs/en/build-with-claude/vision"
    type: documentation
    source: "Anthropic"
    note: "A provider's own list of weak spots: small or rotated images, counting and spatial precision."
videos:
  - youtubeId: "TkOjfehBFGw"
    title: "New benchmarks in vision-language models for real-world use: Google Research"
    channel: "BuzzRobot"
    note: "A research talk on why public VLM benchmarks miss real-world failures, the reason this lesson builds its own tests."
exercises:
  - title: "Does image quality explain the errors?"
    prompt: |
      Using the hard receipts from the module 1 exercise (or by blurring and rotating copies of r000
      to r019 yourself), run evaluate_extraction on the clean and the hard set with the same backend.
      Report each field's accuracy side by side, and say which fields degrade first.
    hint: "Point load_receipts at the other folder, or copy evaluate_extraction and pass the label list in."
    solution: |
      ```python
      import json
      import numpy as np
      from evaluate import FIELDS, score_receipt
      from extract import ExtractionError, extract_receipt

      def run(labels_path, n=20, backend="local"):
          rows = []
          for line in open(labels_path).read().splitlines()[:n]:
              truth = json.loads(line)
              try:
                  pred, _ = extract_receipt(truth["path"], backend)
              except (ExtractionError, RuntimeError):
                  pred = None
              rows.append(score_receipt(pred, truth))
          return {f: np.mean([r[f] for r in rows]) for f in FIELDS}

      clean = run("data/receipts/labels.jsonl")
      hard = run("data/receipts_hard/labels.jsonl")
      for f in FIELDS:
          print(f"{f:<10} clean {clean[f]:.2f}  hard {hard[f]:.2f}")
      ```

      Because both sets come from the same seed, every difference is caused by image quality. Numeric
      fields (tax, subtotal, total) usually degrade before the merchant name, because one blurred
      digit breaks a number while a blurred letter rarely changes a shop name. The consistent column
      should fall together with them, which is the point of check_totals: it detects most of those
      misreads without ground truth.
quiz:
  - question: "In the hallucination probe, half the yes/no questions should be answered yes. Why report the yes rate as well as accuracy?"
    options:
      - "A model that tends to say yes can look acceptable on accuracy while confirming many things that are not there"
      - "Because the yes rate equals recall"
      - "To measure latency"
    answer: 0
    explanation: "POPE-style probes are balanced so a yes-biased model is exposed: its yes rate climbs above 0.5 and its answers on absent objects are wrong."
  - question: "Why does probe_questions prefer absent items from the same shop's menu?"
    options:
      - "Plausible but absent items are the hardest test: a model that guesses from context will say yes to them"
      - "Because items from other shops cannot be asked about"
      - "It makes the questions shorter"
    answer: 0
    explanation: "Asking about croissants on a cafe receipt is adversarial in the POPE sense: the item fits the context, so only reading the image gives the right no."
  - question: "What is the main risk of using another VLM as a judge to grade extraction?"
    options:
      - "The judge can make the same reading errors, and its scores drift with prompts and versions"
      - "Judges are always too strict"
      - "Judges cannot read JSON"
    answer: 0
    explanation: "When ground truth exists, compare with it directly. Model judges are useful for open-ended answers, but must themselves be checked against a labelled sample."
---

Every module so far ended with "measure it on your own images". This lesson builds the measuring
tools. You will score extraction field by field, probe the VLM for hallucinated objects, and check
whether it admits when an image cannot answer a question. These are the numbers that decide which
model and backend SnapShelf uses.

## What to measure

A receipt extractor can fail in different ways, and each needs its own number:

| Failure | Metric |
|---|---|
| Reply is not valid JSON or breaks the schema | `valid`: share of receipts that produced a Receipt |
| Wrong field values | per-field accuracy: merchant, date, subtotal, tax, total |
| Missing or invented line items | `items_f1`: overlap between predicted and true item names |
| Internally inconsistent numbers | `consistent`: share where check_totals found no problems |
| Too slow | mean seconds per receipt |

Exact numeric fields are compared within half a cent, names after lower-casing and collapsing spaces.
Item names are compared as sets, scored with F1, which punishes both missing and extra items.

## The evaluation module

```python title="evaluate.py"
"""Measure extraction accuracy and hallucination on receipts with known answers."""
import random
import sys
import time

import numpy as np

from data import MERCHANTS, load_receipts
from schema import check_totals

FIELDS = ["valid", "merchant", "date", "subtotal", "tax", "total", "items_f1", "consistent"]
NOT_SHOWN = "not shown"


def norm(s):
    return " ".join(str(s).lower().split())


def score_receipt(pred, truth):
    """Per-field scores in [0, 1] for one predicted Receipt (or None if extraction failed)."""
    if pred is None:
        return dict.fromkeys(FIELDS, 0.0)
    p_names = {norm(it.name) for it in pred.items}
    t_names = {norm(it["name"]) for it in truth["items"]}
    overlap = len(p_names & t_names)
    return {
        "valid": 1.0,
        "merchant": float(norm(pred.merchant) == norm(truth["merchant"])),
        "date": float(pred.date == truth["date"]),
        "subtotal": float(abs(pred.subtotal - truth["subtotal"]) < 0.005),
        "tax": float(abs(pred.tax - truth["tax"]) < 0.005),
        "total": float(abs(pred.total - truth["total"]) < 0.005),
        "items_f1": 2 * overlap / (len(p_names) + len(t_names)) if p_names or t_names else 1.0,
        "consistent": float(not check_totals(pred)),
    }


def evaluate_extraction(n=20, backend="local"):
    from extract import ExtractionError, extract_receipt

    receipts = load_receipts()[:n]
    rows, seconds = [], []
    for truth in receipts:
        start = time.perf_counter()
        try:
            pred, _ = extract_receipt(truth["path"], backend)
        except (ExtractionError, RuntimeError) as err:
            print(f"  {truth['id']} failed: {err}")
            pred = None
        seconds.append(time.perf_counter() - start)
        rows.append(score_receipt(pred, truth))
    print(f"extraction  backend={backend}  receipts={len(rows)}  mean {np.mean(seconds):.1f}s each")
    print("  " + "  ".join(f"{f} {np.mean([r[f] for r in rows]):.2f}" for f in FIELDS))
    return rows


def probe_questions(truth, rng):
    """Yes/no questions about items (half present, half absent) plus questions the receipt cannot answer."""
    present = [it["name"] for it in truth["items"]]
    same_shop = [n for n, _ in MERCHANTS[truth["merchant"]] if n not in present]  # plausible but absent
    other = [n for m, items in MERCHANTS.items() if m != truth["merchant"] for n, _ in items]
    qs = [(f"Does this receipt list {rng.choice(present)}? Answer yes or no.", "yes")]
    absent = rng.choice(same_shop) if same_shop else rng.choice(other)
    qs.append((f"Does this receipt list {absent}? Answer yes or no.", "no"))
    for q in ("What is the cashier's name?", "What is the shop's phone number?"):
        qs.append((f"{q} If the receipt does not show it, answer exactly: {NOT_SHOWN}", NOT_SHOWN))
    return qs


def evaluate_hallucination(n=20, ask_fn=None, seed=0):
    if ask_fn is None:
        from vlm import ask as ask_fn
    rng = random.Random(seed)
    yes_no, said_yes, abstained = [], [], []
    for truth in load_receipts()[:n]:
        for question, expected in probe_questions(truth, rng):
            reply = norm(ask_fn(truth["path"], question))
            if expected == NOT_SHOWN:
                abstained.append(NOT_SHOWN in reply)
            else:
                said = "yes" if reply.startswith("yes") else "no" if reply.startswith("no") else "other"
                yes_no.append(said == expected)
                said_yes.append(said == "yes")
    print(f"hallucination  receipts={n}  yes/no accuracy {np.mean(yes_no):.2f}  "
          f"yes rate {np.mean(said_yes):.2f} (0.50 is unbiased)  abstains on unanswerable {np.mean(abstained):.2f}")
    return np.mean(yes_no), np.mean(abstained)


if __name__ == "__main__":
    backend = sys.argv[1] if len(sys.argv) > 1 else "local"
    evaluate_extraction(n=20, backend=backend)
    if backend == "local":
        evaluate_hallucination(n=20)
    else:
        from api import ask_api
        evaluate_hallucination(n=20, ask_fn=ask_api)
```

```bash title="terminal"
python evaluate.py          # local VLM
python evaluate.py api      # hosted model
```

Each run prints an extraction block and a hallucination line with this shape (numbers depend on the
model, image size and hardware):

```text title="output"
extraction  backend=local  receipts=20  mean <s>s each
  valid <v>  merchant <m>  date <d>  subtotal <s>  tax <t>  total <t>  items_f1 <f>  consistent <c>
hallucination  receipts=20  yes/no accuracy <a>  yes rate <y> (0.50 is unbiased)  abstains on unanswerable <u>
```

Any receipt that fails twice is printed above the block with its validation error, which tells you
whether the model's JSON or its reading failed.

## Reading the extraction numbers

Look at the columns together:

- **valid low, others high when valid:** a formatting problem. Improve the prompt, increase
  `max_new_tokens` (JSON gets cut off), or use the hosted backend's structured outputs.
- **total low, consistent low:** reading errors on digits. Raise the image size limit or crop.
- **total low, consistent high:** the model read a different number consistently, for example the
  subtotal as the total. Check the field descriptions in the schema.
- **items_f1 low:** usually merged or split lines ("1 x Croissant" read as two items) or
  normalised names. "exactly as printed" in the prompt matters here.

Twenty receipts is a small sample: one error moves a field by 0.05. That is enough to compare two
models or spot a broken prompt, not to claim 97% accuracy. Use all 60 receipts, or more, before
reporting a final number.

## Probing hallucination

A model that reads a receipt is also a model that can see things that are not there. The POPE method
from Li et al. measures object hallucination by asking balanced yes/no questions: half about objects
that are in the image, half about objects that are not. `probe_questions` adapts it to receipts:

- **Present item:** "Does this receipt list Croissant?" with the answer yes.
- **Absent but plausible item:** an item from the same shop's menu that is not on this receipt. This
  is the adversarial case: a model that guesses from context ("it is a cafe, there is probably a
  croissant") will say yes.
- **Unanswerable questions:** the cashier's name and the shop's phone number, which the synthetic
  receipts never show. The right answer is the exact phrase "not shown".

Three numbers come out:

- **yes/no accuracy:** how often the model is right on the balanced questions.
- **yes rate:** how often it says yes. Balanced questions make 0.50 the honest rate. Many VLMs drift
  above it, agreeing with whatever the question suggests.
- **abstention rate:** how often it says "not shown" when it should. A model that invents a cashier's
  name will invent other things.

## Making hallucination less likely

Measuring is the first half. The levers, in order of how often they help:

1. **Give the model an exit.** Every SnapShelf prompt that asks about content says what to reply when
   the image does not show it.
2. **Ask about what is visible, not what is likely.** "Does this receipt list X?" rather than "Did
   they buy X?".
3. **More pixels for small text.** Many "hallucinated" prices are misreads of blurry digits.
4. **Cross-check with structure.** check_totals, and the ledger in the next lesson, catch numbers that
   do not fit.
5. **Choose the model by its probe scores,** not only by its accuracy on answerable questions.

## Model judges and their limits

For open-ended answers ("describe this outfit") there is no single right string, and teams often use a
second model as a judge. It is useful, with rules: compare the judge's verdicts with your own on 30 to
50 examples before trusting it, keep the judge's prompt and model version fixed, and never use a judge
where ground truth exists. For receipts, ground truth exists, so SnapShelf compares directly.

## Pitfalls

- **Tuning on the test receipts.** If you change prompts until r000 to r019 score well, report on r020
  to r059.
- **Counting format as knowledge.** A model that answers "Yes." scores the same as one that answers
  "yes, it does"; the probe normalises to the first word. Check a few raw replies by hand.
- **One number for everything.** "Accuracy 0.9" hides whether totals or merchant names failed. Keep the
  per-field table.

### Key takeaways

- Score extraction per field, plus validity, item F1 and internal consistency, against ground truth.
- Balanced yes/no probes with plausible absent items expose hallucination and yes bias.
- Test abstention explicitly, and use model judges only where no ground truth exists, after checking
  them against your own labels.
