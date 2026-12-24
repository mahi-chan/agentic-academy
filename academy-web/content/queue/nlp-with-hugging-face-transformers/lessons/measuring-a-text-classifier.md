---
title: "Measuring a text classifier"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Compute precision, recall and F1 per queue, and choose between macro, weighted and micro averages"
  - "Read a confusion matrix to find which queues the model mixes up"
  - "Pick a confidence threshold for automatic routing from the trade-off between coverage and accuracy"
resources:
  - title: "Metrics and scoring: quantifying the quality of predictions"
    url: "https://scikit-learn.org/stable/modules/model_evaluation.html"
    type: documentation
    source: "scikit-learn"
    note: "The definitions of macro, weighted and micro averaging used here."
videos:
  - youtubeId: "Kdsp6soqA7o"
    title: "Machine Learning Fundamentals: The Confusion Matrix"
    channel: "StatQuest with Josh Starmer"
    note: "A clear picture of what each cell of a confusion matrix means."
exercises:
  - title: "Cost-weighted routing"
    prompt: |
      Suppose a ticket routed to the wrong queue costs Lumio 10 minutes of agent time, and a ticket
      sent to human review costs 2 minutes. Using the test probabilities from eval_classifier.py, find
      the confidence threshold between 0.3 and 0.99 that minimises total minutes for the test split.
    hint: "For each threshold: wrong = auto-routed tickets that are wrong; review = tickets below the threshold. Cost = 10 * wrong + 2 * review."
    solution: |
      ```python
      import numpy as np
      from transformers import AutoModelForSequenceClassification, AutoTokenizer

      from data import load_tickets
      from eval_classifier import MODEL_DIR, predict_proba

      test = load_tickets()["test"]
      probs = predict_proba(test["text"], AutoModelForSequenceClassification.from_pretrained(MODEL_DIR),
                            AutoTokenizer.from_pretrained(MODEL_DIR))
      gold, conf, pred = np.array(test["label"]), probs.max(1), probs.argmax(1)
      best = min((10 * ((conf >= t) & (pred != gold)).sum() + 2 * (conf < t).sum(), t)
                 for t in np.arange(0.30, 1.00, 0.01))
      print(f"best threshold {best[1]:.2f} costs {best[0]} minutes")
      ```
      The best threshold depends on the two costs, not on a rule of thumb. If review were cheaper,
      the threshold would rise.
quiz:
  - question: "Feature requests are 7% of tickets. The model never predicts feature_request. What happens to accuracy and macro F1?"
    options:
      - "Both drop by about 7%"
      - "Accuracy drops only a few points, but macro F1 drops sharply because one of six classes has F1 0"
      - "Neither changes"
    answer: 1
    explanation: "Accuracy weights classes by frequency, so a small class can fail almost invisibly. Macro F1 averages per-class F1 equally, so a dead class costs a sixth of the score."
  - question: "In a confusion matrix with true queues as rows, what does a large number in row billing, column refund_return mean?"
    options:
      - "Many refund tickets were predicted as billing"
      - "Many billing tickets were predicted as refund_return"
      - "Billing and refund tickets are equally common"
    answer: 1
    explanation: "Rows are the truth and columns the prediction. Off-diagonal cells show which mistakes happen and in which direction."
  - question: "Why look at the test split only after you have finished choosing models and settings?"
    options:
      - "The test split is too small to be useful earlier"
      - "Every decision made by looking at it fits the model to it, so its score stops being an honest estimate for new tickets"
      - "Trainer cannot evaluate on the test split"
    answer: 1
    explanation: "Use the validation split for every choice. The test split is scored once, at the end, so it still behaves like tickets the model has never influenced."
---

Validation accuracy told you the model works. It did not tell you where it fails, which mistakes
are expensive, or how much of the work you can hand to it safely. This lesson builds the evaluation
script you will use for the rest of the course and teaches you to read what it prints.

## Precision, recall and F1, per queue

For one queue, say `refund_return`, every test ticket falls into one of four boxes: correctly sent
to refunds (true positive), wrongly sent to refunds (false positive), a refund ticket sent elsewhere
(false negative), or neither (true negative). From those:

- **Precision** is the share of tickets sent to refunds that belong there. Low precision means the
  refunds team wastes time on tickets for other teams.
- **Recall** is the share of refund tickets that reached the refunds team. Low recall means
  customers wait in the wrong queue.
- **F1** is the harmonic mean of the two. It is high only when both are high.

Accuracy is the share of all tickets in the right queue. With six imbalanced queues it hides
problems: technical issues are 31% of tickets and feature requests 7%, so a model can fail on feature
requests and lose only a few points of accuracy.

## Averaging over queues

Per-queue scores are combined in three ways, and scikit-learn's `classification_report` prints all
of them:

| Average | How | Use it when |
|---|---|---|
| Macro | mean of the six F1 scores, each counted once | every queue matters, however small |
| Weighted | mean weighted by how many tickets each queue has | you care about the typical ticket |
| Micro | pool all decisions, then compute once (equals accuracy for single-label tasks) | rarely, for single-label tasks |

For triage, **macro F1** is the main number: the feature-request team is small, but a model that
never sends them anything is broken. Report accuracy next to it, because people outside your team
understand it.

## The confusion matrix

A confusion matrix has one row per true queue and one column per predicted queue. The diagonal is
right; every other cell is a specific mistake in a specific direction. It answers questions a single
number cannot: is the model confusing billing with refunds both ways, or only sending refunds to
billing? Is one queue a dumping ground for everything the model is unsure about?

## The evaluation script

```python title="eval_classifier.py"
"""Score the fine-tuned classifier on the test split, then look for errors and suspicious labels."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import LABELS, load_tickets

MODEL_DIR = "models/ticket-classifier"
REPORTS = Path("reports")


def predict_proba(texts, model, tokenizer, batch_size=64):
    """Class probabilities for a list of texts, shape (n_texts, n_labels)."""
    texts = list(texts)
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(texts[i:i + batch_size], padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            logits = model(**batch).logits
        out.append(torch.softmax(logits, dim=-1).numpy())
    return np.concatenate(out)


def confusion_table(y_true, y_pred):
    """Rows are the true queue, columns the predicted queue."""
    m = confusion_matrix(y_true, y_pred, labels=range(len(LABELS)))
    short = [name[:8] for name in LABELS]
    return pd.DataFrame(m, index=LABELS, columns=short)


def error_table(split, probs):
    """Every wrong prediction, most confident first: those are the ones to read."""
    preds = probs.argmax(1)
    df = pd.DataFrame({"id": split["id"], "text": split["text"],
                       "gold": [LABELS[i] for i in split["label"]], "pred": [LABELS[i] for i in preds],
                       "confidence": probs.max(1).round(3), "words": [len(t.split()) for t in split["text"]]})
    return df[df.gold != df.pred].sort_values("confidence", ascending=False)


def find_suspect_labels(split, probs, threshold=0.9):
    """Training rows where a confident model disagrees with the label: likely labelling mistakes."""
    errors = error_table(split, probs)
    return errors[errors.confidence >= threshold]


def auto_route_report(y_true, probs, threshold):
    """Share of tickets confident enough to route without a human, and accuracy on that share."""
    sure = probs.max(1) >= threshold
    acc = (probs.argmax(1)[sure] == np.asarray(y_true)[sure]).mean() if sure.any() else float("nan")
    return sure.mean(), acc


def main():
    REPORTS.mkdir(exist_ok=True)
    ds = load_tickets()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

    test = ds["test"]
    probs = predict_proba(test["text"], model, tokenizer)
    preds = probs.argmax(1)
    print(classification_report(test["label"], preds, target_names=LABELS, digits=3))
    print(confusion_table(test["label"], preds), "\n")

    for t in (0.5, 0.8, 0.9, 0.95):
        share, acc = auto_route_report(test["label"], probs, t)
        print(f"confidence >= {t:.2f}: auto-route {share:.1%} of tickets at accuracy {acc:.3f}")

    errors = error_table(test, probs)
    errors.to_csv(REPORTS / "test_errors.csv", index=False)
    print(f"\n{len(errors)} test errors written to {REPORTS / 'test_errors.csv'}")

    train = ds["train"]
    suspects = find_suspect_labels(train, predict_proba(train["text"], model, tokenizer))
    suspects.to_csv(REPORTS / "suspect_labels.csv", index=False)
    print(f"{len(suspects)} training tickets with a suspicious label written to {REPORTS / 'suspect_labels.csv'}")

    # The generator kept each ticket's true issue, so here (and only here) we can check the suspects
    issue_of = dict(zip(train["id"], train["issue"]))
    real = sum(issue_of[i].split("/")[0] != g for i, g in zip(suspects.id, suspects.gold))
    print(f"  of these, {real} really were filed under the wrong queue")
    clean = [LABELS.index(i.split("/")[0]) for i in test["issue"]]
    print(f"test macro F1 against the noisy labels {f1_score(test['label'], preds, average='macro'):.3f}, "
          f"against the true categories {f1_score(clean, preds, average='macro'):.3f}")


if __name__ == "__main__":
    main()
```

This lesson covers the first half of `main()`; the error and suspect-label parts are the subject of
the next lesson. Two functions do the work:

- `predict_proba` runs the model on batches of texts and turns logits into probabilities with
  softmax. It sets `model.eval()` (which turns off dropout) and wraps the forward pass in
  `torch.no_grad()` (no gradients, less memory). Forgetting either is the classic reason why
  "the same model gives different answers every time".
- `confusion_table` wraps scikit-learn's `confusion_matrix` in a pandas table with readable names.

Run `python eval_classifier.py`. The output has this shape (your numbers depend on your run):

```text title="output (shape)"
                 precision    recall  f1-score   support

        billing      0.9..     0.9..     0.9..        82
 account_access      ...
       shipping      ...
technical_issue      ...
  refund_return      ...        38
feature_request      ...        30

       accuracy                          0.9..       450
      macro avg      ...
   weighted avg      ...

                 billing  account_  shipping  technica  refund_r  feature_
billing               7x         0         .         0         .         0
...
confidence >= 0.50: auto-route 100.0% of tickets at accuracy 0.9..
confidence >= 0.80: auto-route 9x.x% of tickets at accuracy 0.9..
confidence >= 0.90: auto-route 9x.x% of tickets at accuracy 0.9..
confidence >= 0.95: auto-route 9x.x% of tickets at accuracy 0.9..
```

`support` is the number of test tickets per queue, and it matches the data: 82 billing, 38 refund
and 30 feature-request tickets in the test split. Look first at the smallest queues' recall and at
the largest off-diagonal cells. On this data the usual suspects are billing and refund_return, which
share words such as "charged" and "cancelled", and a scatter of single errors in other cells. Many of
those single errors are not the model's fault, as you will find in the next lesson.

## Confidence and automatic routing

A classifier does not have to decide every ticket. If the top probability is below a threshold, the
ticket goes to a person, and TicketSense routes only the confident ones. `auto_route_report` prints,
for a few thresholds, the share of tickets routed automatically (coverage) and the accuracy on that
share. Raising the threshold trades coverage for accuracy.

Two warnings about these probabilities. First, softmax scores from a fine-tuned network are often
**overconfident**: 0.95 does not reliably mean "right 95% of the time". Check it on validation data,
as the table does, instead of trusting the number. Second, choose the threshold on the **validation**
split and confirm it once on test. Picking the threshold that looks best on test is the same mistake
as tuning epochs on it.

## Test once

You now have three splits doing three jobs. Train teaches the model. Validation picks epochs, models,
learning rates and thresholds, as many times as you like. Test is scored once, when every choice is
made, and is the number you report. If you go back and change something after seeing the test score,
the next test score is a little optimistic; do it often enough and it means nothing.

## A worked example

Numbers in a report are easier to trust once you have computed one by hand. Suppose the test split
has 38 refund tickets, and the model sends 37 tickets to the refund queue, of which 35 really are
refunds. Then:

- precision = 35 / 37 = 0.946 (two tickets reached refunds by mistake),
- recall = 35 / 38 = 0.921 (three refund tickets went elsewhere),
- F1 = 2 x 0.946 x 0.921 / (0.946 + 0.921) = 0.933.

Now look at the confusion matrix row for `refund_return`: its diagonal cell is 35 and the three
off-diagonal cells in that row are the missed tickets. The column for `refund_return` has the 35 plus
the two tickets that should have gone elsewhere. Every number in `classification_report` can be read
off the matrix in this way, and doing it once makes both much easier to read.

## Is the model's confidence honest?

A quick check of calibration needs no extra library: group validation tickets by confidence (for
example 0.5 to 0.8, 0.8 to 0.9, 0.9 to 0.99, above 0.99) and compute the accuracy in each group. If
tickets with confidence above 0.99 are right 99% of the time and the 0.8 to 0.9 group about 85%, the
scores are well calibrated and the routing threshold means what it says. If every group is right far
less often than its confidence suggests, the model is overconfident. Temperature scaling, dividing
the logits by a constant fitted on validation data, is the standard fix and does not change which
queue wins.

### Key takeaways

- Report macro F1 with accuracy; read per-queue precision and recall to see who is hurt.
- The confusion matrix shows which queues are confused and in which direction.
- Confidence thresholds turn a classifier into a routing policy with a coverage-accuracy trade-off.
- Tune on validation, score test once.
