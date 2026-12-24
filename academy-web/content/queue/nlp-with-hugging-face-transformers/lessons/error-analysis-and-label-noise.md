---
title: "Error analysis and label noise"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Sort, read and categorise a model's errors to decide what to fix next"
  - "Find likely labelling mistakes in the training data with the model's own confident disagreements"
  - "Explain how noisy test labels cap the score you can measure, and slice results to find weak spots"
resources:
  - title: "Metrics and scoring: quantifying the quality of predictions"
    url: "https://scikit-learn.org/stable/modules/model_evaluation.html"
    type: documentation
    source: "scikit-learn"
    note: "Reference for the per-class metrics you compute on each slice."
videos:
  - youtubeId: "4jRBRDbJemM"
    title: "ROC and AUC, Clearly Explained!"
    channel: "StatQuest with Josh Starmer"
    note: "How moving a threshold trades one kind of error for another, which is what routing thresholds do."
exercises:
  - title: "Retrain without the suspects"
    prompt: |
      Remove the training tickets listed in reports/suspect_labels.csv, retrain the classifier into
      models/ticket-classifier-clean, and compare test macro F1 against both the noisy and the true
      categories. Did cleaning the training data change the model, the measurement, or both?
    hint: "Filter the train split with ds['train'].filter(lambda r: r['id'] not in drop) inside a copy of build_trainer, or add an optional drop_ids argument to it."
    solution: |
      ```python
      import pandas as pd

      import train_classifier as tc

      drop = set(pd.read_csv("reports/suspect_labels.csv")["id"])
      trainer, encoded = tc.build_trainer(output_dir="models/ticket-classifier-clean")
      raw_train = tc.load_tickets()["train"]
      keep = [i for i, tid in enumerate(raw_train["id"]) if tid not in drop]
      trainer.train_dataset = encoded["train"].select(keep)
      trainer.train()
      trainer.save_model("models/ticket-classifier-clean")
      print(len(drop), "tickets dropped")
      ```
      Then point MODEL_DIR in eval_classifier.py at the new folder and run it. With only a couple of
      percent noise, the model barely changes: pretrained encoders are fairly robust to a little
      label noise. The measurement against noisy test labels does not change at all, because those
      labels are still wrong. Cleaning matters most for the test set, where it changes what you
      believe about the model.
  - title: "Slice by ticket length"
    prompt: |
      Using reports/test_errors.csv and the test split, compute the error rate for tickets of up to
      8 words, 9 to 14 words and 15 or more words. Is any slice clearly worse?
    hint: "error_table already stores a words column for the errors; count all test tickets per slice too."
quiz:
  - question: "Why read the most confident errors first?"
    options:
      - "They are the easiest to fix in code"
      - "A confident disagreement is often a wrong label or a systematic blind spot, and both teach you more than borderline cases"
      - "Low-confidence errors do not count in F1"
    answer: 1
    explanation: "Borderline tickets are often genuinely ambiguous. When the model is very sure and still 'wrong', either the label is wrong or the model learned something systematic you need to know about."
  - question: "Some test labels are wrong. What does that do to the measured macro F1?"
    options:
      - "Nothing, because errors cancel out"
      - "It puts a ceiling on it: a model that is right about a mislabeled ticket is counted as wrong"
      - "It makes the measured score higher than the true one"
    answer: 1
    explanation: "Every wrong test label costs a correct model a point. That is why measured scores of a few percent noise plateau below 1.0 and why cleaning the test set is often the best evaluation work you can do."
  - question: "The suspect finder runs the model on the same tickets it was trained on. What is the weakness of that?"
    options:
      - "None: training predictions are as reliable as test predictions"
      - "A model can memorise wrong labels it saw in training, so it misses some noise; cross-validated predictions catch more"
      - "It only works for binary classification"
    answer: 1
    explanation: "Fine-tuned networks can fit noisy labels given enough epochs. Out-of-fold predictions, where each ticket is scored by a model that never trained on it, find more of them; that is what tools like cleanlab automate."
---

A macro F1 of 0.96 tells you that about one ticket in twenty-five is misrouted. It does not tell you
whether to collect more data, change the model, rewrite the labelling guide or do nothing. Error
analysis does: you read the mistakes, group them, and fix the biggest group. It is the
highest-value hour you can spend on most NLP projects, and it is almost always skipped.

## The error table

`eval_classifier.py` from the last lesson writes every wrong test prediction to
`reports/test_errors.csv`, sorted with the most confident errors first:

```python title="eval_classifier.py (part)"
def error_table(split, probs):
    """Every wrong prediction, most confident first: those are the ones to read."""
    preds = probs.argmax(1)
    df = pd.DataFrame({"id": split["id"], "text": split["text"],
                       "gold": [LABELS[i] for i in split["label"]], "pred": [LABELS[i] for i in preds],
                       "confidence": probs.max(1).round(3), "words": [len(t.split()) for t in split["text"]]})
    return df[df.gold != df.pred].sort_values("confidence", ascending=False)
```

Open the CSV and read every row. With a few hundred test tickets that takes ten minutes. For each
error, write one word in a new column, choosing from a small set of causes:

| Cause | What it looks like | What fixes it |
|---|---|---|
| **Wrong label** | "Where is order LM-91050?" labelled `billing`, predicted `shipping` | fix the label; tighten the labelling guide |
| **Ambiguous** | a ticket that is honestly about two queues, such as being charged after cancelling | allow two labels, or route low-confidence tickets to a person |
| **Model mistake** | a clear ticket the model got wrong, often with unusual words or typos | more examples of that kind; a bigger model |
| **Out of scope** | a ticket no queue fits | an `other` queue or a human fallback |

Then count. If most errors are wrong labels, more training will not help, and the next step is
cleaning data. If most are ambiguous, the queue design is the problem. Only a pile of genuine model
mistakes calls for modelling work.

## Finding wrong labels in the training data

Label mistakes in the training data are harder to see, because nobody looks at training tickets. A
simple trick finds many of them: run the trained model over its own training set and list the tickets
where it **confidently disagrees** with the label.

```python title="eval_classifier.py (part)"
def find_suspect_labels(split, probs, threshold=0.9):
    """Training rows where a confident model disagrees with the label: likely labelling mistakes."""
    errors = error_table(split, probs)
    return errors[errors.confidence >= threshold]
```

This works because a fine-tuned model learns the patterns shared by thousands of correct tickets. A
lone ticket labelled `billing` that reads exactly like hundreds of `shipping` tickets cannot pull the
model with it in three epochs, so the model keeps predicting `shipping` with high confidence.

The TicketSense generator kept each ticket's true issue, so the script can check the suspects, which
you never can on real data. Expect a few dozen suspects, and expect nearly all of them to be real
labelling mistakes, which the script reports on the line after the count. On real data you would
hand the list to the team that labels tickets: they fix them in minutes, because the model has
already done the search.

The method has a blind spot. Train long enough and a network memorises wrong labels, after which
it agrees with them and they disappear from the list. The stronger version uses **out-of-fold**
predictions: split the training data into five parts, train five models each without one part, and
score every ticket with the model that never saw it. Libraries such as cleanlab implement this
"confident learning" approach with better statistics. The simple version above is enough to show
the idea, and it catches most mistakes after only three epochs.

## What noisy test labels do to your score

The last line of the script compares test macro F1 against the labels in the file and against the
true categories the generator knows. The second number is clearly higher. The gap is not the model
being lucky: it is the measurement being wrong. Every test ticket with a wrong label turns a correct
prediction into a counted error.

This changes how you read any benchmark. When two models differ by less than the label noise in the
test set, you cannot tell which is better. On real projects, re-checking the test labels (two people
label each ticket, a third settles disagreements) is often worth more than any model change, because
it is the only way to know what the model really does.

## Slicing

Overall metrics can hide a group the model handles badly. **Slicing** means computing the same
metric on subsets: short and long tickets, tickets with and without typos, tickets mentioning each
product, tickets that start with "Urgent". The `words` column in the error table makes the first
slice easy (see the exercise). On real data the slices that matter most are usually channels (email,
chat, app), languages and new products the model has never seen.

When a slice is clearly worse, check its size before you react: a slice of 15 tickets with two
errors has a huge margin of error. Collect more examples of it first.

## Thresholds trade one error for another

The routing threshold from the last lesson is a lever between two kinds of cost: wrongly
auto-routed tickets and tickets a person must read. The StatQuest video on ROC curves explains the
same trade-off for a single class: moving a threshold always buys fewer of one error with more of
the other. The right setting depends on the costs, which is a business question. Write it down with
the threshold, so the next person knows why it is 0.9 and not 0.8.

## Writing up what you found

Error analysis only pays off if someone acts on it, so end each round with a short note. A useful
template has four lines: how many errors you read and from which split, the count per cause, the two
or three examples that best show the biggest cause, and the action you propose with the expected
gain. For TicketSense after module 2 it might read: "Read all test errors. Most are wrong labels,
a few are billing and refund tickets that mention both a charge and a cancellation. Proposal: fix the
labels the suspect finder lists and add a line to the labelling guide saying that a charge after
cancelling is a refund ticket." That note is worth more to the team than another tenth of a point of
F1.

Repeat the round after each change. The causes shift: once the wrong labels are fixed, real model
mistakes become visible, and those are the ones more data or a bigger model can fix.

### Key takeaways

- Read every error, give each a cause, and count causes before deciding what to do.
- A model's confident disagreements on its own training data point to wrong labels.
- Wrong test labels cap the score you can measure; cleaning the test set is real progress.
- Slice metrics to find weak groups, and check slice sizes before trusting them.
