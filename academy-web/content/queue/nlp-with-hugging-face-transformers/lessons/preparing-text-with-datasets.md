---
title: "Preparing text with Datasets"
type: handsOn
estimatedMinutes: 45
objectives:
  - "Tokenize a whole DatasetDict with batched map and remove the columns the model must not see"
  - "Choose max_length from the measured token lengths instead of guessing"
  - "Use dynamic padding with DataCollatorWithPadding and explain why it is faster than padding everything to one length"
resources:
  - title: "LLM Course: Processing the data"
    url: "https://huggingface.co/learn/llm-course/en/chapter3/2?fw=pt"
    type: course
    source: "Hugging Face"
    note: "Loading, mapping and dynamic padding, step by step."
  - title: "Text classification task guide"
    url: "https://huggingface.co/docs/transformers/tasks/sequence_classification"
    type: documentation
    source: "Hugging Face Transformers"
    note: "The official preprocessing recipe this lesson follows."
videos:
  - youtubeId: "_BZearw7f0w"
    title: "Hugging Face Datasets overview (Pytorch)"
    channel: "Hugging Face"
    note: "Loading, indexing and mapping datasets."
  - youtubeId: "7q5NyFT8REg"
    title: "What is dynamic padding?"
    channel: "Hugging Face"
    note: "Why padding per batch saves time."
exercises:
  - title: "Measure the cost of fixed padding"
    prompt: |
      Tokenize the training split twice: once as in tokenize_tickets, and once with
      padding="max_length", max_length=128. Count how many of all the token positions are padding in
      each case when you batch 32 tickets at a time. What share of the work would the model spend on
      padding with fixed-length padding?
    hint: "Padding positions are the zeros in attention_mask. For dynamic padding, pad each group of 32 rows to the longest row in that group."
    solution: |
      ```python
      import numpy as np
      from transformers import AutoTokenizer

      from data import load_tickets
      from train_classifier import MODEL_NAME

      tok = AutoTokenizer.from_pretrained(MODEL_NAME)
      texts = list(load_tickets()["train"]["text"])
      lengths = [len(ids) for ids in tok(texts)["input_ids"]]
      fixed = 128 * len(lengths)
      dynamic = sum(max(lengths[i:i + 32]) * len(lengths[i:i + 32]) for i in range(0, len(lengths), 32))
      real = sum(lengths)
      print(f"padding share fixed {1 - real / fixed:.0%}, dynamic {1 - real / dynamic:.0%}")
      ```
      With tickets of about twenty tokens, fixed padding to 128 wastes most of every batch, while
      dynamic padding wastes only a small share.
quiz:
  - question: "Why call map with batched=True when tokenizing?"
    options:
      - "It shuffles the data"
      - "The function receives many rows at once, so the fast Rust tokenizer can process them together, which is much quicker"
      - "It is required for the Trainer to accept the dataset"
    answer: 1
    explanation: "Fast tokenizers are written in Rust and parallelise over a list of texts. Passing one row at a time throws most of that speed away."
  - question: "What does DataCollatorWithPadding do?"
    options:
      - "Pads every example to the model's maximum length when the dataset is created"
      - "Pads each batch to its own longest row when the batch is built, and returns tensors"
      - "Removes tickets that are too long"
    answer: 1
    explanation: "Padding at batch time keeps batches as short as their longest member. It also renames the label column to labels, the name the model's forward pass expects."
---

The Trainer in the next lesson needs each split as rows of `input_ids`, `attention_mask` and a
`label`, and nothing else. This lesson builds that, measures how long tickets really are, and shows
why padding belongs in the data collator and not in the dataset.

## Datasets in five operations

A `Dataset` is a table backed by Apache Arrow on disk, so it can be larger than memory and it maps
quickly. You will use five operations again and again:

```python title="datasets_tour.py"
from data import id2label, load_tickets

ds = load_tickets()
train = ds["train"]
print(train.features["label"].names)               # the ClassLabel keeps the names
print(train[0]["text"], "->", id2label[train[0]["label"]])
short = train.filter(lambda row: len(row["text"].split()) < 8)         # keep rows that pass a test
print(len(short), "short tickets")
sample = train.shuffle(seed=0).select(range(5))                      # a reproducible sample
df = sample.to_pandas()[["text", "label"]]                           # hand a small slice to pandas
print(df)
upper = sample.map(lambda row: {"shout": row["text"].upper()})       # add a column
print(upper.column_names)
```

`map` is the workhorse. It calls your function on each row (or on a batch of rows with
`batched=True`) and merges the dicts it returns into the table as new columns. Results are cached on
disk next to the source files, which makes re-runs instant. That cache has a cost: while you are
still editing a function, a stale cache can hide your changes. The course scripts pass
`load_from_cache_file=False` so an edit always takes effect; for large datasets you would remove it
once the function is stable.

## Tokenizing the splits

Here is the function the training script uses. It lives in `train_classifier.py` because only the
classifier needs it:

```python title="train_classifier.py (part)"
def tokenize_tickets(ds, tokenizer, max_length=128):
    """Turn text into input_ids and attention_mask; padding waits for the collator."""
    def tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)
    return ds.map(tok, batched=True, remove_columns=["text", "tokens", "ner_tags", "issue", "id"],
                  load_from_cache_file=False)   # always re-tokenize: a stale cache hides your edits
```

Three decisions are packed in here.

- **`batched=True`.** The function receives up to 1,000 rows at once as lists, and the fast
  tokenizer processes them in parallel. Row-by-row mapping is many times slower.
- **`truncation=True` and no padding.** Every ticket is cut at `max_length` tokens, but nothing is
  padded yet; rows keep their own lengths.
- **`remove_columns`.** The Trainer passes every remaining column to the model's `forward()`. A
  leftover `text` column breaks batching, and a leftover `tokens` column could leak the NER tags.
  Keep only what the model should see: the tokenizer outputs and `label`.

## How long are tickets, in tokens?

Never pick `max_length` by habit. Measure it:

```python title="token_lengths.py"
"""How long are tickets in tokens? Check before you choose max_length, then look at one padded batch."""
import numpy as np
from transformers import AutoTokenizer, DataCollatorWithPadding

from data import load_tickets
from train_classifier import MODEL_NAME, tokenize_tickets

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
ds = load_tickets()

lengths = ds["train"].map(lambda b: {"n_tokens": [len(ids) for ids in tokenizer(b["text"])["input_ids"]]},
                          batched=True)["n_tokens"]
print("tokens per ticket: median", int(np.median(lengths)), " 95th percentile", int(np.percentile(lengths, 95)),
      " max", max(lengths))
print("words per ticket:  median", int(np.median([len(t.split()) for t in ds["train"]["text"]])))

encoded = tokenize_tickets(ds, tokenizer)
print(encoded["train"])
collator = DataCollatorWithPadding(tokenizer)
batch = collator([encoded["train"][i] for i in range(4)])
print({k: tuple(v.shape) for k, v in batch.items()})
print("row lengths before padding:", [len(encoded["train"][i]["input_ids"]) for i in range(4)])
```

With DistilBERT's tokenizer, TicketSense tickets come to about twenty tokens at the median and stay
far below 128 at the maximum, so `max_length=128` truncates nothing. On real support data you will
see a long tail of pasted logs and email threads with thousands of tokens. Then you choose: truncate
(and maybe keep the start, where customers usually state the problem), split long tickets into
chunks and combine the predictions, or move to a long-context encoder such as ModernBERT, which reads
up to 8,192 tokens.

The last lines of the script show the collator at work. Four rows of different lengths become one
batch whose width is the longest of the four, and the `label` column comes out as `labels`, the name
the model's `forward()` expects.

## Dynamic padding

There are two ways to make batches rectangular:

| Strategy | Where | Batch width | Cost |
|---|---|---|---|
| Fixed padding (`padding="max_length"`) | in `map`, once | always `max_length` | every batch pays for the longest possible ticket |
| Dynamic padding (`DataCollatorWithPadding`) | in the data loader, per batch | the longest row in that batch | only pays for what is there |

Attention costs grow with the square of the sequence length, so a batch padded to 128 when its
longest ticket has 30 tokens does several times more work than it needs to, for nothing. Dynamic
padding is the default in every current Hugging Face example. Fixed padding still has one use: some
accelerators and compiled models want every batch the same shape.

## Labels and label maps

The classifier must know how many outputs it has and what each one means. `data.py` defines
`label2id` and `id2label` once, and the training script passes them to `from_pretrained`. They are
saved in the model's `config.json`, which is why a pipeline loaded from your folder later prints
`shipping` and not `LABEL_2`. If you ever see `LABEL_0` in production output, a model was trained
without these maps.

Check that the ids line up: `ClassLabel(names=LABELS)` in `data.py` gives `billing` id 0, and so does
`label2id`. Both come from the same `LABELS` list, so they cannot drift apart. Defining label order
in two places is a classic source of models that look 20% accurate for no visible reason.

## Pitfalls

- **Tokenizing with one model's tokenizer and training another model.** Always tokenize inside the
  training script, from the same `MODEL_NAME`.
- **Leaving text columns in.** The Trainer drops columns the model's `forward()` does not accept
  (`remove_unused_columns=True` by default), but explicit removal makes the data you train on obvious.
- **Shuffling before splitting.** The splits here were made once by the generator. Never re-split
  inside a training script, or your test set changes from run to run.

## Look at what the model will see

Before training, print one encoded example and turn its ids back into tokens. It takes a minute and
catches most preprocessing bugs:

```python title="inspect_encoded.py"
from transformers import AutoTokenizer

from data import id2label, load_tickets
from train_classifier import MODEL_NAME, tokenize_tickets

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
encoded = tokenize_tickets(load_tickets(), tokenizer)
row = encoded["train"][0]
print(row.keys())
print(tokenizer.convert_ids_to_tokens(row["input_ids"]))
print("label:", row["label"], id2label[row["label"]])
```

You should see only the tokenizer outputs and `label`, a token list that starts with `[CLS]` and ends
with `[SEP]`, lowercased words, and a label name that fits the ticket. If the label looks wrong for
the text, stop and fix the data: no model can learn from misaligned labels.

## Imbalanced queues

TicketSense has almost five times as many technical tickets as feature requests. Imbalance this mild
needs no special handling for a fine-tuned encoder; the model still sees about 135 feature requests
in training. Watch for it in evaluation instead (macro F1, per-queue recall). When a class is truly
rare, say under 1% of data, the usual tools are to collect more examples of it (often by searching
unlabelled tickets with keywords or embeddings), to oversample it in training, or to weight the loss
by class. The Trainer accepts a custom loss through `compute_loss_func` if you need weights. Try the
simple fix, more data, first.

### Key takeaways

- Tokenize with `map(batched=True)`, truncate there, and leave padding to the collator.
- Measure token lengths and pick `max_length` from the distribution.
- Keep only `input_ids`, `attention_mask` and `label` in the training data.
- One `LABELS` list feeds the dataset, the model config and every report.
