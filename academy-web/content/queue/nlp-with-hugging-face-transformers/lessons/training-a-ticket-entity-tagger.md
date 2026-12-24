---
title: "Training a ticket entity tagger"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Fine-tune a cased encoder for token classification with DataCollatorForTokenClassification and seqeval metrics"
  - "Extract entities from raw ticket text with the token-classification pipeline and character offsets"
  - "Decide which fields a model should extract and which a regular expression handles better"
resources:
  - title: "Token classification task guide"
    url: "https://huggingface.co/docs/transformers/tasks/token_classification"
    type: documentation
    source: "Hugging Face Transformers"
    note: "The official recipe: alignment, collator, seqeval and inference."
  - title: "LLM Course: Token classification"
    url: "https://huggingface.co/learn/llm-course/chapter7/2?fw=pt"
    type: course
    source: "Hugging Face"
    note: "The same task on CoNLL-2003, with a custom training loop as an alternative to Trainer."
videos:
  - youtubeId: "iY2AZYdZAr0"
    title: "Data processing for Token Classification"
    channel: "Hugging Face"
    note: "Aligning labels with tokens, step by step."
  - youtubeId: "0E7ltQB7fM8"
    title: "Inside the Token classification pipeline (PyTorch)"
    channel: "Hugging Face"
    note: "How the pipeline turns token predictions into grouped entities."
exercises:
  - title: "A hybrid extractor"
    prompt: |
      Order ids and error codes follow fixed patterns (LM- plus five digits, E- plus three digits).
      Write extract_hybrid(text, extractor) that finds those two with regular expressions, takes
      PRODUCT and PLAN from the model, and returns the same dict format as extract_entities. On the
      test split, compare entity counts per type from the model alone and from the hybrid.
    hint: "Use re.finditer with word boundaries, for example r'\\bLM-\\d{5}\\b', and keep start and end from the match."
    solution: |
      ```python
      import re

      from extract import extract_entities

      PATTERNS = {"ORDER_ID": re.compile(r"\bLM-\d{5}\b"), "ERROR_CODE": re.compile(r"\bE-\d{3}\b")}


      def extract_hybrid(text, extractor):
          found = [e for e in extract_entities(text, extractor) if e["type"] not in PATTERNS]
          for kind, pattern in PATTERNS.items():
              found += [{"type": kind, "text": m.group(), "start": m.start(), "end": m.end(), "score": 1.0}
                        for m in pattern.finditer(text)]
          return sorted(found, key=lambda e: e["start"])
      ```
      For strict formats a regex is exact, instant and explainable. The model earns its place on
      products and plans, which customers write in many ways and with typos.
quiz:
  - question: "What does DataCollatorForTokenClassification add over DataCollatorWithPadding?"
    options:
      - "It pads the labels too, with -100, so each label row matches its padded input row"
      - "It converts tags to BIO format"
      - "It removes the O tags"
    answer: 0
    explanation: "Labels are lists as long as the tokens. When inputs are padded to the batch width, labels must be padded to the same width, with -100 so the padding is ignored by the loss."
  - question: "Why use the start and end offsets instead of the pipeline's word field?"
    options:
      - "The word field is slower to compute"
      - "The word field is rebuilt from tokens and can differ from the original text; offsets cut the exact characters the customer typed"
      - "Offsets include the entity type"
    answer: 1
    explanation: "With uncased models the word field is lowercased, and spaces or ## markers can appear. text[start:end] is always exactly what was written."
---

You know how BIO tags and alignment work. Now you train TicketSense's second model: a tagger that
finds products, order ids, plans and error codes in any ticket, so the service can fill in the
support system's fields automatically.

## Why a cased model

The classifier used an uncased encoder, because "Pro plan" and "pro plan" belong to the same queue.
For entities, capitals carry information: "Glow Strip" is a product, "glow" on its own usually is
not, and "LM-48213" looks like an id partly because of its capitals. So the tagger uses
`distilbert/distilbert-base-cased`. The rest of the setup mirrors the classifier.

## The training script

```python title="train_ner.py"
"""Fine-tune an encoder to tag products, order ids, plans and error codes in tickets."""
import numpy as np
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from transformers import (AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification,
                          Trainer, TrainingArguments, set_seed)

from data import NER_LABELS, load_tickets, ner_id2label, ner_label2id

MODEL_NAME = "distilbert/distilbert-base-cased"   # cased: "Pro plan" and "LM-48213" keep their shape
OUTPUT_DIR = "models/ticket-ner"


def align_labels(batch, tokenizer, max_length=128):
    """Tokenize pre-split words and give every sub-token a tag: B- on a word's first piece, I- on the rest."""
    enc = tokenizer(batch["tokens"], is_split_into_words=True, truncation=True, max_length=max_length)
    all_labels = []
    for i, tags in enumerate(batch["ner_tags"]):
        previous, labels = None, []
        for word in enc.word_ids(batch_index=i):
            if word is None:
                labels.append(-100)                      # [CLS], [SEP] and padding are not scored
            elif word != previous:
                labels.append(tags[word])                # first piece keeps the word's own tag
            else:
                name = ner_id2label[tags[word]]          # later pieces continue the entity
                labels.append(ner_label2id[name.replace("B-", "I-")])
            previous = word
        all_labels.append(labels)
    enc["labels"] = all_labels
    return enc


def to_tag_lists(logits, labels):
    """Drop the -100 positions and turn ids back into tag strings, one list per ticket."""
    preds = np.argmax(logits, axis=-1)
    true_tags, pred_tags = [], []
    for p_row, l_row in zip(preds, labels):
        keep = l_row != -100
        true_tags.append([ner_id2label[int(x)] for x in l_row[keep]])
        pred_tags.append([ner_id2label[int(x)] for x in p_row[keep]])
    return true_tags, pred_tags


def compute_metrics(eval_pred):
    true_tags, pred_tags = to_tag_lists(*eval_pred)
    return {"precision": precision_score(true_tags, pred_tags), "recall": recall_score(true_tags, pred_tags),
            "f1": f1_score(true_tags, pred_tags)}


def build_trainer(model_name=MODEL_NAME, output_dir=OUTPUT_DIR, epochs=3, learning_rate=5e-5):
    set_seed(42)
    ds = load_tickets()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoded = ds.map(align_labels, batched=True, fn_kwargs={"tokenizer": tokenizer},
                     remove_columns=ds["train"].column_names,
                     load_from_cache_file=False)   # always re-align: a stale cache hides your edits
    model = AutoModelForTokenClassification.from_pretrained(
        model_name, num_labels=len(NER_LABELS), id2label=ner_id2label, label2id=ner_label2id)
    args = TrainingArguments(
        output_dir=output_dir, num_train_epochs=epochs, learning_rate=learning_rate,
        per_device_train_batch_size=32, per_device_eval_batch_size=64, weight_decay=0.01,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="f1", logging_steps=20, report_to="none",
    )
    trainer = Trainer(model=model, args=args, train_dataset=encoded["train"], eval_dataset=encoded["validation"],
                      processing_class=tokenizer, data_collator=DataCollatorForTokenClassification(tokenizer),
                      compute_metrics=compute_metrics)
    return trainer, encoded


def main():
    trainer, encoded = build_trainer()
    trainer.train()
    out = trainer.predict(encoded["test"])
    true_tags, pred_tags = to_tag_lists(out.predictions, out.label_ids)
    print(classification_report(true_tags, pred_tags, digits=3))
    trainer.save_model(OUTPUT_DIR)
    print(f"saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
```

What changed compared with `train_classifier.py`:

- **`align_labels`** tokenizes the pre-split `tokens` with `is_split_into_words=True` and builds
  one label per token from `word_ids()`, giving later pieces the I- tag (option 2 from the last
  lesson). `fn_kwargs` passes the tokenizer into the mapped function.
- **`remove_columns=ds["train"].column_names`** drops every original column, `label` included:
  this model must not see the queue.
- **`AutoModelForTokenClassification`** puts a linear layer on every token's vector, with nine
  outputs. The label maps go into the config, as before.
- **`DataCollatorForTokenClassification`** pads `input_ids` and `attention_mask` like the other
  collator, and also pads `labels` with -100.
- **`to_tag_lists`** turns logits into tag strings, dropping the -100 positions, and
  **`compute_metrics`** scores them with seqeval. `metric_for_best_model="f1"` keeps the epoch with
  the best entity F1.

Run `python train_ner.py`. Training takes about as long as the classifier. At the end the script
scores the test split with `trainer.predict` and prints a seqeval report with this shape:

```text title="output (shape)"
              precision    recall  f1-score   support

  ERROR_CODE      0.9..     0.9..     0.9..        39
    ORDER_ID      0.9..     0.9..     0.9..       100
        PLAN      0.9..     0.9..     0.9..        99
     PRODUCT      0.9..     0.9..     0.9..       244

   micro avg      ...
   macro avg      ...
weighted avg      ...
saved to models/ticket-ner
```

The supports are real counts of test entities: 244 products, 100 order ids, 99 plans and 39 error
codes. Expect entity F1 very close to 1.0: the entity values in this data come from short lists and
fixed formats, which is much easier than real tickets. On real data, product names would arrive
misspelled, abbreviated ("the mini") and in new forms every month, and an F1 of 0.85 would be good.

## Extracting from raw text

Training used pre-split words. In production you get a string. The pipeline handles tokenization,
the forward pass, softmax and grouping:

```python title="extract.py"
"""Pull entities out of raw ticket text with the fine-tuned tagger."""
from transformers import pipeline

NER_DIR = "models/ticket-ner"
TRAILING = ".,!?;:"


def load_extractor(model=NER_DIR):
    # "simple" joins neighbouring sub-tokens tagged B-X, I-X, I-X ... into one entity of type X
    return pipeline("token-classification", model=model, aggregation_strategy="simple")


def extract_entities(text, extractor, min_score=0.5):
    """A list of {type, text, start, end, score}, with spans taken from the original text."""
    entities = []
    for ent in extractor(text):
        start, end = ent["start"], ent["end"]
        while end > start and text[end - 1] in TRAILING:   # never keep a full stop that sneaked in
            end -= 1
        if ent["score"] >= min_score and end > start:
            entities.append({"type": ent["entity_group"], "text": text[start:end],
                             "start": start, "end": end, "score": round(float(ent["score"]), 3)})
    return entities


def main():
    extractor = load_extractor()
    for text in ["Hi, my order LM-48213 arrived but the Glow Strip is cracked.",
                 "Since the update my Lumio Hub Mini shows error E-417 and the Pro plan app won't load",
                 "please cancel my Family plan, I was charged twice"]:
        print(text)
        for e in extract_entities(text, extractor):
            print(f"  {e['type']:<10} {e['text']!r:<20} score {e['score']}")


if __name__ == "__main__":
    main()
```

`aggregation_strategy="simple"` joins neighbouring tokens tagged B-X, I-X, ... into one entity with
the average score. `extract_entities` then does three small but important things:

- it cuts the entity text from the original string with `start` and `end`,
- it trims trailing punctuation, a guard for tickets where a full stop sits against an entity,
- it drops entities with a score below `min_score`, a knob you can turn for precision.

`python extract.py` runs three example tickets. Expect output in this form:

```text title="output (shape)"
Hi, my order LM-48213 arrived but the Glow Strip is cracked.
  ORDER_ID   'LM-48213'           score 0.99..
  PRODUCT    'Glow Strip'         score 0.99..
Since the update my Lumio Hub Mini shows error E-417 and the Pro plan app won't load
  PRODUCT    'Lumio Hub Mini'     score 0.99..
  ERROR_CODE 'E-417'              score 0.99..
  PLAN       'Pro plan'           score 0.9..
  ...
please cancel my Family plan, I was charged twice
  PLAN       'Family plan'        score 0.9..
```

Look carefully at the second ticket. The model may also tag "app" as a `PRODUCT`, because "Lumio
app" is one of the products and the model learned that "app" after a product-like phrase belongs to
it. That is the kind of error you only find by reading outputs on text that differs from the
training data. Note it, add a few tickets like it to the training set, and retrain.

## Model or regular expression?

A trained tagger is not always the best tool. Order ids here are always "LM-" and five digits, and
error codes "E-" and three digits. A regular expression finds those exactly, in microseconds, and
never invents one. Models earn their place on fields that vary: product names with typos and
nicknames, plan names in different words, people's names, addresses. Production extractors are often
**hybrids**: patterns for strict formats, a model for the rest, and validation afterwards (does this
order id exist in the orders database?). The exercise builds one.

## Pitfalls

- **Labels that do not line up.** If F1 stays near 0 while the loss falls, print a few aligned
  examples (tokens next to label names) and check them by eye. Most bugs are visible at once.
- **Evaluating tokens instead of entities.** Always report seqeval's entity-level scores.
- **`aggregation_strategy="first"` on an all-piece model.** It works for ordinary words but
  splits ids and codes at punctuation, as the last lesson showed; use `"simple"`.
- **Reading `word` instead of offsets.** Cut from the original string.

## Analysing tagger errors

The error analysis habits from module 3 apply here, with a twist: an entity can be wrong in several
ways. Compare gold and predicted spans for each test ticket and sort the differences into:

- **missed**: a gold entity with no predicted entity overlapping it,
- **spurious**: a predicted entity with no gold entity overlapping it, such as "app" above,
- **wrong type**: same span, different type, such as a plan tagged as a product,
- **wrong boundary**: overlapping spans that differ, such as "Lumio Hub" for "Lumio Hub Mini".

Boundary errors are usually the most common in real data and the most annoying, because seqeval
counts each one as a miss and a false alarm. They often come from inconsistent labelling ("is
'the' part of the product name?"), so the fix is frequently a clearer labelling guide rather than a
model change.

## Long tickets

The tagger truncates at 128 tokens in training. At inference a pasted email thread can be much
longer, and an order id near the end would be lost. The token-classification pipeline can process
long text in overlapping windows: pass `stride` when you create it, for example
`pipeline("token-classification", model=NER_DIR, aggregation_strategy="simple", stride=32)`, and it
splits the text into chunks of the model's maximum length that overlap by that many tokens, then
merges the entities. Stride needs a fast tokenizer and an aggregation strategy other than `"none"`.

### Key takeaways

- Token classification reuses the Trainer workflow with an aligned dataset, a token-level head and a
  collator that pads labels with -100.
- Use a cased encoder when capitals carry meaning.
- Extract from raw text with the pipeline, simple aggregation and character offsets.
- Use patterns for strict formats and models for fields that vary.
