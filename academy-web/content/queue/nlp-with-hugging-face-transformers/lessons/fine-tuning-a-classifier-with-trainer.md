---
title: "Fine-tuning a classifier with Trainer"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Fine-tune DistilBERT (or ModernBERT) on the ticket queues with Trainer, TrainingArguments and a compute_metrics function"
  - "Explain what each training argument does and which ones changed name in Transformers 5"
  - "Save the best checkpoint with its tokenizer and label names, and use it through a pipeline"
resources:
  - title: "LLM Course: Fine-tuning a model with the Trainer API"
    url: "https://huggingface.co/learn/llm-course/en/chapter3/3?fw=pt"
    type: course
    source: "Hugging Face"
    note: "The same workflow on a sentence-pair task, with the current argument names."
  - title: "ModernBERT-base model card"
    url: "https://huggingface.co/answerdotai/ModernBERT-base"
    type: documentation
    source: "Hugging Face Hub"
    note: "A newer encoder with an 8,192-token context; a drop-in alternative to DistilBERT."
  - title: "Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder"
    url: "https://arxiv.org/abs/2412.13663"
    type: paper
    source: "Warner et al., 2024"
    note: "The ModernBERT paper: what changed in encoders since BERT."
videos:
  - youtubeId: "nvBXf7s7vTI"
    title: "The Trainer API"
    channel: "Hugging Face"
    note: "Trainer from start to finish in a few minutes."
  - youtubeId: "MUqNwgPjJvQ"
    title: "Transformer models: Encoders"
    channel: "Hugging Face"
    note: "Why an encoder suits classification."
exercises:
  - title: "Swap in ModernBERT"
    prompt: |
      Train the classifier again with MODEL_NAME = "answerdotai/ModernBERT-base" and a separate
      output_dir. Compare validation macro F1, training time and the size of the saved folder with
      DistilBERT. Is the bigger, newer encoder worth it on this data?
    hint: "Call build_trainer(model_name=..., output_dir=...) from a small script so train_classifier.py stays unchanged. ModernBERT often prefers a lower learning rate such as 3e-5."
    solution: |
      ```python
      import time

      from train_classifier import build_trainer

      start = time.perf_counter()
      trainer, _ = build_trainer(model_name="answerdotai/ModernBERT-base",
                                 output_dir="models/ticket-classifier-modernbert", learning_rate=3e-5)
      trainer.train()
      print(trainer.evaluate()["eval_macro_f1"], f"{time.perf_counter() - start:.0f}s")
      trainer.save_model("models/ticket-classifier-modernbert")
      ```
      On short, clean tickets both encoders land close to the ceiling set by label noise, and
      ModernBERT takes longer and saves a larger folder. Its advantages show on long or harder text.
  - title: "Learning-rate sweep"
    prompt: |
      Train for one epoch each with learning rates 1e-5, 5e-5 and 2e-4 and record validation macro
      F1. Which one fails, and how does its training loss look?
    hint: "Pass epochs=1 and learning_rate to build_trainer; read the loss lines Trainer prints every 20 steps."
quiz:
  - question: "In Transformers 5, how do you tell Trainer to evaluate at the end of every epoch?"
    options:
      - "evaluation_strategy=\"epoch\""
      - "eval_strategy=\"epoch\""
      - "evaluate_every=\"epoch\""
    answer: 1
    explanation: "The argument was renamed eval_strategy in 2024 and the old name no longer exists in version 5. Many older tutorials still use evaluation_strategy and now fail with an unexpected keyword error."
  - question: "Why set load_best_model_at_end=True with metric_for_best_model=\"macro_f1\"?"
    options:
      - "It makes training faster"
      - "After training, the checkpoint with the best validation macro F1 is loaded back, so you save the best epoch and not simply the last"
      - "It stops training when the loss stops falling"
    answer: 1
    explanation: "Later epochs can overfit. With these settings Trainer keeps track of the best evaluation and restores it; save_strategy must match eval_strategy for this to work."
---

You have a baseline to beat and tokenized splits. Now you train a model on Lumio's own labels. The
recipe is the same for almost any text classification problem: take a pretrained encoder, put a
classification head on it, and train the whole network for a few epochs with a small learning rate.

## The model with a head

```python
from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert/distilbert-base-uncased", num_labels=6, id2label=id2label, label2id=label2id)
```

`AutoModelForSequenceClassification` loads the pretrained encoder and adds a new linear layer that
maps the sentence vector to six scores, one per queue. The library prints a note that some weights
were newly initialised. That is expected: the head did not exist before, and training is what fills
it in. Passing `id2label` and `label2id` stores the queue names in the config, so every tool that
loads the model later shows real names.

Which encoder? `distilbert/distilbert-base-uncased` is small (66 million parameters), fast on a CPU
and still strong on short text, which is why the course uses it. `answerdotai/ModernBERT-base`
(149 million) is a 2024 encoder trained on far more data with a context of 8,192 tokens; it is the
better choice for long tickets or harder tasks if you have a GPU. Changing one line, `MODEL_NAME`,
switches between them, because the `Auto` classes read the architecture from the checkpoint.

## The training script

```python title="train_classifier.py"
"""Fine-tune an encoder to sort tickets into the six support queues."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)

from data import LABELS, id2label, label2id, load_tickets

MODEL_NAME = "distilbert/distilbert-base-uncased"   # or "answerdotai/ModernBERT-base"
OUTPUT_DIR = "models/ticket-classifier"


def tokenize_tickets(ds, tokenizer, max_length=128):
    """Turn text into input_ids and attention_mask; padding waits for the collator."""
    def tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)
    return ds.map(tok, batched=True, remove_columns=["text", "tokens", "ner_tags", "issue", "id"],
                  load_from_cache_file=False)   # always re-tokenize: a stale cache hides your edits


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds), "macro_f1": f1_score(labels, preds, average="macro")}


def build_trainer(model_name=MODEL_NAME, output_dir=OUTPUT_DIR, epochs=3, learning_rate=5e-5):
    set_seed(42)
    ds = load_tickets()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoded = tokenize_tickets(ds, tokenizer)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS), id2label=id2label, label2id=label2id)
    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        weight_decay=0.01,
        warmup_steps=0.1,          # v5: a float below 1 is a fraction of all steps (warmup_ratio was removed)
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=20,
        report_to="none",
    )
    trainer = Trainer(model=model, args=args, train_dataset=encoded["train"], eval_dataset=encoded["validation"],
                      processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
                      compute_metrics=compute_metrics)
    return trainer, encoded


def main():
    trainer, encoded = build_trainer()
    trainer.train()
    print("validation:", {k: round(v, 4) for k, v in trainer.evaluate().items() if k.startswith("eval_")})
    trainer.save_model(OUTPUT_DIR)   # model weights, config with id2label, and the tokenizer
    print(f"saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
```

Run it with `python train_classifier.py`. On a recent laptop CPU three epochs take a few minutes; on
any GPU well under one.

## What each argument does

- **`num_train_epochs=3`.** Pretrained encoders learn new labels quickly. Two to four epochs is
  typical; more mainly memorises the training set.
- **`learning_rate=5e-5`.** Fine-tuning needs a small step size, between 1e-5 and 1e-4. Too large and
  the pretrained knowledge is destroyed in the first steps (the loss jumps and stays high); too small
  and three epochs are not enough.
- **`per_device_train_batch_size=32`.** Short tickets fit comfortably. With long texts on a small
  GPU, lower it and add `gradient_accumulation_steps` to keep the effective batch size.
- **`weight_decay=0.01`** and **`warmup_steps=0.1`.** A little regularisation, and a learning rate
  that ramps up over the first 10% of steps so the random head does not push large gradients into
  the encoder. In Transformers 5 a float below 1 means a fraction of all steps; the separate
  `warmup_ratio` argument from older versions is gone.
- **`eval_strategy="epoch"`** with **`save_strategy="epoch"`.** Evaluate on the validation split and
  save a checkpoint after each epoch. The two must match for the next setting.
- **`load_best_model_at_end=True`, `metric_for_best_model="macro_f1"`.** When training ends,
  Trainer reloads the checkpoint with the best validation macro F1. `save_total_limit=1` keeps disk
  use down by deleting older checkpoints (the best is always kept).
- **`report_to="none"`.** No experiment tracker. Set `"wandb"`, `"mlflow"` or `"tensorboard"` to log
  runs there.

The `Trainer` itself gets the model, the arguments, both splits, the collator and the tokenizer as
`processing_class`. That name replaced the old `tokenizer=` argument because the same slot also takes
image processors and multimodal processors. Trainer uses it to save the tokenizer with every
checkpoint.

## compute_metrics

During evaluation Trainer collects the logits for the whole validation split and calls your
`compute_metrics` with `(logits, labels)`. You turn logits into predicted ids with `argmax` and
return a dict of numbers. Trainer prefixes each key with `eval_`, so `macro_f1` becomes
`eval_macro_f1`, and `metric_for_best_model` can name it without the prefix. The course uses
scikit-learn's metrics directly: they are fast, well documented and need no download. (The
`evaluate` library offers the same metrics if you prefer it.)

## Reading the output

Expect three kinds of lines. Every 20 steps a dict with `loss`, `grad_norm`, `learning_rate` and
`epoch`; the loss should fall from about 1.8 (the loss of a uniform guess over six classes is
ln 6, about 1.79) towards a small number. After each epoch an evaluation dict with `eval_loss`,
`eval_accuracy` and `eval_macro_f1`. And at the end the summary from the script:

```text title="output (shape)"
{'loss': ..., 'grad_norm': ..., 'learning_rate': ..., 'epoch': ...}
{'eval_loss': ..., 'eval_accuracy': 0.9..., 'eval_macro_f1': 0.9..., 'epoch': 1.0}
...
validation: {'eval_loss': ..., 'eval_accuracy': 0.9..., 'eval_macro_f1': 0.9..., ...}
saved to models/ticket-classifier
```

You should see validation accuracy well above 0.9 after the first epoch, far ahead of zero-shot. It
cannot reach 1.0: a few validation labels are wrong on purpose, and a model that agrees with a wrong
label is not a better model. Module 3 shows how to see that.

## Using the saved model

`trainer.save_model(OUTPUT_DIR)` writes `model.safetensors`, `config.json` (with your label names)
and the tokenizer files into one folder. Anything that takes a model name takes that folder:

```python title="try_classifier.py"
from transformers import pipeline

classifier = pipeline("text-classification", model="models/ticket-classifier")
print(classifier(["the hub drops off the wifi every night",
                  "I was billed after cancelling, I want my money back"], top_k=2))
```

`top_k=2` returns the two best queues with their scores, which is useful for tickets that sit
between queues; leave it out to get only the best one.

## When things go wrong

- **`TypeError: unexpected keyword argument 'evaluation_strategy'`** (or `warmup_ratio`): code
  written for Transformers 4. Use `eval_strategy` and `warmup_steps`.
- **The loss does not fall.** Check that `label` survived `remove_columns` and that labels are
  integers from 0 to 5. A learning rate of 1e-3 or more also causes this.
- **Out of memory on a GPU.** Lower the batch size, add gradient accumulation, or enable `bf16=True`
  on cards that support it.
- **Validation F1 is great but test F1 drops.** You tuned many runs on validation. That is what the
  untouched test split in module 3 is for.

## What one training step does

`trainer.train()` hides a loop you should be able to write yourself. For every batch it:

1. moves the batch to the model's device and runs the forward pass; because the batch contains
   `labels`, the model also returns the **cross-entropy loss** between its logits and the labels,
2. calls `loss.backward()` to compute gradients for every weight, the new head and the pretrained
   encoder alike,
3. clips the gradient norm (to 1.0 by default) so a single odd batch cannot blow up the weights,
4. takes an AdamW optimiser step, and
5. moves the learning-rate scheduler one step: up during warmup, then linearly down to zero.

On top of that loop Trainer handles evaluation, checkpointing, mixed precision, gradient
accumulation, multiple GPUs and logging. You can write the loop with plain PyTorch, and the Hugging
Face course does so in its chapter on a full training loop; it is worth doing once. For day-to-day
work, Trainer removes a lot of code that is easy to get subtly wrong, such as forgetting
`model.eval()` before evaluation or `optimizer.zero_grad()` between steps.

## Reproducibility

`set_seed(42)` seeds Python, NumPy and PyTorch, so the new head starts from the same random weights
and batches come in the same order. Two runs on the same machine then give very close results. Small
differences remain across machines and library versions, and GPUs add some non-determinism. When you
compare two settings, the honest practice is to run each with two or three seeds and look at the
spread before claiming one is better.

### Key takeaways

- Fine-tuning is a pretrained encoder plus a new head, trained a few epochs at a small learning rate.
- `TrainingArguments` controls the loop; `eval_strategy`, `processing_class` and float
  `warmup_steps` are the Transformers 5 names.
- `load_best_model_at_end` with a matching save strategy keeps the best epoch.
- The saved folder is a complete model: weights, config with label names, and tokenizer.
