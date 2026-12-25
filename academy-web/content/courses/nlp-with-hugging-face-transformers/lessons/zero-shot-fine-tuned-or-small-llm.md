---
title: "Zero-shot, fine-tuned or a small LLM?"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Compare a zero-shot NLI model, a fine-tuned encoder and a prompted small LLM on the same tickets for macro F1 and latency"
  - "Prompt an instruction-tuned model through the text-generation pipeline and parse its answer robustly"
  - "Choose an approach from data available, accuracy, speed, cost and control, and use an LLM to bootstrap labels"
resources:
  - title: "Qwen2.5-0.5B-Instruct model card"
    url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"
    type: documentation
    source: "Hugging Face Hub"
    note: "The small instruction-tuned model used in the comparison."
  - title: "LLM Course: Transformer architectures"
    url: "https://huggingface.co/learn/llm-course/en/chapter1/6?fw=pt"
    type: course
    source: "Hugging Face"
    note: "Why encoders and decoders suit different jobs."
videos:
  - youtubeId: "d_ixlCubqQw"
    title: "Transformer models: Decoders"
    channel: "Hugging Face"
    note: "How decoder models, the family behind chat LLMs, generate text."
  - youtubeId: "zsfR7eY9Uho"
    title: "LLM Course - Chapter 1 Unit 5 - How Transformers solve tasks"
    channel: "Hugging Face"
    note: "The same tasks solved by different architectures."
exercises:
  - title: "Few-shot prompting"
    prompt: |
      Add one short example ticket per queue to the LLM prompt as earlier chat turns (a user message
      with the ticket, an assistant message with the label). Rerun the LLM part of compare.py. How
      do macro F1, invalid answers and milliseconds per ticket change?
    hint: "Insert the example turns between the system message and the real ticket. Take the examples from the training split, never from the test sample."
    solution: |
      ```python
      from data import LABELS, load_tickets

      train = load_tickets()["train"]
      EXAMPLES = []
      for label_id, name in enumerate(LABELS):
          text = next(r["text"] for r in train if r["label"] == label_id)
          EXAMPLES += [{"role": "user", "content": text}, {"role": "assistant", "content": name}]

      # in llm_predict:
      # messages = [{"role": "system", "content": SYSTEM_PROMPT}, *EXAMPLES, {"role": "user", "content": text}]
      ```
      Examples usually cut invalid answers and lift F1 a little, and every ticket now costs a much
      longer prompt, so latency rises. The fine-tuned encoder stays ahead on both.
  - title: "Label with the LLM, train the encoder"
    prompt: |
      Pretend you have no labels. Label 600 training tickets with the LLM prompt, fine-tune the
      encoder on those labels only, and score it on the test sample. How close does it come to the
      encoder trained on the real labels?
    hint: "Write the LLM labels into the label column with Dataset.map before tokenizing, and keep the validation split's real labels for model selection."
quiz:
  - question: "Your team has 300 labelled tickets and needs answers in under 20 ms on CPUs. Which is the most sensible start?"
    options:
      - "Prompt a 70-billion-parameter LLM for every ticket"
      - "Fine-tune a small encoder on the 300 tickets, and use zero-shot or an LLM to label more if it is not good enough"
      - "Wait until you have 100,000 labels"
    answer: 1
    explanation: "Small encoders fine-tune well on a few hundred examples and run in milliseconds. LLMs are useful for labelling or for rare hard cases, not as the per-ticket engine under that latency budget."
  - question: "Why use greedy decoding (do_sample=False) and a small max_new_tokens for LLM classification?"
    options:
      - "Sampling is not supported for small models"
      - "The answer should be the same every run and only a label name, so there is nothing to gain from randomness or long outputs"
      - "It makes the model more creative"
    answer: 1
    explanation: "Classification needs one reproducible answer. Greedy decoding gives the same output for the same input, and a token limit stops the model from explaining itself at length."
---

There are now three ways to sort a ticket into a queue with the Hugging Face stack, and teams argue
about them constantly. Zero-shot needs no labels. A fine-tuned encoder needs labels and training. A
prompted LLM needs a good prompt and more compute. Instead of arguing, measure all three on the same
tickets, with the same metric and a stopwatch.

## The comparison script

```python title="compare.py"
"""Zero-shot, fine-tuned or a small LLM? Score all three on the same tickets, with time per ticket."""
import time

from sklearn.metrics import accuracy_score, f1_score
from transformers import pipeline

from baseline_zero_shot import ZERO_SHOT_MODEL, zero_shot_predict
from data import LABELS, label2id, load_tickets

CLASSIFIER_DIR = "models/ticket-classifier"
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
N = 200

SYSTEM_PROMPT = (
    "You sort customer support tickets for Lumio, a smart-home company. Reply with exactly one of these "
    "category names and nothing else: " + ", ".join(LABELS) + ".\n"
    "billing = charges, prices, invoices, payment methods. account_access = login, 2FA, sharing, deleting an account. "
    "shipping = delivery, damaged or wrong items, address changes. technical_issue = a device or the app not working. "
    "refund_return = returns and refunds. feature_request = ideas for new features."
)


def parse_label(answer):
    """The first category name found in the model's reply, or None if it gave none."""
    answer = answer.lower().replace(" ", "_")
    found = [(answer.find(name), name) for name in LABELS if name in answer]
    return min(found)[1] if found else None


def llm_predict(texts, generator):
    preds, invalid = [], 0
    for text in texts:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]
        out = generator(messages, max_new_tokens=8, do_sample=False)
        name = parse_label(out[0]["generated_text"][-1]["content"])
        if name is None:
            invalid += 1
            name = "technical_issue"   # the largest queue is the least bad fallback
        preds.append(label2id[name])
    return preds, invalid


def finetuned_predict(texts, classifier):
    return [label2id[out["label"]] for out in classifier(texts, batch_size=32, truncation=True)]


def timed(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return result, 1000 * (time.perf_counter() - start) / N


def main():
    sample = load_tickets()["test"].select(range(N))
    texts, gold = list(sample["text"]), list(sample["label"])
    rows = []

    preds, ms = timed(finetuned_predict, texts, pipeline("text-classification", model=CLASSIFIER_DIR))
    rows.append(("fine-tuned encoder", preds, ms, 0))

    preds, ms = timed(zero_shot_predict, texts, pipeline("zero-shot-classification", model=ZERO_SHOT_MODEL))
    rows.append(("zero-shot NLI", preds, ms, 0))

    (preds, invalid), ms = timed(llm_predict, texts, pipeline("text-generation", model=LLM_MODEL))
    rows.append(("small LLM prompt", preds, ms, invalid))

    print(f"{'approach':<20} {'accuracy':>8} {'macro F1':>9} {'ms/ticket':>10} {'invalid':>8}")
    for name, preds, ms, invalid in rows:
        print(f"{name:<20} {accuracy_score(gold, preds):>8.3f} {f1_score(gold, preds, average='macro'):>9.3f} "
              f"{ms:>10.0f} {invalid:>8}")


if __name__ == "__main__":
    main()
```

It reuses `zero_shot_predict` and its model from module 1, loads your fine-tuned classifier from its
folder, and prompts `Qwen/Qwen2.5-0.5B-Instruct`, a 0.5-billion-parameter instruction-tuned decoder
(about 1 GB to download). All three see the same 200 test tickets. The test split is used here
because every model is already final; nothing is tuned on these numbers.

## Prompting through the pipeline

The text-generation pipeline accepts a chat: a list of `{"role", "content"}` messages. It applies the
model's chat template, generates, and returns the whole conversation with the new assistant message
last, which is why the answer is read from `out[0]["generated_text"][-1]["content"]`.

Three settings make an LLM usable as a classifier:

- **A tight instruction.** The system prompt lists the exact label names and one line per queue
  describing what belongs there. Vague prompts produce vague answers.
- **Greedy decoding and a short limit.** `do_sample=False` gives the same answer every time, and
  `max_new_tokens=8` leaves room for a label name and nothing else.
- **Defensive parsing.** `parse_label` lowercases the reply, joins words with underscores (so
  "refund return" still matches) and takes the first label name it finds. Anything else counts as
  **invalid** and falls back to the largest queue. Always count invalid answers: they are a cost the
  F1 alone hides.

## Reading the table

Running `python compare.py` takes a few minutes, mostly for the LLM. It ends with a table of this
shape:

```text title="output (shape)"
approach             accuracy  macro F1  ms/ticket  invalid
fine-tuned encoder      0.9..     0.9..        ..        0
zero-shot NLI           0.....    0.....      ...        0
small LLM prompt        0.....    0.....      ...       ..
```

What to expect, and why:

- **The fine-tuned encoder wins on quality and speed.** It learned Lumio's queues from 2,100 examples,
  including the boundary between billing and refunds, and it runs in a few milliseconds per ticket
  in batches.
- **Zero-shot NLI is useful but clearly behind.** It runs one forward pass per candidate label, six
  per ticket, so it is also slower than the fine-tuned model. Its errors cluster on queues whose
  descriptions overlap.
- **The small LLM is the slowest** because it generates token by token, one ticket at a time here,
  and its quality depends heavily on the prompt. A 0.5B model follows instructions imperfectly; you
  will likely see some invalid answers. Much larger LLMs, local or behind an API, do far better
  zero-shot and close much of the gap, at a much higher cost per ticket.

Measure milliseconds on the hardware you will deploy on. A GPU changes the absolute numbers a lot,
but rarely the order.

## Choosing

| | Zero-shot NLI | Fine-tuned encoder | Prompted LLM |
|---|---|---|---|
| Labels needed | none | hundreds to thousands | none (a few examples help) |
| Quality on your queues | fair | best, once trained | depends on size and prompt |
| Speed per ticket | slow-ish (one pass per label) | fastest | slowest |
| Cost to run at scale | low | lowest | highest |
| Changing the queues | edit the label list | relabel and retrain | edit the prompt |
| Output control | always a valid label | always a valid label | must be parsed and checked |

A practical path, and the one most teams end up on:

1. **Start with zero-shot or an LLM** on day one, to route tickets while you collect labels.
2. **Use the LLM to bootstrap labels.** Label a few thousand tickets with the best LLM you can
   afford, have people check a sample, and fix what they find.
3. **Fine-tune a small encoder** on those labels. It serves every ticket cheaply and fast, and it
   is easy to retrain when queues change.
4. **Keep the LLM for the hard tail.** Tickets where the encoder's confidence is low can go to the
   LLM or to a person, as the routing threshold from module 3 already allows.

This pattern, sometimes called distillation, combines the flexibility of large models with the speed
and price of small ones. The second exercise tries it.

## Other options worth knowing

- **SetFit** fine-tunes a sentence-transformers model with very few labels (8 to 16 per class) by
  contrastive learning, and often beats zero-shot by a wide margin with almost no labelling.
- **Embedding plus logistic regression**: embed tickets with the model from module 5 and fit a
  scikit-learn classifier on top. It trains in seconds and is a strong baseline.
- **Structured output** from LLM servers can force the reply to be one of a fixed list, which removes
  invalid answers.

## Doing the cost arithmetic

Latency is easier to compare when you turn it into money. Suppose Lumio receives 20,000 tickets a
day. If the fine-tuned encoder needs 5 ms per ticket in batches, a day's tickets take under two
minutes of one CPU core: the model is effectively free to run. If a prompted LLM needs 300 ms per
ticket on a GPU, the same tickets take well over an hour of GPU time each day, and an API charges per
token for the prompt and the answer on every ticket. Neither number is a reason on its own, but
writing them down next to macro F1 turns a debate about taste into a decision with numbers. Repeat
the arithmetic with your own measured milliseconds and current prices; both change quickly.

Privacy belongs in the same table. Support tickets contain names, addresses and order histories. A
model that runs on your own servers keeps them there; an external API sends them to another company,
which may need a data-processing agreement and masking of personal data first. That alone can decide
the question.

### Key takeaways

- Compare approaches on the same tickets with the same metric and timing, and count invalid answers.
- A fine-tuned small encoder is usually the best per-ticket engine once you have labels.
- Zero-shot and LLMs shine when you have no labels, and as labellers for training data.
- Prompt LLM classifiers with exact label names, greedy decoding, a short limit and careful parsing.
