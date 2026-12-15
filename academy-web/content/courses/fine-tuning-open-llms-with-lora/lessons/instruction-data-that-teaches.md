---
title: "Instruction data that teaches"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Turn labelled examples into conversational training records"
  - "Validate every target output against the schema"
  - "Remove near duplicates and keep test items out of training"
resources:
  - title: "TRL documentation: dataset formats (SFT Trainer page)"
    url: "https://huggingface.co/docs/trl/sft_trainer"
    type: documentation
    source: "Hugging Face"
    note: "Shows the language-modeling, prompt-completion and conversational formats SFTTrainer accepts."
exercises:
  - title: "Find the leak"
    prompt: |
      Add five test emails to raw_tickets.csv with tiny edits (a changed name, an extra
      greeting line). Run build_dataset.py and confirm the near-duplicate check removes
      all five. Then lower the threshold to 0.9 and see how many slip through.
    hint: "Edits that change only a few words leave most 5-word shingles unchanged, so Jaccard similarity stays high."
    solution: |
      With the default threshold of 0.6 all five should be dropped. At 0.9 the ones with an
      extra greeting line often survive, because the new line adds enough new shingles
      to push similarity below 0.9. Keep the stricter threshold for test-set protection.
quiz:
  - question: "Why does the script put the system prompt in every training record?"
    options:
      - "Because the model must see the same instructions at training and at inference"
      - "To make the dataset larger"
      - "Because SFTTrainer refuses records without one"
    answer: 0
    explanation: "Training and serving must use the same prompt layout; otherwise the model learns a behaviour tied to a context it never sees in production."
  - question: "Your dataset has 700 billing tickets and 40 security tickets. What is the main risk?"
    options:
      - "Training will be slow"
      - "The model learns to over-predict billing and underperform on security"
      - "JSON validity will drop"
    answer: 1
    explanation: "Label imbalance teaches the prior. Add more minority examples or upsample them, and always report per-class accuracy."
videos:
  - youtubeId: "7xTGNNLPyMI"
    title: "Deep Dive into LLMs like ChatGPT"
    channel: "Andrej Karpathy"
---

The quality of a fine-tuned model is capped by the quality of its training data. For a
narrow task like triage, a few hundred clean, consistent and varied examples beat ten
thousand noisy ones. In this lesson you write `build_dataset.py`, which turns raw
labelled tickets into the conversational format TRL expects, checks every example,
removes near duplicates and protects the test set.

## What good instruction data looks like

Good examples share four properties:

- **Correct.** Every label and every reply is what you would actually want. One wrong
  priority repeated fifty times becomes a habit.
- **Consistent.** The same kind of email always gets the same kind of answer. If two
  annotators disagree about what counts as "high" priority, write the rule down and
  relabel.
- **Varied.** Short and long emails, polite and angry ones, typos, several languages if
  your customers write in several. Variety teaches the model to generalise instead of
  matching surface patterns.
- **Representative.** The mix of categories roughly matches production, with enough
  of the rare but important classes (security, legal) that the model learns them.

## Where the examples come from

You have three common sources, and most projects mix them:

1. **Historical data.** Past tickets with the labels agents assigned. Real, but often
   inconsistent; spot-check and clean it.
2. **Hand-written examples.** Slow, but the best way to cover rare cases.
3. **Synthetic examples from a stronger model.** Ask a large model to write emails for
   each category and difficulty, then label them. This is called distillation. It is
   fast, but check the provider's terms before training on its outputs, and review a
   sample by hand because synthetic data is often too clean and too similar.

Whatever the source, the target output must be exactly what you want the fine-tuned
model to produce, because it will copy it.

## The conversational format

TRL's `SFTTrainer` accepts several dataset formats. For a chat model the best fit is
the conversational format: each record has a `messages` list of `role` and `content`
pairs. The trainer applies the model's own chat template, so you never hand-craft
special tokens.

```json
{"messages": [
  {"role": "system", "content": "You are a support triage assistant..."},
  {"role": "user", "content": "Hi, I was charged twice for December..."},
  {"role": "assistant", "content": "{\"category\": \"billing\", ...}"}
]}
```

## The build script

Assume your labelled data is a CSV with columns `email`, `category`, `priority`,
`summary` and `reply`, and that your 60 held-out test emails live in `test.jsonl`.

```python title="build_dataset.py"
import csv, json, random, re

SYSTEM = (
    "You are a support triage assistant. Read the customer email and reply with JSON "
    "only, using the keys category, priority, summary and reply. "
    "category is one of billing, technical, account, shipping, security, other. "
    "priority is one of low, medium, high, urgent. Never invent order numbers or promises."
)
CATEGORIES = {"billing", "technical", "account", "shipping", "security", "other"}
PRIORITIES = {"low", "medium", "high", "urgent"}

def valid(target: dict) -> bool:
    return (set(target) == {"category", "priority", "summary", "reply"}
            and target["category"] in CATEGORIES
            and target["priority"] in PRIORITIES
            and 0 < len(target["summary"]) <= 200
            and len(target["reply"]) > 20)

def shingles(text: str, n: int = 5) -> set:
    words = re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()
    return {" ".join(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}

def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0

def main():
    test_sh = [shingles(json.loads(line)["email"]) for line in open("test.jsonl")]

    records, seen, dropped = [], [], {"invalid": 0, "test_leak": 0, "duplicate": 0}
    with open("raw_tickets.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            target = {k: row[k].strip() for k in ("category", "priority", "summary", "reply")}
            if not valid(target):
                dropped["invalid"] += 1
                continue
            sh = shingles(row["email"])
            if any(jaccard(sh, t) > 0.6 for t in test_sh):
                dropped["test_leak"] += 1
                continue
            if any(jaccard(sh, s) > 0.8 for s in seen):
                dropped["duplicate"] += 1
                continue
            seen.append(sh)
            records.append({"messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": row["email"].strip()},
                {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
            ]})

    random.seed(42)
    random.shuffle(records)
    n_val = max(50, len(records) // 10)
    for name, part in (("val.jsonl", records[:n_val]), ("train.jsonl", records[n_val:])):
        with open(name, "w", encoding="utf-8") as out:
            for r in part:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"kept {len(records)}, dropped {dropped}")

if __name__ == "__main__":
    main()
```

The `main()` guard matters: later scripts import `SYSTEM` and `valid` from this
file, and the guard stops that import from rebuilding the dataset. A few other
choices are worth explaining. The pairwise duplicate check is quadratic, which is
fine for a few thousand examples; for hundreds of thousands, switch to MinHash with a
library such as `datasketch`. The test-leak threshold is stricter than the duplicate
threshold because a leaked test item silently inflates every score you report later.
`ensure_ascii=False` keeps non-English text readable in the file.

## Check the distribution

Before training, count labels in `train.jsonl` and `val.jsonl`. If a class has fewer
than about 30 examples, write or generate more. Upsampling (repeating rare examples)
helps a little but adds no new information.

## Write a data card

Keep a short `DATA.md` next to the files: where examples came from, which filters
ran, how many were dropped and why, and the final label counts. Six weeks from now,
when a model behaves oddly, this is the first thing you will read.

### Key takeaways

- Correct, consistent, varied and representative data matters more than volume.
- Use the conversational `messages` format and let the chat template do the rest.
- Validate every target, remove near duplicates and check for test leakage by script.
- Record sources, filters and counts in a data card.
