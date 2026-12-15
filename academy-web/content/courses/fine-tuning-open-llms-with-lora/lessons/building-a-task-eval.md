---
title: "Building a task evaluation"
type: handsOn
estimatedMinutes: 70
objectives:
  - "Score structured outputs against gold labels with a repeatable script"
  - "Report validity, per-field accuracy and per-class results"
  - "Compare base, prompted and fine-tuned models on identical settings"
resources:
  - title: "scikit-learn: classification_report"
    url: "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html"
    type: documentation
    source: "scikit-learn"
    note: "Per-class precision, recall and F1 in one call."
exercises:
  - title: "Add a confusion matrix"
    prompt: |
      Extend eval.py to print a confusion matrix for priority (rows are gold labels,
      columns are predictions). Which two priorities does the adapter confuse most,
      and does the training data explain why?
    hint: "sklearn.metrics.confusion_matrix accepts a labels= argument to fix the order."
    solution: |
      ```python
      from sklearn.metrics import confusion_matrix
      labels = ["low", "medium", "high", "urgent"]
      print(confusion_matrix(gold_p, pred_p, labels=labels))
      ```
      Adjacent levels (high and urgent, or low and medium) are usually confused most.
      If the annotation rule for "urgent" is vague in your data card, the model has
      learned the vagueness; tighten the rule and relabel.
quiz:
  - question: "Why does eval.py count an unparseable output as wrong for every field instead of skipping it?"
    options:
      - "Skipping would make the scores look better than what users experience"
      - "Because json.loads is slow"
      - "Skipping would crash the script"
    answer: 0
    explanation: "In production an invalid output is a failure. Excluding failures from accuracy hides exactly the problem you need to see."
  - question: "Why use greedy decoding (do_sample=False) for this evaluation?"
    options:
      - "It is required by PEFT"
      - "Results are deterministic, so differences between models are not sampling noise"
      - "It produces longer outputs"
    answer: 1
    explanation: "With sampling, two runs of the same model give different scores. Greedy decoding makes comparisons fair and repeatable."
videos:
  - youtubeId: "GL0XhAj5LPE"
    title: "LLM Evals: Common Mistakes"
    channel: "Hamel Husain"
---

"It looks better" is not a result. Before you trust an adapter, you need a script that
runs every model the same way on the held-out test set and prints numbers you can put
in a table. In this lesson you build `eval.py` for the triage task. It is the most
reused piece of code in the project: every later change, from DPO to merging to
serving, is checked with it.

## Decide what to measure

The task brief from module 1 lists the metrics. For triage they are:

- **JSON validity:** the share of outputs that parse and match the schema exactly.
- **Category accuracy** and **priority accuracy:** exact match against gold labels,
  counting invalid outputs as wrong.
- **Per-class recall:** so a model that never predicts `security` cannot hide behind
  a good average.
- **Reply quality:** judged separately in module 5, because it has no single right
  answer.

Automatic exact-match metrics are cheap and objective, so make them cover as much of
the task as possible and save human or model judgement for what is left.

## The evaluation script

`test.jsonl` holds 60 records, each with `email`, `category` and `priority`. The
script takes a base model, an optional adapter, and the system prompt from your data
script, so the prompt is identical to training.

```python title="eval.py"
import argparse, json, torch
from peft import PeftModel
from sklearn.metrics import classification_report
from transformers import AutoModelForCausalLM, AutoTokenizer
from build_dataset import SYSTEM, valid

p = argparse.ArgumentParser()
p.add_argument("--base", default="Qwen/Qwen3-0.6B")
p.add_argument("--adapter", default=None)
p.add_argument("--out", default="preds.jsonl")
args = p.parse_args()

tok = AutoTokenizer.from_pretrained(args.base)
tok.padding_side = "left"                      # required for batched generation
model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map="auto")
if args.adapter:
    model = PeftModel.from_pretrained(model, args.adapter)
model.eval()

tests = [json.loads(line) for line in open("test.jsonl")]
prompts = [
    tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": t["email"]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    for t in tests
]

outputs = []
for i in range(0, len(prompts), 8):
    batch = tok(prompts[i:i + 8], return_tensors="pt", padding=True,
                add_special_tokens=False).to(model.device)
    with torch.no_grad():
        gen = model.generate(**batch, max_new_tokens=300, do_sample=False)
    outputs += tok.batch_decode(gen[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)

def parse(text):
    try:
        obj = json.loads(text.strip())
        return obj if isinstance(obj, dict) and valid(obj) else None
    except json.JSONDecodeError:
        return None

parsed = [parse(o) for o in outputs]
gold_c = [t["category"] for t in tests]
gold_p = [t["priority"] for t in tests]
pred_c = [x["category"] if x else "INVALID" for x in parsed]
pred_p = [x["priority"] if x else "INVALID" for x in parsed]

n = len(tests)
print(f"JSON valid:        {sum(x is not None for x in parsed) / n:.1%}")
print(f"Category accuracy: {sum(a == b for a, b in zip(gold_c, pred_c)) / n:.1%}")
print(f"Priority accuracy: {sum(a == b for a, b in zip(gold_p, pred_p)) / n:.1%}")
print(classification_report(gold_c, pred_c, zero_division=0))

with open(args.out, "w") as f:
    for t, o in zip(tests, outputs):
        f.write(json.dumps({"email": t["email"], "gold": [t["category"], t["priority"]],
                            "output": o}, ensure_ascii=False) + "\n")
```

Points worth noticing:

- **Left padding.** Decoder-only models generate from the end of the sequence, so
  batched prompts must be padded on the left. Right padding silently corrupts outputs.
- **`add_special_tokens=False`.** The chat template already inserted every special
  token; adding a beginning-of-sequence token again would change the input.
- **Same prompt as training.** Importing `SYSTEM` and `valid` from the data script
  guarantees it. Copy-pasted prompts drift.
- **Saved predictions.** `preds.jsonl` lets you read failures instead of guessing.

## Run the comparison

```bash
python eval.py --out preds_base.jsonl
python eval.py --adapter runs/triage-lora/final --out preds_lora.jsonl
python eval.py --base Qwen/Qwen3-4B-Instruct-2507 --adapter runs/triage-qlora-4b/final --out preds_qlora4b.jsonl
```

Put the results in one table in your report: model, JSON validity, category accuracy,
priority accuracy. The prompted base model is your baseline from milestone 1; it is
normal for a 0.6B base to produce invalid JSON often, and for the adapter to fix most
of that.

## Read the failures

Numbers tell you how much; outputs tell you why. Open `preds_lora.jsonl` and sort
failures into buckets: wrong category, wrong priority, invalid JSON, invented details
in the reply. For each bucket, ask whether the training data taught it. Most failures
trace back to a handful of mislabelled or ambiguous training examples, and fixing them
is cheaper than another sweep.

## How big must a difference be

With 60 test items, one item is 1.7 points of accuracy. A 3-point gain is two emails
and may be noise. Report the counts, not just percentages, and prefer differences of
10 points or more when deciding between models on a test set this small. If the
decision is close, grow the test set before arguing about it.

## Freeze the evaluation

Treat `eval.py`, `test.jsonl` and the system prompt as a frozen contract once your
baseline is recorded. If you change the prompt, the parsing rules or the test items,
every earlier number stops being comparable, and you have to rerun all models. When a
change really is needed, for example a mislabelled test item, fix it, bump a version
number in the file name (`test_v2.jsonl`), and rerun every model you report. Keep the
old results file too, so the history of the project stays readable for a reviewer.

### Key takeaways

- Fix the metrics before training and compute them with one script for every model.
- Count invalid outputs as failures; report per-class results.
- Batch with left padding and use the exact training prompt.
- Save predictions and read the failures; small test sets need large differences.
