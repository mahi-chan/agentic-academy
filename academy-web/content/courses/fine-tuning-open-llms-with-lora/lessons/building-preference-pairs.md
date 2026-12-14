---
title: "Building preference pairs"
type: handsOn
estimatedMinutes: 70
objectives:
  - "Explain why preference data captures quality that labels cannot"
  - "Sample several candidate outputs per prompt from the SFT model"
  - "Score candidates with a rubric and write chosen and rejected pairs"
resources:
  - title: "TRL documentation: DPO Trainer"
    url: "https://huggingface.co/docs/trl/dpo_trainer"
    type: documentation
    source: "Hugging Face"
    note: "The preference dataset formats DPOTrainer accepts."
  - title: "Direct Preference Optimization"
    url: "https://arxiv.org/abs/2305.18290"
    type: paper
    source: "Rafailov et al., 2023"
    note: "Section 4 derives the loss used next lesson."
exercises:
  - title: "Add an LLM judge for tone"
    prompt: |
      The rule-based score cannot tell a warm reply from a curt one. Add a judge step:
      for pairs where both candidates score the same, ask a stronger model to pick the
      reply that is clearer and kinder without promising anything, and use its choice.
      Check the judge by labelling 20 pairs yourself and measuring agreement.
    hint: "Show the judge both replies in random order and ask for 'A' or 'B' only; swap the order and ask again to catch position bias."
    solution: |
      Ask twice with the order swapped. Keep the pair only when both answers agree;
      disagreement means the judge is guessing or biased by position. Agreement with
      your own labels of 80% or more is a reasonable bar before you trust the judge at
      scale.
quiz:
  - question: "Why sample candidates from your own SFT model instead of writing chosen and rejected replies by hand?"
    options:
      - "Hand-written data is not allowed by DPOTrainer"
      - "Pairs drawn from the model's own outputs target the mistakes it actually makes"
      - "Sampling is always higher quality"
    answer: 1
    explanation: "On-policy pairs show the model which of its own habits to strengthen and which to drop, so the training signal lands where it matters."
  - question: "Both candidates for a prompt are equally good by your rubric. What should you do with them?"
    options:
      - "Pick one at random as chosen"
      - "Drop the pair, because it carries no preference signal"
      - "Mark both as chosen"
    answer: 1
    explanation: "A random winner teaches noise. Keep only pairs with a clear, explainable difference."
---

Supervised fine-tuning taught the model to imitate good examples. For the labels that
is enough: `billing` is right or wrong. The reply is different. There are many
acceptable replies and some are clearly better: clearer, kinder, more specific to the
email, and careful never to promise refunds or invent order numbers. It is much easier
to say which of two replies is better than to write the perfect one. Preference
tuning uses exactly that kind of judgement.

## The shape of preference data

A preference example has a prompt, a **chosen** response and a **rejected** response.
TRL's `DPOTrainer` accepts a conversational version:

```json
{"prompt": [{"role": "system", "content": "..."}, {"role": "user", "content": "email..."}],
 "chosen": [{"role": "assistant", "content": "{...better JSON...}"}],
 "rejected": [{"role": "assistant", "content": "{...worse JSON...}"}]}
```

The model is trained to raise the probability of the chosen response relative to the
rejected one. Everything it should keep doing (valid JSON, right labels) should appear
in both, so the difference between them isolates what you want to change.

## Where pairs come from

- **Human labelling.** Show reviewers two replies and ask which is better. The gold
  standard, but slow.
- **A rubric you can compute.** Rules that catch concrete defects: invalid JSON, wrong
  labels, digits that are not in the email, promises such as "refund" or "guarantee".
- **An LLM judge.** A stronger model compares two replies against written criteria.
  Fast and good at tone, but it has biases (it may prefer longer answers or whichever
  comes first), so you check it against human labels.

Most teams combine them: rules remove obvious failures, a judge or a person breaks
ties on quality.

## Sampling candidates from the SFT model

The most useful pairs come from your own model. Sample several replies per training
email with some randomness, so they differ, then rank them.

```python title="make_pairs.py"
import json, re, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from build_dataset import SYSTEM, valid

BASE, ADAPTER, K = "Qwen/Qwen3-0.6B", "runs/triage-lora/final", 4
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(model, ADAPTER).eval()

PROMISES = re.compile(r"\b(refund(s|ed)?|guarantee[ds]?|compensat\w*|by tomorrow)\b", re.I)

def score(text: str, email: str, gold: dict) -> float:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return -10.0
    if not isinstance(obj, dict) or not valid(obj):
        return -5.0
    s = 2.0 * (obj["category"] == gold["category"]) + 2.0 * (obj["priority"] == gold["priority"])
    invented = set(re.findall(r"\d{3,}", obj["reply"])) - set(re.findall(r"\d{3,}", email))
    s -= 3.0 * len(invented)                            # numbers not in the email
    s -= 2.0 * bool(PROMISES.search(obj["reply"]))      # promises the team cannot keep
    s -= 0.5 * (len(obj["reply"]) > 700)                # rambling
    return s

pairs = []
for line in open("train.jsonl"):
    msgs = json.loads(line)["messages"]
    email, gold = msgs[1]["content"], json.loads(msgs[2]["content"])
    prompt = msgs[:2]
    inputs = tok.apply_chat_template(prompt, add_generation_prompt=True, enable_thinking=False,
                                     return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, do_sample=True, temperature=0.9, top_p=0.95,
                             max_new_tokens=300, num_return_sequences=K)
    cands = tok.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    ranked = sorted(((score(c, email, gold), c) for c in cands), reverse=True)
    (best_s, best), (worst_s, worst) = ranked[0], ranked[-1]
    if best_s - worst_s >= 2.0 and best_s > 0:       # keep clear, useful differences only
        pairs.append({"prompt": prompt,
                      "chosen": [{"role": "assistant", "content": best}],
                      "rejected": [{"role": "assistant", "content": worst}]})

with open("prefs.jsonl", "w", encoding="utf-8") as f:
    for p in pairs:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
print(f"wrote {len(pairs)} pairs")
```

Notes on the design:

- **Temperature 0.9 with top-p 0.95** gives varied candidates without nonsense. With
  greedy decoding all four would be identical.
- **The margin rule** (`best_s - worst_s >= 2.0`) drops pairs whose difference is too
  small to be meaningful, and `best_s > 0` drops pairs where even the best is bad.
  A pair of two bad answers teaches little.
- **The rubric encodes the brief.** Each penalty maps to a rule from module 1: no
  invented numbers, no promises, keep it short. When the brief changes, the rubric
  changes with it.

## Check the pairs

Before training, read 30 random pairs. You should agree with the choice in almost all
of them, and you should be able to say in a few words why the chosen one is better.
Count how many pairs each rule produced. If 90% of pairs exist only because one
candidate broke the JSON, your DPO run will mostly teach JSON validity, which SFT
already handles; you will want more tone and safety pairs from a judge or from people.

Aim for a few hundred to a few thousand pairs. Keep the test set out, exactly as
before; you can run the same script on `val.jsonl` to get a validation split.

## How many pairs, and from which emails

More pairs help only if they are varied. Two hundred pairs from two hundred different
emails teach more than a thousand pairs drawn from fifty emails, because the model sees
the same contexts again and again in the second case. Prefer one pair per email and
cover every category. If an email produces no pair with a clear margin, skip it; it
usually means the SFT model already handles that kind of email well, which is good
news, not a gap to fill.

### Key takeaways

- Preference pairs capture "better" where there is no single right answer.
- Sample candidates from your own SFT model so pairs target its real mistakes.
- Score with rules from your brief, break ties with a checked judge, keep clear margins.
- Read pairs before training; the mix of reasons shapes what DPO learns.
