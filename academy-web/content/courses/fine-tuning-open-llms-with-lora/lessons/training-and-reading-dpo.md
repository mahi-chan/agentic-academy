---
title: "Training and reading DPO"
type: handsOn
estimatedMinutes: 75
objectives:
  - "Explain what the DPO loss optimises and what beta controls"
  - "Train a DPO adapter on top of a merged SFT model with TRL"
  - "Read reward margins and accuracies to judge whether a run is healthy"
resources:
  - title: "TRL documentation: DPO Trainer"
    url: "https://huggingface.co/docs/trl/dpo_trainer"
    type: documentation
    source: "Hugging Face"
    note: "Definitions of every logged reward metric."
exercises:
  - title: "Blind win-rate check"
    prompt: |
      Generate replies for 50 test emails with the SFT model and with the DPO model
      (greedy decoding). For each email, show the two replies to a reviewer (you, a
      friend, or a checked LLM judge) in random order as A and B, and record which is
      better or "tie". Compute the DPO win rate as wins / (wins + losses).
    hint: "Store the random order with each item so you can unblind afterwards."
    solution: |
      ```python
      import random, json
      random.seed(0)
      rows = []
      for email, sft, dpo in zip(emails, sft_replies, dpo_replies):
          flip = random.random() < 0.5
          a, b = (dpo, sft) if flip else (sft, dpo)
          rows.append({"email": email, "A": a, "B": b, "dpo_is": "A" if flip else "B"})
      json.dump(rows, open("blind.json", "w"), indent=2)
      # after review: wins = sum(r["choice"] == r["dpo_is"] for r in rows)
      ```
      The capstone target is a win rate of at least 60% with classification accuracy
      unchanged.
quiz:
  - question: "In TRL's DPO logs, what does rewards/accuracies measure?"
    options:
      - "Classification accuracy on the test set"
      - "The share of pairs where the chosen response's implicit reward is higher than the rejected one's"
      - "The share of valid JSON outputs"
    answer: 1
    explanation: "It is computed on preference pairs from the policy's and reference model's log-probabilities, not on your task labels."
  - question: "rewards/chosen and rewards/rejected are both falling fast, while the margin grows. What should you check?"
    options:
      - "Nothing, this is ideal"
      - "Whether the model is getting worse at producing the chosen outputs too, by running eval.py"
      - "Whether the GPU is overheating"
    answer: 1
    explanation: "DPO can widen the margin by pushing both probabilities down. Always confirm with task metrics that good behaviour was not lost."
videos:
  - youtubeId: "hvGa5Mba4c8"
    title: "Direct Preference Optimization (DPO) explained: Bradley-Terry model, log probabilities, math"
    channel: "Umar Jamil"
---

You have a supervised adapter and a file of preference pairs. Direct Preference
Optimization (DPO) uses them to push the model toward chosen replies and away from
rejected ones, without training a separate reward model or running reinforcement
learning. It is the most widely used preference method for this reason: it is a
single supervised-style training loop.

## What DPO optimises

DPO keeps two models in view: the **policy** being trained and a frozen **reference**,
normally the SFT model you start from. For each pair it computes how much more likely
the policy finds the chosen reply than the reference does, and the same for the
rejected reply. These log-probability ratios, multiplied by a constant `beta`, are
called **implicit rewards**. The loss rewards a larger gap between the chosen and the
rejected implicit reward.

The reference keeps the policy honest. Without it, the easiest way to prefer chosen
over rejected would be to drift into strange text that happens to score well. `beta`
sets how far the policy may move: higher `beta` keeps it closer to the reference.
TRL's default is `0.1`, a good place to start.

## Start from the SFT model

DPO should start from your SFT model, not from the raw base, because the pairs were
sampled from it and it already knows the format. With LoRA the cleanest setup is to
merge the SFT adapter into the base, then train a fresh DPO adapter on top. When you
pass a `peft_config`, TRL uses the model with the adapter disabled as the reference,
so you do not need to load a second copy into memory.

```python title="train_dpo.py"
import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

BASE, SFT_ADAPTER = "Qwen/Qwen3-0.6B", "runs/triage-lora/final"

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, SFT_ADAPTER).merge_and_unload()

prefs = load_dataset("json", data_files={"train": "prefs.jsonl", "val": "prefs_val.jsonl"})

args = DPOConfig(
    output_dir="runs/triage-dpo",
    beta=0.1,
    learning_rate=5e-6,
    num_train_epochs=1,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    lr_scheduler_type="cosine",
    warmup_steps=0.1,
    max_length=1024,
    bf16=True,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=50,
    seed=42,
    report_to="none",
)

trainer = DPOTrainer(
    model=model,
    args=args,
    train_dataset=prefs["train"],
    eval_dataset=prefs["val"],
    processing_class=tok,
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                           target_modules="all-linear", task_type="CAUSAL_LM"),
)
trainer.train()
trainer.save_model("runs/triage-dpo/final")
```

Two settings differ sharply from SFT:

- **Learning rate.** DPO is sensitive. `DPOConfig` defaults to `1e-6` for full
  training; with LoRA, values from about `5e-6` to `5e-5` are common. Start low.
- **One epoch.** Preference data overfits quickly. One epoch over a few hundred pairs
  is usually enough; watch the evaluation metrics before adding more.

Remember that the DPO adapter sits on the merged SFT model. To use it, load the base,
merge the SFT adapter, then attach the DPO adapter, or merge both in sequence and save
a single model, which module 6 covers.

## Reading the logs

TRL logs these metrics for training and evaluation:

- `rewards/chosen`: average implicit reward of chosen replies.
- `rewards/rejected`: the same for rejected replies.
- `rewards/margins`: chosen minus rejected. Should grow.
- `rewards/accuracies`: share of pairs where the chosen reward beats the rejected one.
  At the very first step every reward is zero, so it reads 0; it should then climb
  toward 1.
- `logps/chosen`, `logps/rejected`: raw log-probabilities under the policy.

A healthy run shows the margin growing steadily and accuracies passing 0.7 on the
evaluation pairs. Watch out for two unhealthy patterns:

- **Both rewards collapse.** `rewards/chosen` and `rewards/rejected` both fall fast
  and the margin grows. The model is making the rejected replies unlikely by making
  everything less likely, including good outputs. Lower the learning rate or raise
  `beta`, and check task metrics.
- **Training accuracy near 1.0, evaluation flat.** The model memorised the training
  pairs. Use fewer steps or more varied pairs.

## Prove it helped

DPO metrics are measured on preference pairs, not on your task. After training, run
`eval.py` on the merged SFT plus DPO model and confirm category and priority accuracy
did not drop. Then run the blind win-rate comparison from the exercise: it is the only
measurement that tells you replies actually got better.

If accuracy dropped, the pairs probably included label changes. Rebuild them so the
chosen and rejected candidates share the same labels and differ only in the reply.

### Key takeaways

- DPO raises the chosen reply's probability relative to a frozen reference; `beta`
  limits drift.
- Merge the SFT adapter and train a new DPO adapter on top; TRL uses the adapter-free
  model as reference.
- Use a low learning rate and one epoch; read margins and accuracies.
- Confirm with task metrics and a blind win-rate test.
