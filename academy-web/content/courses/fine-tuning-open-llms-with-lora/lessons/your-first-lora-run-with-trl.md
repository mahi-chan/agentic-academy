---
title: "Your first LoRA run with TRL"
type: handsOn
estimatedMinutes: 75
objectives:
  - "Configure SFTConfig and LoraConfig for a small chat model"
  - "Train, evaluate and save a LoRA adapter with SFTTrainer"
  - "Load the adapter for inference and compare it with the base model"
resources:
  - title: "TRL documentation: SFT Trainer"
    url: "https://huggingface.co/docs/trl/sft_trainer"
    type: documentation
    source: "Hugging Face"
    note: "Every SFTConfig field with its default."
  - title: "PEFT documentation: LoRA"
    url: "https://huggingface.co/docs/peft/main/en/developer_guides/lora"
    type: documentation
    source: "Hugging Face"
    note: "LoraConfig reference and loading adapters."
exercises:
  - title: "Ten-minute smoke test"
    prompt: |
      Before the full run, train for max_steps=20 on 64 examples with eval_steps=10.
      Confirm that the loss falls, the adapter saves, and predict.py runs end to end.
      Write down how long one step takes so you can estimate the full run.
    hint: "Pass max_steps in SFTConfig; it overrides num_train_epochs."
    solution: |
      ```python
      args = SFTConfig(..., max_steps=20, eval_steps=10, save_strategy="no")
      trainer = SFTTrainer(model=MODEL, args=args,
                           train_dataset=train.select(range(64)),
                           eval_dataset=val.select(range(32)),
                           peft_config=peft_config)
      ```
      Multiply seconds per step by (examples / effective batch size) * epochs to estimate
      the full run.
quiz:
  - question: "With per_device_train_batch_size=4 and gradient_accumulation_steps=4 on one GPU, how many examples contribute to each optimizer step?"
    options:
      - "4"
      - "8"
      - "16"
    answer: 2
    explanation: "Gradients from 4 micro-batches of 4 are summed before each update, so the effective batch is 16."
---

Time to train. In this lesson you fine-tune Qwen3-0.6B on the triage dataset with
LoRA, using TRL's `SFTTrainer`. The full run takes well under an hour on a single
16 GB GPU. The same script works for larger models with more memory, or with the
QLoRA changes in the next lesson.

## Set up the environment

Create a fresh virtual environment and install the current releases. At the time of
writing these are Transformers 5.x, TRL 1.x and PEFT 0.22; the code below uses only
stable APIs.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -U torch transformers trl peft datasets accelerate
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line should print `True` and your GPU's name. If it prints `False`, fix the
CUDA install before going further; training a 0.6B model on CPU is not practical.

## The training script

```python title="train_sft.py"
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

MODEL = "Qwen/Qwen3-0.6B"

data = load_dataset("json", data_files={"train": "train.jsonl", "val": "val.jsonl"})

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

args = SFTConfig(
    output_dir="runs/triage-lora",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=0.03,
    max_length=1024,
    assistant_only_loss=True,
    bf16=True,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=50,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    seed=42,
    report_to="none",
    model_init_kwargs={"dtype": "bfloat16"},
)

trainer = SFTTrainer(
    model=MODEL,
    args=args,
    train_dataset=data["train"],
    eval_dataset=data["val"],
    peft_config=peft_config,
)
trainer.model.print_trainable_parameters()
trainer.train()
trainer.save_model("runs/triage-lora/final")
```

Run it with `python train_sft.py`. Here is what each block does and why.

**Model as a string.** `SFTTrainer` loads the model for you and passes
`model_init_kwargs` to `from_pretrained`. Be explicit about the dtype: when TRL loads
the model from a string and you do not set `dtype`, it uses float32, which doubles
memory compared with bfloat16.

**LoraConfig.** Rank 16 with alpha 32 on all linear layers is a strong default for a
narrow task. `print_trainable_parameters()` should report that well under 5% of
parameters are trainable.

**Learning rate.** `SFTConfig` defaults to `2e-5`, a value chosen for full
fine-tuning. LoRA adapters need a much higher rate; `1e-4` to `2e-4` is the usual
range. Forgetting this is the most common reason a first LoRA run "does nothing".

**Effective batch size.** 4 examples per step times 4 accumulation steps gives 16
examples per update. Accumulation lets you use a large effective batch on a small GPU.

**Warmup.** In current Transformers, `warmup_steps` accepts a float below 1, read as a
fraction of total steps. The older `warmup_ratio` argument was removed, so tutorials
that use it will fail with an unexpected-keyword error.

**Evaluation and checkpoints.** Evaluating every 50 steps on the validation set gives
you a curve to read. `load_best_model_at_end` restores the checkpoint with the lowest
validation loss, which guards against the last epoch overfitting.

**Gradient checkpointing** is on by default in `SFTConfig`. It trades some speed for a
large memory saving. Leave it on unless you have memory to spare.

## Read the logs

Every 10 steps you get a line with `loss`, `grad_norm` and `learning_rate`; every 50
steps, `eval_loss` and `eval_mean_token_accuracy`. A healthy first run shows training
loss dropping fast in the first epoch and then flattening, and validation loss
following it down. Module 3's last lesson covers what to do when it does not.

## Try the adapter

`save_model` writes only the adapter: a small `adapter_model.safetensors` and its
config. To use it, load the base model and attach the adapter:

```python title="predict.py"
import json, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE, ADAPTER = "Qwen/Qwen3-0.6B", "runs/triage-lora/final"
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(model, ADAPTER).eval()

def triage(system: str, email: str) -> str:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": email}]
    inputs = tok.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False,
        return_tensors="pt", return_dict=True,
    ).to(model.device)
    out = model.generate(**inputs, max_new_tokens=300, do_sample=False)
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

first = json.loads(open("val.jsonl").readline())["messages"]
print(triage(first[0]["content"], first[1]["content"]))
with model.disable_adapter():
    print(triage(first[0]["content"], first[1]["content"]))
```

The `disable_adapter()` context manager runs the same model without the adapter, so
you can compare base and fine-tuned outputs side by side without loading two models.
Greedy decoding (`do_sample=False`) keeps outputs deterministic, which is what you
want for a classifier and for repeatable evaluation.

## When the first run goes wrong

Three problems account for most failed first runs. If the loss barely moves, check the
learning rate first: the default `2e-5` is too low for LoRA. If you run out of memory,
lower `per_device_train_batch_size` and raise `gradient_accumulation_steps` by the same
factor, so the effective batch stays at 16; if that is not enough, move to QLoRA in the
next lesson. If the adapter produces text that never ends, the end-of-turn token was
probably not trained: rerun `inspect_masking.py` from the previous lesson and confirm
that the decoded loss tokens end with the marker. Write down each fix in your project
notes, because you will meet the same problems again on bigger models.

### Key takeaways

- `SFTTrainer` plus a `LoraConfig` is a complete fine-tuning setup in about 40 lines.
- Raise the learning rate to around `2e-4` for LoRA; the default is for full training.
- Set `dtype` explicitly and use `warmup_steps` as a fraction instead of `warmup_ratio`.
- Saved adapters are small; load them onto the base model with `PeftModel`.
