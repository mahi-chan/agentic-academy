---
title: "QLoRA on a single GPU"
type: handsOn
estimatedMinutes: 70
objectives:
  - "Explain what 4-bit NF4 quantization and double quantization save"
  - "Train a LoRA adapter on a 4-bit base model with SFTTrainer"
  - "Estimate GPU memory for a model size and choose LoRA or QLoRA"
resources:
  - title: "QLoRA: Efficient Finetuning of Quantized LLMs"
    url: "https://arxiv.org/abs/2305.14314"
    type: paper
    source: "Dettmers et al., 2023"
    note: "Sections 3 and 4 explain NF4, double quantization and paged optimizers."
  - title: "TRL documentation: SFT Trainer"
    url: "https://huggingface.co/docs/trl/sft_trainer"
    type: documentation
    source: "Hugging Face"
    note: "Documents the quantization_config argument used here."
quiz:
  - question: "In QLoRA, which weights are stored in 4-bit precision?"
    options:
      - "The LoRA adapter matrices A and B"
      - "The frozen base model weights"
      - "The optimizer state"
    answer: 1
    explanation: "The frozen base is quantized to NF4. The adapters train in higher precision, and computation runs in the compute dtype."
  - question: "Your GPU is a T4, which has no bfloat16 support. What should you change?"
    options:
      - "Use bnb_4bit_compute_dtype=torch.float16 and fp16=True instead of bf16"
      - "Switch off LoRA"
      - "Nothing, bfloat16 is emulated at full speed"
    answer: 0
    explanation: "T4s run float16 natively. Mixed bfloat16 settings either fail or fall back to slow paths."
videos:
  - youtubeId: "G8mn5SVgThA"
    title: "QLoRA: Efficient Finetuning of Quantized LLMs"
    channel: "UW Information Technology"
---

LoRA removed the memory cost of gradients and optimizer state for the base model, but
the base weights themselves still sit in GPU memory. In bfloat16 every parameter takes
2 bytes, so a 4B model needs about 8 GB just to load, and an 8B model about 16 GB,
before activations. QLoRA stores the frozen base in 4 bits instead, cutting that by
roughly four, and trains LoRA adapters on top. It is how people fine-tune 7B to 14B
models on a single consumer GPU.

## What QLoRA actually does

Three ideas from the QLoRA paper do the work:

- **NF4 quantization.** Weights of a trained network are roughly normally distributed.
  NormalFloat4 is a 4-bit data type whose 16 levels are placed to suit that
  distribution, so it loses less information than plain 4-bit integers.
- **Double quantization.** Quantization stores a scale constant for every block of
  weights. Double quantization quantizes those constants too, saving a little more
  memory per parameter.
- **Compute in higher precision.** Weights are stored in NF4 but de-quantized on the
  fly to the compute dtype (bfloat16 or float16) for each matrix multiplication. The
  LoRA adapters are ordinary trainable weights in that higher precision.

Because the base is frozen, quantization error is never "trained into" it. The
adapters learn to work with the quantized base, and the paper showed this matches
16-bit LoRA quality on its benchmarks.

## A memory estimate you can do in your head

For training with LoRA, a rough budget is:

| Part | LoRA (bf16 base) | QLoRA (4-bit base) |
|---|---|---|
| Base weights | 2 bytes x params | about 0.55 bytes x params |
| Adapters + optimizer | small (adapters are ~1% of params) | small |
| Activations | depends on batch and length | same |

So a 4B model needs about 8 GB of base weights with LoRA and a little over 2 GB with
QLoRA. Activations for batch size 4 and 1,024 tokens with gradient checkpointing add a
few GB. That is why QLoRA on a 4B model fits comfortably on a 16 GB card, and an 8B
model fits on 24 GB.

QLoRA is slower per step than plain LoRA, because of the de-quantization work. If the
bf16 model fits, plain LoRA is usually the faster choice. Use QLoRA when it does not.

## Install bitsandbytes

4-bit loading uses the `bitsandbytes` library. It is best supported on NVIDIA GPUs.

```bash
pip install -U bitsandbytes
python -c "import bitsandbytes as bnb; print(bnb.__version__)"
```

## The QLoRA training script

You will scale the triage model up to Qwen3-4B-Instruct-2507, a 4B instruction model
in non-thinking style. Only the model loading changes from the previous lesson.

```python title="train_qlora.py"
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
data = load_dataset("json", data_files={"train": "train.jsonl", "val": "val.jsonl"})

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,   # torch.float16 on a T4
)

peft_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules="all-linear", task_type="CAUSAL_LM",
)

args = SFTConfig(
    output_dir="runs/triage-qlora-4b",
    num_train_epochs=2,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=0.03,
    max_length=1024,
    assistant_only_loss=True,
    bf16=True,                                # fp16=True on a T4
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=50,
    save_total_limit=2,
    seed=42,
    report_to="none",
    model_init_kwargs={"dtype": torch.bfloat16},
)

trainer = SFTTrainer(
    model=MODEL,
    args=args,
    train_dataset=data["train"],
    eval_dataset=data["val"],
    peft_config=peft_config,
    quantization_config=bnb_config,
)
trainer.model.print_trainable_parameters()
trainer.train()
trainer.save_model("runs/triage-qlora-4b/final")
print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
```

Current TRL accepts `quantization_config` directly in `SFTTrainer`; it is used when
the trainer loads the model from a string and combined with `peft_config` for QLoRA.
Older tutorials load the quantized model themselves and call
`prepare_model_for_kbit_training`; that still works, but you no longer need it.

The batch is smaller per device (2) and accumulation larger (8), keeping the effective
batch at 16 while lowering activation memory. The last line prints peak memory so you
can compare it with your estimate.

## Using the QLoRA adapter

The saved adapter was trained against the 4-bit base. For the closest match, load the
base in 4-bit with the same `BitsAndBytesConfig` when you run inference with the
unmerged adapter. When you later merge for deployment (module 6), merge into the
bf16 base; the small difference from quantization is usually negligible, but always
re-run your evaluation after merging rather than assuming it.

## Common failure modes

- **Out of memory at the first step.** Lower `per_device_train_batch_size` to 1, raise
  accumulation, or cut `max_length` after checking your longest example.
- **Loss is NaN.** Usually float16 overflow on older GPUs. Lower the learning rate or
  try `max_grad_norm=0.3`.
- **Very slow steps.** Check that the GPU is used at all (`nvidia-smi`), and that you
  are not on a CPU-only build of PyTorch.

### Key takeaways

- QLoRA stores the frozen base in 4-bit NF4 and trains bf16 or fp16 adapters on top.
- It cuts base-weight memory about four times at some cost in speed.
- In current TRL, pass `quantization_config` with `peft_config` to `SFTTrainer`.
- Re-evaluate after any change in precision, including merging.
