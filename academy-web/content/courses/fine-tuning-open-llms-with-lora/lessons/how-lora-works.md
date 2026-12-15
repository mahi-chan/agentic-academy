---
title: "How LoRA works"
type: concept
estimatedMinutes: 50
objectives:
  - "Explain the low-rank update W + BA and why B starts at zero"
  - "Compute how many parameters a LoRA adapter trains"
  - "Describe what rank, alpha and target modules control"
resources:
  - title: "PEFT documentation: LoRA"
    url: "https://huggingface.co/docs/peft/main/en/developer_guides/lora"
    type: documentation
    source: "Hugging Face"
    note: "Initialization options, target modules and merging, with code."
  - title: "QLoRA: Efficient Finetuning of Quantized LLMs"
    url: "https://arxiv.org/abs/2305.14314"
    type: paper
    source: "Dettmers et al., 2023"
    note: "Shows that adapting all linear layers matters more than a large rank."
exercises:
  - title: "Count the trainable parameters"
    prompt: |
      A projection layer has a weight of shape 4096 x 4096. You attach a LoRA adapter
      with rank r = 16. How many parameters does the adapter train, and what fraction
      of the layer's original parameters is that? Repeat for r = 64.
    hint: "A has shape r x 4096 and B has shape 4096 x r."
    solution: |
      Original: 4096 * 4096 = 16,777,216.
      r = 16: 16 * 4096 + 4096 * 16 = 131,072, which is about 0.78%.
      r = 64: 524,288, about 3.1%.
quiz:
  - question: "Why is LoRA's B matrix initialised to zero?"
    options:
      - "To save memory"
      - "So the adapted model starts out identical to the base model"
      - "Because A is already random so B must be too"
    answer: 1
    explanation: "With B = 0 the product BA is zero, so training begins from exactly the base model's behaviour."
  - question: "After training, you merge a LoRA adapter into its base weights. What happens to inference speed?"
    options:
      - "It is the same as the base model, because the update is folded into W"
      - "It is slower, because two extra matrices are multiplied"
      - "It is faster than the base model"
    answer: 0
    explanation: "Merging computes W + (alpha/r)·BA once, so the merged model has the same shape and cost as the original."
videos:
  - youtubeId: "t509sv5MT0w"
    title: "LoRA explained (and a bit about precision and quantization)"
    channel: "DeepFindr"
  - youtubeId: "PXWYUTMt-AU"
    title: "LoRA: Low-Rank Adaptation of Large Language Models - Explained visually + PyTorch code from scratch"
    channel: "Umar Jamil"
---

Full fine-tuning updates every weight of a model. For a 4-billion parameter model in
16-bit precision that means 8 GB of weights, plus gradients, plus optimizer state
(Adam keeps two extra values per weight), which quickly needs 40 GB or more of GPU
memory. LoRA, short for Low-Rank Adaptation, sidesteps most of this. It is the method
you will use in every lab, so it is worth understanding properly.

## The core idea

Take one linear layer with weight matrix `W` of shape `d_out x d_in`. Fine-tuning
would learn a change `ΔW` of the same shape. The LoRA paper's observation is that
useful changes for a new task tend to have low intrinsic rank: they can be
approximated by the product of two thin matrices.

So LoRA freezes `W` and learns:

- `A`, shape `r x d_in`
- `B`, shape `d_out x r`

with `r` small (8, 16, 32 or 64). The layer's output becomes:

`h = W x + (alpha / r) · B A x`

Only `A` and `B` receive gradients. `W` stays frozen, so you need no gradients or
optimizer state for it. That is where the memory savings come from.

Two details matter:

- **`B` starts at zero.** `A` is initialised randomly and `B` to zeros, so `BA = 0` at
  the start and the adapted model behaves exactly like the base model on step one.
  Training only moves it away from there as far as the data demands.
- **`alpha / r` is a scale.** `lora_alpha` controls how strongly the update is applied.
  A common habit is `lora_alpha = 2 * r`. If you change `r`, keeping this ratio keeps
  the effective learning rate roughly comparable.

## A LoRA layer in twenty lines

The library does this for you, but writing it once removes the mystery:

```python title="lora_layer.py"
import torch
import torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False          # freeze the original weight
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)

layer = LoRALinear(nn.Linear(4096, 4096), r=16, alpha=32)
trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
total = sum(p.numel() for p in layer.parameters())
print(f"trainable {trainable:,} of {total:,} ({trainable / total:.2%})")

x = torch.randn(2, 4096)
assert torch.allclose(layer(x), layer.base(x))   # B = 0, so no change yet
```

Running it prints that about 0.8% of the layer's parameters are trainable, and the
assertion confirms that the adapter changes nothing until it is trained.

## Which layers to adapt

A transformer block contains several linear layers: the attention projections
(`q_proj`, `k_proj`, `v_proj`, `o_proj`) and the MLP projections (`gate_proj`,
`up_proj`, `down_proj` in Qwen and Llama style models). The original LoRA paper
adapted only the query and value projections. The QLoRA paper later found that
adapting **all linear layers** was what closed the gap with full fine-tuning, more than
increasing the rank. In PEFT you write `target_modules="all-linear"` and it finds them
for you, skipping the output head.

## Merged or separate

After training you can keep the adapter separate or merge it:

- **Separate.** The adapter file is small (tens of megabytes for a small model). One
  base model in memory can serve many adapters, one per customer or task. vLLM
  supports this directly, as you will see in the last module.
- **Merged.** You compute `W + (alpha/r)·BA` once and save a normal model. It runs at
  exactly the base model's speed and works with any tool that loads a regular
  checkpoint.

## What LoRA does not change

LoRA reduces the memory for gradients and optimizer state. It does not shrink the base
weights themselves, which still have to sit in GPU memory during training. That is the
problem QLoRA solves by storing the frozen base in 4-bit precision; you will do that
in module 3.

LoRA also does not make bad data good. With fewer trainable parameters it is a little
harder to overfit than full fine-tuning, but a few hundred wrong examples will still
teach wrong behaviour. The next module is about data for that reason.

### Key takeaways

- LoRA learns a low-rank update `BA` beside a frozen weight `W`.
- `B` starts at zero, so training begins from the base model's behaviour.
- `r` sets capacity, `alpha / r` sets strength; adapt all linear layers.
- Merge for simplicity and speed; keep adapters separate to serve many from one base.
