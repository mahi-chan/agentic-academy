---
title: "Residual connections, LayerNorm and the feed-forward layer"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Explain why deep networks need residual connections, and measure the effect on gradients"
  - "Describe what LayerNorm does and where a pre-norm block applies it"
  - "Build the per-position MLP and combine it with attention into a transformer block"
resources:
  - title: "Deep Residual Learning for Image Recognition"
    url: "https://arxiv.org/abs/1512.03385"
    type: paper
    source: "He et al., 2015"
    note: "The paper that introduced residual connections, for image models first."
  - title: "On Layer Normalization in the Transformer Architecture"
    url: "https://arxiv.org/abs/2002.04745"
    type: paper
    source: "Xiong et al., 2020"
    note: "Why putting LayerNorm before each sub-layer (pre-norm) trains more easily than after it."
videos:
  - youtubeId: "9-Jl0dxWQs8"
    title: "How might LLMs store facts | Deep Learning Chapter 7"
    channel: "3Blue1Brown"
quiz:
  - question: "In a pre-norm transformer block, what is added to the residual stream?"
    options:
      - "The LayerNorm of the stream"
      - "The output of attention (or the MLP) applied to the normalised stream"
      - "The input tokens again"
    answer: 1
    explanation: "x = x + attn(ln1(x)): the sub-layer reads a normalised copy and writes its result back into the unnormalised stream."
  - question: "What does the MLP in a transformer block do that attention does not?"
    options:
      - "It lets positions exchange information"
      - "It processes each position on its own, transforming the information that attention gathered"
      - "It applies the causal mask"
    answer: 1
    explanation: "Attention moves information between positions; the MLP is applied to every position independently. The two alternate: communicate, then compute."
  - question: "In the demo, why is the first-layer gradient of the plain 24-layer stack almost zero?"
    options:
      - "The gradient is multiplied by a small factor at every layer on the way back, so it shrinks exponentially"
      - "The learning rate is too low"
      - "Tanh has no derivative"
    answer: 0
    explanation: "Each small-weight layer scales the gradient down. A residual connection adds an identity path, so the gradient can flow back unchanged."
exercises:
  - title: "Count the parameters by hand"
    prompt: |
      Without running code, work out how many parameters one block has with n_embd = 128:
      the qkv layer, the attention output projection, the two MLP layers and the two
      LayerNorms (each has a gain and a bias per channel). Then check your answer against the
      demo's 198,272. Which part holds the most parameters?
    hint: "A Linear layer from a inputs to b outputs has a × b weights and b biases."
    solution: |
      - qkv: 128 × 384 + 384 = 49,536
      - attention projection: 128 × 128 + 128 = 16,512
      - MLP first layer: 128 × 512 + 512 = 66,048
      - MLP second layer: 512 × 128 + 128 = 65,664
      - two LayerNorms: 2 × (128 + 128) = 512

      The total is 198,272, matching the demo. The MLP holds 131,712 of them, two thirds of
      the block, which is why it is often described as the model's memory. Notice that no
      count depends on the sequence length: attention's cost grows with T, but its parameter
      count does not.
---

Attention lets positions talk. On its own it is not enough: a stack of attention layers
trains badly and has little capacity to transform what it gathers. A transformer block
adds three things around attention: a **feed-forward network** that thinks about each
position on its own, **residual connections** that make deep stacks trainable, and
**LayerNorm** that keeps the numbers at a steady scale. This lesson explains each one with
a small experiment, then assembles the block.

## The residual stream

Picture a vector per position flowing from the embeddings at the bottom to the output
head at the top. Each sub-layer reads that vector, computes something, and **adds** its
result back:

```python title="the heart of model.py's Block"
x = x + self.attn(self.ln1(x))
x = x + self.mlp(self.ln2(x))
```

This running sum is called the **residual stream**. Its great advantage shows up when you
train. The derivative of `x + f(x)` with respect to `x` is `1 + f'(x)`: there is always a
direct path with a derivative of 1. Gradients from the loss can travel down that path to
the earliest layers without being shrunk at every layer on the way.

The demo below makes the difference concrete with two stacks of 24 small layers that
start with small weights, as a fresh network does:

```python title="block_demo.py"
"""Why transformer blocks use residual connections and LayerNorm."""
import torch
import torch.nn as nn

from model import Block, GPTConfig

torch.manual_seed(0)

# 1. LayerNorm: each position's vector gets mean 0 and standard deviation 1
x = 5 + 3 * torch.randn(2, 4, 128)
ln = nn.LayerNorm(128)
y = ln(x)
print(f"before LayerNorm: mean {x.mean():.2f}  std {x.std():.2f}")
print(f"after  LayerNorm: mean {y.mean():.2f}  std {y.std():.2f}")


# 2. Gradient reaching the first layer of a deep stack, with and without residuals
def first_layer_grad(residual: bool, depth: int = 24) -> float:
    layers = nn.ModuleList(nn.Sequential(nn.Linear(64, 64), nn.Tanh()) for _ in range(depth))
    for layer in layers:
        nn.init.normal_(layer[0].weight, std=0.02)
    h = torch.randn(32, 64)
    for layer in layers:
        h = h + layer(h) if residual else layer(h)
    h.pow(2).mean().backward()
    return layers[0][0].weight.grad.norm().item()


print(f"first-layer gradient, plain stack:    {first_layer_grad(False):.2e}")
print(f"first-layer gradient, residual stack: {first_layer_grad(True):.2e}")

# 3. One transformer block keeps the shape and holds about 198k parameters
block = Block(GPTConfig())
x = torch.randn(2, 16, 128)
print("block output shape:", tuple(block(x).shape))
print(f"parameters in one block: {sum(p.numel() for p in block.parameters()):,}")
```

```bash title="terminal"
uv run block_demo.py
```

```text title="output"
before LayerNorm: mean 5.10  std 3.08
after  LayerNorm: mean 0.00  std 1.00
first-layer gradient, plain stack:    6.11e-21
first-layer gradient, residual stack: 1.05e+00
block output shape: (2, 16, 128)
parameters in one block: 198,272
```

The plain stack passes back a gradient of about 10⁻²⁰ to its first layer, which means
that layer would never learn. The residual stack passes back a gradient of about 1. Every
modern deep network, from image classifiers to the largest language models, depends on
this trick.

## LayerNorm

LayerNorm takes each position's vector and rescales it to mean 0 and standard deviation
1, then multiplies by a learned gain and adds a learned bias. The demo shows a vector with
mean 5 and spread 3 coming out with mean 0 and spread 1. Without it, the scale of the
residual stream drifts as layers add to it, and the softmax inside attention, which is
sensitive to scale, behaves differently in deep layers than in shallow ones.

There are two places to put it:

- **Post-norm**, as in the 2017 paper: normalise after adding, `x = ln(x + f(x))`. Every
  path back to the input passes through a normalisation.
- **Pre-norm**, as in GPT-2 and almost everything since: normalise a copy of the stream
  before the sub-layer reads it, `x = x + f(ln(x))`. The stream itself stays a clean sum,
  which keeps the gradient highway open.

Your block uses pre-norm, and the GPT adds one final LayerNorm, `ln_f`, before the output
head, because nothing else normalises the end of the stream.

## The feed-forward layer

After attention has gathered information into each position, the **MLP** transforms it.
It is applied to every position separately and identically:

1. A linear layer widens each 128-dimensional vector to 512 dimensions.
2. A GELU non-linearity, a smooth relative of ReLU, lets the layer compute more than a
   linear function.
3. A second linear layer projects back to 128.

Two thirds of the block's parameters live here: 131,712 of the 198,272 the demo counts.
The video for this lesson explores one popular way to think about these layers: as a
large memory in which the first layer detects patterns and the second writes associated
facts into the residual stream. In a character model, the "facts" are things like "after
`ROME` comes `O`" and "after a newline and a capitalised name comes a colon".

A useful slogan for the whole block: attention is **communication** between positions,
the MLP is **computation** within each position, and the residual stream is the shared
memory they both read from and write to.

## The block

Here are the two classes from `model.py` that form one block:

```python title="model.py (MLP and Block)"
class MLP(nn.Module):
    """A per-position feed-forward network: widen four times, apply GELU, project back."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Communication (attention) followed by computation (MLP), each wrapped in a residual connection."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head, cfg.block_size, cfg.dropout)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # pre-norm: normalise the input to each sub-layer
        x = x + self.mlp(self.ln2(x))
        return x
```

The block's output has the same shape as its input, `(B, T, C)`, so you can stack as many
as you like. Your GPT stacks four. GPT-2 small stacks 12 blocks of width 768, and the
largest models stack around a hundred blocks of width over 10,000. The block itself barely
changes.

## Dropout inside the block

The MLP ends with dropout, and the attention layer drops some attention weights and some
of its output. All three are switched off in evaluation mode. They make the block noisier
to train, and in exchange they are meant to make it better at text it has not seen. In
module 5 you measure whether that trade pays off for MiniBard.
