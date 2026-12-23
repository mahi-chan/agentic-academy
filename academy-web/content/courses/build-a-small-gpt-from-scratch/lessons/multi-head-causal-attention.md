---
title: "Multi-head causal self-attention in PyTorch"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Implement multi-head causal self-attention as an nn.Module with batched matrix multiplies"
  - "Track tensor shapes through the split into heads and back"
  - "Write a test that proves the layer never uses future positions"
resources:
  - title: "torch.nn.functional.scaled_dot_product_attention"
    url: "https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html"
    type: documentation
    source: "PyTorch"
    note: "The fused, faster version of the same computation, with is_causal=True."
  - title: "nanoGPT model.py"
    url: "https://github.com/karpathy/nanoGPT/blob/master/model.py"
    type: repository
    source: "Andrej Karpathy"
    note: "A reference GPT implementation; compare its CausalSelfAttention with yours."
quiz:
  - question: "With n_embd = 128 and n_head = 4, what is the size of each head?"
    options:
      - "4"
      - "32"
      - "128"
    answer: 1
    explanation: "The embedding is split evenly between the heads: 128 / 4 = 32 channels each, and the heads' outputs are concatenated back to 128."
  - question: "Why does the layer register the mask with register_buffer instead of as a parameter?"
    options:
      - "The mask is fixed: it should move to the GPU and be saved with the model, but never be trained"
      - "Buffers are faster to multiply"
      - "Parameters cannot be boolean"
    answer: 0
    explanation: "A buffer is part of the module's state (it follows .to(device) and appears in state_dict) but the optimizer never sees it."
  - question: "Your test changes positions 5 to 7 of the input. Which outputs must stay exactly the same?"
    options:
      - "Positions 0 to 4"
      - "Positions 5 to 7"
      - "None of them"
    answer: 0
    explanation: "Positions 0 to 4 may only attend to positions 0 to 4, which did not change. If any of them moved, the mask would be leaking the future."
exercises:
  - title: "Check against PyTorch's fused attention"
    prompt: |
      PyTorch has a fused function, `F.scaled_dot_product_attention(q, k, v, is_causal=True)`.
      Copy `CausalSelfAttention` into a new class whose forward pass uses it in place of the
      four lines that compute `att` and `y`, load the original layer's weights into it with
      `load_state_dict`, and check that both give the same output for the same input (with
      dropout 0).
    hint: "The fused function takes q, k and v already split into heads, shape (B, nh, T, hs)."
    solution: |
      ```python title="fused_check.py"
      import torch
      import torch.nn.functional as F
      from attention import CausalSelfAttention

      class FusedAttention(CausalSelfAttention):
          def forward(self, x):
              B, T, C = x.shape
              q, k, v = self.qkv(x).split(C, dim=2)
              hs = C // self.n_head
              q, k, v = (t.view(B, T, self.n_head, hs).transpose(1, 2) for t in (q, k, v))
              y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
              return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))

      torch.manual_seed(0)
      a = CausalSelfAttention(64, 4, 16).eval()
      b = FusedAttention(64, 4, 16).eval()
      b.load_state_dict(a.state_dict())
      x = torch.randn(2, 16, 64)
      print(torch.allclose(a(x), b(x), atol=1e-5))   # True
      ```
      Both agree to within rounding. The fused version is faster and uses less memory because
      it never stores the full T × T matrix, which is why real models use it; writing it out
      once by hand is how you learn what it does.
---

The last lesson computed attention for one sequence with one set of queries, keys and
values. A real layer processes a whole batch at once and runs several attention **heads**
side by side. In this lesson you read the `CausalSelfAttention` module line by line,
following the shapes, and test the one property that must never break: no position may
see the future.

## Why several heads

One head computes one set of attention weights per position. But a position may want
several things at once: the previous character, the start of the current word, the name
of the speaker a few lines up. Multi-head attention splits the embedding into `n_head`
smaller pieces, gives each its own queries, keys and values, and lets each attend
independently. The heads' outputs are concatenated and mixed by one more linear layer.

With `n_embd = 128` and `n_head = 4`, each head works with 32 channels. The cost is about
the same as one head of 128, because the work is split, not repeated.

## The module, shape by shape

Here is the class from `attention.py` again:

```python title="attention.py (CausalSelfAttention)"
class CausalSelfAttention(nn.Module):
    """Multi-head self-attention where each position may only look at itself and earlier positions."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must divide evenly between the heads"
        self.n_head = n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)      # queries, keys and values in one matrix multiply
        self.proj = nn.Linear(n_embd, n_embd)         # mixes the heads back together
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, head_size): every head attends independently
        hs = C // self.n_head
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(hs)          # (B, nh, T, T) affinities
        att = att.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v                                               # weighted sum of values
        y = y.transpose(1, 2).contiguous().view(B, T, C)          # put the heads side by side
        return self.resid_drop(self.proj(y))
```

Follow one batch through `forward` with B = 32, T = 128, C = 128 and 4 heads:

1. `self.qkv(x)` is one linear layer that produces queries, keys and values together:
   `(32, 128, 384)`. One big multiply is faster than three small ones. `.split(C, dim=2)`
   cuts it into three `(32, 128, 128)` tensors.
2. `.view(B, T, n_head, hs).transpose(1, 2)` reshapes each to `(32, 4, 128, 32)`. The head
   dimension now sits next to the batch dimension, so the next multiplies treat every
   (sequence, head) pair as an independent problem.
3. `q @ k.transpose(-2, -1)` gives `(32, 4, 128, 128)`: for each sequence and head, a score
   for every pair of positions. Dividing by √32 keeps them at unit scale.
4. `masked_fill` sets the upper triangle to minus infinity, using the stored mask cropped
   to the current length T. Generation starts with short sequences, so the crop matters.
5. Softmax along the last dimension turns each row into weights that sum to one.
   Dropout on the weights randomly blocks some connections during training.
6. `att @ v` gives `(32, 4, 128, 32)`, the weighted sum of values for each head.
7. `transpose(1, 2).contiguous().view(B, T, C)` puts the heads side by side again:
   `(32, 128, 128)`. `.contiguous()` is needed because `view` requires memory laid out in
   order, and the transpose only changed how the memory is read.
8. `self.proj` mixes information across heads, and dropout follows.

The output has the same shape as the input. That is what lets you stack attention layers
and add them to a residual stream in the next module.

## Buffers versus parameters

The causal mask is not learned, but it must move to the GPU with the model and be saved
with it. `register_buffer` does exactly that. The optimizer only sees `.parameters()`, so
the mask is never changed by training.

## Testing that nothing leaks

A mask bug does not crash. A model that can see the next character learns to copy it,
reaches a training loss near zero, and then generates garbage, because at generation time
the next character does not exist yet. So test the property directly, which the last part
of the demo in the previous lesson does:

```python title="the no-look-ahead test"
y = attn(x)
x2 = x.clone()
x2[:, 5:, :] = torch.randn(2, 3, 16)        # change only positions 5, 6 and 7
y2 = attn(x2)
assert torch.allclose(y[:, :5], y2[:, :5])  # positions 0 to 4 must not notice
```

If the output at any position before 5 changes when only later positions change,
information is flowing backwards in time. Try deleting the `masked_fill` line and run the
demo again: the test prints `False`. Keep this test; it is part of your milestone.

Note what the test does not check: positions 5 to 7 should change, and they do. Attention
is supposed to use the present and the past.

## Fused attention

PyTorch 2 ships `F.scaled_dot_product_attention`, which does steps 3 to 6 in one call and
never stores the 128 × 128 score matrix, which saves memory on long sequences. The
exercise has you swap it in and show the results match. Large models always use a fused
version; you write the long form once so you know what it computes.

## A note on dropout

Dropout randomly zeroes a fraction of values during training and scales up the rest, so
the model cannot lean too hard on any single connection. It is a guard against
overfitting, and it is switched off by `model.eval()`. Whether it helps depends on how
close the model is to overfitting. In module 5 you measure it on MiniBard, and the answer
may surprise you.
