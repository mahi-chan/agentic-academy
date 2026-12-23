---
title: "Self-attention as data-dependent averaging"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Compute a running average of past tokens with a lower-triangular matrix multiply"
  - "Show that a masked softmax produces the same weights, and why that makes the weights learnable"
  - "Explain queries, keys and values, and why scores are divided by the square root of the head size"
resources:
  - title: "The Illustrated Transformer"
    url: "https://jalammar.github.io/illustrated-transformer/"
    type: article
    source: "Jay Alammar"
    note: "Step-by-step diagrams of queries, keys, values and multi-head attention."
  - title: "Attention Is All You Need, section 3.2"
    url: "https://arxiv.org/abs/1706.03762"
    type: paper
    source: "Vaswani et al., 2017"
    note: "Scaled dot-product attention in half a page, including the square-root scaling."
videos:
  - youtubeId: "eMlx5fFNoYc"
    title: "Attention in transformers, step-by-step | Deep Learning Chapter 6"
    channel: "3Blue1Brown"
quiz:
  - question: "Why is the lower triangle of the attention matrix kept and the upper triangle masked?"
    options:
      - "To save memory"
      - "So that each position can only use itself and earlier positions, never the future token it is trying to predict"
      - "Because softmax only works on triangles"
    answer: 1
    explanation: "Position t predicts token t+1. If it could see later positions, training would be trivially easy and generation, where the future does not exist yet, would fail."
  - question: "In attention, what does the dot product of a query and a key measure?"
    options:
      - "How much the earlier token should contribute to this position's output"
      - "The distance between two positions in the text"
      - "The loss of the model"
    answer: 0
    explanation: "A large query·key score means 'this earlier token has what I am looking for', so after softmax it gets a large weight in the average of values."
exercises:
  - title: "Why scale by the square root?"
    prompt: |
      Make queries and keys of shape (1000, 64) from torch.randn. Compute their dot products
      with and without dividing by sqrt(64), and print the standard deviation of each. Then
      apply softmax to one row of 8 scores from each version and compare the largest
      weight. What would unscaled scores do to the gradients?
    hint: "The dot product of two random 64-dimensional vectors is a sum of 64 products."
    solution: |
      ```python title="scale_check.py"
      import torch
      torch.manual_seed(0)
      q, k = torch.randn(1000, 64), torch.randn(1000, 64)
      raw = (q * k).sum(dim=1)
      print(raw.std().item(), (raw / 8).std().item())          # about 8 and about 1
      row = raw[:8]
      print(row.softmax(0).max().item(), (row / 8).softmax(0).max().item())
      ```
      The unscaled scores have a standard deviation of about 8, the scaled ones about 1.
      With seed 0, softmax of the unscaled row puts about 0.73 of the weight on one of the 8
      positions, while the scaled row's largest weight is about 0.20. Longer rows and bigger
      head sizes push the unscaled version even closer to a one-hot vector, and a near
      one-hot softmax has gradients close to zero, so attention would barely learn at the
      start of training.
---

The bigram model failed because each position sees only itself. The fix is to let each
position collect information from the positions before it. The simplest way to collect
is to average. Self-attention is averaging where the model learns, for each position,
**which** earlier positions deserve weight. This lesson builds that idea in three small
steps, using the first half of `attention.py`.

## Step 1: averaging the past with a matrix multiply

Suppose each of 4 positions holds a number: 1, 2, 3, 4. You want position t to hold the
mean of positions 0 to t: 1, 1.5, 2, 2.5. A loop would work, but a matrix multiply does
it for every position at once. Take a lower-triangular matrix of ones, divide each row by
its sum, and multiply. Row t has weight 1/(t+1) on each of the first t+1 positions and
zero on the rest.

That zero above the diagonal is the most important detail in a GPT: it means a position
cannot use the future. It is called the **causal mask**.

## Step 2: the same weights from a masked softmax

Now write the weights differently. Start with a matrix of scores, all zero. Set every
score above the diagonal to minus infinity. Apply softmax along each row. Because
e^(−∞) = 0, the masked positions get zero weight, and the remaining equal scores share the
weight equally: exactly the averaging matrix from step 1.

Why bother? Because the scores no longer have to be zero. If the model can compute a
score for each pair of positions, softmax turns those scores into weights that are still
causal and still sum to one, but now favour whatever earlier tokens matter.

Here is the demo, which also previews the full attention module of the next lesson:

```python title="attention.py"
"""Causal self-attention, written out step by step and then as a module."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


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


def demo() -> None:
    torch.manual_seed(1337)
    T = 4
    # 1. Averaging the past with a lower-triangular matrix
    x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    weights = torch.tril(torch.ones(T, T))
    weights = weights / weights.sum(dim=1, keepdim=True)
    print("averaging weights:\n", weights)
    print("running mean of x:", (weights @ x).squeeze().tolist())

    # 2. The same weights from a masked softmax
    scores = torch.zeros(T, T).masked_fill(torch.tril(torch.ones(T, T)) == 0, float("-inf"))
    print("softmax of masked zeros equals the averaging weights:",
          torch.allclose(F.softmax(scores, dim=-1), weights))

    # 3. A real attention layer keeps the shape and never looks ahead
    attn = CausalSelfAttention(n_embd=16, n_head=4, block_size=8)
    x = torch.randn(2, 8, 16)
    y = attn(x)
    x2 = x.clone()
    x2[:, 5:, :] = torch.randn(2, 3, 16)                          # change only the future
    y2 = attn(x2)
    print("output shape:", tuple(y.shape))
    print("positions 0-4 unchanged when the future changes:", torch.allclose(y[:, :5], y2[:, :5]))


if __name__ == "__main__":
    demo()
```

```bash title="terminal"
uv run attention.py
```

```text title="output"
averaging weights:
 tensor([[1.0000, 0.0000, 0.0000, 0.0000],
        [0.5000, 0.5000, 0.0000, 0.0000],
        [0.3333, 0.3333, 0.3333, 0.0000],
        [0.2500, 0.2500, 0.2500, 0.2500]])
running mean of x: [1.0, 1.5, 2.0, 2.5]
softmax of masked zeros equals the averaging weights: True
output shape: (2, 8, 16)
positions 0-4 unchanged when the future changes: True
```

The first two results confirm steps 1 and 2. The last two belong to the next lesson.

## Step 3: queries, keys and values

Where do the scores come from? Each position's vector `x` (its token embedding, later
also its position) is projected three ways by learned linear layers:

- The **query** says what this position is looking for. A vowel after "th" might be
  looking for evidence of which word is being spelled.
- The **key** says what this position offers to anyone looking.
- The **value** is what this position actually passes on if it is chosen.

The score between position t and an earlier position s is the dot product of t's query
and s's key. A high score means "s has what t wants". After masking and softmax, t's
output is the weighted sum of the values of positions 0 to t.

In matrix form, for a whole sequence at once:

```python title="the core of attention"
scores = q @ k.transpose(-2, -1) / math.sqrt(head_size)   # (T, T)
scores = scores.masked_fill(~causal_mask, float("-inf"))
weights = scores.softmax(dim=-1)
out = weights @ v                                          # (T, head_size)
```

Nothing in this computation knows about language. The projections are learned, and
training discovers which queries and keys are useful for predicting the next character.

## Why divide by the square root of the head size

If queries and keys have unit variance and length 64, their dot product is a sum of 64
products and has variance 64, a standard deviation of 8. Softmax of numbers that large is
almost one-hot: one position gets nearly all the weight and the rest get none, and
gradients through a nearly one-hot softmax are nearly zero. Dividing by √64 = 8 brings the
scores back to unit variance, so attention starts out soft and can learn. The exercise
lets you see this with real numbers.

## Attention is communication

A good mental model: the positions in a sequence are nodes in a graph, each with an edge
from every earlier node and from itself. Attention is one round of message passing along
those edges, where each node decides how much to listen to each neighbour. Positions do
not otherwise know where they are; in module 4 you add position embeddings so that "the
character just before me" is something a query can ask for.

The video for this lesson animates queries, keys and values on real words, and is the
clearest picture of what the dot products mean. Watch it before the next lesson, where
you turn this into a multi-head module and prove that it never looks ahead.
