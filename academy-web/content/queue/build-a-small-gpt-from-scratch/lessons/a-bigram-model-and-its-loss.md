---
title: "A bigram language model and its training loop"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Build a bigram language model as an nn.Module with an embedding table"
  - "Compute cross-entropy loss on (B, T, V) logits and train with AdamW"
  - "Estimate train and validation loss reliably and generate text from the model"
resources:
  - title: "torch.nn.functional.cross_entropy"
    url: "https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html"
    type: documentation
    source: "PyTorch"
    note: "Why logits must be reshaped to (N, V) and targets to (N,)."
  - title: "torch.nn.Embedding"
    url: "https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html"
    type: documentation
    source: "PyTorch"
    note: "A lookup table from integer ids to learned vectors."
videos:
  - youtubeId: "PaCmpygFfXo"
    title: "The spelled-out intro to language modeling: building makemore"
    channel: "Andrej Karpathy"
quiz:
  - question: "Why does the bigram model start with a loss of about 4.7, above the uniform guess of 4.17?"
    options:
      - "Because the code has a bug"
      - "Because its random initial logits are confidently wrong in places, which is worse than spreading probability evenly"
      - "Because the validation set is harder"
    answer: 1
    explanation: "nn.Embedding initialises with standard normal values, so some wrong characters get high scores. In module 4 the GPT uses a small initialisation and starts close to 4.17."
  - question: "What is the main limit of a bigram model?"
    options:
      - "It can only see the current character when predicting the next one"
      - "It cannot be trained with gradient descent"
      - "It needs a GPU"
    answer: 0
    explanation: "Its prediction depends only on the last character, so 'the q' and 'Iraq' give the same prediction after 'q'. Attention removes this limit."
exercises:
  - title: "Count instead of learn"
    prompt: |
      A bigram model can also be built by counting. Count how often each character follows
      each other character in the training split, turn each row of counts into
      probabilities (add 1 to every count first), and compute the average negative log
      probability of the validation split. Compare it with the trained model's validation
      loss.
    hint: "Build a 65 × 65 tensor of counts with a loop or with torch.bincount on a × 65 + b."
    solution: |
      ```python title="count_bigram.py"
      import torch
      from data import load_splits

      train, val, tok = load_splits()
      V = tok.vocab_size
      counts = torch.bincount(train[:-1] * V + train[1:], minlength=V * V).view(V, V).float()
      probs = (counts + 1) / (counts + 1).sum(dim=1, keepdim=True)
      nll = -probs[val[:-1], val[1:]].log().mean()
      print(f"counting bigram val loss: {nll:.3f}")
      ```
      The counting model scores 2.482 on the whole validation split, the same as the trained
      model's estimate of about 2.48. Counting finds the best possible bigram table directly,
      so this shows that 3,000 AdamW steps have already reached it. The two are the same
      model; the gradient version is worth having because it extends to models that cannot
      be counted.
---

You now have batches and a training loop pattern. Time to train a real language model on
Shakespeare. It is the simplest one possible: a **bigram** model, which predicts the next
character from the current character alone. It writes nonsense, but it gives you the full
pipeline, a loss to beat and the `generate` method that the GPT will reuse.

## A table of next-character scores

A bigram model is a 65 × 65 table. Row `i` holds the logits for the character that comes
after character `i`. In PyTorch, a learned lookup table is an `nn.Embedding`: give it a
tensor of ids of shape `(B, T)` and it returns the matching rows, shape `(B, T, 65)`.
Those rows are already logits over the next character, so the forward pass is a single
lookup.

## Cross-entropy on three dimensions

`F.cross_entropy` expects logits of shape `(N, V)` and targets of shape `(N,)`. Our logits
are `(B, T, V)`, so we flatten the batch and time dimensions together: every position of
every chunk becomes one row. This reshaping appears again in the GPT unchanged.

## Generating

`generate` repeats the loop from the first lesson: run the model, take the logits at the
last position, softmax them into probabilities, sample one character with
`torch.multinomial`, append it and repeat. The bigram model only looks at the last
character, but `generate` passes the whole sequence anyway, so the same method works for
the GPT later.

## Estimating the loss properly

The loss of one batch is noisy. To compare models you average it over many batches, with
the model in evaluation mode and gradients turned off. `estimate_loss` does that for the
training and validation splits; the training script in module 5 imports it from here.
`model.eval()` matters once the model has dropout, which behaves differently in training.

Here is the whole file:

```python title="bigram.py"
"""A bigram language model: the next character depends only on the current one."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import get_batch, load_splits


class BigramLM(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        # Row i holds the logits (unnormalised scores) for the character after character i.
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)                      # (B, T, vocab)
        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


@torch.no_grad()
def estimate_loss(model, splits: dict, block_size: int, batch_size: int, iters: int = 50) -> dict:
    """Average the loss over several random batches so the number is not noisy."""
    model.eval()
    out = {}
    for name, ids in splits.items():
        losses = torch.zeros(iters)
        for k in range(iters):
            x, y = get_batch(ids, block_size, batch_size)
            x, y = x.to(next(model.parameters()).device), y.to(next(model.parameters()).device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main() -> None:
    torch.manual_seed(1337)
    train, val, tok = load_splits()
    model = BigramLM(tok.vocab_size)
    print(f"uniform guess loss: {math.log(tok.vocab_size):.3f}")
    print("before training:", {k: round(v, 3) for k, v in estimate_loss(model, {"train": train, "val": val}, 8, 32).items()})

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for step in range(3000):
        x, y = get_batch(train, block_size=8, batch_size=32)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 1000 == 0:
            print(f"step {step:4d}  batch loss {loss.item():.3f}")

    losses = estimate_loss(model, {"train": train, "val": val}, 8, 32)
    print("after training:", {k: round(v, 3) for k, v in losses.items()})
    start = torch.zeros((1, 1), dtype=torch.long)     # token 0 is the newline character
    print(tok.decode(model.generate(start, 200)[0]))


if __name__ == "__main__":
    main()
```

```bash title="terminal"
uv run bigram.py
```

```text title="output"
uniform guess loss: 4.174
before training: {'train': 4.733, 'val': 4.726}
step    0  batch loss 4.764
step 1000  batch loss 2.513
step 2000  batch loss 2.500
after training: {'train': 2.491, 'val': 2.477}


OLAn hindlairsed writ tho aieck, or be, haf whoul dico.
HES:

FLO, kshiseline MEYRLAEN Fin: tathaite, n: o o--tsatofthind te.
lo anchty ared makin cecheas aime, by f hougrpove s, cthtwourm, wive?
Th
```

## Reading the results

- **Before training**, the loss is about 4.7, worse than the uniform 4.17. The table
  starts with random values from a standard normal distribution, so the model is
  confidently wrong about some characters. Good initialisation, which the GPT uses, starts
  near the uniform loss.
- **After 3,000 steps** both losses are about 2.48. That is a big improvement: the right
  next character now gets about e^(−2.48) ≈ 8% probability on average, up from 1.5%.
- **Train and validation losses are almost equal.** A 65 × 65 table has only 4,225
  parameters, far too few to memorise a million characters. It underfits, and its limit
  is not data but what it can see.
- **The sample** has the shape of a play: names in capitals followed by a colon, short
  lines and the odd real word. Spelling is hopeless, because the model cannot remember
  anything beyond one character.

## The ceiling of a bigram

The best a bigram model can do on this text is about 2.48, the value you get by simply
counting pairs (see the exercise), and the trained model is already there. No amount of training gets below that. To do better
the model must use more of the context: after `"to b"` it should think of `e`, and after
`"ROMEO"` it should think of `:`. That needs each position to gather information from the
positions before it, which is what self-attention does.

The video for this lesson builds the same bigram model two ways, by counting and with a
neural network, on a data set of names. It is the best explanation of why the loss of a
counting model and a trained model meet, and of what the loss actually measures.

## What you have now

`bigram.py` is the first milestone's core: a model class with `forward` and `generate`, a
loss estimate and a training loop. The GPT keeps this interface exactly: `forward(idx,
targets)` returns logits and a loss, and `generate(idx, max_new_tokens)` extends a
sequence. Only what happens inside `forward` grows, over the next two modules, from one
table lookup to a stack of transformer blocks.
