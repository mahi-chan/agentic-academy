---
title: "Learning to rank with BPR in PyTorch"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Explain the pairwise BPR loss: a read book should score above a book the reader has not read"
  - "Train a factorisation model with embeddings, item biases and sampled negatives in PyTorch"
  - "Compare BPR with ALS on the same split and explain why the simpler method can win"
resources:
  - title: "BPR: Bayesian Personalized Ranking from Implicit Feedback"
    url: "https://arxiv.org/abs/1205.2618"
    type: paper
    source: "Rendle, Freudenthaler, Gantner and Schmidt-Thieme, UAI 2009"
    note: "The pairwise ranking loss implemented in this lesson."
  - title: "torch.nn.Embedding"
    url: "https://docs.pytorch.org/docs/2.15/generated/torch.nn.Embedding.html"
    type: documentation
    source: "PyTorch"
    note: "Lookup tables of vectors, used for readers, books and biases."
quiz:
  - question: "What does one BPR training example contain?"
    options:
      - "A reader, a book they read and a book drawn at random, with the loss pushing the read book's score above the other's"
      - "A reader and a rating to predict"
      - "Two readers and a book they both read"
    answer: 0
    explanation: "BPR only cares about order: -log sigmoid(score(u, i) - score(u, j)). It never asks what the absolute score should be."
  - question: "Why does BPR include a bias per book?"
    options:
      - "So the model can learn how generally popular a book is without spending factor dimensions on it"
      - "To make training faster"
      - "Because PyTorch requires one"
    answer: 0
    explanation: "Some books are read by many kinds of readers. A single number per book captures that, and the factors are left for taste."
exercises:
  - title: "Change how negatives are drawn"
    prompt: |
      Use the neg_p argument of train_bpr to draw negatives in proportion to popularity raised to a
      power: 0 (uniform), 0.5 and 1. Train 30 epochs each on the validation window and print recall@10
      and coverage. What happens, and why?
    hint: "neg_p must sum to one; add 1 to counts so books with no reads can still be drawn."
    solution: |
      ```python
      import numpy as np
      import torch

      from baselines import recommend_all
      from bpr import scores, train_bpr
      from data import TEST_START, VALID_START, interaction_matrix, load, time_split
      from metrics import coverage, recall_at_k

      items, events = load()
      train, targets = time_split(events, VALID_START, TEST_START)
      X = interaction_matrix(train, events["user_id"].max() + 1, len(items))
      counts = np.asarray(X.sum(0)).ravel()
      for name, power in (("uniform", 0.0), ("popularity^0.5", 0.5), ("popularity^1", 1.0)):
          p = None if power == 0 else (counts + 1) ** power / ((counts + 1) ** power).sum()
          torch.manual_seed(0)
          S = scores(train_bpr(X, epochs=30, verbose=False, neg_p=p))
          recs = recommend_all(lambda u: S[u], targets, X)
          print(f"{name:<15} recall@10 {recall_at_k(recs, targets):.4f}  coverage {coverage(recs, X.shape[1]):.1%}")
      ```

      ```text title="output"
      uniform         recall@10 0.1809  coverage 53.8%
      popularity^0.5  recall@10 0.1643  coverage 77.2%
      popularity^1    recall@10 0.0993  coverage 88.0%
      ```

      Popular negatives teach the model to score popular books lower, because they are so often the
      "wrong" side of a pair. Coverage rises and recall falls. Harder negatives help when the
      uniform ones are too easy to teach anything, which happens with huge catalogues; here they
      overcorrect. The two-tower lesson meets the same effect from the other side, and fixes it with
      the logQ correction.
---

## Optimise the order, not the value

ALS fits 0 and 1 targets with squared error. What a shelf needs is order: books a reader will read
should rank above books they will not. Bayesian personalised ranking optimises that directly. Each
training example is a triple: a reader u, a book i they read, and a book j drawn at random. The loss
is

`-log sigmoid(score(u, i) - score(u, j))`

It is small when the read book scores well above the random one, and large when the order is wrong.
The random book is usually unread, so it is a fair stand-in for "not chosen". Now and then it is a
book the reader did read; BPR tolerates that noise.

```python title="bpr.py"
"""Bayesian personalised ranking (Rendle et al., 2009) in PyTorch: learn to rank a read book above an unread one."""
import time

import numpy as np
import torch

from baselines import recommend_all
from data import TEST_START, VALID_START, interaction_matrix, load, time_split
from metrics import recall_at_k, report

torch.manual_seed(0)


class MF(torch.nn.Module):
    def __init__(self, n_users, n_items, dim=32):
        super().__init__()
        self.user = torch.nn.Embedding(n_users, dim)
        self.item = torch.nn.Embedding(n_items, dim)
        self.bias = torch.nn.Embedding(n_items, 1)
        for e in (self.user, self.item):
            torch.nn.init.normal_(e.weight, std=0.1)
        torch.nn.init.zeros_(self.bias.weight)

    def score(self, u, i):
        return (self.user(u) * self.item(i)).sum(-1) + self.bias(i).squeeze(-1)


def train_bpr(X, epochs=60, dim=32, lr=0.01, weight_decay=1e-2, batch=1024, seed=0, verbose=True, neg_p=None):
    rng = np.random.default_rng(seed)
    users, pos = X.nonzero()
    model = MF(X.shape[0], X.shape[1], dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        order = rng.permutation(len(users))
        # random negatives (a few are actually read, which BPR tolerates), or drawn with weights neg_p
        neg = rng.integers(0, X.shape[1], len(users)) if neg_p is None else rng.choice(X.shape[1], len(users), p=neg_p)
        total = 0.0
        for s in range(0, len(order), batch):
            b = order[s:s + batch]
            u = torch.as_tensor(users[b]); i = torch.as_tensor(pos[b]); j = torch.as_tensor(neg[b])
            diff = model.score(u, i) - model.score(u, j)
            reg = weight_decay * (model.user(u).pow(2).sum() + model.item(i).pow(2).sum() + model.item(j).pow(2).sum())
            loss = -torch.nn.functional.logsigmoid(diff).mean() + reg / len(b)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(b)
        if verbose and epoch in (0, 9, 29, epochs - 1):
            print(f"  epoch {epoch + 1:>2}  loss {total / len(users):.4f}")
    return model


def scores(model):
    with torch.no_grad():
        return (model.user.weight @ model.item.weight.T + model.bias.weight.T).numpy()


def main():
    items, events = load()
    n_users, n_items = events["user_id"].max() + 1, len(items)

    print("tuning weight decay on the validation window (30 epochs):")
    train, targets = time_split(events, VALID_START, TEST_START)
    X = interaction_matrix(train, n_users, n_items)
    for wd in (1e-4, 1e-3, 1e-2, 3e-2):
        torch.manual_seed(0)
        S = scores(train_bpr(X, epochs=30, weight_decay=wd, verbose=False))
        print(f"  weight decay {wd:g}: recall@10 {recall_at_k(recommend_all(lambda u: S[u], targets, X), targets):.4f}")

    train, targets = time_split(events, TEST_START)
    X = interaction_matrix(train, n_users, n_items)
    t = time.perf_counter()
    torch.manual_seed(0)
    S = scores(train_bpr(X))
    print(f"trained in {time.perf_counter() - t:.1f}s")
    counts = np.asarray(X.sum(0)).ravel()
    report("BPR", recommend_all(lambda u: S[u], targets, X), targets, n_items, counts)


if __name__ == "__main__":
    main()
```

## The model

`MF` holds three embedding tables: a 32-number vector per reader, a 32-number vector per book, and a
single bias per book. The score is the dot product plus the book's bias. The bias lets the model say
"this book is generally popular" in one number, and leaves the factors to describe taste.

The vectors start small and random. Biases start at zero.

## The training loop

Each epoch shuffles the 61,000 training reads, draws a fresh random negative for each, and walks
through them in batches of 1,024:

1. Look up the reader, positive and negative embeddings.
2. Compute the score difference and the BPR loss.
3. Add an L2 penalty on the embeddings used in the batch, scaled by weight decay.
4. Take an Adam step.

Penalising only the embeddings in the batch is the standard way to regularise sparse models: books
seen rarely are not pulled towards zero on every step.

## Tune and train

```bash title="terminal"
python bpr.py
```

```text title="output"
tuning weight decay on the validation window (30 epochs):
  weight decay 0.0001: recall@10 0.1341
  weight decay 0.001: recall@10 0.1433
  weight decay 0.01: recall@10 0.1809
  weight decay 0.03: recall@10 0.1712
  epoch  1  loss 0.6547
  epoch 10  loss 0.3046
  epoch 30  loss 0.2877
  epoch 60  loss 0.2848
trained in 7.9s
BPR            recall@10 0.1844  ndcg@10 0.1505  coverage 56.5%  popularity rank 135
```

Weight decay is the setting that matters. At 1e-4 the model overfits and recall on the validation
window is 0.134; at 1e-2 it is 0.181. The final model trains for 60 epochs on all reads before day
330 and reaches recall@10 of 0.184 on the test window, in about eight seconds on a laptop CPU.

The loss falls quickly and then flattens near 0.285. With regularisation this strong, the loss does
not go to zero, and that is expected: the penalty keeps vectors small enough to generalise.

## BPR against ALS

| Model | recall@10 | ndcg@10 | coverage |
|---|---|---|---|
| item-kNN | 0.201 | 0.169 | 44.9% |
| ALS | 0.209 | 0.176 | 44.7% |
| BPR | 0.184 | 0.151 | 56.5% |

BPR's loss matches the goal more closely, and it still loses to ALS here. That happens often. ALS
looks at every unread cell in every step through the shared `V'V` term; BPR sees one random negative
per read per epoch, so it learns from a tiny sample of the unread books. ALS also has a closed-form
step, so there is no learning rate to get wrong. BPR's strengths show elsewhere: it handles any
scoring function you can write in PyTorch, including features, sequences and deep networks, and it
scales to catalogues where ALS's per-row solves become slow.

## Why this lesson matters

BPR is the bridge from classical factorisation to neural recommenders. The pattern you just wrote,
embeddings, a score, sampled negatives and a ranking loss, is the same pattern as the two-tower
model in the next lesson. The difference there is that the reader and book vectors come from small
networks with features, and the negatives come from the rest of the batch.

## Things that go wrong with BPR

- **Too little regularisation.** Without weight decay the loss keeps falling while validation recall
  stalls: the embeddings memorise the training pairs. That is why weight decay was tuned first.
- **False negatives.** A uniformly sampled book is almost always one the reader would not pick, but
  now and then it is one they would have liked. With 1,200 books and about 20 reads per reader this is
  rare enough to ignore; with a small catalogue it is not.
- **Judging by the loss.** A lower training loss is not a better shelf. Always decide with recall and
  NDCG on the validation window.
