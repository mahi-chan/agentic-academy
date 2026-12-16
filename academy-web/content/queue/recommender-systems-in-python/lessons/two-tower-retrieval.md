---
title: "Two-tower retrieval"
type: handsOn
estimatedMinutes: 65
objectives:
  - "Build a two-tower model: a reader tower from recent history and a book tower from id, genre and author"
  - "Train with in-batch negatives and a softmax loss, and correct for popularity with logQ"
  - "Use id dropout so the book tower can place books with no reads at all"
resources:
  - title: "Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations"
    url: "https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/"
    type: paper
    source: "Yi et al., RecSys 2019"
    note: "In-batch softmax for two-tower models and the logQ correction used in this lesson."
  - title: "TensorFlow Recommenders: retrieval"
    url: "https://www.tensorflow.org/recommenders/examples/basic_retrieval"
    type: documentation
    source: "TensorFlow"
    note: "The same two-tower idea in another framework, with serving via approximate nearest neighbours."
videos:
  - youtubeId: "XSh40oNcL3c"
    title: "Two Tower Model, Explained for Interviews"
    channel: "Interview Clozo"
quiz:
  - question: "Without the logQ correction, the two-tower model's average popularity rank is about 613 and recall halves. Why?"
    options:
      - "Popular books appear as in-batch negatives far more often, so the model learns to score them too low"
      - "The model did not train long enough"
      - "logQ adds more training data"
    answer: 0
    explanation: "A book appears as a negative in proportion to how often it is a positive in other rows. Subtracting log of its frequency from the logits during training removes that sampling bias."
  - question: "Why does the book tower add genre and author embeddings to the id embedding?"
    options:
      - "A new book has a genre and author from day one, so its vector is meaningful before anyone reads it"
      - "It makes the model smaller"
      - "Ids alone cannot be learned by PyTorch"
    answer: 0
    explanation: "The id vector learns what is special about one book from its reads. Genre and author vectors are shared and learned from many books, so they transfer to new ones."
exercises:
  - title: "How much id dropout?"
    prompt: |
      train_model takes id_dropout. Train with 0.0, 0.3 and 0.6 and compare recall@10 overall and on
      cold books. Which would you choose, and on which window should the final choice be made?
    hint: "Use recall_on from metrics.py for the cold-book recall."
    solution: |
      ```python
      import numpy as np
      import torch

      from baselines import recommend_all
      from data import TEST_START, interaction_matrix, load, time_split
      from metrics import recall_at_k, recall_on
      from two_tower import all_item_vectors, last_history, train_model

      items, events = load()
      train, targets = time_split(events, TEST_START)
      X = interaction_matrix(train, events["user_id"].max() + 1, len(items))
      counts = np.asarray(X.sum(0)).ravel()
      cold = set(np.flatnonzero(counts == 0))
      users = sorted(targets)
      row = {u: r for r, u in enumerate(users)}
      hist = last_history(train, users, len(items))
      for p in (0.0, 0.3, 0.6):
          model, genre, author = train_model(train, items, verbose=False, id_dropout=p)
          V = all_item_vectors(model, genre, author, counts)
          with torch.no_grad():
              S = (model.user_vec(hist) @ V.T).numpy()
          recs = recommend_all(lambda u: S[row[u]], targets, X)
          print(f"id dropout {p}: recall@10 {recall_at_k(recs, targets):.4f}  cold {recall_on(recs, targets, cold):.4f}")
      ```

      ```text title="output"
      id dropout 0.0: recall@10 0.1846  cold 0.1765
      id dropout 0.3: recall@10 0.1927  cold 0.2029
      id dropout 0.6: recall@10 0.1915  cold 0.2093
      ```

      Dropout helps both numbers here, because it also regularises the id vectors. 0.3 and 0.6 are
      close, so either is reasonable. This exercise looks at the test window to show the effect;
      to choose a value for real, repeat it with time_split(events, VALID_START, TEST_START) and
      keep the test window for the final score.
---

## Two networks, one space

A two-tower model has a **reader tower** that turns what it knows about a reader into a vector, and
a **book tower** that turns what it knows about a book into a vector of the same size. The score is
the dot product of the two. Because the towers do not look at each other, every book vector can be
computed ahead of time and stored in a nearest-neighbour index, and a request only needs one pass
through the reader tower. That is why this design powers retrieval at large services.

```python title="two_tower.py"
"""A two-tower retrieval model in PyTorch: a reader tower and a book tower meet in one vector space."""
import time

import numpy as np
import torch
import torch.nn.functional as F

from baselines import recommend_all
from data import TEST_START, interaction_matrix, load, time_split
from metrics import recall_on, report

HISTORY = 20


class TwoTower(torch.nn.Module):
    def __init__(self, n_items, n_genres, n_authors, dim=64, id_dropout=0.3):
        super().__init__()
        self.pad = n_items
        self.history = torch.nn.Embedding(n_items + 1, dim, padding_idx=n_items)
        self.user_mlp = torch.nn.Sequential(torch.nn.Linear(dim, dim), torch.nn.ReLU(), torch.nn.Linear(dim, dim))
        self.item_id = torch.nn.Embedding(n_items, dim)
        self.genre = torch.nn.Embedding(n_genres, dim)
        self.author = torch.nn.Embedding(n_authors, dim)
        self.id_dropout = id_dropout

    def user_vec(self, hist):                      # hist: (batch, HISTORY) book ids, padded
        mask = (hist != self.pad).float().unsqueeze(-1)
        mean = (self.history(hist) * mask).sum(1) / mask.sum(1).clamp(min=1)
        return F.normalize(self.user_mlp(mean), dim=-1)

    def item_vec(self, ids, genre, author, use_id=None):
        idv = self.item_id(ids)
        if self.training:                          # sometimes hide the id, so content alone must work
            keep = (torch.rand(len(ids), 1) > self.id_dropout).float()
            idv = idv * keep
        if use_id is not None:
            idv = idv * use_id.unsqueeze(-1)
        return F.normalize(idv + self.genre(genre) + self.author(author), dim=-1)


def training_examples(train, pad):
    """For every read after a reader's first: the previous HISTORY books and the book read next."""
    hist, target = [], []
    for _, g in train.sort_values(["user_id", "day"]).groupby("user_id"):
        seq = g["item_id"].tolist()
        for t in range(1, len(seq)):
            h = seq[max(0, t - HISTORY):t]
            hist.append([pad] * (HISTORY - len(h)) + h)
            target.append(seq[t])
    return torch.tensor(hist), torch.tensor(target)


def last_history(train, users, pad):
    rows = []
    by_user = train.sort_values("day").groupby("user_id")["item_id"].apply(list)
    for u in users:
        h = by_user.get(u, [])[-HISTORY:]
        rows.append([pad] * (HISTORY - len(h)) + h)
    return torch.tensor(rows)


def train_model(train, items, epochs=8, batch=512, temperature=0.1, logq=True, seed=0, verbose=True,
                id_dropout=0.3):
    torch.manual_seed(seed)
    n_items = len(items)
    genre = torch.tensor(items["genre"].astype("category").cat.codes.values, dtype=torch.long)
    author = torch.tensor(items["author"].astype("category").cat.codes.values, dtype=torch.long)
    model = TwoTower(n_items, int(genre.max()) + 1, int(author.max()) + 1, id_dropout=id_dropout)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    hist, target = training_examples(train, n_items)
    freq = torch.bincount(target, minlength=n_items).float() / len(target)
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(target))
        total = 0.0
        for s in range(0, len(order), batch):
            b = order[s:s + batch]
            u = model.user_vec(hist[b])
            t = target[b]
            v = model.item_vec(t, genre[t], author[t])
            logits = u @ v.T / temperature          # every other book in the batch is a negative
            if logq:                                # popular books appear as negatives more often; correct for it
                logits = logits - torch.log(freq[t] + 1e-9)
            labels = torch.arange(len(b))
            same = t.unsqueeze(0) == t.unsqueeze(1)  # a book twice in one batch is not a negative for itself
            logits = logits.masked_fill(same & ~torch.eye(len(b), dtype=torch.bool), -1e9)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(b)
        if verbose:
            print(f"  epoch {epoch + 1}  loss {total / len(target):.4f}")
    return model, genre, author


def all_item_vectors(model, genre, author, counts):
    model.eval()
    ids = torch.arange(len(genre))
    known = torch.tensor(counts > 0, dtype=torch.float)   # a cold book's id vector was never trained
    with torch.no_grad():
        return model.item_vec(ids, genre, author, use_id=known)


def main():
    items, events = load()
    n_users, n_items = events["user_id"].max() + 1, len(items)
    train, targets = time_split(events, TEST_START)
    X = interaction_matrix(train, n_users, n_items)
    counts = np.asarray(X.sum(0)).ravel()
    cold = set(np.flatnonzero(counts == 0))
    users = sorted(targets)
    for logq in (False, True):
        print(f"training with logQ correction: {logq}")
        t = time.perf_counter()
        model, genre, author = train_model(train, items, logq=logq)
        print(f"  trained in {time.perf_counter() - t:.0f}s")
        V = all_item_vectors(model, genre, author, counts)
        with torch.no_grad():
            Uv = model.user_vec(last_history(train, users, n_items))
        S = (Uv @ V.T).numpy()
        row = {u: r for r, u in enumerate(users)}
        recs = recommend_all(lambda u: S[row[u]], targets, X)
        report("two-tower" + (" logQ" if logq else ""), recs, targets, n_items, counts)
        print(f"{'':<14} recall@10 on cold books {recall_on(recs, targets, cold):.4f}")
    torch.save({"model": model.state_dict()}, "data/two_tower.pt")


if __name__ == "__main__":
    main()
```

## The towers

The **reader tower** takes the reader's last 20 books, looks up a history embedding for each, takes
the mean (ignoring padding), and passes it through a two-layer network. A reader is described by what
they did, not by an id, so a reader who reads a new book gets a new vector at once, with no
retraining.

The **book tower** adds three embeddings: the book's id, its genre and its author. Both vectors are
normalised to length one, so the score is a cosine similarity, and a **temperature** of 0.1 scales it
before the softmax. A smaller temperature makes the model more confident and sharper.

## In-batch negatives

Each training example is "reader history, then the book they read next". For a batch of 512
examples, the model scores every reader against every target book in the batch: a 512 by 512 grid.
The diagonal holds the true pairs; the other 511 books in each row act as negatives. A cross-entropy
loss over each row pushes the true book up and the rest down. This is far cheaper than scoring the
whole catalogue and gives many negatives per step. When the same book appears twice in a batch, the
copy is masked out, so a book is never its own negative.

## The logQ correction

In-batch negatives are not drawn at random. A popular book is a positive in many rows, so it is a
negative in many others, and the model learns to score popular books too low. The fix is to subtract
the log of each book's sampling frequency from its logit during training. The script trains both
ways:

```bash title="terminal"
python two_tower.py
```

```text title="output"
training with logQ correction: False
  epoch 1  loss 5.9520
  epoch 2  loss 5.5976
  epoch 3  loss 5.5062
  epoch 4  loss 5.4518
  epoch 5  loss 5.4096
  epoch 6  loss 5.3771
  epoch 7  loss 5.3464
  epoch 8  loss 5.3195
  trained in 7s
two-tower      recall@10 0.0955  ndcg@10 0.0743  coverage 99.5%  popularity rank 613
               recall@10 on cold books 0.1254
training with logQ correction: True
  epoch 1  loss 6.1881
  epoch 2  loss 5.7216
  epoch 3  loss 5.6055
  epoch 4  loss 5.5428
  epoch 5  loss 5.4982
  epoch 6  loss 5.4648
  epoch 7  loss 5.4329
  epoch 8  loss 5.4050
  trained in 5s
two-tower logQ recall@10 0.1927  ndcg@10 0.1541  coverage 44.6%  popularity rank 176
               recall@10 on cold books 0.2029
```

Without the correction, the model avoids popular books: the average popularity rank of what it shows
is 613 out of 1,200, coverage is 99.5%, and recall@10 is only 0.096. With it, recall doubles to
0.193, and the shelf looks like the other models': coverage 45%, popularity rank 176. This is the
same effect as the popular negatives in the BPR exercise, from the other side.

## Id dropout and cold books

A book nobody has read has an untrained id vector. During training the book tower randomly zeroes the
id vector for 30% of examples, so genre and author have to carry the score alone some of the time.
When scoring, `all_item_vectors` zeroes the id vector for any book with no training reads. Cold
books then get a vector from their genre and author, which places them near similar books.

The result: 20% of the target reads of cold books are hit, where ALS and item-kNN hit none, because
they cannot score a book without reads.

## Where it stands

| Model | recall@10 | cold-book recall@10 |
|---|---|---|
| ALS | 0.209 | 0.000 |
| two-tower, logQ | 0.193 | 0.203 |

On this small catalogue ALS is still the better ranker for books with reads. The two-tower model's
value is what it can use: features, history order and context such as time of day, plus a design that
serves millions of items through an index. Module 6 combines the two, so the shelf gets ALS's accuracy
and the two-tower model's reach.

## Training notes

Eight epochs take about six seconds on a CPU. Training time varies a little between runs; the
metrics do not, because the script fixes PyTorch's seed and the data order.
