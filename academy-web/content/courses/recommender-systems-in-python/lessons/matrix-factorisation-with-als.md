---
title: "Matrix factorisation with alternating least squares"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Explain matrix factorisation: readers and books as vectors whose dot product predicts a read"
  - "Implement weighted ALS for implicit feedback, using the shared F'F term to keep each step cheap"
  - "Tune factors, confidence and regularisation on the validation window and read what each does"
resources:
  - title: "Collaborative Filtering for Implicit Feedback Datasets"
    url: "https://yifanhu.net/PUB/cf.pdf"
    type: paper
    source: "Hu, Koren and Volinsky, ICDM 2008"
    note: "The confidence-weighted ALS method implemented in this lesson."
  - title: "Matrix Factorization Techniques for Recommender Systems"
    url: "https://datajobs.com/data-science-repo/Recommender-Systems-%5BNetflix%5D.pdf"
    type: paper
    source: "Koren, Bell and Volinsky, IEEE Computer 2009"
    note: "The Netflix Prize view of latent factors, biases and regularisation."
videos:
  - youtubeId: "ZspR5PZemcs"
    title: "How does Netflix recommend movies? Matrix Factorization"
    channel: "Luis Serrano Academy"
  - youtubeId: "TFjk_th3qME"
    title: "Implicit ALS in Python: Build a Recommender from Clicks"
    channel: "Professor Py: AI Foundations"
quiz:
  - question: "In implicit ALS, what does the confidence weight alpha change?"
    options:
      - "How much more a read cell counts than an unread one when fitting the factors"
      - "How many factors each reader gets"
      - "How many iterations ALS runs"
    answer: 0
    explanation: "Unread cells have confidence 1 and target 0; read cells have confidence 1 + alpha and target 1. A larger alpha trusts reads more relative to the sea of unknowns."
  - question: "Validation recall drops from 0.2125 at reg 100 to 0.1716 at reg 300. What happened?"
    options:
      - "Too much regularisation shrinks readers' vectors towards zero, and the shelf falls back on what most readers share"
      - "The model overfit"
      - "ALS did not converge"
    answer: 0
    explanation: "Regularisation pulls vectors towards zero. Too little lets vectors fit noise (reg 10 scores 0.1752); too much flattens personal taste. The best value balances the two."
exercises:
  - title: "Fold in a new reader"
    prompt: |
      Write fold_in(read_books, V) that computes a reader vector from the trained book factors V with
      one ALS user step, without retraining. Check that it matches the trained vector for reader 15,
      then use it for a brand-new reader who has read three poetry books. What genres do they get?
    hint: "It is solve_side for a single row: A = V'V + alpha F'F + reg I, b = (1 + alpha) F'1."
    solution: |
      ```python
      import numpy as np
      from als import fit
      from data import TEST_START, interaction_matrix, load, time_split

      items, events = load()
      train, targets = time_split(events, TEST_START)
      X = interaction_matrix(train, events["user_id"].max() + 1, len(items))
      U, V = fit(X)


      def fold_in(read_books, V, alpha=20.0, reg=100.0):
          F = V[read_books]
          A = V.T @ V + alpha * F.T @ F + reg * np.eye(V.shape[1])
          return np.linalg.solve(A, (1 + alpha) * F.sum(0))


      x = fold_in(X[15].indices, V)
      print("difference from the trained vector:", round(float(np.abs(x - U[15]).max()), 6))
      new_reader = items.index[items.genre == "poetry"][:3].tolist()
      s = fold_in(new_reader, V) @ V.T
      s[new_reader] = -np.inf
      print(items.genre[np.argsort(-s)[:10]].value_counts().to_dict())
      ```

      ```text title="output"
      difference from the trained vector: 0.003187
      {'business': 4, 'poetry': 3, 'horror': 2, 'biography': 1}
      ```

      The small difference is because the last ALS step updated V after U. For the new reader only 3
      of 10 books are poetry: with three reads and reg 100, their vector is small, so the shelf leans
      on what their few books share with other readers. That is why products ask new users for a few
      favourites, and why the reg that suits busy readers can be too strong for new ones.
---

## Taste as vectors

Matrix factorisation gives every reader a vector u and every book a vector v, each with a few dozen
numbers, and predicts how likely a reader is to read a book with the dot product `u · v`. The numbers
are learned, not designed, but they end up describing taste: readers who like dark fantasy point in
a similar direction, and so do the books they read.

The reader-by-book matrix has 3.6 million cells. Factorisation with 32 factors describes it with
(3,000 + 1,200) × 32 = 134,400 numbers. That compression forces the model to find shared patterns,
and it connects books whose readers never overlap directly but have similar tastes.

## Implicit feedback needs weights

With ratings you fit only the known cells. With implicit data every cell matters: a read is a strong
signal, and an unread cell is weak evidence that the reader is not interested. Hu, Koren and
Volinsky's method fits every cell, with a target of 1 for read and 0 for unread, and a **confidence**
of 1 + alpha for read cells and 1 for unread ones. The loss is

`sum over all cells of c(u, i) * (p(u, i) - u · v)^2 + reg * (|U|^2 + |V|^2)`

Fitting 3.6 million cells sounds slow. The trick is that most cells are unread with confidence 1, so
their part of the solution is the same for every reader.

```python title="als.py"
"""Matrix factorisation for implicit feedback with alternating least squares (Hu, Koren and Volinsky, 2008)."""
import time

import numpy as np

from baselines import recommend_all
from data import TEST_START, VALID_START, interaction_matrix, load, time_split
from metrics import ndcg_at_k, recall_at_k, report


def solve_side(R, fixed, alpha, reg):
    """Solve every row of one side while the other side's factors stay fixed.

    For row u with read books I(u): (F'F + alpha * F_I' F_I + reg * I) x = (1 + alpha) * F_I' 1
    F'F is shared by every row, so each solve only touches the books that row has read.
    """
    k = fixed.shape[1]
    FtF = fixed.T @ fixed
    out = np.zeros((R.shape[0], k))
    for u in range(R.shape[0]):
        idx = R.indices[R.indptr[u]:R.indptr[u + 1]]
        if len(idx) == 0:
            continue
        F = fixed[idx]
        A = FtF + alpha * F.T @ F + reg * np.eye(k)
        b = (1 + alpha) * F.sum(0)
        out[u] = np.linalg.solve(A, b)
    return out


def fit(X, factors=32, alpha=20.0, reg=100.0, iterations=12, seed=0):
    rng = np.random.default_rng(seed)
    U = 0.01 * rng.normal(size=(X.shape[0], factors))
    V = 0.01 * rng.normal(size=(X.shape[1], factors))
    Xt = X.T.tocsr()
    for _ in range(iterations):
        U = solve_side(X, V, alpha, reg)
        V = solve_side(Xt, U, alpha, reg)
    return U, V


def main():
    items, events = load()
    n_users, n_items = events["user_id"].max() + 1, len(items)

    print("tuning on the validation window:")
    train, targets = time_split(events, VALID_START, TEST_START)
    X = interaction_matrix(train, n_users, n_items)
    for factors, alpha, reg in [(32, 20, 10), (32, 20, 100), (32, 20, 300), (16, 20, 100), (64, 20, 100), (32, 40, 100)]:
        U, V = fit(X, factors, alpha, reg)
        recs = recommend_all(lambda u: U[u] @ V.T, targets, X)
        print(f"  factors {factors:>2} alpha {alpha:>2} reg {reg:>3}: "
              f"recall@10 {recall_at_k(recs, targets):.4f}  ndcg@10 {ndcg_at_k(recs, targets):.4f}")

    train, targets = time_split(events, TEST_START)
    X = interaction_matrix(train, n_users, n_items)
    t = time.perf_counter()
    U, V = fit(X)
    print(f"trained in {time.perf_counter() - t:.1f}s")
    counts = np.asarray(X.sum(0)).ravel()
    report("ALS", recommend_all(lambda u: U[u] @ V.T, targets, X), targets, n_items, counts)
    np.save("data/als_items.npy", V)


if __name__ == "__main__":
    main()
```

## Alternating least squares

If the book vectors are fixed, the best vector for one reader is the solution of a small linear
system: a ridge regression with 32 unknowns. ALS alternates: solve every reader with books fixed,
then every book with readers fixed, and repeat.

For reader u with read books F (the rows of V for those books), the system is

`(V'V + alpha F'F + reg I) x = (1 + alpha) F'1`

`V'V` covers all books at confidence 1 and is computed once per sweep. The `alpha F'F` term adds the
extra confidence of the reader's own books, and touches only those rows. So each solve costs time in
proportion to how many books the reader has read, not the size of the catalogue. `solve_side` runs
the same code for books, using the transposed matrix.

## Tune it

```bash title="terminal"
python als.py
```

```text title="output"
tuning on the validation window:
  factors 32 alpha 20 reg  10: recall@10 0.1752  ndcg@10 0.1393
  factors 32 alpha 20 reg 100: recall@10 0.2125  ndcg@10 0.1710
  factors 32 alpha 20 reg 300: recall@10 0.1716  ndcg@10 0.1362
  factors 16 alpha 20 reg 100: recall@10 0.2109  ndcg@10 0.1721
  factors 64 alpha 20 reg 100: recall@10 0.2078  ndcg@10 0.1684
  factors 32 alpha 40 reg 100: recall@10 0.1958  ndcg@10 0.1549
trained in 1.4s
ALS            recall@10 0.2086  ndcg@10 0.1761  coverage 44.7%  popularity rank 105
```

Regularisation matters most. At reg 10 the vectors fit noise and recall is 0.175; at 100 it is
0.213; at 300 the vectors are shrunk so far that personal taste fades and recall falls to 0.172.
Factors matter less here: 16, 32 and 64 are within half a point of each other at reg 100. A larger
alpha (40) trusts reads more than unreads and hurts slightly. With the chosen setting, ALS trains in
about a second and a half and reaches recall@10 of 0.209 on the test window, ahead of item-kNN's 0.201.

## Why tuning order matters

These settings interact: a larger alpha needs a different reg, and more factors need more
regularisation. A small grid around a sensible start, like the one here, is usually enough, but
always tune each model on the same validation window before comparing it with others. An untuned ALS
at reg 10 would have lost to item-kNN, and the conclusion would have been wrong.

## What ALS gives you

The book vectors V are useful on their own. Books close together in this space are read by similar
readers, which gives a "more like this" shelf from `V @ V[i]`. The script saves V for later lessons.
Reader vectors can be computed for new readers from V in one step, which the exercise shows, so a
reader who joins today can get a personal shelf without retraining.

## Limits

ALS cannot place a book nobody has read: its vector stays at zero, so its score is always zero.
Module 5 fixes that. ALS also optimises squared error on 0 and 1 targets, which is not the same as
ranking. The next module tries a loss that optimises ranking directly.
