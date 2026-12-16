---
title: "Item-to-item collaborative filtering"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Compute cosine similarity between books from co-reads with one sparse matrix product"
  - "Use shrinkage and a neighbour limit, and tune both on the validation window"
  - "Score a reader by summing similarities to what they have read, and explain any recommendation"
resources:
  - title: "Amazon.com Recommendations: Item-to-Item Collaborative Filtering"
    url: "https://www.cs.umd.edu/~samir/498/Amazon-Recommendations.pdf"
    type: paper
    source: "Linden, Smith and York, IEEE Internet Computing 2003"
    note: "The paper that made item-to-item recommendations the default for online shops."
  - title: "scipy.sparse.csr_matrix"
    url: "https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html"
    type: documentation
    source: "SciPy"
    note: "The matrix type behind X.T @ X and X @ sim."
videos:
  - youtubeId: "kZxgvtciJFk"
    title: "Item-Based Collaborative Filtering In Python | Machine Learning"
    channel: "Grab N Go Info"
quiz:
  - question: "What does shrinkage do in item_similarity?"
    options:
      - "It lowers the similarity of pairs with few co-readers, so a single shared reader cannot make two books look identical"
      - "It removes popular books"
      - "It makes the matrix smaller"
    answer: 0
    explanation: "Two books read by the same single reader have cosine 1.0. Adding a constant to the denominator pulls such pairs down while barely touching pairs with many co-readers."
  - question: "Why is item-kNN easy to explain to users?"
    options:
      - "Each score is a sum over books the reader has read, so you can show the ones that contributed most"
      - "It uses fewer parameters than popularity"
      - "It never recommends unpopular books"
    answer: 0
    explanation: "'Because you read X' is the item similarity between X and the recommended book. Factorisation models have no such direct breakdown."
exercises:
  - title: "Because you read"
    prompt: |
      For reader 15, find their top recommendation with the tuned similarity, then print the three
      books they have read that contributed most to its score, with each similarity.
    hint: "The score for book b is the sum of sim[i, b] over the reader's read books i."
    solution: |
      ```python
      import numpy as np
      from data import TEST_START, interaction_matrix, load, time_split
      from itemknn import item_similarity

      items, events = load()
      train, targets = time_split(events, TEST_START)
      X = interaction_matrix(train, events["user_id"].max() + 1, len(items))
      sim = item_similarity(X, neighbours=200, shrink=10.0)

      u = 15
      scores = np.asarray(X[u] @ sim).ravel()
      scores[X[u].indices] = -np.inf
      book = int(np.argmax(scores))
      print(f"top pick for reader {u}: book {book}, {items.title[book]} ({items.genre[book]})")
      read = X[u].indices
      for i in read[np.argsort(-sim[read, book])][:3]:
          print(f"  because you read book {i}, {items.title[i]}: similarity {sim[i, book]:.3f}")
      ```

      ```text title="output"
      top pick for reader 15: book 631, The Secret of the Village (mystery)
        because you read book 1150, The Letter of the Case: similarity 0.380
        because you read book 1089, The Clue of the Case: similarity 0.324
        because you read book 993, The Mage of the Shadow: similarity 0.272
      ```

      Two mysteries and a fantasy book explain a mystery pick: this reader's shelf mixes both, and
      some fantasy readers also read this mystery. That is the strength of collaborative filtering:
      it finds links between genres that no label says exist.
---

## Books read by the same people

The idea is old and still one of the strongest: if many people who read book A also read book B,
then a reader of A is a good bet for B. Item-to-item collaborative filtering computes that
similarity for every pair of books, then scores a reader by adding up the similarity of each
candidate to everything they have read.

```python title="itemknn.py"
"""Item-to-item collaborative filtering: books read by the same people are similar."""
import numpy as np
from scipy import sparse

from baselines import recommend_all
from data import TEST_START, VALID_START, interaction_matrix, load, time_split
from metrics import ndcg_at_k, recall_at_k, report


def item_similarity(X, neighbours=50, shrink=10.0):
    """Cosine similarity between book columns, shrunk for small overlaps, top neighbours only."""
    co = (X.T @ X).toarray()                      # co[i, j] = readers of both i and j
    norms = np.sqrt(np.diag(co))
    sim = co / (np.outer(norms, norms) + shrink + 1e-9)
    np.fill_diagonal(sim, 0.0)
    # keep each book's strongest neighbours and drop the rest
    weak = np.argsort(-sim, axis=1)[:, neighbours:]
    np.put_along_axis(sim, weak, 0.0, axis=1)
    return sim


def fit_and_score(train, n_users, n_items, **params):
    X = interaction_matrix(train, n_users, n_items)
    sim = item_similarity(X, **params)
    scores = X @ sim                              # sum of similarities to what each reader has read
    return X, np.asarray(scores)


def main():
    items, events = load()
    n_users, n_items = events["user_id"].max() + 1, len(items)

    print("tuning on the validation window (days 295 to 329):")
    train, targets = time_split(events, VALID_START, TEST_START)
    for neighbours in (20, 50, 200):
        for shrink in (0.0, 10.0):
            X, S = fit_and_score(train, n_users, n_items, neighbours=neighbours, shrink=shrink)
            recs = recommend_all(lambda u: S[u], targets, X)
            print(f"  neighbours {neighbours:>3} shrink {shrink:>4}: "
                  f"recall@10 {recall_at_k(recs, targets):.4f}  ndcg@10 {ndcg_at_k(recs, targets):.4f}")

    train, targets = time_split(events, TEST_START)
    X, S = fit_and_score(train, n_users, n_items, neighbours=200, shrink=10.0)
    counts = np.asarray(X.sum(0)).ravel()
    report("item-kNN", recommend_all(lambda u: S[u], targets, X), targets, n_items, counts)


if __name__ == "__main__":
    main()
```

## Similarity in one product

`X` has one row per reader and one column per book. `X.T @ X` is a books-by-books matrix whose cell
`(i, j)` counts readers who read both i and j. Its diagonal holds how many readers each book has.
Cosine similarity divides each co-read count by the square root of the two books' reader counts:

`sim(i, j) = co(i, j) / (sqrt(n_i) * sqrt(n_j) + shrink)`

Without the division, the most popular books would be similar to everything simply because they are
read a lot. With it, two books are similar when they share an unusually large part of their
readers.

## Shrinkage and neighbours

Two refinements make a large difference.

- **Shrinkage** adds a constant to the denominator. A pair of books that share one reader, each with
  one reader, would have cosine 1.0 without it; with a shrink of 10 it drops to about 0.09. Pairs
  with hundreds of co-readers barely move.
- **A neighbour limit** keeps only each book's strongest neighbours and sets the rest to zero. Weak
  similarities are mostly noise, and dropping them speeds up scoring on large catalogues.

The diagonal is set to zero so a book is not its own neighbour.

## Scoring a reader

`X @ sim` gives, for every reader and every book, the sum of similarities between that book and the
reader's read books. A reader with many mystery books scores other mysteries highly, but also books
that mystery readers tend to read, whatever their genre. The top-k helper then removes books the
reader already has.

## Tune on validation

```bash title="terminal"
python itemknn.py
```

```text title="output"
tuning on the validation window (days 295 to 329):
  neighbours  20 shrink  0.0: recall@10 0.1913  ndcg@10 0.1528
  neighbours  20 shrink 10.0: recall@10 0.1966  ndcg@10 0.1554
  neighbours  50 shrink  0.0: recall@10 0.1944  ndcg@10 0.1554
  neighbours  50 shrink 10.0: recall@10 0.2023  ndcg@10 0.1613
  neighbours 200 shrink  0.0: recall@10 0.2021  ndcg@10 0.1632
  neighbours 200 shrink 10.0: recall@10 0.2062  ndcg@10 0.1671
item-kNN       recall@10 0.2007  ndcg@10 0.1694  coverage 44.9%  popularity rank 104
```

On the validation window both refinements help, and the best setting is 200 neighbours with shrink
10. More neighbours help here because the catalogue is small; on a catalogue of millions you would
cap neighbours much lower for speed and memory. The script then trains on all reads before day 330
and scores the test window once.

Item-kNN reaches recall@10 of 0.201, almost four times the best popularity baseline. Coverage rises
from 2% to 45%, and the average popularity rank of shown books goes from 29 to 104: the shelf is
personal and reaches deeper into the catalogue.

## Strengths and limits

Item-kNN is fast to compute, needs no training loop and has two settings. It updates easily: when a
reader starts a book, their scores change at once, with no retraining. Recommendations come with a
built-in explanation, which the exercise shows.

Its limits come from working only with direct co-reads. Two books that are never read by the same
person have similarity zero, even if they are read by very similar people. Books with few readers get
noisy, sparse neighbour lists, and a book nobody has read cannot be recommended at all. The next
lesson learns compact taste vectors that connect books through readers who never overlap directly.

## Scale

`X.T @ X` is sparse in real catalogues, and production systems compute it in batches or with
approximate methods, keeping only the top neighbours of each item. The densified 1,200 by 1,200
matrix here is about 11 MB, which is fine for a laptop, but with a million items you would never
build it dense.

## Explaining a recommendation

Item-kNN has a property later models lack: every recommendation comes with a reason. A book scores
highly because it is a close neighbour of specific books the reader finished, so the shelf can say
"because you read" and name them. Readers trust explained recommendations more, and the same
neighbour lists power "readers also enjoyed" shelves on each book's page without any reader history
at all.
