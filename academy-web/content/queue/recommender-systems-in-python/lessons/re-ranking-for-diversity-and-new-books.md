---
title: "Two-stage shelves: fusion and re-ranking"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Gather candidates from two retrieval models and fuse them with reciprocal rank fusion"
  - "Re-rank with maximal marginal relevance to trade a little accuracy for variety"
  - "Reserve slots for new books and measure what each rule costs and buys"
resources:
  - title: "The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries"
    url: "https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_LTMIR_1998.pdf"
    type: paper
    source: "Carbonell and Goldstein, SIGIR 1998"
    note: "The original maximal marginal relevance method used in the re-ranker."
  - title: "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods"
    url: "https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf"
    type: paper
    source: "Cormack, Clarke and Buettcher, SIGIR 2009"
    note: "The simple fusion rule used to merge the ALS and two-tower lists."
quiz:
  - question: "After fusing ALS and two-tower lists, cold-book recall drops from 0.20 to zero. Why?"
    options:
      - "Cold books appear only in the two-tower list, usually low, so their fused score is below books both lists agree on"
      - "Fusion removes books without reads"
      - "The two-tower model was retrained without cold books"
    answer: 0
    explanation: "Reciprocal rank fusion rewards agreement. A book near the top of both lists beats a book in one list only, and only the two-tower model can rank cold books at all."
  - question: "What does lowering MMR's lambda from 0.9 to 0.5 do?"
    options:
      - "It weighs similarity to already picked books more, so lists get more genres and a little less recall"
      - "It removes popular books"
      - "It makes lists longer"
    answer: 0
    explanation: "Each pick maximises lambda times relevance minus (1 - lambda) times its highest similarity to what is already on the list. Smaller lambda means stronger penalty for repeats."
exercises:
  - title: "No more than two by one author"
    prompt: |
      Write author_cap(ranked, cap, k=10) that walks down a ranked list and skips books once an author
      already has cap books on the shelf. Apply it to each reader's ALS top 50 with cap 2 and cap 1.
      Report recall@10, distinct authors per list and coverage.
    hint: "Keep a dictionary of how many books each author already has on the shelf."
    solution: |
      ```python
      import numpy as np

      from als import fit
      from baselines import top_k
      from data import TEST_START, interaction_matrix, load, time_split
      from metrics import coverage, recall_at_k

      items, events = load()
      train, targets = time_split(events, TEST_START)
      X = interaction_matrix(train, events["user_id"].max() + 1, len(items))
      author = items["author"].values
      U, V = fit(X)
      longer = {u: top_k(U[u] @ V.T, X[u].indices, 50) for u in targets}


      def author_cap(ranked, cap=2, k=10):
          out, per = [], {}
          for i in ranked:
              if per.get(author[i], 0) < cap:
                  out.append(i); per[author[i]] = per.get(author[i], 0) + 1
              if len(out) == k:
                  break
          return out


      def authors_per_list(recs):
          return np.mean([len({author[i] for i in r[:10]}) for r in recs.values()])


      for name, recs in [("ALS top 10", {u: l[:10] for u, l in longer.items()}),
                         ("ALS, at most 2 per author", {u: author_cap(l, 2) for u, l in longer.items()}),
                         ("ALS, at most 1 per author", {u: author_cap(l, 1) for u, l in longer.items()})]:
          print(f"{name:<27} recall@10 {recall_at_k(recs, targets):.4f}  "
                f"authors/list {authors_per_list(recs):.2f}  coverage {coverage(recs, len(items)):.1%}")
      ```

      ```text title="output"
      ALS top 10                  recall@10 0.2086  authors/list 8.33  coverage 44.7%
      ALS, at most 2 per author   recall@10 0.2080  authors/list 8.51  coverage 44.8%
      ALS, at most 1 per author   recall@10 0.1948  authors/list 10.00  coverage 45.5%
      ```

      A cap of two costs almost nothing and removes the worst shelves, where one author fills half
      the list. A cap of one costs over a point of recall, because readers here really do read
      several books by an author they like. Hard rules like this are easy to explain to editors and
      authors, which is often why products use them alongside MMR.
---

## Retrieval, fusion and re-ranking

Lesson 1 described the stages large systems use. This lesson builds them for ShelfWise:

1. **Retrieve** 100 candidates per reader from ALS and 100 from the two-tower model.
2. **Fuse** the two lists into one ranking.
3. **Re-rank** the top 50 for variety with maximal marginal relevance.
4. **Reserve** the last slot for a new book.

Each stage is a few lines, and each has a measurable cost and benefit.

```python title="rerank.py"
"""Two-stage recommendations: gather candidates from two models, fuse them, then re-rank for variety."""
import json

import numpy as np
import torch

from als import fit as fit_als
from content import content_features
from data import TEST_START, interaction_matrix, load, time_split
from metrics import coverage, ndcg_at_k, recall_at_k, recall_on
from two_tower import all_item_vectors, last_history, train_model

CANDIDATES = 100


def top_n(scores, seen, n):
    s = scores.copy(); s[seen] = -np.inf
    idx = np.argpartition(-s, n)[:n]
    return idx[np.argsort(-s[idx])]


def fuse(*ranked_lists, k=60):
    """Reciprocal rank fusion: a book scores 1 / (k + rank) in each list it appears in."""
    score = {}
    for ranked in ranked_lists:
        for r, i in enumerate(ranked):
            score[i] = score.get(i, 0.0) + 1.0 / (k + r + 1)
    return sorted(score, key=score.get, reverse=True)


def mmr(ranked, sim, lam, k=10):
    """Maximal marginal relevance: trade the fused rank against similarity to what is already picked."""
    rel = {i: 1.0 - r / len(ranked) for r, i in enumerate(ranked)}   # 1.0 for the top, near 0 at the bottom
    picked, pool = [], list(ranked)
    while pool and len(picked) < k:
        def value(i):
            redundancy = max((sim[i, j] for j in picked), default=0.0)
            return lam * rel[i] - (1 - lam) * redundancy
        best = max(pool, key=value)
        picked.append(best); pool.remove(best)
    return picked


def with_new_book_slots(ranked, tt_ranked, new_books, slots=2, k=10):
    """Keep the top k - slots, then fill the last slots with the two-tower model's best new books."""
    head = [i for i in ranked if i not in new_books][:k - slots]
    fresh = [i for i in tt_ranked if i in new_books and i not in head][:slots]
    return head + fresh + [i for i in ranked if i not in head and i not in fresh][:k - len(head) - len(fresh)]


def genres_per_list(recs, genre, k=10):
    return np.mean([len({genre[i] for i in r[:k]}) for r in recs.values()])


def main():
    items, events = load()
    n_users, n_items = events["user_id"].max() + 1, len(items)
    train, targets = time_split(events, TEST_START)
    X = interaction_matrix(train, n_users, n_items)
    counts = np.asarray(X.sum(0)).ravel()
    cold = set(np.flatnonzero(counts == 0))
    genre = items["genre"].values
    users = sorted(targets)

    U, V = fit_als(X)
    model, g, a = train_model(train, items, verbose=False)
    TV = all_item_vectors(model, g, a, counts)
    with torch.no_grad():
        TU = model.user_vec(last_history(train, users, n_items))
    S_tt = (TU @ TV.T).numpy()
    C = content_features(items)
    sim = (C @ C.T).toarray()

    als_lists, tt_lists = {}, {}
    for r, u in enumerate(users):
        seen = X[u].indices
        als_lists[u] = top_n(U[u] @ V.T, seen, CANDIDATES)
        tt_lists[u] = top_n(S_tt[r], seen, CANDIDATES)
    fused = {u: fuse(als_lists[u], tt_lists[u]) for u in users}

    def show(name, recs):
        print(f"{name:<18} recall@10 {recall_at_k(recs, targets):.4f}  ndcg@10 {ndcg_at_k(recs, targets):.4f}  "
              f"cold {recall_on(recs, targets, cold):.4f}  coverage {coverage(recs, n_items):.1%}  "
              f"genres/list {genres_per_list(recs, genre):.2f}")

    show("ALS only", {u: list(l) for u, l in als_lists.items()})
    show("two-tower only", {u: list(l) for u, l in tt_lists.items()})
    show("fused", fused)
    for lam in (0.9, 0.7, 0.5):
        show(f"fused + MMR {lam}", {u: mmr(fused[u][:50], sim, lam) for u in users})
    diverse = {u: mmr(fused[u][:50], sim, 0.7) for u in users}
    for slots in (1, 2):
        show(f"+ {slots} new-book slot" + ("s" if slots > 1 else ""),
             {u: with_new_book_slots(diverse[u], tt_lists[u], cold, slots) for u in users})

    final = {u: with_new_book_slots(diverse[u], tt_lists[u], cold, 1) for u in users}
    with open("data/final_recs.json", "w") as f:
        json.dump({str(u): [int(i) for i in r] for u, r in final.items()}, f)

    # one reader whose shelf already gets two right, to see what the re-ranking changed
    n_genres = train.merge(items, on="item_id").groupby("user_id")["genre"].nunique()
    u = next(u for u in users if len(set(fused[u][:10]) & targets[u]) >= 2 and n_genres[u] >= 3)
    read = train[train["user_id"] == u].merge(items, on="item_id")
    print(f"\nreader {u} has read {len(read)} books; genres: "
          + ", ".join(f"{g} {n}" for g, n in read["genre"].value_counts().items()))
    stronger = with_new_book_slots(mmr(fused[u][:50], sim, 0.5), tt_lists[u], cold, 1)
    for name, recs in [("fused", fused[u][:10]), ("fused + MMR 0.5 + 1 new-book slot", stronger)]:
        print(f"{name}:")
        for i in recs:
            mark = "  <- read in the test window" if i in targets[u] else ""
            new = " (new)" if i in cold else ""
            print(f"  book {i:>4}  {items.title[i]:<28} {genre[i] + new:<22}{mark}")


if __name__ == "__main__":
    main()
```

## Reciprocal rank fusion

Scores from two models are on different scales: ALS dot products and two-tower cosines cannot be
added. Ranks can. Reciprocal rank fusion gives each book `1 / (60 + rank)` from every list it
appears in and sorts by the total. A book ranked highly by both models comes out on top; a book only
one model likes can still make it if it ranks high there. The constant 60 comes from the original
paper and keeps the top few ranks from dominating.

## Maximal marginal relevance

MMR builds the shelf one book at a time. At each step it picks the candidate with the best

`lambda * relevance - (1 - lambda) * highest similarity to a book already picked`

Relevance here is the fused rank, scaled from 1 at the top to near 0 at rank 50. Similarity is the
content cosine from module 5, so two books by the same author, or with the same genre and similar
words, count as similar. Lambda of 1 is the fused order unchanged; smaller values push the shelf to
spread out.

## New-book slots

`with_new_book_slots` keeps the top of the re-ranked list and fills the last one or two places with
the two-tower model's best cold books for that reader. It is a rule, not a score, which makes the
trade explicit: a fixed share of every shelf goes to books that need a chance.

## Results

```bash title="terminal"
python rerank.py
```

```text title="output"
ALS only           recall@10 0.2086  ndcg@10 0.1761  cold 0.0000  coverage 44.7%  genres/list 1.80
two-tower only     recall@10 0.1927  ndcg@10 0.1541  cold 0.2029  coverage 44.6%  genres/list 1.77
fused              recall@10 0.2032  ndcg@10 0.1690  cold 0.0000  coverage 42.3%  genres/list 1.67
fused + MMR 0.9    recall@10 0.2035  ndcg@10 0.1688  cold 0.0000  coverage 41.7%  genres/list 1.77
fused + MMR 0.7    recall@10 0.1985  ndcg@10 0.1644  cold 0.0000  coverage 42.2%  genres/list 2.06
fused + MMR 0.5    recall@10 0.1888  ndcg@10 0.1582  cold 0.0000  coverage 41.8%  genres/list 2.52
+ 1 new-book slot  recall@10 0.1964  ndcg@10 0.1634  cold 0.1422  coverage 44.2%  genres/list 2.02
+ 2 new-book slots recall@10 0.1981  ndcg@10 0.1636  cold 0.3251  coverage 43.2%  genres/list 2.01

reader 15 has read 21 books; genres: mystery 10, fantasy 6, thriller 4, horror 1
fused:
  book 1147  The Case of the Manor        mystery               
  book 1137  The Detective of the Murder  mystery                 <- read in the test window
  book  631  The Secret of the Village    mystery               
  book   37  The Secret of the Murder     mystery               
  book  100  The Clue of the Murder       mystery               
  book  582  The Case of the Manor        mystery               
  book  984  The Manor of the Letter      mystery                 <- read in the test window
  book  678  The Detective of the Letter  mystery               
  book  574  The Clue of the Manor        mystery               
  book  693  The Village of the Detective mystery               
fused + MMR 0.5 + 1 new-book slot:
  book 1147  The Case of the Manor        mystery               
  book 1137  The Detective of the Murder  mystery                 <- read in the test window
  book  631  The Secret of the Village    mystery               
  book   37  The Secret of the Murder     mystery               
  book  715  The Letter of the Clue       mystery               
  book  984  The Manor of the Letter      mystery                 <- read in the test window
  book  574  The Clue of the Manor        mystery               
  book  442  The Shadow of the Sword      fantasy               
  book  693  The Village of the Detective mystery               
  book  318  The Case of the Village      mystery (new)
```

Read the table from the top.

- **Fusion** lands between its two inputs on recall and loses all cold-book hits, for the reason in
  the first quiz question: agreement wins, and only one model can see cold books.
- **MMR** raises distinct genres per shelf from 1.67 to 2.06 at lambda 0.7 and to 2.52 at 0.5. Recall
  falls from 0.203 to 0.199 and then to 0.189. That is a measured price for variety.
- **One new-book slot** brings cold-book recall to 14% for a small loss in recall; two slots bring it
  to 33%.

The example reader reads mostly mysteries, some fantasy and a few thrillers. The fused shelf is all
mystery. With MMR at 0.5 and one new-book slot, a fantasy book and a new mystery appear, and the two
books the reader really went on to start are still there.

## Which to ship

Offline metrics reward showing people more of what they already read, so every diversity rule looks
like a loss here. The benefits, readers discovering a second genre, new books getting their first
readers, fewer complaints that the shelf is repetitive, only show up in behaviour over time. That is
why these rules are set as product decisions with a small, known offline cost, and then tested
online. The final shelf saved by the script uses MMR at 0.7 and one new-book slot; the next lesson
tests it against the popularity shelf.

## Scaling the stages

At ShelfWise's size every stage runs for all readers in seconds. At large scale, retrieval uses
approximate nearest-neighbour indexes over the book vectors, ranking uses a heavier model with many
features over a few hundred candidates, and re-ranking rules run last, on a list short enough that
an O(k × candidates) loop like `mmr` costs nothing.
