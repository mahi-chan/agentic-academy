---
title: "Measuring recommendations offline"
type: handsOn
estimatedMinutes: 45
objectives:
  - "Compute recall@k and NDCG@k for top-k lists and explain what each rewards"
  - "Measure catalogue coverage and the popularity of what is shown, next to accuracy"
  - "Avoid the common evaluation mistakes: tuning on the test window, leaking the future and comparing untuned baselines"
resources:
  - title: "Metrics and scoring"
    url: "https://scikit-learn.org/stable/modules/model_evaluation.html"
    type: documentation
    source: "scikit-learn"
    note: "Includes NDCG and other ranking metrics, with formulas."
  - title: "Evaluation Metrics for Item Recommendation under Sampling"
    url: "https://arxiv.org/abs/1912.02263"
    type: paper
    source: "Rendle, 2019"
    note: "Why ranking against all items, as this course does, beats ranking against a small sample of negatives."
videos:
  - youtubeId: "BD9TkvEsKwM"
    title: "Evaluation Measures for Search and Recommender Systems"
    channel: "James Briggs"
quiz:
  - question: "Two models each put one of a reader's target books in their top ten. Model A puts it first, model B tenth. Which metric tells them apart?"
    options:
      - "NDCG@10, because it gives more credit to hits near the top"
      - "Recall@10, because it counts hits"
      - "Coverage, because it counts distinct books"
    answer: 0
    explanation: "Recall@10 is the same for both: one hit. NDCG divides each hit's gain by log2 of its position plus one, so a hit at position 1 is worth more than one at position 10."
  - question: "A model has the best recall@10 but its coverage is 2%. What does that suggest?"
    options:
      - "It shows nearly everyone the same few books, which may hurt discovery and the long tail"
      - "It is overfitting the test window"
      - "Coverage is broken"
    answer: 0
    explanation: "Coverage is the share of the catalogue that appears in anyone's top ten. Two percent means about 24 books fill every shelf. Recall alone cannot see that."
exercises:
  - title: "Precision and hit rate"
    prompt: |
      Add two metrics to metrics.py: precision@k (hits divided by k, averaged over readers) and hit
      rate@k (the share of readers with at least one hit). Print both for the popularity baseline in
      the next lesson. Why is precision@10 lower than recall@10 here?
    hint: "Recall divides by min(len(targets), k); precision always divides by k."
    solution: |
      ```python
      def precision_at_k(recs, targets, k=10):
          return np.mean([len(set(recs[u][:k]) & t) / k for u, t in targets.items()])


      def hit_rate_at_k(recs, targets, k=10):
          return np.mean([bool(set(recs[u][:k]) & t) for u, t in targets.items()])
      ```

      For the popularity shelf it prints precision@10 0.026 and hit rate@10 0.205, against recall@10
      0.049. Precision is lower than recall because many readers have
      fewer than ten target books, and recall divides by that smaller number. Hit rate is much higher
      than both, because it only asks whether the shelf got at least one right. Product teams often
      like hit rate because it maps to "did the shelf do anything for this person"; it says nothing
      about the rest of the list.
---

## What a good list is

A recommender returns an ordered list. Offline, you hide what each reader did in the test window,
ask for their top ten, and compare. Three questions matter:

1. **How many of the hidden reads are on the list?** That is recall.
2. **Are they near the top?** That is NDCG.
3. **What does the list look like across everyone?** That is coverage and popularity.

The first two reward accuracy. The third keeps you honest about what accuracy costs.

```python title="metrics.py"
"""Offline ranking metrics for top-k recommendation."""
import numpy as np


def recall_at_k(recs, targets, k=10):
    return np.mean([len(set(recs[u][:k]) & t) / min(len(t), k) for u, t in targets.items()])


def recall_on(recs, targets, subset, k=10):
    """Recall counted only over target books in `subset` (for example, cold books)."""
    hits, total = 0, 0
    for u, t in targets.items():
        t = t & subset
        if t:
            hits += len(set(recs[u][:k]) & t); total += len(t)
    return hits / max(total, 1)


def ndcg_at_k(recs, targets, k=10):
    scores = []
    for u, t in targets.items():
        gains = [1.0 / np.log2(r + 2) for r, i in enumerate(recs[u][:k]) if i in t]
        ideal = sum(1.0 / np.log2(r + 2) for r in range(min(len(t), k)))
        scores.append(sum(gains) / ideal)
    return np.mean(scores)


def coverage(recs, n_items, k=10):
    """Share of the catalogue that appears in at least one top-k list."""
    return len({i for r in recs.values() for i in r[:k]}) / n_items


def mean_popularity_rank(recs, item_counts, k=10):
    """Average popularity rank of what we show (1 = the most read book). Lower means more mainstream."""
    rank = {i: r + 1 for r, i in enumerate(np.argsort(-item_counts))}
    return np.mean([rank[i] for r in recs.values() for i in r[:k]])


def report(name, recs, targets, n_items, item_counts, k=10):
    print(f"{name:<14} recall@{k} {recall_at_k(recs, targets, k):.4f}  ndcg@{k} {ndcg_at_k(recs, targets, k):.4f}  "
          f"coverage {coverage(recs, n_items, k):.1%}  popularity rank {mean_popularity_rank(recs, item_counts, k):.0f}")
```

## Recall@k

For one reader, recall@10 is the number of target books in the top ten divided by the number that
could have fitted: `min(len(targets), 10)`. Capping the denominator at ten means a reader with forty
target books is not impossible to satisfy. The metric is averaged over readers, so every reader
counts the same, whether they read two books in the window or forty.

Recall is easy to explain: "on average, one in five of the books a reader went on to start was on
their shelf". It ignores order inside the list.

## NDCG@k

Normalised discounted cumulative gain gives each hit a gain of `1 / log2(position + 1)`, counting
positions from 1. A hit in first place is worth 1.0, second place 0.63, tenth place 0.29. The total
is divided by the best possible total for that reader, so a perfect list scores 1.0.

NDCG matters because people look at the top first. A model that pushes the right book from tenth
to first is better, and only NDCG sees it. In this course recall and NDCG usually move together; when
they disagree, the model changed the order inside the list.

`recall_on` is a narrower version of recall for module 5. It counts only target books in a chosen
set, such as books that had no reads before the test window, and divides the hits by all target
reads of those books. It answers one question: when readers went on to read a new book, did our
shelf show it?

## Coverage and popularity

`coverage` is the share of all books that appear in at least one reader's top ten. `mean_popularity_rank`
is the average popularity rank of what is shown, where 1 is the most read book. A model that
recommends the same 24 bestsellers to everyone has coverage near 2% and a popularity rank near 12.

Neither metric is good or bad by itself. A shelf can be accurate and narrow. Watching them together
tells you whether a gain in accuracy came from personalisation or from leaning harder on popular
books.

## Rank against the whole catalogue

Every score in this course ranks a reader's target books against all unread books, not against a
small random sample. Ranking against 100 sampled negatives is common in papers because it is cheap,
but it changes which model looks best and inflates every number. With 1,200 books there is no reason
to sample.

## Mistakes to avoid

- **Tuning on the test window.** Choose settings on the validation window, then score the test
  window once. Every tuning loop in this course follows that rule.
- **Leaking the future.** Popularity, similarity and embeddings must come from training data only.
  A popularity baseline that counts test-window reads will look excellent and be useless.
- **Comparing against weak baselines.** A neural model that beats an untuned baseline has proved
  little. Tune the simple model too: item-kNN and ALS both gain several points from tuning.
- **Trusting small differences.** With about 2,700 test readers, a recall gap of 0.002 is noise.
  When two models are close, rerun with another seed or bootstrap readers before choosing.

## What the numbers will look like

Recall@10 near 0.2 sounds low. It is normal: readers start many books, and the shelf has ten slots.
What matters is the gap between models on the same split. You will see random ordering near 0.01,
popularity near 0.05, and the best personalised models near 0.21.

## Run it

The metrics have no script of their own; every model script imports `report`. The next lesson runs
them for the first time, on three baselines.
