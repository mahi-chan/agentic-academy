---
title: "Hybrids and the cold-start problem"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Measure how much of the test window is cold books, and what each model does for them"
  - "Map content features to collaborative vectors with ridge regression, so new books get ALS vectors"
  - "Diagnose why predicted vectors score too low, and correct their scale"
resources:
  - title: "Ridge regression"
    url: "https://scikit-learn.org/stable/modules/linear_model.html#ridge-regression-and-classification"
    type: documentation
    source: "scikit-learn"
    note: "The linear model used to map content vectors to ALS vectors."
  - title: "DropoutNet: Addressing Cold Start in Recommender Systems"
    url: "https://papers.nips.cc/paper/7081-dropoutnet-addressing-cold-start-in-recommender-systems"
    type: paper
    source: "Volkovs, Yu and Poutanen, NeurIPS 2017"
    note: "The idea behind the two-tower model's id dropout: train so content alone can stand in for missing behaviour."
videos:
  - youtubeId: "UFpF108gyaw"
    title: "Mitigating the challenges of cold start in TensorFlow Recommenders"
    channel: "TensorFlow"
quiz:
  - question: "Why does the hybrid fit the ridge mapping on warm books only?"
    options:
      - "Only warm books have trained ALS vectors to learn from; cold books' vectors are all zero"
      - "Cold books have no content"
      - "Ridge cannot handle more than 1,000 rows"
    answer: 0
    explanation: "The mapping learns 'books with this author and genre tend to have this ALS vector' from books that have both. It is then applied to books that only have content."
  - question: "Predicted cold-book vectors have a median length of 0.72, warm vectors 0.95. What does that do?"
    options:
      - "Cold books score lower than they should, so they rarely reach a top ten"
      - "Nothing, because only the direction matters in a dot product"
      - "Cold books score higher"
    answer: 0
    explanation: "Scores are dot products, so length matters. Regression to the mean shrinks predictions; rescaling them, as the exercise does, recovers most of the lost cold-book recall."
exercises:
  - title: "Fix the scale"
    prompt: |
      Print the median vector length of warm books and of predicted cold books. Then multiply the
      predicted vectors by 1.0, 1.5, 2.0 and 3.0 and report overall and cold-book recall@10. Which
      scale would you ship, and what does a too-large scale cost?
    hint: "np.linalg.norm(V, axis=1) gives each row's length."
    solution: |
      ```python
      import numpy as np
      from sklearn.linear_model import Ridge

      from als import fit
      from baselines import recommend_all
      from content import content_features
      from data import TEST_START, interaction_matrix, load, time_split
      from metrics import recall_at_k, recall_on

      items, events = load()
      train, targets = time_split(events, TEST_START)
      X = interaction_matrix(train, events["user_id"].max() + 1, len(items))
      counts = np.asarray(X.sum(0)).ravel()
      warm, cold_idx = np.flatnonzero(counts > 0), np.flatnonzero(counts == 0)
      cold = set(cold_idx)
      U, V = fit(X)
      C = content_features(items)
      pred = Ridge(alpha=1.0).fit(C[warm], V[warm]).predict(C[cold_idx])
      print(f"median length: warm {np.median(np.linalg.norm(V[warm], axis=1)):.3f}, "
            f"predicted cold {np.median(np.linalg.norm(pred, axis=1)):.3f}")
      for scale in (1.0, 1.5, 2.0, 3.0):
          Vh = V.copy(); Vh[cold_idx] = scale * pred
          recs = recommend_all(lambda u: U[u] @ Vh.T, targets, X)
          print(f"scale {scale}: recall@10 {recall_at_k(recs, targets):.4f}  cold {recall_on(recs, targets, cold):.4f}")
      ```

      ```text title="output"
      median length: warm 0.946, predicted cold 0.721
      scale 1.0: recall@10 0.2109  cold 0.0511
      scale 1.5: recall@10 0.2094  cold 0.3786
      scale 2.0: recall@10 0.1830  cold 0.5767
      scale 3.0: recall@10 0.1331  cold 0.6789
      ```

      At 1.5 cold-book recall jumps from 5% to 38% while overall recall barely moves. Beyond that,
      cold books crowd out warm ones the reader would have read, and overall recall falls fast. That
      is the real trade: every slot given to a new book is taken from an established one. Choose the
      scale on the validation window, and watch both numbers.
---

## The cold-start problem

Every catalogue keeps adding items, and every new item starts with no behaviour. In ShelfWise, 68
books have no reads before day 330, and they account for 6.3% of what readers start in the test
window. Collaborative models never show them. If they are never shown, they never get reads, so they
stay cold: the feedback loop from lesson 1 in its plainest form.

There are two cold-start problems. **New items** have content but no behaviour; this lesson solves
that. **New readers** have no history; fold-in from the ALS lesson handles readers with a few reads,
and popular or onboarding choices handle readers with none.

## Three ways to combine

1. **Switch**: use content for cold books, collaborative filtering for the rest. Simple, but the two
   scores are on different scales, so mixing them in one list needs care.
2. **Blend**: a weighted sum of scores. Needs the same care with scales, and one weight for all books.
3. **Map**: learn to predict a book's collaborative vector from its content, then use the predicted
   vector wherever the real one is missing. One model, one scale, and every book can be scored.

The script uses the third.

## Learn the mapping

`content.py` (from the last lesson) ends with the hybrid. It fits a ridge regression from each warm
book's TF-IDF vector to its ALS vector: 32 outputs, one per factor. The regression learns, for
example, that books by a given author sit in a particular region of taste space. It is then applied
to the cold books' content, and the predicted vectors are written into a copy of V. Readers keep
their ALS vectors, so warm books are scored exactly as before.

```text title="output"
books with no reads before day 330: 68; they are 1,252 of 19,905 test targets (6.3%)
content        recall@10 0.0921  ndcg@10 0.0741  coverage 96.4%  popularity rank 581
               recall@10 on cold books 0.1438
ALS            recall@10 0.2086  ndcg@10 0.1761  coverage 44.7%  popularity rank 105
               recall@10 on cold books 0.0000
hybrid         recall@10 0.2109  ndcg@10 0.1780  coverage 45.1%  popularity rank 110
               recall@10 on cold books 0.0511
```

The hybrid line shows a small overall gain, 0.2109 against ALS's 0.2086, and cold-book recall of
5%. That is better than ALS's zero but well below the content model's 14%, which is a sign that
something is off.

## Why the predictions score low

Regression predicts the average vector for books like this one, and averages are shorter than
individual vectors: specific directions cancel out. The median warm vector has length 0.95; the
median predicted cold vector has length 0.72. Since scores are dot products, cold books score about
a quarter lower than a warm book pointing the same way, and few of them reach a top ten. The exercise
measures this and corrects it with a scale factor. At 1.5, cold-book recall rises to 38% while
overall recall barely moves.

## The two-tower model did this by design

The two-tower model from module 4 reached 20% cold-book recall without any of this, because id
dropout trained its book tower to produce useful vectors from genre and author alone, on the same
scale as everything else. That is the DropoutNet idea: train the model under the conditions it will
face. The ridge mapping is the quick version you can add to an existing ALS system in a few lines.

## Choosing the trade

New books need a chance, and each slot they take costs a slot for a book the reader might have read.
Offline numbers can show the cost, but not the benefit: a new book that gets shown gets reads, and
its future recommendations improve. Most teams set this trade deliberately, with a fixed number of
slots or a boost for new items, and test it online. Module 6 does both.

## Cold readers, not only cold books

New readers are the other half of the problem. A reader with no history gets the popularity shelf
from module 2, which is a reasonable start. Products usually improve on it in two ways: ask a few
questions at sign-up, such as favourite genres or three books they loved, and build a content profile
from the answers; and update the shelf after every one of the first few reads, because a reader with
two reads already has a usable content profile and, for the two-tower model, a short history.
