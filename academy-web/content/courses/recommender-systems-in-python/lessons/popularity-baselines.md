---
title: "Popularity baselines"
type: handsOn
estimatedMinutes: 35
objectives:
  - "Build random, popular and recently popular baselines and score them with the shared metrics"
  - "Write the top-k helper that excludes books a reader already has"
  - "Explain why a recent popularity window beats all-time popularity"
resources:
  - title: "numpy.argpartition"
    url: "https://numpy.org/doc/stable/reference/generated/numpy.argpartition.html"
    type: documentation
    source: "NumPy"
    note: "Finds the top k scores without sorting the whole array, used in top_k."
  - title: "Rules of Machine Learning"
    url: "https://developers.google.com/machine-learning/guides/rules-of-ml"
    type: article
    source: "Google for Developers"
    note: "Rule 1 and onwards: start with a simple, well-understood baseline before any model."
quiz:
  - question: "Why does 'popular in the last 30 days' beat 'popular of all time' on the test window?"
    options:
      - "Tastes and new releases shift; recent reads are closer to what people read next"
      - "It uses test-window data"
      - "It recommends more books"
    answer: 0
    explanation: "Both use only reads before day 330. The recent window favours books that are rising, including some released late in the year, and those are what readers start next."
  - question: "Why does the random baseline have 100% coverage and the worst recall?"
    options:
      - "Each reader gets a different random list, so every book appears somewhere, but almost none are wanted"
      - "Random lists include books the reader already read"
      - "Coverage is calculated incorrectly for random scores"
    answer: 0
    explanation: "Coverage measures spread, not usefulness. The random shelf is the extreme: it reaches the whole catalogue and helps almost no one."
exercises:
  - title: "Choose the window"
    prompt: |
      Try popularity windows of 7, 14, 30, 60 and 120 days on the validation window (train before
      day 295, test days 295 to 329). Which is best? Then score that window once on the test window.
    hint: "Use time_split(events, VALID_START, TEST_START) and count reads with day >= VALID_START - window."
    solution: |
      ```python
      import numpy as np
      from baselines import recommend_all
      from data import TEST_START, VALID_START, interaction_matrix, load, time_split
      from metrics import recall_at_k

      items, events = load()
      n_users, n_items = events["user_id"].max() + 1, len(items)
      train, targets = time_split(events, VALID_START, TEST_START)
      X = interaction_matrix(train, n_users, n_items)
      for window in (7, 14, 30, 60, 120):
          recent = train[train["day"] >= VALID_START - window]
          counts = np.bincount(recent["item_id"], minlength=n_items).astype(float)
          print(window, round(recall_at_k(recommend_all(lambda u: counts, targets, X), targets), 4))
      ```

      On validation it prints 0.0424, 0.0420, 0.0463, 0.0486 and 0.0480, so 60 days wins. Scored once
      on the test window, the 60-day shelf gets 0.0525, below the 30-day shelf's 0.0562 from the
      lesson. That is the honest outcome: the setting that won on validation is not always the one
      that would have won on test, and you still report 0.0525, because choosing by the test number
      would be tuning on it. Short windows react faster to new books but are noisier; long windows
      drift back towards all-time popularity.
---

## The first scores

Before any model, measure the obvious alternatives. They tell you how hard the problem is and give
every later model a number to beat.

```python title="baselines.py"
"""Popularity baselines: the bar every recommender has to clear."""
import numpy as np

from data import TEST_START, interaction_matrix, load, time_split
from metrics import report


def top_k(scores, seen_row, k=10):
    """Highest scores first, skipping books the reader already has."""
    s = scores.copy()
    s[seen_row] = -np.inf
    idx = np.argpartition(-s, k)[:k]
    return idx[np.argsort(-s[idx])].tolist()


def recommend_all(score_fn, users, X, k=10):
    return {u: top_k(score_fn(u), X[u].indices, k) for u in users}


def main():
    items, events = load()
    train, targets = time_split(events, TEST_START)
    n_users, n_items = events["user_id"].max() + 1, len(items)
    X = interaction_matrix(train, n_users, n_items)
    counts = np.asarray(X.sum(0)).ravel()
    print(f"train events {len(train):,}  test readers {len(targets):,}  "
          f"test targets {sum(len(t) for t in targets.values()):,}")

    rng = np.random.default_rng(0)
    report("random", recommend_all(lambda u: rng.random(n_items), targets, X), targets, n_items, counts)
    report("popular", recommend_all(lambda u: counts, targets, X), targets, n_items, counts)

    recent = train[train["day"] >= TEST_START - 30]
    recent_counts = np.bincount(recent["item_id"], minlength=n_items).astype(float)
    report("popular 30d", recommend_all(lambda u: recent_counts, targets, X), targets, n_items, counts)


if __name__ == "__main__":
    main()
```

```bash title="terminal"
python baselines.py
```

```text title="output"
train events 61,226  test readers 2,693  test targets 19,905
random         recall@10 0.0084  ndcg@10 0.0070  coverage 100.0%  popularity rank 603
popular        recall@10 0.0488  ndcg@10 0.0409  coverage 2.0%  popularity rank 6
popular 30d    recall@10 0.0562  ndcg@10 0.0476  coverage 2.1%  popularity rank 29
```

## Reading the table

**Random** gives each reader a different random order. It reaches the whole catalogue (coverage
100%) and almost never helps: recall@10 of 0.008. That is roughly what you get by chance with 1,200
books.

**Popular** shows every reader the most read books they have not already read. Recall jumps six-fold
to 0.049. Coverage is 2%: the same couple of dozen books fill everyone's shelf, and their average
popularity rank is 6.

**Popular 30d** counts only the last 30 days before the cutoff. It is better again, 0.056, because
readers are drawn to what is current: books released late in the year and books that are rising.
Recent popularity is the baseline most production teams keep running, because it costs nothing and
it adapts on its own.

## The top-k helper

`top_k` is shared by every model in the course. It copies the scores, sets the reader's already read
books to minus infinity, and uses `np.argpartition` to find the top k without sorting all 1,200
scores, then sorts just those k. `recommend_all` calls it once per test reader with a scoring
function, so every model only has to say how it scores one reader.

Excluding already read books is a product decision. ShelfWise readers rarely reread, so showing a
book they finished is wasted space. A grocery or music app would make the opposite choice.

## Why baselines matter

It is tempting to skip straight to a neural model. Published work shows why you should not: careful
reproductions have found that many deep recommendation models did not beat well-tuned neighbourhood
methods or simple factorisation on the same data. A baseline you tuned and measured on the same split
is the only way to know your model earned its complexity.

## What popularity misses

Popularity has no idea who the reader is. A reader who has only ever read poetry gets the same
thrillers as everyone else. The gap between 0.056 and what a personalised model can reach is the
value of personalisation, and the next module captures most of it with a method that is almost as
simple: books read by the same people.

## Other cheap baselines worth knowing

Popularity has a few variations that teams keep around because they are nearly free:

- **Popular in the reader's favourite genre.** Count reads per book, then for each reader keep only
  books in the genre they read most. It is a first, crude step toward personalisation and often a
  surprisingly strong one when tastes split cleanly by category.
- **Trending.** Rank books by how much their reads grew from one week to the next, not by the total.
  It favours rising books over books that are big but flat, which is what a "new and noteworthy"
  shelf wants.
- **Decayed popularity.** Instead of a hard 30-day window, weight every read by how recent it is, for
  example by halving the weight every two weeks. It changes more smoothly than a window and has one
  number to tune instead of a cutoff.

Each of these is a scoring function, so each fits into `recommend_all` in a couple of lines and is
measured with exactly the same metrics.

## Tuning a baseline is fair, and necessary

The 30-day window was not picked out of the air: the exercise below compares several windows on the
validation days and only then scores the chosen one on the test window. Treat every baseline the way
you will treat your models. If you tune your model on validation data and leave the baseline at a
guess, the comparison flatters the model. The fair version is the same split, the same tuning budget
and the same metrics for everything you compare.

## When popularity is the right answer

Some places in a product should stay popular on purpose: the home page for a reader who just signed
up and has no history, a "most read this week" shelf people expect to be the same for everyone, and
any shelf shown when the personalised service is down. Keep the baseline running in production as
the fallback for all three.
