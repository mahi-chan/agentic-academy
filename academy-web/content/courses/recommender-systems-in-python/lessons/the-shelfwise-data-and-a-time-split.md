---
title: "The ShelfWise data and a time-based split"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Generate the ShelfWise data and describe its shape: readers, books, events, and how skewed they are"
  - "Split interactions by time so the test window comes strictly after the training data"
  - "Build a sparse reader-by-book matrix and explain why it is stored sparse"
resources:
  - title: "Sparse arrays in SciPy"
    url: "https://docs.scipy.org/doc/scipy/reference/sparse.html"
    type: documentation
    source: "SciPy"
    note: "CSR matrices, used for the reader-by-book table throughout the course."
  - title: "A Troubling Analysis of Reproducibility and Progress in Recommender Systems Research"
    url: "https://arxiv.org/abs/1911.07698"
    type: paper
    source: "Ferrari Dacrema et al., 2019"
    note: "Why careful splits and well-tuned simple baselines matter: many published neural models did not beat them."
quiz:
  - question: "Why split by time instead of picking random interactions for the test set?"
    options:
      - "A random split lets the model learn from reads that happened after the ones it is tested on"
      - "Random splits make the test set too small"
      - "Time splits make every model score higher"
    answer: 0
    explanation: "In production you always predict the future from the past. A random split leaks future behaviour, such as a book that became popular later, into training, and makes every model look better than it will be."
  - question: "Why does time_split remove test reads of books the reader had already read before the cutoff?"
    options:
      - "Recommenders here skip books a reader already has, so those reads could never be hit"
      - "Repeated reads are errors in the data"
      - "It makes the test window shorter"
    answer: 0
    explanation: "The shelf only shows new books. Counting rereads as targets would punish every model for something it is designed not to do. Some products do recommend repeats, such as groceries or songs, and there you would keep them."
exercises:
  - title: "How sparse is it?"
    prompt: |
      Using interaction_matrix on the training data, print the share of cells that are filled, the
      number of readers in the test window who have fewer than 5 training reads, and how many test
      readers have at least one target book.
    hint: "X.nnz is the number of stored values; X.sum(1) gives reads per reader."
    solution: |
      ```python
      import numpy as np
      from data import TEST_START, interaction_matrix, load, time_split

      items, events = load()
      train, targets = time_split(events, TEST_START)
      X = interaction_matrix(train, events["user_id"].max() + 1, len(items))
      print(f"filled: {X.nnz / (X.shape[0] * X.shape[1]):.2%}")
      reads = np.asarray(X.sum(1)).ravel()
      print("test readers with fewer than 5 reads:", sum(reads[u] < 5 for u in targets))
      print("test readers:", len(targets))
      ```

      It prints 1.70% filled, 286 test readers with fewer than 5 reads, and 2,693 test readers.
      So 1.7% of cells are filled, which is typical and still dense compared with real catalogues,
      where it is often well under 0.1%. A dense float32 array would be mostly zeros; CSR stores only
      the filled cells.
---

## Set up the project

Make one folder for the whole course, create a virtual environment and install the pinned
libraries. Every script runs on a laptop CPU in seconds; no GPU is needed.

```text title="requirements.txt"
numpy==2.5.5
pandas==3.1.2
scipy==1.18.1
scikit-learn==1.10.0
torch==2.15.0
```

```bash title="terminal"
mkdir shelfwise && cd shelfwise
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Generate the data

ShelfWise has 1,200 books, 3,000 readers and a year of reading events. The generator gives each book
an author and a genre, and a hidden taste vector close to its author's. Each reader gets one to three
favourite genres, a taste vector near those genres, a start day and an activity level. On each
reading day, a reader picks an unread, already released book with a probability that grows with how
well it matches their taste and how popular it is. About one book in ten is released in the last two
months of the year, so it has few or no reads before the test window.

```python title="make_data.py"
"""Generate the ShelfWise reading data: books, readers and a year of reading events.

Fixed seed, so every run writes the same three CSV files into data/.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 11
N_USERS, N_ITEMS, N_AUTHORS, DIM = 3000, 1200, 300, 16
DAYS = 365
GENRES = ["fantasy", "science fiction", "mystery", "thriller", "romance", "history",
          "biography", "science", "self help", "business", "poetry", "horror"]
WORDS = {
    "fantasy": "dragon crown sword realm mage throne shadow kingdom",
    "science fiction": "star planet machine signal orbit colony drift void",
    "mystery": "murder secret letter village detective case clue manor",
    "thriller": "hunt agent night protocol target escape code edge",
    "romance": "heart summer wedding promise kiss love letter bloom",
    "history": "empire war century revolution river ancient silk siege",
    "biography": "life story journey memoir years portrait voice road",
    "science": "brain universe gene atom evolution climate number cell",
    "self help": "habit mind focus calm power change simple daily",
    "business": "startup market money leader strategy growth team scale",
    "poetry": "rain moon songs salt light hours bones garden",
    "horror": "house hollow blood whisper dark grave hunger ghost",
}


def main(out=Path("data")):
    rng = np.random.default_rng(SEED)
    out.mkdir(exist_ok=True)
    centroids = rng.normal(size=(len(GENRES), DIM))

    # Books: genre share follows a long tail; authors write in one main genre.
    genre_p = np.array([0.16, 0.12, 0.13, 0.11, 0.12, 0.07, 0.05, 0.06, 0.06, 0.05, 0.03, 0.04])
    author_genre = rng.choice(len(GENRES), N_AUTHORS, p=genre_p)
    author_vec = centroids[author_genre] + 0.5 * rng.normal(size=(N_AUTHORS, DIM))
    item_author = rng.integers(0, N_AUTHORS, N_ITEMS)
    item_genre = author_genre[item_author]
    item_vec = author_vec[item_author] + 0.6 * rng.normal(size=(N_ITEMS, DIM))
    popularity = rng.lognormal(0, 1.0, N_ITEMS)
    release_day = np.where(rng.random(N_ITEMS) < 0.1, rng.integers(DAYS - 60, DAYS - 10, N_ITEMS), 0)
    titles = []
    for g in item_genre:
        w = rng.choice(WORDS[GENRES[g]].split(), 2, replace=False)
        titles.append(f"The {w[0].title()} of the {w[1].title()}")
    items = pd.DataFrame({"item_id": np.arange(N_ITEMS), "title": titles,
                          "author": [f"author_{a:03d}" for a in item_author],
                          "genre": [GENRES[g] for g in item_genre], "release_day": release_day})

    # Readers: one to three favourite genres, and very different activity levels.
    user_vec = np.zeros((N_USERS, DIM))
    for u in range(N_USERS):
        favs = rng.choice(len(GENRES), rng.integers(1, 4), replace=False, p=genre_p)
        user_vec[u] = centroids[favs].mean(0) + 0.7 * rng.normal(size=DIM)
    activity = np.clip(rng.lognormal(3.0, 0.8, N_USERS).astype(int), 5, 250)
    start = rng.integers(0, DAYS - 30, N_USERS)

    rows = []
    for u in range(N_USERS):
        days = np.sort(rng.integers(start[u], DAYS, activity[u]))
        taste = user_vec[u] @ item_vec.T / np.sqrt(DIM)
        seen = set()
        for d in days:
            ok = (release_day <= d)
            logit = 1.6 * taste + 0.8 * np.log(popularity)
            logit[~ok] = -np.inf
            logit[list(seen)] = -np.inf
            p = np.exp(logit - logit[ok].max()); p /= p.sum()
            i = rng.choice(N_ITEMS, p=p)
            seen.add(i)
            rows.append((u, i, int(d)))
    events = pd.DataFrame(rows, columns=["user_id", "item_id", "day"])
    users = pd.DataFrame({"user_id": np.arange(N_USERS), "joined_day": start})

    items.to_csv(out / "items.csv", index=False)
    users.to_csv(out / "users.csv", index=False)
    events.to_csv(out / "events.csv", index=False)
    print(f"books {len(items):,}  readers {len(users):,}  reading events {len(events):,}")
    per_user = events.groupby("user_id").size()
    print(f"events per reader: median {per_user.median():.0f}, max {per_user.max()}")
    counts = events["item_id"].value_counts()
    top = counts.head(int(0.1 * N_ITEMS)).sum() / len(events)
    print(f"top 10% of books get {top:.0%} of reads; {(counts.reindex(range(N_ITEMS)).fillna(0) == 0).sum()} books never read")
    print(f"new books released in the last 60 days: {(release_day > 0).sum()}")


if __name__ == "__main__":
    main()
```

```bash title="terminal"
python make_data.py
```

```text title="output"
books 1,200  readers 3,000  reading events 82,584
events per reader: median 20, max 250
top 10% of books get 31% of reads; 0 books never read
new books released in the last 60 days: 125
```

Look at the shape before modelling. The median reader has 20 reads and the busiest has 250, so a few
readers produce much of the data. The top 10% of books get 31% of reads. Both are normal: real
interaction data is always skewed like this, and it is why popularity is such a strong baseline.

```text title="output"
item_id,title,author,genre,release_day
0,The Empire of the War,author_203,history,0
1,The Startup of the Market,author_097,business,311
2,The Love of the Promise,author_193,romance,0
```

```text title="output"
user_id,item_id,day
0,7,98
0,408,98
0,738,99
```

Events are one row per start: reader, book and day of the year. There are no ratings; this is
implicit feedback.

## Split by time

The data helpers live in one file so every later script uses the same split.

```python title="data.py"
"""Load ShelfWise data, split it by time, and build the sparse user-item matrix."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

DATA = Path("data")
TEST_START = 330   # the last 35 days are the test window
VALID_START = 295  # for tuning: train on days before 295, check on days 295 to 329


def load():
    items = pd.read_csv(DATA / "items.csv")
    events = pd.read_csv(DATA / "events.csv")
    return items, events


def time_split(events, start, end=None):
    """Train on everything before `start`; the targets are new books read from `start` on."""
    train = events[events["day"] < start]
    test = events[(events["day"] >= start) & ((events["day"] < end) if end else True)]
    seen = set(zip(train["user_id"], train["item_id"]))
    test = test[[(u, i) not in seen for u, i in zip(test["user_id"], test["item_id"])]]
    test = test[test["user_id"].isin(train["user_id"])]  # cold users are a separate problem
    targets = test.groupby("user_id")["item_id"].apply(set).to_dict()
    return train, targets


def interaction_matrix(train, n_users, n_items):
    """Rows are readers, columns are books, 1 where the reader read the book."""
    m = sparse.csr_matrix((np.ones(len(train), dtype=np.float32),
                           (train["user_id"], train["item_id"])), shape=(n_users, n_items))
    m.data[:] = 1.0  # a reader who appears twice for a book still counts once
    return m
```

`time_split` trains on everything before a cutoff day and tests on what happens after it. The final
test window is the last 35 days, from day 330. A second, earlier window, days 295 to 329, is for
tuning: you train on days before 295, try settings, and keep the best. Only then do you train on all
days before 330 and score the test window once. If you tune on the test window, you are fitting to
it, and the score stops meaning anything.

The targets for each reader are the new books they read in the window. Two kinds of test reads are
dropped:

- **Books the reader already read before the cutoff.** The shelf never shows those, so they could
  never be hit.
- **Readers with no reads before the cutoff.** A recommender that has never seen a reader cannot
  personalise. New readers are a separate problem, usually handled with popular or onboarding
  choices, and mixing them in would blur the comparison.

## The interaction matrix

Most models work on a matrix with one row per reader and one column per book, holding 1 where the
reader read the book. With 3,000 readers and 1,200 books that is 3.6 million cells, of which about
61,000 are filled. A compressed sparse row (CSR) matrix stores just the filled cells and makes two
operations fast: getting all books in one row, and multiplying the matrix by vectors or other
matrices. Item-kNN, ALS and the content model all lean on those.

`interaction_matrix` sets every stored value to 1 so that a reader who appears twice for a book still
counts once. In this data that never happens, because readers do not reread, but real logs often
contain duplicates, and it is cheaper to guard against them once here.

## What you have

You now have three CSV files, a split that respects time, and a sparse matrix. In the next module
you write the metrics every model is judged by, and the popularity baselines that every model has
to beat.

## Checks before any model

Look at the split before you train on it. Four quick checks catch most mistakes:

- **No overlap in time.** The last day in train must be before the first day in the targets.
- **No repeats in the targets.** A target that the reader already read in train would reward a model
  for showing old books.
- **How many readers drop out.** Readers who first appear in the test window have no history, so they
  are removed and handled separately, the way a sign-up flow would.
- **How many targets each reader has.** A reader with one target and a reader with forty are treated
  equally by recall averaged over readers, which is usually what a product wants.
