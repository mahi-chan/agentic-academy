---
title: "Content-based recommendations"
type: handsOn
estimatedMinutes: 45
objectives:
  - "Describe books as TF-IDF vectors from their title, genre and author"
  - "Build reader profiles as the average of the books they read and score books by cosine similarity"
  - "Explain why content alone is weaker than collaborative filtering, and where it is still the right tool"
resources:
  - title: "TfidfVectorizer"
    url: "https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html"
    type: documentation
    source: "scikit-learn"
    note: "Turns each book's text into a weighted bag of words."
quiz:
  - question: "Why does TF-IDF give the token genre_fantasy less weight than a rare title word?"
    options:
      - "Many books share the genre token, so it says less about any one book; rare words are more distinctive"
      - "TF-IDF ignores genres"
      - "Genre tokens are removed as stop words"
    answer: 0
    explanation: "Inverse document frequency lowers the weight of tokens that appear in many documents. A genre shared by 190 books is less specific than an author shared by four."
  - question: "Content-based recall@10 is 0.092, far below ALS's 0.209. What is it still good for?"
    options:
      - "Books with no reads yet, where it hits 14% of target reads and collaborative models hit none"
      - "Nothing; it should be removed"
      - "Readers with long histories"
    answer: 0
    explanation: "Content is available on the day a book is listed. Its value is coverage of new and rarely read books, which the next lesson combines with collaborative filtering."
exercises:
  - title: "Which content helps?"
    prompt: |
      Compare three versions of the book text: genre only, genre plus author, and title plus genre plus
      author. Score the content model on the test window for each. Which is best, and why might title
      words hurt?
    hint: "Build each version as a pandas Series of strings, then repeat the TF-IDF and profile steps."
    solution: |
      ```python
      from sklearn.feature_extraction.text import TfidfVectorizer
      from sklearn.preprocessing import normalize

      from baselines import recommend_all
      from data import TEST_START, interaction_matrix, load, time_split
      from metrics import recall_at_k

      items, events = load()
      train, targets = time_split(events, TEST_START)
      X = interaction_matrix(train, events["user_id"].max() + 1, len(items))
      genre = " genre_" + items["genre"].str.replace(" ", "_")
      variants = {
          "genre only": genre.str.strip(),
          "genre + author": genre + " " + items["author"],
          "title + genre + author": items["title"].str.lower() + genre + " " + items["author"],
      }
      for name, text in variants.items():
          C = normalize(TfidfVectorizer(token_pattern=r"[a-z_0-9]+", stop_words=["the", "of"]).fit_transform(text))
          S = (normalize(X @ C) @ C.T).toarray()
          print(f"{name:<24} recall@10 {recall_at_k(recommend_all(lambda u: S[u], targets, X), targets):.4f}")
      ```

      ```text title="output"
      genre only               recall@10 0.0708
      genre + author           recall@10 0.0978
      title + genre + author   recall@10 0.0921
      ```

      The author adds the most: in this data, books by one author are close in taste. Title words
      hurt a little, because they come from a small word list per genre, so two books share words by
      chance. Real titles are noisier still. More content is not always better; test each field.
---

## Recommending from what a book is

Collaborative filtering knows nothing about books, only who read them. Content-based recommendation
does the opposite: it describes each book by its own attributes and recommends books similar to the
ones a reader liked. In ShelfWise every book has a title, an author and a genre. In a real catalogue
you would add the description, subjects, page count, publication year or an embedding of the text.

```python title="content.py"
"""Content-based scores and a hybrid that can recommend books nobody has read yet."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize

from als import fit as fit_als
from baselines import recommend_all
from data import TEST_START, interaction_matrix, load, time_split
from metrics import recall_at_k, recall_on, report


def item_text(items):
    """One short document per book: title words, the genre as one token, and the author."""
    return (items["title"].str.lower() + " genre_" + items["genre"].str.replace(" ", "_")
            + " " + items["author"]).tolist()


def content_features(items):
    tfidf = TfidfVectorizer(token_pattern=r"[a-z_0-9]+", stop_words=["the", "of"])
    return normalize(tfidf.fit_transform(item_text(items)))


def main():
    items, events = load()
    n_users, n_items = events["user_id"].max() + 1, len(items)
    train, targets = time_split(events, TEST_START)
    X = interaction_matrix(train, n_users, n_items)
    counts = np.asarray(X.sum(0)).ravel()
    cold = set(np.flatnonzero(counts == 0))
    n_targets = sum(len(t) for t in targets.values())
    n_cold = sum(len(t & cold) for t in targets.values())
    print(f"books with no reads before day {TEST_START}: {len(cold)}; "
          f"they are {n_cold:,} of {n_targets:,} test targets ({n_cold / n_targets:.1%})")

    # 1. Content only: a reader's profile is the average of the books they read.
    C = content_features(items)
    profiles = normalize(X @ C)
    S_content = (profiles @ C.T).toarray()
    recs = recommend_all(lambda u: S_content[u], targets, X)
    report("content", recs, targets, n_items, counts)
    print(f"{'':<14} recall@10 on cold books {recall_on(recs, targets, cold):.4f}")

    # 2. Collaborative only: ALS gives cold books an all-zero vector, so it can never show them.
    U, V = fit_als(X)
    recs = recommend_all(lambda u: U[u] @ V.T, targets, X)
    report("ALS", recs, targets, n_items, counts)
    print(f"{'':<14} recall@10 on cold books {recall_on(recs, targets, cold):.4f}")

    # 3. Hybrid: learn to predict a book's ALS vector from its content, then use it for cold books.
    warm = np.flatnonzero(counts > 0)
    mapper = Ridge(alpha=1.0).fit(C[warm], V[warm])
    V_hybrid = V.copy()
    cold_idx = np.flatnonzero(counts == 0)
    V_hybrid[cold_idx] = mapper.predict(C[cold_idx])
    recs = recommend_all(lambda u: U[u] @ V_hybrid.T, targets, X)
    report("hybrid", recs, targets, n_items, counts)
    print(f"{'':<14} recall@10 on cold books {recall_on(recs, targets, cold):.4f}")


if __name__ == "__main__":
    main()
```

This file holds the content model and the hybrid from the next lesson. This lesson covers the first
part of `main` and the two helpers above it.

## Text to vectors

`item_text` builds one short document per book: the title in lower case, the genre as a single token
such as `genre_science_fiction`, and the author id. `TfidfVectorizer` turns these into sparse
vectors. Each token's weight is its count in the document times its **inverse document frequency**:
tokens that appear in many books, like a genre, get low weight; tokens in few books, like an author,
get high weight. The words "the" and "of" appear in every title and are dropped. Rows are normalised
to length one, so a dot product between two books is their cosine similarity.

## Reader profiles

A reader's profile is the average of the vectors of the books they read: `X @ C`, normalised. It is a
weighted list of the authors, genres and words they have read most. Scoring is one more product:
`profiles @ C.T` gives every reader's similarity to every book.

## Results

```bash title="terminal"
python content.py
```

```text title="output"
books with no reads before day 330: 68; they are 1,252 of 19,905 test targets (6.3%)
content        recall@10 0.0921  ndcg@10 0.0741  coverage 96.4%  popularity rank 581
               recall@10 on cold books 0.1438
ALS            recall@10 0.2086  ndcg@10 0.1761  coverage 44.7%  popularity rank 105
               recall@10 on cold books 0.0000
hybrid         recall@10 0.2109  ndcg@10 0.1780  coverage 45.1%  popularity rank 110
               recall@10 on cold books 0.0511
```

This lesson is about the first two lines. Content alone reaches recall@10 of 0.092, better than any
popularity baseline but less than half of ALS. Its coverage is 96%, and its average popularity rank
is 581: it ignores popularity entirely, because nothing in the text says how many people read a book.
That is both its weakness and its strength.

The line that matters most is cold-book recall. The test window has 1,252 target reads of 68 books
that had no reads before day 330. ALS cannot show any of them: recall on cold books is zero. The
content model hits 14% of them, because a new book has an author and a genre from the day it is
listed.

## Why content is weaker

- **It cannot see quality or appeal.** Two thrillers by unknown authors look alike to TF-IDF even if
  readers love one and abandon the other.
- **It stays in its lane.** A reader of mysteries gets mysteries. Collaborative filtering finds that
  mystery readers also read a particular fantasy series; content never will.
- **It depends on good metadata.** Missing or inconsistent fields hurt it directly.

## Where it is the right tool

- New items, before anyone has interacted with them.
- "More like this" shelves on an item page, where similarity to one book is the point.
- Niche catalogues where behaviour is sparse but metadata is rich, such as academic papers or
  legal documents.
- Explaining a recommendation in terms people understand: "same author", "also science fiction".

The next lesson keeps collaborative filtering's accuracy and borrows content's reach.

## Choosing what goes into the text

The features decide what "similar" means. Genre alone makes every mystery look the same as every
other mystery. Adding the author lets the model tell a reader's favourite writer from the rest of the
shelf. Titles add a little, but here they are built from a small word list per genre, so they mostly
repeat the genre. In a real catalogue you would add a description, subjects, series and maybe an
embedding from a language model, and you would compare each choice on the validation window, exactly
as the exercise below does for three versions of the text.

Weighting matters too. TF-IDF already gives rare words more weight than common ones, so a rare
author's name counts for more than a common genre word. That is usually what you want: two books by
the same uncommon author are more alike than two books that only share a genre.
