---
title: "Finding similar tickets with semantic search"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Build and save an embedding index of past tickets and query it with util.semantic_search"
  - "Evaluate search with precision@k on hand-written queries and compare it with a TF-IDF baseline"
  - "Plan how the index grows: approximate search, re-ranking and hybrid keyword plus vector search"
resources:
  - title: "LLM Course: Semantic search with FAISS"
    url: "https://huggingface.co/learn/llm-course/en/chapter5/6?fw=pt"
    type: course
    source: "Hugging Face"
    note: "Embedding a dataset and searching it with a FAISS index."
  - title: "Semantic search"
    url: "https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html"
    type: documentation
    source: "Sentence Transformers"
    note: "util.semantic_search, dot-product scoring and speed tips."
videos:
  - youtubeId: "OATCgQtNX2o"
    title: "Text embeddings & semantic search"
    channel: "Hugging Face"
    note: "Embeddings and search in a few minutes, from the Hugging Face course."
exercises:
  - title: "Hybrid search"
    prompt: |
      Combine the two rankings with reciprocal rank fusion: for each corpus ticket, add
      1 / (60 + rank) from the TF-IDF ranking and from the embedding ranking (rank starts at 1), and
      sort by the sum. Take the top 50 from each method as input. Does the fused top 5 beat both on
      precision@5 for the 46 queries?
    hint: "Run tfidf_search and find_similar with top_k=50, then build a dict corpus_id -> score per query."
    solution: |
      ```python
      from collections import defaultdict

      from sentence_transformers import SentenceTransformer

      from data import load_tickets
      from similar import EMBED_MODEL, build_index, find_similar, load_queries, precision_at_k, tfidf_search

      corpus = load_tickets()["train"]
      queries = load_queries()
      q_texts, q_issues = [q["text"] for q in queries], [q["issue"] for q in queries]
      model = SentenceTransformer(EMBED_MODEL)
      emb = build_index(corpus["text"], model)
      runs = [tfidf_search(q_texts, corpus["text"], top_k=50), find_similar(q_texts, model, emb, top_k=50)]

      fused = []
      for per_query in zip(*runs):
          score = defaultdict(float)
          for hits in per_query:
              for rank, h in enumerate(hits, start=1):
                  score[h["corpus_id"]] += 1 / (60 + rank)
          best = sorted(score, key=score.get, reverse=True)[:5]
          fused.append([{"corpus_id": c, "score": score[c]} for c in best])
      print("fused precision@5", round(precision_at_k(fused, q_issues, corpus["issue"]), 3))
      ```
      Fusion helps most when the two methods fail on different queries: keywords on exact codes and
      names, embeddings on paraphrases.
quiz:
  - question: "Why test search with hand-written queries instead of test tickets?"
    options:
      - "Test tickets are too short"
      - "Test tickets reuse the training phrasings, so keyword search finds near-copies and the test says nothing about paraphrases"
      - "semantic_search cannot take test tickets"
    answer: 1
    explanation: "The generated tickets come from shared templates. Queries written in other words measure what matters: finding the same problem described differently."
  - question: "What does precision@5 measure here?"
    options:
      - "The share of queries that return five results"
      - "The average share of the top five results that are about the same issue as the query"
      - "How fast five results are returned"
    answer: 1
    explanation: "For each query, count how many of the five results share its issue, divide by five, and average over queries."
---

You can embed a ticket. Now you build the search: index every past ticket once, embed each new ticket
when it arrives, and return the closest matches. Then you measure whether it beats plain keyword
search, because a vector index you have not evaluated is a guess.

## The search module

```python title="similar.py"
"""Find past tickets that describe the same problem, with sentence embeddings."""
import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer, util
from sklearn.feature_extraction.text import TfidfVectorizer

from data import load_tickets

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_DIR = Path("models/ticket-index")


def build_index(texts, model, batch_size=64):
    """Unit-length document embeddings, so a dot product is the cosine similarity."""
    return model.encode_document(texts, batch_size=batch_size, convert_to_tensor=True, normalize_embeddings=True)


def find_similar(queries, model, corpus_emb, top_k=5):
    """For each query, the top_k corpus rows as [{'corpus_id': int, 'score': float}, ...]."""
    q = model.encode_query(queries, convert_to_tensor=True, normalize_embeddings=True)
    return util.semantic_search(q, corpus_emb, top_k=top_k, score_function=util.dot_score)


def tfidf_search(queries, corpus, top_k=5):
    """The keyword baseline: the same output shape as find_similar, from TF-IDF vectors."""
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(corpus)
    scores = (vec.transform(queries) @ vec.transform(corpus).T).toarray()
    top = np.argsort(-scores, axis=1)[:, :top_k]
    return [[{"corpus_id": int(j), "score": float(scores[i, j])} for j in row] for i, row in enumerate(top)]


def precision_at_k(hits, query_issues, corpus_issues, k=5):
    """Share of the top k results that are about the same underlying issue as the query."""
    return float(np.mean([np.mean([corpus_issues[h["corpus_id"]] == qi for h in hs[:k]])
                          for hs, qi in zip(hits, query_issues)]))


def save_index(emb, rows, path=INDEX_DIR):
    path.mkdir(parents=True, exist_ok=True)
    torch.save(emb.cpu(), path / "embeddings.pt")
    with open(path / "tickets.json", "w") as f:
        json.dump(rows, f)


def load_index(path=INDEX_DIR):
    with open(path / "tickets.json") as f:
        return torch.load(path / "embeddings.pt"), json.load(f)


def load_queries(path="data/search_queries.jsonl"):
    with open(path) as f:
        return [json.loads(line) for line in f]


def main():
    corpus = load_tickets()["train"]
    queries = load_queries()
    q_texts, q_issues = [q["text"] for q in queries], [q["issue"] for q in queries]
    model = SentenceTransformer(EMBED_MODEL)

    emb = build_index(corpus["text"], model)
    print(f"indexed {emb.shape[0]:,} tickets, {emb.shape[1]} dimensions; {len(queries)} hand-written queries")
    for name, hits in [("tf-idf", tfidf_search(q_texts, corpus["text"])),
                       ("embeddings", find_similar(q_texts, model, emb))]:
        print(f"{name:<11} precision@5 {precision_at_k(hits, q_issues, corpus['issue']):.3f}")

    query = "my bulb keeps going offline at night"
    print(f"\nquery: {query}")
    for h in find_similar([query], model, emb, top_k=3)[0]:
        print(f"  {h['score']:.3f}  {corpus[h['corpus_id']]['text']}")
    save_index(emb, [{"id": r["id"], "text": r["text"], "label": r["label"]} for r in corpus])
    print(f"saved the index to {INDEX_DIR}")


if __name__ == "__main__":
    main()
```

The pieces:

- **`build_index`** embeds every training ticket with `encode_document`, normalised, as one tensor of
  shape (2,100, 384). This is the expensive step, and it runs once.
- **`find_similar`** embeds the queries with `encode_query` and calls `util.semantic_search`,
  which returns for each query a list of `{"corpus_id", "score"}` dicts sorted by score. Because the
  vectors are normalised, `score_function=util.dot_score` gives cosine similarity with less work.
- **`tfidf_search`** is the baseline with the same output format: TF-IDF vectors over words and
  word pairs, scored by dot product (TfidfVectorizer normalises rows, so this is also cosine).
- **`precision_at_k`** checks, for each query, how many of the top k results share its issue.
- **`save_index`** and **`load_index`** write the vectors with `torch.save` and the ticket metadata
  as JSON, so the web service can load them in a second instead of re-embedding at start-up.

## Evaluating search honestly

What should the test queries be? The obvious choice, the test split, is a trap here. Generated
tickets share templates, so almost every test ticket has a near-copy in the training set, and both
methods would look perfect. The question that matters is different: when a customer describes the
same problem in other words, does search still find it?

That is why `make_data.py` writes `data/search_queries.jsonl`: 46 queries, two per issue, written
on purpose with few of the template words ("my bulb keeps going offline at night" for the wifi issue,
"erase everything you have on me" for account deletion). Building a small set like this by hand is
normal practice: 50 to 200 real queries with known good answers are enough to compare methods and to
catch regressions.

Run `python similar.py`. The output has this shape:

```text title="output (shape)"
indexed 2,100 tickets, 384 dimensions; 46 hand-written queries
tf-idf      precision@5 0.478
embeddings  precision@5 0.xxx

query: my bulb keeps going offline at night
  0.xxx  ...a ticket about a device dropping off the wifi...
  0.xxx  ...
  0.xxx  ...
saved the index to models/ticket-index
```

The TF-IDF line is exact, because it involves no model. The embedding numbers depend on the model
version, but expect the embedding model to beat TF-IDF clearly
on these paraphrased queries, and the example query to bring back tickets about devices losing their
connection even though they share almost no words with it. If embeddings do not win, check that both
sides are normalised and that you used the sentence-transformers model, not the classifier.

TF-IDF still has strengths. It is exact on rare tokens such as error codes and product names, where
an embedding model may treat "E-417" and "E-471" as nearly the same. That is the reason for hybrid
search below.

## Reading results like a support agent

Look beyond the score. For a few queries, print the top five texts and ask whether an agent would
find them useful. Two failure patterns are common:

- **Surface matches.** Results that share a product name or a sign-off but describe another problem.
  Embeddings encode everything in the text, not only the problem.
- **Near-duplicates crowding the list.** Five copies of the same complaint push out a different,
  more useful ticket. Production systems often group results by issue or drop near-identical ones.

## Growing the index

A matrix product over 2,100 vectors takes well under a millisecond. Exact search stays fast for
hundreds of thousands of tickets on one machine. Beyond that, three techniques appear in every
production search system:

- **Approximate nearest-neighbour search.** Libraries such as FAISS and vector databases build
  indexes (HNSW graphs, inverted lists) that find almost all of the true nearest neighbours in a
  fraction of the time. The Hugging Face course chapter linked above shows FAISS on a Dataset.
- **Re-ranking.** Retrieve the top 50 with embeddings, then re-score them with a **cross-encoder**,
  a model that reads the query and each candidate together and is more accurate but too slow to run
  on the whole index. Sentence Transformers includes a `CrossEncoder` class for this.
- **Hybrid search.** Run keyword search (TF-IDF or BM25) and vector search, and merge the two ranked
  lists, for example with reciprocal rank fusion. The exercise does this.

Whatever you add, keep the 46 queries and the precision@5 line. Every change to the search must beat
the number you have now.

## Keeping the index fresh

New tickets arrive all day. Embed each one when it is created and append its vector to the index;
there is no retraining. Re-embed everything only when you change the embedding model, because vectors
from two models cannot be mixed: they live in different spaces.

## Is this a known issue?

Similar-ticket search becomes much more useful with one more decision: is the new ticket part of a
known problem? A simple rule works well. If at least three of the top five results share an issue and
the top score is above a threshold, attach the ticket to that issue and show the agent its standard
answer. Otherwise treat it as new. Pick the threshold the same way as the routing threshold in
module 3: on validation data, by looking at what it costs to attach a ticket wrongly against what it
costs to miss a duplicate.

With that rule TicketSense can also spot incidents. When many tickets that match no known issue
arrive in an hour and are similar to each other, something new is happening, perhaps a failed
firmware update. Clustering the embeddings of the last hour's unmatched tickets, even with plain
k-means from scikit-learn, turns that into an alert with example texts, which is often the most
valued feature of a triage system.

### Key takeaways

- Embed the corpus once, save it, and embed only the query at request time.
- `util.semantic_search` with normalised vectors and `dot_score` returns ranked hits per query.
- Evaluate with a small hand-written query set and precision@k, against a keyword baseline.
- At scale add approximate search, cross-encoder re-ranking and hybrid keyword plus vector search.
