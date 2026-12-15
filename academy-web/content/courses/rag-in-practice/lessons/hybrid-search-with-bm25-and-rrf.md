---
title: "Hybrid search with BM25 and reciprocal rank fusion"
type: handsOn
estimatedMinutes: 80
objectives:
  - "Explain where lexical search beats semantic search and where it loses"
  - "Combine BM25 and embedding results with reciprocal rank fusion"
  - "Compare retrieval methods on the same questions and read the misses"
resources:
  - title: "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods"
    url: "https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf"
    type: paper
    source: "Cormack, Clarke and Buettcher, SIGIR 2009"
    note: "The short paper that introduced RRF and the constant k = 60."
  - title: "bm25s on GitHub"
    url: "https://github.com/xhluca/bm25s"
    type: tool
    source: "Xing Han Lu"
    note: "Shows how to add a stemmer to tokenisation."
exercises:
  - title: "Add stemming to BM25"
    prompt: |
      BM25 misses "Who do I tell if I lose my phone?" because the handbook says
      "lost" and "phones". Add an English stemmer to `SparseIndex` so that both
      chunks and queries are reduced to word stems, then rerun
      `compare_retrievers.py` and compare the bm25 and hybrid rows.
    hint: "Install PyStemmer with `uv add PyStemmer`, create `Stemmer.Stemmer(\"english\")` once, and pass it as `stemmer=` to every `bm25s.tokenize` call, for the index and for queries."
    solution: |
      ```python
      import Stemmer

      STEMMER = Stemmer.Stemmer("english")

      class SparseIndex:
          def __init__(self, chunks):
              self.chunks = chunks
              self.bm25 = bm25s.BM25()
              tokens = bm25s.tokenize([chunk_text(c) for c in chunks], stopwords="en",
                                      stemmer=STEMMER, show_progress=False)
              self.bm25.index(tokens, show_progress=False)

          def search(self, query, k=5):
              tokens = bm25s.tokenize([query], stopwords="en", stemmer=STEMMER,
                                      show_progress=False)
              k = min(k, len(self.chunks))
              ids, scores = self.bm25.retrieve(tokens, k=k, show_progress=False)
              return [(self.chunks[int(i)], float(s))
                      for i, s in zip(ids[0], scores[0]) if s > 0]
      ```
      On the sample handbook, stemming lifts BM25's hit@1 noticeably: "needs"
      now matches "need" and "phones" matches "phone". The phone question
      still depends on more than stems ("lose" and "lost" are different
      stems), which is where the dense side of hybrid search helps.
quiz:
  - question: "A user searches for the policy code 'HR-104'. Which method is most likely to find it?"
    options:
      - "Embedding search"
      - "BM25"
      - "Neither"
    answer: 1
    explanation: "Exact identifiers, codes and rare names are BM25's strength. Embedding models often blur them with similar-looking strings."
  - question: "Why does reciprocal rank fusion use ranks rather than the raw scores?"
    options:
      - "Ranks are faster to compute"
      - "BM25 scores and cosine similarities are on different, incomparable scales, but ranks are comparable"
      - "Raw scores are not returned by FAISS"
    answer: 1
    explanation: "A BM25 score of 3.8 and a cosine of 0.62 cannot be added meaningfully. Positions in each list can, which makes RRF robust without any tuning."
  - question: "With k = 60, a chunk ranked 1st by BM25 and absent from the dense list, and a chunk ranked 3rd in both lists: which gets the higher fused score?"
    options:
      - "The chunk ranked 1st by BM25 only"
      - "The chunk ranked 3rd in both"
      - "They tie"
    answer: 1
    explanation: "1/61 is about 0.0164. 1/63 + 1/63 is about 0.0317. Agreement between methods counts for more than a single top rank, which is the point of fusion."
videos:
  - youtubeId: "BXvCxG_H31M"
    title: "Build your own Hybrid Search"
    channel: "Abhishek Thakur"
  - youtubeId: "lFf1gM-13Sk"
    title: "Reciprocal Rank Fusion (RRF) with Qdrant + BM25 in Python"
    channel: "Professor Py: Information Retrieval with Python"
---

Lexical and semantic search fail in different places. BM25 misses paraphrases and
synonyms but nails exact words, numbers and codes. Embeddings handle paraphrase well but
can blur identifiers, rare names and negations. Because their failures overlap so
little, running both and merging the results is one of the most reliable improvements
in RAG, and it costs very little. This lesson builds that hybrid retriever.

## Reciprocal rank fusion

You cannot simply add a BM25 score to a cosine similarity: they live on different
scales, and the scale changes from query to query. Reciprocal rank fusion (RRF)
sidesteps the problem by using positions instead of scores. Every list votes for each
chunk it contains with `1 / (k + rank)`, and the votes are summed:

```text
fused(chunk) = sum over lists of 1 / (k + rank of chunk in that list)
```

The constant `k` (60 in the original paper) dampens the advantage of the very top
ranks, so a chunk that both methods place reasonably high usually beats a chunk that
only one method loves. RRF needs no training and no score calibration, which is why it
is the default fusion method in many search engines.

## The retrieval module

The file below is the course's retrieval code. `SparseIndex` wraps BM25, `DenseIndex`
wraps the embedding search from the previous lesson, `rrf` fuses any number of ranked
lists, and `Retriever` puts them together. The reranker in `Retriever` is the subject of
the next lesson; for now, create it with `rerank=False`.

```python title="retrieve.py"
"""Dense, sparse and hybrid retrieval over chunks.jsonl, with optional reranking."""
import os

import bm25s
import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from ingest import Chunk, load_chunks

EMBED_MODEL = os.getenv("EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2")


def chunk_text(c: Chunk) -> str:
    # Prepending the heading path gives short chunks the context they lack.
    return f"{c.section}\n{c.text}"


class DenseIndex:
    def __init__(self, chunks: list[Chunk], model_name: str = EMBED_MODEL):
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        vecs = self.model.encode_document([chunk_text(c) for c in chunks],
                                          normalize_embeddings=True)
        self.index = faiss.IndexFlatIP(vecs.shape[1])   # inner product on unit vectors = cosine
        self.index.add(np.asarray(vecs, dtype="float32"))

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        q = self.model.encode_query([query], normalize_embeddings=True)
        scores, ids = self.index.search(np.asarray(q, dtype="float32"), k)
        return [(self.chunks[i], float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]


class SparseIndex:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = bm25s.BM25()
        self.bm25.index(bm25s.tokenize([chunk_text(c) for c in chunks], stopwords="en",
                                       show_progress=False), show_progress=False)

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
        k = min(k, len(self.chunks))
        ids, scores = self.bm25.retrieve(tokens, k=k, show_progress=False)
        return [(self.chunks[int(i)], float(s)) for i, s in zip(ids[0], scores[0]) if s > 0]


def rrf(*rankings: list[tuple[Chunk, float]], k: int = 60) -> list[tuple[Chunk, float]]:
    """Reciprocal rank fusion: score = sum of 1 / (k + rank) over every ranking."""
    fused: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, (chunk, _) in enumerate(ranking, start=1):
            fused[chunk.id] = fused.get(chunk.id, 0.0) + 1.0 / (k + rank)
            by_id[chunk.id] = chunk
    return sorted(((by_id[i], s) for i, s in fused.items()), key=lambda x: -x[1])


class Retriever:
    def __init__(self, chunks: list[Chunk], rerank: bool = True):
        self.dense = DenseIndex(chunks)
        self.sparse = SparseIndex(chunks)
        self.reranker = CrossEncoder(RERANK_MODEL) if rerank else None

    def search(self, query: str, k: int = 4, candidates: int = 20) -> list[tuple[Chunk, float]]:
        hits = rrf(self.dense.search(query, candidates), self.sparse.search(query, candidates))
        hits = hits[:candidates]
        if self.reranker is None:
            return hits[:k]
        ranked = self.reranker.rank(query, [chunk_text(c) for c, _ in hits], top_k=k)
        return [(hits[r["corpus_id"]][0], float(r["score"])) for r in ranked]


if __name__ == "__main__":
    retriever = Retriever(load_chunks())
    for chunk, score in retriever.search("How many sick days do I get?"):
        print(f"{score:7.3f}  {chunk.id:14}  {chunk.section}")
```

A few design choices to notice:

- Both indexes embed or tokenise `chunk_text(c)`, which puts the heading path in front of
  the chunk. For short chunks this extra context often decides the match.
- `SparseIndex.search` drops results with a score of zero, so BM25 contributes nothing
  for a question with no word in common with any chunk, rather than contributing noise.
- The two model names come from environment variables with sensible defaults. That
  lets you swap models for an experiment without editing code, for example
  `EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2 uv run compare_retrievers.py`.
- `Retriever.search` asks each method for 20 candidates before fusing. Fusion can only
  promote chunks that at least one method found, so the candidate list should be a good
  deal longer than the final `k`.

## Compare the three methods

```python title="compare_retrievers.py"
"""Compare BM25, embeddings and hybrid fusion on the same questions."""
from chunk_experiment import CHECKS
from ingest import load_chunks
from retrieve import DenseIndex, SparseIndex, rrf

chunks = load_chunks()
sparse = SparseIndex(chunks)
dense = DenseIndex(chunks)

methods = {
    "bm25": lambda q, k: sparse.search(q, k),
    "dense": lambda q, k: dense.search(q, k),
    "hybrid": lambda q, k: rrf(dense.search(q, 20), sparse.search(q, 20))[:k],
}

for name, search in methods.items():
    hits1 = hits3 = 0
    misses = []
    for question, phrase in CHECKS:
        top = [chunk.text for chunk, _ in search(question, 3)]
        hits1 += bool(top) and phrase in top[0]
        hits3 += any(phrase in text for text in top)
        if not any(phrase in text for text in top):
            misses.append(question)
    n = len(CHECKS)
    print(f"{name:7} hit@1={hits1 / n:.2f}  hit@3={hits3 / n:.2f}  missed: {misses}")
```

This script reuses the question and phrase pairs from the chunking experiment and prints
hit@1, hit@3 and the questions each method missed. Run it with
`uv run compare_retrievers.py` and copy the three rows into your notes; you will compare
against them after adding reranking.

When you read the output, look at the misses more than the averages. Seven questions is
far too few to rank methods by a decimal point, but it is plenty to see patterns. Typical
observations:

- BM25 misses questions whose wording differs from the handbook.
- Dense search finds paraphrases but can rank a vaguely related section first, for
  example core hours above working from abroad for a travel question.
- Hybrid search tends to keep each method's wins: a chunk that either method ranks
  highly usually survives into the fused top three.

If hybrid search does worse than one of its parts on your data, check the candidate
count and make sure both indexes were built from the same chunks. A frequent bug is
fusing two lists built from different chunk files, where the same id refers to
different text.

## Beyond plain RRF

Two refinements are common in production. **Weighted fusion** multiplies each list's
votes by a weight, for example trusting BM25 more on a corpus full of part numbers.
**Metadata filters** restrict both searches to chunks the user may see, or to the newest
version of a document, before fusion. Apply filters inside each search rather than
afterwards, or a filtered-out chunk can take a slot in the top k and leave you with
fewer results than you asked for.

### Key takeaways

- BM25 and embeddings fail in different places, so combining them is a cheap, reliable
  gain.
- Reciprocal rank fusion merges ranked lists without comparing incompatible scores.
- Retrieve generously (20 or more candidates per method) before fusing.
- Judge methods by their misses on real questions, not by small differences in
  averages.
