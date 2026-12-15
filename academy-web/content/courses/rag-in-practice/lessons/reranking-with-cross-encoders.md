---
title: "Reranking with cross-encoders"
type: handsOn
estimatedMinutes: 70
objectives:
  - "Explain the difference between a bi-encoder used for search and a cross-encoder used for reranking"
  - "Rerank hybrid search candidates with CrossEncoder.rank and choose the candidate and final counts"
  - "Weigh the accuracy gain of reranking against its latency cost"
resources:
  - title: "MS MARCO Cross-Encoders"
    url: "https://sbert.net/docs/pretrained-models/ce-msmarco.html"
    type: documentation
    source: "Sentence Transformers"
    note: "The pretrained rerankers used here, with the rank and predict usage."
exercises:
  - title: "Measure what reranking buys you"
    prompt: |
      Extend `compare_retrievers.py` with a fourth method, "hybrid + rerank",
      that uses `Retriever(chunks, rerank=True)` and returns its top 3. Run it
      and compare hit@1 with plain hybrid. Then time 20 searches with and
      without reranking and report the average extra milliseconds per query.
    hint: "Build both Retriever objects once, outside the loop, so you time searches and not model loading. time.perf_counter() is precise enough."
    solution: |
      ```python
      import time
      from retrieve import Retriever

      reranked = Retriever(chunks, rerank=True)
      plain = Retriever(chunks, rerank=False)
      methods["hybrid + rerank"] = lambda q, k: reranked.search(q, k)

      def avg_ms(retriever, runs=20):
          start = time.perf_counter()
          for i in range(runs):
              retriever.search(CHECKS[i % len(CHECKS)][0], k=3)
          return (time.perf_counter() - start) * 1000 / runs

      print(f"rerank adds {avg_ms(reranked) - avg_ms(plain):.1f} ms per query")
      ```
      Expect reranking to fix ordering mistakes, mostly visible in hit@1,
      for a cost of tens of milliseconds per query on a CPU with 20
      candidates. Your numbers depend on hardware and candidate count.
quiz:
  - question: "Why can a cross-encoder rank more accurately than an embedding model?"
    options:
      - "It has more parameters"
      - "It reads the question and the passage together, so every word of one can attend to every word of the other"
      - "It uses BM25 internally"
    answer: 1
    explanation: "A bi-encoder compresses each text into one vector separately, then compares vectors. A cross-encoder sees both texts at once and judges the pair directly, which captures much finer interactions."
  - question: "Why not use a cross-encoder to search the whole corpus directly?"
    options:
      - "It cannot handle long questions"
      - "It must run once per (question, chunk) pair at query time, which is far too slow for thousands of chunks"
      - "It needs a GPU"
    answer: 1
    explanation: "Embeddings of chunks are computed once, ahead of time. A cross-encoder has nothing to precompute, so it is only practical on a short candidate list."
  - question: "Reranking is enabled but answers did not improve. Which check comes first?"
    options:
      - "Whether the right chunk is among the candidates passed to the reranker"
      - "Whether the reranker model is the largest available"
      - "Whether max_tokens is high enough"
    answer: 0
    explanation: "A reranker can only reorder what it is given. If the right chunk is not in the candidate list, increase the candidate count or fix first-stage retrieval."
videos:
  - youtubeId: "aVgZE746OXw"
    title: "How Retrieval and Reranking works in RAG | Bi Encoder vs Cross Encoder"
    channel: "Techventures"
  - youtubeId: "tA85v3aGBIU"
    title: "RAG Reranking Explained: Bi-Encoder vs Cross-Encoder (with benchmarking code)"
    channel: "Abid Saudagar"
---

Hybrid search finds a good set of candidates, but its order is rough: RRF only knows
positions, and embeddings judge each text on its own. A reranker takes the short list
of candidates and scores each one against the question with a more careful model. The
best chunk then moves to the top, which matters because the model reads the top few
chunks most closely, and you can pass fewer chunks to it. In most RAG systems this is
the second cheapest big win after hybrid search.

## Bi-encoders and cross-encoders

The embedding model from module 3 is a **bi-encoder**. It encodes the question and each
chunk separately into vectors and compares the vectors. Because chunk vectors can be
computed once and stored, search over millions of chunks is fast. The cost is that
everything a chunk means must be squeezed into one vector before the question is known.

A **cross-encoder** takes the question and one chunk together as a single input and
outputs one relevance score. Inside the model, every word of the question can attend to
every word of the chunk, so it notices things like "the question asks about abroad and
this paragraph is about core hours". It is more accurate, but nothing can be
precomputed: it must run once for every candidate at query time.

So the two work as a pipeline. Fast retrieval narrows thousands of chunks to 20 to 50
candidates; the cross-encoder orders those few precisely; the top 3 to 5 go to the
language model.

## The model

This course uses `cross-encoder/ms-marco-MiniLM-L6-v2`, a small reranker trained on the
MS MARCO passage ranking data of real search queries. It runs comfortably on a CPU.
Sentence Transformers lists larger and smaller variants on its MS MARCO cross-encoder
page; larger ones are more accurate and slower. Its scores are relevance scores for
ranking within one question, not calibrated probabilities, so compare them within a
question rather than across questions.

## See reranking at work

```python title="rerank_demo.py"
"""Show how a cross-encoder reorders hybrid search candidates."""
from sentence_transformers import CrossEncoder

from ingest import load_chunks
from retrieve import RERANK_MODEL, DenseIndex, SparseIndex, chunk_text, rrf

chunks = load_chunks()
dense, sparse = DenseIndex(chunks), SparseIndex(chunks)
reranker = CrossEncoder(RERANK_MODEL)

question = "Can I work from Spain for a month?"
candidates = rrf(dense.search(question, 20), sparse.search(question, 20))[:10]

print("Before reranking (hybrid order):")
for rank, (chunk, score) in enumerate(candidates[:5], 1):
    print(f"  {rank}. {chunk.id:14} fused={score:.4f}  {chunk.section}")

ranked = reranker.rank(question, [chunk_text(c) for c, _ in candidates], top_k=5)
print("\nAfter reranking (cross-encoder order):")
for rank, r in enumerate(ranked, 1):
    chunk = candidates[r["corpus_id"]][0]
    print(f"  {rank}. {chunk.id:14} score={r['score']:.3f}  {chunk.section}")

# predict() scores arbitrary (query, passage) pairs, for example to set a cut-off.
pairs = [(question, chunk_text(c)) for c, _ in candidates[:3]]
print("\nRaw pair scores:", [round(float(s), 3) for s in reranker.predict(pairs)])
```

Run `uv run rerank_demo.py`. It prints the top five hybrid candidates for the Spain
question, then the same candidates reordered by the cross-encoder, then the raw scores
from `predict` for three pairs.

`CrossEncoder.rank(query, documents, top_k=...)` returns a list of dictionaries sorted
by score, each with `corpus_id` (the position in the list you passed in) and `score`.
That is why the code maps `corpus_id` back to `candidates`. `predict` takes a list of
(question, passage) pairs and returns one score per pair, which is handy when you want
to score pairs you built yourself.

In `retrieve.py`, the same logic lives in `Retriever.search`: fuse, keep the top 20
candidates, rerank, return the top `k`. Turn it on with `Retriever(chunks, rerank=True)`,
which is the default.

## Choosing the numbers

Two settings control the trade-off:

- **Candidates.** More candidates raise the chance that the right chunk is in the list,
  and raise latency roughly in proportion. 20 to 50 is typical.
- **Final k.** How many reranked chunks go to the language model. With a good reranker,
  3 to 5 is usually enough. Sending more costs tokens and can distract the model.

Always measure on your own questions. The exercise asks you to measure both quality and
time, because a reranker that adds a second to every answer may not be worth it for a
chat interface, while it clearly is for an overnight report.

## A cut-off for "nothing relevant"

Because cross-encoder scores are fairly consistent for one model, some teams set a
minimum score below which a chunk is dropped. If every candidate falls below it, the
system can say it found nothing instead of asking the model to answer from weak
passages. Choose that threshold from data: score your evaluation questions, including
unanswerable ones, and look at where relevant and irrelevant chunks fall. Never copy a
threshold from another model.

### Key takeaways

- Bi-encoders search fast; cross-encoders judge pairs accurately. Use both, in that
  order.
- Rerank 20 to 50 candidates and send the top 3 to 5 to the language model.
- A reranker cannot recover a chunk that retrieval missed.
- Measure the latency it adds, not only the quality it brings.
