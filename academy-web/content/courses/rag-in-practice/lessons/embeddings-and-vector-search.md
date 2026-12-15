---
title: "Embeddings and vector search"
type: handsOn
estimatedMinutes: 85
objectives:
  - "Explain what a text embedding is and why similar meanings give nearby vectors"
  - "Embed chunks and queries with Sentence Transformers and search them with FAISS"
  - "Choose between exact search and approximate indexes (HNSW, IVF) as a corpus grows"
resources:
  - title: "Sentence Transformers quickstart"
    url: "https://sbert.net/docs/quickstart.html"
    type: documentation
    source: "Sentence Transformers"
    note: "encode_query, encode_document and similarity, with Qwen3-Embedding as the example model."
  - title: "Faiss indexes"
    url: "https://www.github.com/facebookresearch/faiss/wiki/Faiss-indexes"
    type: documentation
    source: "FAISS wiki"
    note: "The index types, their parameters and when to use each."
  - title: "The Faiss library"
    url: "https://arxiv.org/abs/2401.08281"
    type: paper
    source: "Douze et al."
    note: "Background on vector search trade-offs: speed, memory and accuracy."
exercises:
  - title: "Tune HNSW for recall"
    prompt: |
      In `ann_demo.py`, run the HNSW index with `efSearch` set to 16, 32, 64
      and 128. Record recall@10 and time per query for each, and pick the
      smallest value that gives at least 0.99 recall.
    hint: "efSearch only affects search, so you can change it and search again without rebuilding the index."
    solution: |
      ```python
      for ef in [16, 32, 64, 128]:
          hnsw.hnsw.efSearch = ef
          start = time.perf_counter()
          _, found = hnsw.search(queries, 10)
          ms = (time.perf_counter() - start) * 1000 / len(queries)
          recall = np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth)])
          print(f"efSearch={ef:4}  recall@10={recall:.3f}  {ms:.2f} ms")
      ```
      Recall rises and speed falls as efSearch grows. The exact numbers depend
      on your machine and data; the habit is to choose the setting from a
      measured curve, not a default.
quiz:
  - question: "Why does embed_search.py use encode_query for questions and encode_document for chunks?"
    options:
      - "encode_query is faster"
      - "Many retrieval models are trained with different prompts for queries and documents, and these methods apply the right one"
      - "Documents need longer vectors"
    answer: 1
    explanation: "Asymmetric retrieval models expect a short question on one side and a passage on the other. Using the matching method applies the model's configured prompt for each side."
  - question: "What does normalising the vectors before using IndexFlatIP achieve?"
    options:
      - "It compresses the index"
      - "Inner product between unit vectors equals cosine similarity"
      - "It makes search approximate"
    answer: 1
    explanation: "Cosine similarity ignores vector length. After normalisation every vector has length 1, so the inner product that IndexFlatIP computes is exactly the cosine."
  - question: "Your index has 2,000 chunks. Which FAISS index should you start with?"
    options:
      - "IndexFlatIP, exact search"
      - "IndexIVFFlat with 4,096 lists"
      - "IndexHNSWFlat with M=64"
    answer: 0
    explanation: "Exact search over a few thousand vectors takes well under a millisecond and is always correct. Approximate indexes pay off at hundreds of thousands or millions of vectors."
videos:
  - youtubeId: "lR931Iz8Z6U"
    title: "Vector Databases Full Course for Beginners – Embeddings, Similarity Search & ChromaDB"
    channel: "freeCodeCamp.org"
---

BM25 only finds chunks that share words with the question. People rarely use the
author's words: they ask about "maternity leave" when the handbook says "parental
leave", or about a "phone" they "lost" when it says "lost device". Embeddings fix much of
this. An embedding model turns a piece of text into a list of numbers, a vector, so that
texts with similar meaning end up close together. Search then becomes "find the chunk
vectors closest to the question vector".

## What an embedding model does

An embedding model is a neural network trained on huge numbers of text pairs that
belong together, such as a question and the passage that answers it, and pairs that do
not. Training pulls matching pairs together in vector space and pushes others apart.
After training, distance in that space is a useful stand-in for relevance.

Two properties matter in practice:

- **Query and document sides.** Many retrieval models are asymmetric: a short question
  and a long passage are handled differently, often with a short instruction added to
  the query. Sentence Transformers exposes this as `encode_query` and
  `encode_document`, which apply the model's configured prompts for you. Use them
  rather than plain `encode` for retrieval.
- **Input limits.** Every model has a maximum input length. Text beyond it is truncated
  without an error, which is one more reason to keep chunks to a few hundred words.

This course uses `Qwen/Qwen3-Embedding-0.6B`, a recent open embedding model that
Sentence Transformers uses in its own quickstart. It runs on a laptop CPU. If you need
something lighter, `sentence-transformers/all-MiniLM-L6-v2` is small and fast but less
accurate. The code does not change; only the model name does.

## Embed and search the handbook

```python title="embed_search.py"
"""Semantic search over the handbook chunks with an embedding model and FAISS."""
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from ingest import load_chunks

model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
chunks = load_chunks()
texts = [f"{c.section}\n{c.text}" for c in chunks]

# Documents and queries are encoded differently; normalising makes dot product = cosine.
doc_vecs = model.encode_document(texts, normalize_embeddings=True)
doc_vecs = np.asarray(doc_vecs, dtype="float32")
index = faiss.IndexFlatIP(doc_vecs.shape[1])
index.add(doc_vecs)
print(f"Indexed {index.ntotal} chunks, {doc_vecs.shape[1]} dimensions each")

questions = [
    "How long is maternity leave?",
    "Who do I tell if I lose my phone?",
    "Can I work from Spain for a month?",
]
query_vecs = np.asarray(model.encode_query(questions, normalize_embeddings=True),
                        dtype="float32")
scores, ids = index.search(query_vecs, 3)
for question, row_ids, row_scores in zip(questions, ids, scores):
    print(f"\n{question}")
    for i, s in zip(row_ids, row_scores):
        print(f"  {s:.3f}  {chunks[i].id:14}  {chunks[i].section}")
```

Run `uv run embed_search.py` after `ingest.py` has created `data/chunks.jsonl`. The
first run downloads the model from the Hugging Face Hub, which takes a little while.

For each question you get the three closest chunks and their cosine similarity. Look
at the questions that failed with BM25 in module 2. Embedding search should place the
parental leave section near the top for "maternity leave" and the working-from-abroad
section for "Spain", because the model has learned that Spain is a country and maternity
leave is a kind of parental leave. Check the results yourself rather than trusting this
claim: models make surprising mistakes, and short chunks give them little to work with.

Notice also that the scores are not probabilities. A cosine of 0.6 might be a great
match for one model and a poor one for another. Do not hard-code a threshold without
checking how scores spread on your own data.

## How FAISS fits in

FAISS is a library for searching vectors. `IndexFlatIP` stores every vector and compares
the query with all of them using the inner product. Because we normalised the vectors,
inner product equals cosine similarity. This exact search is simple and always right,
and for up to a few hundred thousand vectors it is usually fast enough.

`index.search` takes a matrix of queries and returns two arrays shaped
`(number of queries, k)`: scores and row positions. When `k` is larger than the number
of stored vectors, FAISS fills the extra slots with -1, which is why the course's
`DenseIndex` class skips ids of -1.

## When exact search is too slow

With millions of chunks, comparing the query against every vector costs too much time.
Approximate nearest neighbour (ANN) indexes trade a little accuracy for a lot of speed:

- **HNSW** (`IndexHNSWFlat`) builds a layered graph of neighbours and walks it toward
  the query. `M` sets how many links each vector keeps (more links use more memory and
  give better accuracy). `efSearch` sets how widely the search explores; you can raise
  it at query time for better recall. HNSW does not support removing vectors.
- **IVF** (`IndexIVFFlat`) clusters the vectors into `nlist` groups during a training
  step and, at query time, searches only the `nprobe` closest groups. It needs training
  data and works best when there are at least a few dozen vectors per group.

The script below compares exact search with both on 100,000 synthetic vectors grouped
around topics, much like real embeddings.

```python title="ann_demo.py"
"""Exact search versus two approximate FAISS indexes on synthetic embeddings."""
import time

import faiss
import numpy as np

rng = np.random.default_rng(0)
d, n = 256, 100_000
# Real embeddings cluster by topic, so build 1,000 topics with noisy members.
centers = rng.standard_normal((1_000, d)).astype("float32")
docs = centers[rng.integers(0, 1_000, n)] + 0.6 * rng.standard_normal((n, d)).astype("float32")
faiss.normalize_L2(docs)
queries = docs[:200] + 0.05 * rng.standard_normal((200, d)).astype("float32")
faiss.normalize_L2(queries)

flat = faiss.IndexFlatIP(d)
flat.add(docs)
_, truth = flat.search(queries, 10)

hnsw = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
hnsw.hnsw.efConstruction = 80
hnsw.add(docs)
hnsw.hnsw.efSearch = 64

nlist = 1024                      # about 4 * sqrt(n); FAISS wants ~39 training points per list
ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, nlist, faiss.METRIC_INNER_PRODUCT)
ivf.train(docs)
ivf.add(docs)
ivf.nprobe = 32

for name, index in [("flat", flat), ("hnsw", hnsw), ("ivf", ivf)]:
    start = time.perf_counter()
    _, found = index.search(queries, 10)
    ms = (time.perf_counter() - start) * 1000 / len(queries)
    recall = np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth)])
    print(f"{name:5} recall@10 vs exact: {recall:.3f}   {ms:.2f} ms per query")
```

On a laptop you should see HNSW and IVF return almost exactly the same top 10 as exact
search while answering several times faster per query. Exact timings vary by machine.
Try `nprobe = 1` for IVF and watch recall fall: searching only one group often misses
neighbours that sit just across a group boundary.

## Pitfalls

- **Mixing models.** Vectors from different models, or different versions of one model,
  are not comparable. If you change the embedding model, re-embed everything.
- **Forgetting to normalise.** Without normalisation, IndexFlatIP rewards long vectors
  rather than similar ones.
- **Treating embeddings as magic.** Embeddings are weak at exact identifiers, numbers
  and rare names, such as a policy code or a product SKU. BM25 is strong exactly there,
  which is why the next lesson combines the two.

### Key takeaways

- Embeddings map meaning to geometry, so search can match paraphrases and synonyms.
- Use encode_query and encode_document, normalise, and use IndexFlatIP for cosine.
- Exact search is the right default for small and medium corpora; reach for HNSW or IVF
  only when measurements say search is too slow.
