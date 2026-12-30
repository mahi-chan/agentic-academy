---
title: "Evaluating and scaling image search"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Build a labelled query set from product metadata and score search with recall@k and hit@k"
  - "Compare CLIP and SigLIP 2 on the same queries and read the hardest failures"
  - "Choose between exact search, HNSW in FAISS and a vector database as a collection grows"
resources:
  - title: "Faiss: MetricType and distances"
    url: "https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances"
    type: documentation
    source: "Meta FAISS wiki"
    note: "Inner-product indexes, used here with index_factory and METRIC_INNER_PRODUCT."
  - title: "SigLIP 2 base model card"
    url: "https://huggingface.co/google/siglip2-base-patch16-224"
    type: documentation
    source: "Google on Hugging Face"
    note: "The second encoder compared in this lesson."
videos:
  - youtubeId: "QvKMwLjdK-s"
    title: "HNSW for Vector Search Explained and Implemented with Faiss (Python)"
    channel: "James Briggs"
    note: "How the HNSW graph works and what M, efConstruction and efSearch do, with FAISS code."
exercises:
  - title: "Fix the hardest queries"
    prompt: |
      search_eval.py prints the three hardest queries. For each, look at the top 10 results and
      decide whether the problem is the model, the query wording or the labels. Then rewrite the
      query text (keep the same relevant set), for example "tshirts" to "a t-shirt", and measure
      recall@10 again. Report which fixes helped.
    hint: "evaluate() takes a queries list of (text, relevant_ids) pairs, so you can pass your rewritten ones."
    solution: |
      ```python
      from index import load_index
      from search_eval import evaluate, make_queries

      _, items, _ = load_index()
      queries = make_queries(items)
      rename = {"tshirts": "t-shirt", "casual shoes": "casual shoe", "sports shoes": "sports shoe"}
      rewritten = []
      for text, relevant in queries:
          for old, new in rename.items():
              text = text.replace(old, new)
          rewritten.append((f"a photo of a {text}", relevant))
      evaluate(queries=queries)
      evaluate(queries=rewritten)
      ```

      Catalogue values such as "Tshirts" and plural nouns are not how captions are written, so
      turning them into a short caption ("a photo of a navy blue t-shirt") usually raises recall a
      little. The remaining failures tend to be label problems ("Casual Shoes" and "Sports Shoes"
      overlap a lot) or colour names the model barely knows ("Teal", "Mustard"). Query rewriting is a
      legitimate production fix: many search systems rewrite user queries before embedding them.
quiz:
  - question: "Why does recall_at_k divide by min(number of relevant items, k)?"
    options:
      - "So a perfect top-k list scores 1.0 even when there are more relevant items than k"
      - "To penalise queries with few relevant items"
      - "Because FAISS returns at most k items"
    answer: 0
    explanation: "With 40 relevant navy blue shirts and k = 10, finding 10 of them is the best possible result. Dividing by 40 would cap it at 0.25."
  - question: "HNSW returns results much faster than a flat index. What do you give up?"
    options:
      - "Exactness: some true nearest neighbours can be missed, depending on efSearch"
      - "The ability to use inner product"
      - "Saving the index to disk"
    answer: 0
    explanation: "HNSW walks a graph and keeps efSearch candidates. Raising efSearch raises recall against exact search and costs time, as the benchmark in this lesson shows."
  - question: "SnapShelf has about 1,500 images. Which index should it use?"
    options:
      - "A flat (exact) index: brute force is already under a millisecond per query at this size"
      - "HNSW, because approximate is always better"
      - "A hosted vector database, because FAISS cannot save files"
    answer: 0
    explanation: "Approximate indexes earn their keep from hundreds of thousands of vectors up. Below that, exact search is fast, simple and never misses."
---

A search engine you have not measured is a demo. In this lesson you turn the product catalogue's
metadata into a test set, score SnapShelf's search with recall@k, compare two encoders on it, and then
look at what changes when a collection grows from thousands of images to millions.

## A test set from metadata

Hand-labelling queries is slow. The catalogue already tells us, for every product, its colour and
category. A query such as "navy blue shirts" should return products labelled `Navy Blue` and `Shirts`,
so the set of those product ids is the relevant set. `make_queries` builds one query per common
(colour, category) pair with at least five products.

The relevant sets are not perfect. A "navy blue" shirt may look black in a 60-pixel photo, and a
"Tops" item may be a t-shirt in all but name. That noise affects every encoder equally, so the test is
fair for comparisons even if absolute numbers are pessimistic.

```python title="search_eval.py"
"""Score text-to-image search against product metadata."""
from collections import Counter

import numpy as np

from index import load_index, search_vector
from embed import embed_texts


def make_queries(items, min_matches=5, max_queries=40):
    """Queries like 'navy blue shirts', with every product of that colour and category as relevant."""
    products = [it for it in items if it["kind"] == "product"]
    pairs = Counter((p["colour"], p["category"]) for p in products)
    queries = []
    for (colour, category), count in pairs.most_common():
        if count >= min_matches:
            relevant = {p["id"] for p in products if p["colour"] == colour and p["category"] == category}
            queries.append((f"{colour} {category}".lower(), relevant))
    return queries[:max_queries]


def recall_at_k(results, relevant, k):
    """Share of relevant items found in the top k, capped so a perfect list scores 1.0."""
    found = len({r["id"] for r in results[:k]} & relevant)
    return found / min(len(relevant), k)


def hit_at_k(results, relevant, k):
    return float(any(r["id"] in relevant for r in results[:k]))


def evaluate(k=10, queries=None):
    index, items, name = load_index()
    queries = queries or make_queries(items)
    vecs = embed_texts([q for q, _ in queries], name)
    rows = []
    for (q, relevant), v in zip(queries, vecs):
        results = search_vector(index, items, v, k, kind="product")
        rows.append((recall_at_k(results, relevant, k), hit_at_k(results, relevant, 1), hit_at_k(results, relevant, k)))
    r, h1, hk = np.mean(rows, axis=0)
    print(f"{name}  {len(queries)} queries  recall@{k} {r:.3f}  hit@1 {h1:.3f}  hit@{k} {hk:.3f}")
    worst = sorted(zip(rows, queries), key=lambda x: x[0][0])[:3]
    print("hardest:", ", ".join(f"{q!r} ({row[0]:.2f})" for row, (q, _) in worst))
    return r


if __name__ == "__main__":
    evaluate()
```

```bash title="terminal"
python search_eval.py
```

```text title="output"
openai/clip-vit-base-patch32  40 queries  recall@10 <r>  hit@1 <h1>  hit@10 <h10>
hardest: '<query>' (<r>), '<query>' (<r>), '<query>' (<r>)
```

Your query count depends on which products you downloaded (up to 40).

## Three numbers, three questions

- **recall@10** answers "how much of the first page is right?" It counts relevant items in the top
  10, divided by min(relevant, 10), so a page full of navy blue shirts scores 1.0.
- **hit@1** answers "is the very first result right?" This is what a user judges you on.
- **hit@10** answers "is anything on the first page right?" When it is low, the model does not
  understand the query at all; when it is high but recall is low, the model understands it roughly
  and ranks related things too high.

Look at the hardest queries before changing anything. Colour words the model rarely saw in training,
categories that overlap, and plural database names like "tshirts" are the usual culprits.

## Comparing encoders fairly

To compare SigLIP 2, rebuild the index with it and run the same queries:

```python title="compare_encoders.py"
from index import build_index
from search_eval import evaluate

for name in ("openai/clip-vit-base-patch32", "google/siglip2-base-patch16-224"):
    build_index(name=name)
    evaluate()
```

Both runs use the same queries and the same relevant sets, so the difference is the encoder. SigLIP 2
is usually the stronger of the two on retrieval benchmarks, but check it on your data: these product
photos are tiny, and a model trained at 224 pixels sees an upsampled blur either way. Note the time
each build takes too; the base SigLIP 2 model is larger than CLIP ViT-B/32 and slower on CPU.

Keep whichever wins as the default `ENCODER` in `embed.py`, and rebuild. The index stores the encoder
name, so `search_text` will always embed queries with the right model.

## When the collection grows

`IndexFlatIP` compares every query with every vector. That is ideal up to a few hundred thousand
vectors. Beyond that, approximate nearest-neighbour (ANN) indexes trade a little recall for a lot of
speed. The most common is **HNSW**, a layered graph that a query walks from a coarse entry point
towards its neighbours. This benchmark builds both on 50,000 synthetic clustered vectors:

```python title="ann.py"
"""Exact (flat) versus approximate (HNSW) search on 50,000 clustered unit vectors."""
import time

import faiss
import numpy as np

rng = np.random.default_rng(0)
d, n = 512, 50_000
centres = rng.normal(size=(500, d))                      # real embeddings come in clusters too
xb = (centres[rng.integers(0, 500, n)] + rng.normal(size=(n, d))).astype("float32")
faiss.normalize_L2(xb)
xq = (xb[:200] + 0.02 * rng.normal(size=(200, d))).astype("float32")  # 200 queries near known items
faiss.normalize_L2(xq)

flat = faiss.IndexFlatIP(d)
flat.add(xb)
start = time.perf_counter()
_, truth = flat.search(xq, 10)
flat_ms = (time.perf_counter() - start) * 1000

hnsw = faiss.index_factory(d, "HNSW32,Flat", faiss.METRIC_INNER_PRODUCT)
start = time.perf_counter()
hnsw.add(xb)
print(f"HNSW build {time.perf_counter() - start:.0f} s, flat search {flat_ms:.0f} ms for 200 queries")
for ef in (16, 64, 256):
    hnsw.hnsw.efSearch = ef                              # how many candidates the graph walk keeps
    start = time.perf_counter()
    _, got = hnsw.search(xq, 10)
    ms = (time.perf_counter() - start) * 1000
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(truth, got)])
    print(f"efSearch {ef:<4} recall@10 vs exact {recall:.3f}  {ms:.0f} ms")
```

```bash title="terminal"
python ann.py
```

On our 4-core test machine it printed:

```text title="output"
HNSW build 27 s, flat search 1426 ms for 200 queries
efSearch 16   recall@10 vs exact 0.945  88 ms
efSearch 64   recall@10 vs exact 1.000  122 ms
efSearch 256  recall@10 vs exact 1.000  427 ms
```

Your timings will differ, but the shape will not: building HNSW is slow, searching it is an order of
magnitude faster than brute force, and `efSearch` is the dial between speed and recall. Here "recall vs
exact" measures how many of the flat index's top 10 the approximate index also found; it says nothing
about whether those 10 were relevant, which is what `search_eval.py` measures.

Other FAISS options matter at larger scale: IVF indexes cluster vectors and search only the nearest
clusters, and product quantisation (PQ) compresses each vector to a few bytes so a billion fit in
memory. `faiss.index_factory(d, "IVF1024,PQ32", faiss.METRIC_INNER_PRODUCT)` builds such an index,
which must be trained on sample vectors first.

## A library or a database

FAISS is a library: it lives in your process and you manage files, ids and metadata yourself, as
SnapShelf does. A vector database (Qdrant, Weaviate, Milvus, LanceDB, or PostgreSQL with pgvector) adds
storage, filtering during search, updates and deletes, replication and an API. Move to one when
several services need the same index, the collection changes constantly, or you need filters such as
"receipts from last month" applied inside the search rather than after it. The embedding code stays
the same; only `index.py` changes.

## Pitfalls

- **Tuning on the test queries.** If you rewrite queries until recall rises, the number no longer
  predicts real use. Keep half of the queries aside and report on those.
- **Benchmarking ANN on random data.** Uniform random high-dimensional vectors have no structure and
  make every ANN index look bad. Real embeddings cluster, which is why `ann.py` generates clusters.
- **Comparing recall at different k.** recall@5 and recall@10 are different metrics; keep k fixed.

### Key takeaways

- Product metadata gives a free, noisy but fair test set; recall@10, hit@1 and hit@10 answer different
  questions about search quality.
- Compare encoders on the same queries and relevant sets, and read the hardest failures by eye.
- Use exact search for thousands of images, HNSW or IVF for millions, and a vector database when you
  need managed storage and filters during search.
