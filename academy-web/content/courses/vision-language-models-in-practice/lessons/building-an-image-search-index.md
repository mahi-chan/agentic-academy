---
title: "Building an image-text search index with FAISS"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Embed a photo collection once and store the vectors in a FAISS inner-product index"
  - "Search the collection by text and by example image, with metadata filters"
  - "Save and reload the index together with the metadata and the encoder name"
resources:
  - title: "Faiss: Getting started"
    url: "https://github.com/facebookresearch/faiss/wiki/Getting-started"
    type: documentation
    source: "Meta FAISS wiki"
    note: "IndexFlatL2, add and search, and the D, I matrices search returns."
  - title: "Faiss: MetricType and distances"
    url: "https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances"
    type: documentation
    source: "Meta FAISS wiki"
    note: "Why inner product equals cosine similarity only for normalised vectors."
videos:
  - youtubeId: "0jOlZpFFxCE"
    title: "349 - Understanding FAISS for efficient similarity search of dense vectors"
    channel: "DigitalSreeni"
    note: "A practical tour of FAISS index types and when each is worth it."
exercises:
  - title: "Find near-duplicates"
    prompt: |
      Catalogues and phone galleries are full of near-identical photos. Using the saved index, find
      every pair of product photos whose cosine similarity is above 0.95, print the ten most similar
      pairs with their names, and look at three of them. Are they duplicates, the same product in a
      different colour, or something else?
    hint: "index.reconstruct_n(0, index.ntotal) returns the stored vectors; search the index with all of them and skip each photo's match with itself."
    solution: |
      ```python
      from index import load_index

      index, items, _ = load_index()
      vecs = index.reconstruct_n(0, index.ntotal)
      scores, ids = index.search(vecs, 3)             # usually neighbour 0 is the photo itself
      pairs = {}
      for i in range(len(items)):
          s, j = next((s, j) for s, j in zip(scores[i], ids[i]) if j != i)
          if s > 0.95 and items[i]["kind"] == items[j]["kind"] == "product":
              pairs[tuple(sorted((i, j)))] = float(s)
      for (i, j), s in sorted(pairs.items(), key=lambda x: -x[1])[:10]:
          print(f"{s:.3f}  {items[i]['name']}  |  {items[j]['name']}")
      ```

      `reconstruct_n` works for a flat index because it stores the raw vectors. Pairs above 0.95
      are usually the same product photographed in two colourways, or the same item listed twice
      under slightly different names. That is why de-duplication thresholds must be checked by eye:
      for a shop, two colours are different products; for a photo gallery, they might be the same
      shoot. Use the threshold to propose duplicates and let a person confirm them.
quiz:
  - question: "Why does SnapShelf use faiss.IndexFlatIP rather than IndexFlatL2?"
    options:
      - "The vectors are unit length, so inner product is cosine similarity and larger means more similar"
      - "IndexFlatL2 cannot store more than 1,000 vectors"
      - "Inner product works without normalising vectors"
    answer: 0
    explanation: "FAISS documents that inner product equals cosine only for normalised vectors. With unit vectors, L2 and inner-product rankings agree, but scores read more naturally as cosines."
  - question: "Why does index.py save the encoder name next to the vectors?"
    options:
      - "Queries must be embedded with the same model that embedded the images, or the vectors are in different spaces"
      - "FAISS needs the model name to load the index"
      - "It makes the index file smaller"
    answer: 0
    explanation: "A CLIP text vector compared with SigLIP image vectors is meaningless. Storing the name lets search_text pick the right encoder automatically."
  - question: "search_vector filters by kind after searching. What can go wrong if you search only k results and then filter?"
    options:
      - "All k hits might be the wrong kind, leaving fewer than k results, or none"
      - "FAISS returns an error"
      - "The scores change after filtering"
    answer: 0
    explanation: "Post-filtering needs a larger candidate list. With a few thousand images it is cheap to scan everything; at scale you over-fetch or use a database that filters during search."
---

Embeddings become useful when you can search them. In this lesson you embed every image in the
SnapShelf collection once, store the vectors in a FAISS index, and search it with sentences ("black
leather wallet") and with photos ("more like this one"). The same pattern runs image search at much
larger scale; only the index type changes, which is the next lesson.

## Why an index, and why FAISS

Search means: given a query vector, find the stored vectors with the highest cosine similarity. With
1,560 images you could do this with one NumPy matrix product. A library is still worth it for three
reasons: it is already optimised for many queries at once, it saves and loads in one call, and it
offers approximate indexes when the collection outgrows brute force. FAISS, from Meta, is the standard
open-source choice and installs as `faiss-cpu`.

FAISS stores vectors in insertion order and returns their positions. Everything else (paths, names,
kinds) lives in our own list, in the same order. Position `i` in the index is `items[i]`.

## The index module

```python title="index.py"
"""A text-to-image and image-to-image search index over the SnapShelf collection."""
import json
import sys
from pathlib import Path

import faiss
import numpy as np

from data import load_collection
from embed import ENCODER, embed_images, embed_texts

INDEX_DIR = Path("index")


def build_index(items=None, name=ENCODER):
    items = items if items is not None else load_collection()
    vecs = embed_images([it["path"] for it in items], name)  # unit vectors, so inner product = cosine
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    INDEX_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "images.faiss"))
    (INDEX_DIR / "meta.json").write_text(json.dumps({"encoder": name, "items": items}))
    return index, items


def load_index():
    meta = json.loads((INDEX_DIR / "meta.json").read_text())
    return faiss.read_index(str(INDEX_DIR / "images.faiss")), meta["items"], meta["encoder"]


def search_vector(index, items, query_vec, k=5, kind=None):
    """Top-k items for one query vector, optionally only of one kind ("product" or "receipt")."""
    fetch = index.ntotal if kind else k  # a flat index over a few thousand images is cheap to scan fully
    scores, ids = index.search(np.asarray(query_vec, dtype="float32").reshape(1, -1), fetch)
    hits = [{**items[i], "score": float(s)} for s, i in zip(scores[0], ids[0]) if i != -1]
    if kind:
        hits = [h for h in hits if h["kind"] == kind]
    return hits[:k]


def search_text(query, k=5, kind=None):
    index, items, name = load_index()
    return search_vector(index, items, embed_texts([query], name)[0], k, kind)


def search_image(path, k=5, kind=None):
    index, items, name = load_index()
    hits = search_vector(index, items, embed_images([path], name)[0], k + 1, kind)
    return [h for h in hits if h["path"] != path][:k]  # drop the query photo itself


if __name__ == "__main__":
    if not (INDEX_DIR / "images.faiss").exists() or "--rebuild" in sys.argv:
        index, items = build_index()
        print(f"indexed {index.ntotal} images, {index.d}-dim vectors")
    for q in sys.argv[1:] or ["red dress", "black leather wallet", "a receipt from a cafe"]:
        if q.startswith("--"):
            continue
        print(f"\n{q!r}")
        for h in search_text(q, k=5):
            print(f"  {h['score']:.3f}  {h['id']:<8} {h['kind']:<8} {h['name']}")
```

```bash title="terminal"
python index.py
python index.py "white running shoes" "a receipt from an electronics shop"
```

The first run embeds all images (a few minutes on CPU with CLIP ViT-B/32) and writes two files:
`index/images.faiss` with the vectors and `index/meta.json` with the encoder name and the item list.
Later runs load them in a fraction of a second. The output has this shape:

```text title="output"
indexed 1560 images, 512-dim vectors

'red dress'
  0.3xx  p...     product  ... Red ... Dress
  ...
```

Two things to notice. First, the cosines between text and images are small numbers, often 0.2 to 0.35
for CLIP, even for good matches. That is normal: text and image vectors never line up exactly, and only
the ranking matters. Second, the receipt query returns receipts even though the collection has no
captions. CLIP knows what a till slip looks like.

## Inner product and normalisation

`embed_images` returns unit vectors, so the inner product of two of them is their cosine. FAISS's
documentation is explicit that inner product is cosine similarity only when vectors are normalised;
if you skip that step, long vectors win regardless of direction. Normalising when you embed, and
checking `np.linalg.norm(vecs, axis=1)` is all ones, prevents a silent ranking bug.

`IndexFlatIP` is exact: it compares the query with every stored vector. For 1,560 vectors of 512
numbers that is under a million multiply-adds per query, far below a millisecond.

## Filters and search by image

`search_vector` takes an optional `kind`. With a filter, it asks FAISS for every vector, ranked, then
keeps the right kind. Fetching everything sounds wasteful but costs nothing here, and it guarantees k
results whenever k matching items exist. At millions of vectors you would over-fetch (say 10k
candidates) or use a vector database that applies filters during the search.

`search_image` embeds a photo and searches with its vector, the "more like this" button every shop
has. It drops the query photo itself from the results, otherwise the best match is always the photo
you started from.

```python title="similar.py"
from index import search_image

for hit in search_image("data/products/p15970.jpg", k=5, kind="product"):
    print(f"{hit['score']:.3f}  {hit['name']}")
```

p15970 is the first row of the catalogue when we streamed it; if that file is missing, use any name
from your `data/products/` folder. Image-to-image cosines are much higher than text-to-image ones, often 0.8 to 0.95,
because both sides come from the same encoder tower.

## Keeping the index honest

An index is a cache of a model's output. Treat it like one:

- **Record the encoder.** `meta.json` stores it, and `search_text` uses it to embed the query. Mixing
  encoders is the most common bug in embedding search.
- **Rebuild when the collection or the model changes.** `python index.py --rebuild`. For a growing
  gallery, add new vectors with `index.add` and append to `items`, keeping order.
- **Keep paths relative.** The project can then move between machines.
- **Do not trust scores across queries.** A 0.31 for one query and a 0.27 for another do not mean the
  first result is better. Thresholds need calibrating per use, as module 6 shows.

## Pitfalls

- **Off-by-one between FAISS ids and metadata.** Never filter or sort `items` without rebuilding the
  index in the same order.
- **Wrong dtype.** FAISS wants `float32` arrays in C order. `np.asarray(v, dtype="float32")` handles
  vectors that come out of PyTorch as other types.
- **Empty results.** When there are fewer than k vectors, FAISS pads ids with -1. `search_vector`
  drops them; code that indexes `items[-1]` would silently return the last item.

### Key takeaways

- Embed once, store unit vectors in `IndexFlatIP`, and keep metadata in a list with the same order.
- Text search and image search share one function; only the query vector differs.
- Save the encoder name with the index, and filter after a search that fetches enough candidates.
