---
title: "Node embeddings with node2vec"
type: handsOn
estimatedMinutes: 45
objectives:
  - "Explain how random walks plus skip-gram turn graph structure into node vectors"
  - "Implement node2vec's biased second-order walks and train embeddings with gensim"
  - "Judge when unsupervised embeddings help a supervised task and when they add noise"
resources:
  - title: "node2vec: Scalable Feature Learning for Networks"
    url: "https://arxiv.org/abs/1607.00653"
    type: paper
    source: "Grover and Leskovec, 2016"
    note: "The paper behind this lesson; section 3 defines the p and q biased walk."
  - title: "Introduction by Example"
    url: "https://pytorch-geometric.readthedocs.io/en/latest/get_started/introduction.html"
    type: documentation
    source: "PyTorch Geometric"
    note: "PyG's own starting point, for when you move from NetworkX to tensors in module 3."
videos:
  - youtubeId: "QZQBnl1QbCQ"
    title: "Pytorch Geometric tutorial: DeepWalk and Node2Vec (Theory)"
    channel: "Antonio Longa"
    note: "The walk and skip-gram ideas, step by step."
  - youtubeId: "5YOcpI3dB7I"
    title: "Pytorch Geometric tutorial: DeepWalk and Node2Vec (Practice)"
    channel: "Antonio Longa"
    note: "The same method with PyG's Node2Vec class, if you have pyg-lib installed."
exercises:
  - title: "Explore or stay local?"
    prompt: |
      Train embeddings twice: once with p=1, q=0.5 (walks that drift outward, like a
      depth-first search) and once with the course default p=0.5, q=2 (walks that stay near
      where they started, like a breadth-first search). Score each set of embeddings on its own
      with fit_and_score. Which setting suits ring detection, and why?
    hint: "node2vec_embeddings(G, p=1, q=0.5) passes p and q through to node2vec_walks."
    solution: |
      ```python title="ex_pq.py"
      from baseline import fit_and_score
      from embeddings import node2vec_embeddings
      from graph import build_graph, load, node_split
      from metrics import show

      accounts, payments, _ = load()
      G = build_graph(accounts, payments)
      y = accounts["is_fraud"].to_numpy()
      split = node_split(accounts)
      for p, q in [(1, 0.5), (0.5, 2.0)]:
          emb = node2vec_embeddings(G, p=p, q=q)
          s, _ = fit_and_score(emb.reset_index(drop=True), y, split)
          show(f"p={p} q={q}", s)
      ```

      ```text title="output"
      p=1 q=0.5                   AP 0.265  ROC-AUC 0.744  P@50 0.360  R@50 0.333
      p=0.5 q=2.0                 AP 0.337  ROC-AUC 0.753  P@50 0.400  R@50 0.370
      ```

      The local walks win. A low q sends walks far out, so the embeddings describe which
      large community an account sits in, and rings are spread across communities. A high q
      and a low p keep walks circling a node's immediate neighbourhood, which is where a
      ring's tight loop of accounts lives.
quiz:
  - question: "In node2vec, what does a large q (for example q = 2) do to the walks?"
    options:
      - "It makes moving away from the previous node less likely, so walks stay local, like breadth-first search"
      - "It makes walks longer"
      - "It makes walks jump to random nodes anywhere in the graph"
    answer: 0
    explanation: "The weight of stepping to a node farther from the previous one is 1/q. With q > 1 those steps are discouraged and walks explore the local neighbourhood; with q < 1 they drift outward, like depth-first search."
  - question: "Adding node2vec embeddings to the hand-made features lowered AP from 0.630 to 0.590. What is the most likely reason?"
    options:
      - "The embeddings are learned without labels, so most of their 32 dimensions describe structure unrelated to fraud and add noise to a model trained on 2,400 accounts"
      - "node2vec embeddings leak the test labels"
      - "Gradient boosting cannot use real-valued features"
    answer: 0
    explanation: "Unsupervised embeddings capture whatever structure dominates the walks, mostly communities. With few positives, extra noisy columns can hurt. This is a key motivation for GNNs: learn the representation with the labels, end to end."
  - question: "A new account opens tomorrow. Why is that a problem for node2vec embeddings?"
    options:
      - "node2vec is transductive: each node has its own learned vector, so a new node has none until you retrain"
      - "node2vec cannot handle undirected graphs"
      - "New accounts have no features"
    answer: 0
    explanation: "node2vec learns a lookup table with one row per node seen in training. GraphSAGE-style GNNs are inductive: they compute a node's vector from its features and neighbours, so they work on nodes that did not exist at training time."
---

Hand-made features need you to guess what matters. **Node embeddings** take a different
route: learn a short vector for every node so that nodes that are close in the graph get
similar vectors, with no labels at all. Then hand those vectors to any model. node2vec is the
classic way to do it, and the idea behind it, treating random walks as sentences, is worth
knowing even when you go on to use GNNs.

## From walks to sentences

Word2vec's skip-gram model learns a vector per word by predicting the words that appear near
it in sentences. DeepWalk (2014) noticed that a random walk over a graph looks like a
sentence: a sequence of tokens where nearby tokens are related. So:

1. Start a walk at every node, several times. At each step move to a random neighbour.
2. Treat each walk, such as `[17, 902, 344, 17, 2051, ...]`, as a sentence of node ids.
3. Train skip-gram on those sentences. Nodes that often appear within a few steps of each
   other end up with similar vectors.

Skip-gram is trained with **negative sampling**: for each (node, context node) pair from a
walk, it also draws a few random nodes as fake contexts and learns to tell real pairs from
fake ones. Keep this idea in mind; module 4 uses the same trick to train link prediction.

## node2vec's biased walks

node2vec (Grover and Leskovec, 2016) adds two knobs that control *how* walks explore. The
walk is **second order**: the next step depends on where you are and where you just came
from. Suppose you arrived at `cur` from `prev`. Each neighbour `x` of `cur` gets a weight:

| Where x is | Weight |
|---|---|
| `x` is `prev` (go back) | 1 / p |
| `x` is also a neighbour of `prev` (stay close) | 1 |
| `x` is farther from `prev` (move outward) | 1 / q |

- **Small p** makes walks return often, so they stay near the start.
- **Large q** discourages moving outward: walks circle the local neighbourhood, like
  breadth-first search. They capture *local structure*, such as a node sitting inside a
  tight group.
- **Small q** encourages moving outward, like depth-first search. Walks travel far and the
  embeddings capture *communities*: which big region of the graph a node belongs to.

DeepWalk is the special case p = q = 1. For rings, small and tight groups spread across
communities, local walks are the better bet, so RingWatch defaults to p = 0.5, q = 2. The
exercise checks that choice.

## embeddings.py

The walks are written out in plain Python so you can see every step; gensim's `Word2Vec`
trains the skip-gram model on them.

```python title="embeddings.py"
"""node2vec: biased random walks over the account graph, then word2vec on the walks."""
import numpy as np
import pandas as pd
from gensim.models import Word2Vec


def node2vec_walks(G, num_walks=10, walk_length=20, p=0.5, q=2.0, seed=0):
    """Second-order random walks. p controls returning to the previous node, q moving outward."""
    rng = np.random.default_rng(seed)
    nbrs = {n: np.array(list(G[n])) for n in G}
    nbr_sets = {n: set(v) for n, v in nbrs.items()}
    walks = []
    nodes = np.array(list(G))
    for _ in range(num_walks):
        for start in rng.permutation(nodes):
            walk = [start]
            while len(walk) < walk_length:
                cur = walk[-1]
                options = nbrs[cur]
                if len(options) == 0:
                    break
                if len(walk) == 1:
                    walk.append(rng.choice(options))
                    continue
                prev = walk[-2]
                # Weight 1/p to go back, 1 to stay near prev (a common neighbour), 1/q to move away.
                w = np.where(options == prev, 1 / p,
                             np.where([o in nbr_sets[prev] for o in options], 1.0, 1 / q))
                walk.append(rng.choice(options, p=w / w.sum()))
            walks.append([str(n) for n in walk])
    return walks


def node2vec_embeddings(G, dim=32, seed=0, **walk_args):
    walks = node2vec_walks(G, seed=seed, **walk_args)
    w2v = Word2Vec(walks, vector_size=dim, window=5, min_count=0, sg=1, negative=5,
                   workers=1, epochs=3, seed=seed)
    nodes = sorted(G)
    emb = np.stack([w2v.wv[str(n)] for n in nodes])
    return pd.DataFrame(emb, index=nodes, columns=[f"n2v_{i}" for i in range(dim)])


if __name__ == "__main__":
    import time

    from baseline import fit_and_score
    from features import graph_features, tabular_features
    from graph import build_graph, load, node_split
    from metrics import show

    accounts, payments, _ = load()
    G = build_graph(accounts, payments)
    t = time.time()
    emb = node2vec_embeddings(G)
    print(f"embeddings {emb.shape} in {time.time() - t:.0f}s")
    emb.to_csv("data/node2vec.csv", index=False)
    y = accounts["is_fraud"].to_numpy()
    split = node_split(accounts)
    hand = pd.concat([tabular_features(accounts),
                      graph_features(G, accounts, payments).reset_index(drop=True)], axis=1)
    for name, X in [("node2vec only", emb.reset_index(drop=True)),
                    ("columns + graph", hand),
                    ("columns + graph + node2vec", pd.concat([hand, emb.reset_index(drop=True)], axis=1))]:
        s, _ = fit_and_score(X, y, split)
        show(name, s)
```

Details worth noticing:

- Node ids are turned into strings because gensim works with tokens.
- `sg=1` selects skip-gram (not CBOW), `window=5` is the context size within a walk, and
  `negative=5` draws five fake contexts per real one.
- `workers=1` and fixed seeds make the result repeatable. More workers train faster but
  vary from run to run.
- 4,000 nodes x 10 walks x 20 steps is 800,000 steps of pure Python, about half a minute.
  For millions of nodes you would use a compiled walker; see the note on PyG below.

```bash title="terminal"
python embeddings.py
```

```text title="output"
embeddings (4000, 32) in 29s
node2vec only               AP 0.337  ROC-AUC 0.753  P@50 0.400  R@50 0.370
columns + graph             AP 0.630  ROC-AUC 0.919  P@50 0.640  R@50 0.593
columns + graph + node2vec  AP 0.590  ROC-AUC 0.944  P@50 0.600  R@50 0.556
```

## Reading the result

- **node2vec alone** reaches AP 0.337, well above account columns alone (0.149): with no
  labels at all, the structure places fraud accounts near each other in embedding space.
- **Added to the hand-made features** it does *not* help: AP falls from 0.630 to 0.590,
  while ROC-AUC rises a little. The embeddings were learned for a different goal
  (reproduce walk co-occurrence) and most of their 32 dimensions say nothing about fraud. With
  only 160 or so fraud accounts in training, extra noisy columns cost more than they give.

That is a useful, honest result. Unsupervised embeddings shine when labels are scarce or when
you need one representation for many tasks (similar-account search, clustering,
visualisation). When you have labels for the task, learning the representation *with* those
labels usually wins, and that is what a graph neural network does.

### Inspecting embeddings

Two quick checks tell you whether embeddings learned anything. First, nearest neighbours: the rows of
the embedding table most similar to account 17 (by cosine similarity, or with gensim's
`w2v.wv.most_similar("17")` if you keep the Word2Vec model) should be accounts close to it in
the graph, often its ring-mates if it is a fraud account. Second, a 2-D projection (PCA or t-SNE of the
32 columns) coloured by label: rings often show up as small tight clumps. Neither check
replaces a downstream score, but both catch bugs such as walks that never leave their start
node.

### Transductive by design

node2vec learns a lookup table: one vector per node id that was in the graph during
training. A brand-new account has no row. You would have to rerun walks and retrain, and the
new vectors would not even live in the same coordinate system as the old ones. GraphSAGE and
other inductive GNNs avoid this by computing each node's vector from its features and its
neighbours.

## PyG's Node2Vec

PyTorch Geometric has a GPU-ready `torch_geometric.nn.Node2Vec(edge_index, embedding_dim,
walk_length, context_size, walks_per_node, p, q, num_negative_samples)` with a `loader()` that
yields batches of positive and negative walks and a `loss()` to train on them. In PyG 2.8 it
needs the optional `pyg-lib` package (version 0.6.0 or later), which provides the compiled
random walker and is installed from PyG's wheel index for your PyTorch version. The course
uses gensim instead so that every line runs with a plain `pip install`, and because writing
the walk yourself is the best way to understand p and q. The practice video above walks
through the PyG version.

### Key takeaways

- node2vec turns biased random walks into sentences and learns node vectors with skip-gram
  and negative sampling, without labels.
- p and q choose between local (breadth-first) and community (depth-first) structure; local
  walks suit small rings.
- Embeddings alone beat account columns, but added to strong features they can add noise.
  They are transductive: new nodes need retraining.
