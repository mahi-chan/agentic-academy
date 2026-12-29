---
title: "Scaling up: mini-batches with NeighborLoader"
type: handsOn
estimatedMinutes: 45
objectives:
  - "Explain why full-batch training stops working on large graphs and how neighbour sampling fixes it"
  - "Train GraphSAGE in mini-batches with NeighborLoader, using seed nodes, n_id and batch_size correctly"
  - "Choose fan-outs for training and evaluation, and know the other scaling tools (clustering, sparse ops, caching)"
resources:
  - title: "Inductive Representation Learning on Large Graphs (GraphSAGE)"
    url: "https://arxiv.org/abs/1706.02216"
    type: paper
    source: "Hamilton, Ying and Leskovec, 2017"
    note: "Section 3 introduces the fixed-size neighbour sampling that NeighborLoader implements."
  - title: "PyG installation: optional libraries"
    url: "https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html"
    type: documentation
    source: "PyTorch Geometric"
    note: "How to install pyg-lib and torch-sparse, which provide the sampling routines."
videos:
  - youtubeId: "Vz5bT8Xw6Dc"
    title: "Pytorch Geometric tutorial: Data handling in PyTorch Geometric (Part 1)"
    channel: "Antonio Longa"
    note: "Datasets, Data objects and loaders in PyG."
  - youtubeId: "Q5T-JdyVCfs"
    title: "Pytorch Geometric tutorial: Data handling in PyTorch Geometric (Part 2)"
    channel: "Antonio Longa"
    note: "Continues with batching and loading larger data."
exercises:
  - title: "How many neighbours are enough?"
    prompt: |
      Train the mini-batch model with three training fan-outs, (2, 2), (5, 5) and (25, 10),
      keeping evaluation on all neighbours. For each, print how many nodes the first training
      batch contains and the test scores. What do you trade when you shrink the fan-out?
    hint: "train_minibatch(data, num_neighbors=...) and loaders(data, num_neighbors) both take the fan-out. Call seed_everything(0) before drawing a batch so the count repeats."
    solution: |
      ```python title="ex_fanout.py"
      from torch_geometric import seed_everything

      from metrics import score, show
      from minibatch import loaders, train_minibatch
      from pyg_data import load_data

      data = load_data()
      for nn in [(2, 2), (5, 5), (25, 10)]:
          seed_everything(0)
          batch = next(iter(loaders(data, nn)[0]))
          _, p = train_minibatch(data, num_neighbors=nn)
          print(f"num_neighbors={nn}: {batch.num_nodes} nodes in the first batch")
          show("  test", score(data.y[data.test_mask], p[data.test_mask]))
      ```

      ```text title="output"
      num_neighbors=(2, 2): 1276 nodes in the first batch
        test                      AP 0.546  ROC-AUC 0.922  P@50 0.520  R@50 0.481
      num_neighbors=(5, 5): 2969 nodes in the first batch
        test                      AP 0.657  ROC-AUC 0.941  P@50 0.640  R@50 0.593
      num_neighbors=(25, 10): 3950 nodes in the first batch
        test                      AP 0.751  ROC-AUC 0.960  P@50 0.740  R@50 0.685
      ```

      Smaller fan-outs make each batch far cheaper (1,276 nodes instead of 3,950) but give
      every seed a noisier, thinner view of its neighbourhood, and AP drops from 0.751 to
      0.546. On a graph with billions of edges you cannot afford (25, 10) everywhere, so you
      tune the fan-out against memory and time, usually larger in the first hop than the
      second. Here the graph is so small that even (25, 10) almost covers it, which is also
      why the full-batch model in the previous lesson was affordable.
quiz:
  - question: "In a NeighborLoader batch, which rows of the model's output belong to the seed nodes you asked for?"
    options:
      - "The first batch.batch_size rows; the remaining rows are sampled neighbours that only provide context"
      - "All rows"
      - "The last batch.batch_size rows"
    answer: 0
    explanation: "NeighborLoader puts the seed nodes first. Loss and predictions use out[:batch.batch_size]; batch.n_id maps each local row back to its id in the full graph."
  - question: "Why does minibatch.py evaluate with num_neighbors=[-1, -1] even though it trains with [10, 10]?"
    options:
      - "Sampling is a training-time approximation; using every neighbour at evaluation makes scores exact and repeatable"
      - "-1 means skip evaluation"
      - "Evaluation must use fewer neighbours than training"
    answer: 0
    explanation: "Random sampling at test time would make the score depend on the sample. When full neighbourhoods are too big, you can still evaluate with large fan-outs, or average several sampled passes."
  - question: "Which of these is NOT a standard way to scale GNN training to very large graphs?"
    options:
      - "Adding more message-passing layers so each node sees the whole graph"
      - "Neighbour sampling (GraphSAGE, NeighborLoader)"
      - "Training on partitions of the graph (Cluster-GCN)"
    answer: 0
    explanation: "Each extra layer multiplies the neighbourhood size, the opposite of scaling. Sampling, graph partitioning, and precomputing propagated features (as in SIGN) are the usual tools."
---

Full-batch training runs every node through every layer on every step. RingWatch has 4,000
accounts and 64,514 edges, so that is cheap. A real payment network has hundreds of millions
of accounts, and the activations of one full-batch pass would not fit in any GPU. The standard
fix, introduced with GraphSAGE, is to train on **mini-batches of sampled subgraphs**.

## The neighbourhood explosion

A two-layer GNN computes an account's output from its two-hop neighbourhood. To train on a
batch of 256 accounts you need their neighbours, and their neighbours' neighbours. With a
median degree of 14 and hubs of 288, the two-hop neighbourhood of 256 random accounts covers
almost the entire graph. On a real network, the two- or three-hop neighbourhood of one hub
can be millions of nodes. Memory grows with the neighbourhood, not with the batch size.

**Neighbour sampling** caps that growth. For each seed node, sample at most `k1` neighbours;
for each of those, at most `k2`; and so on. The per-batch cost becomes roughly
`batch_size x k1 x k2`, no matter how big the graph or its hubs are. The model sees a slightly
different random view of each neighbourhood every epoch, which acts as a mild regulariser.

## NeighborLoader

`torch_geometric.loader.NeighborLoader` does this for you. Its key arguments:

- `num_neighbors=[10, 10]`: the fan-out per hop, one entry per layer. `-1` means "all".
- `input_nodes`: which nodes are seeds. Pass the training mask to train only on labelled
  accounts.
- `batch_size`: how many seeds per batch.

Each batch is a regular `Data` object for the sampled subgraph, with node ids relabelled to
`0 ... batch.num_nodes - 1`, plus three bookkeeping fields:

- `batch.batch_size`: the number of seed nodes. **The seeds always come first**, so the
  predictions you care about are `out[:batch.batch_size]`.
- `batch.n_id`: the original id of every node in the subgraph.
- `batch.y`, `batch.x` and the masks are sliced to the subgraph automatically.

NeighborLoader needs a compiled sampling routine from `pyg-lib` or `torch-sparse`. The
outputs here were produced with `torch-sparse` built from source for PyTorch 2.15.

## minibatch.py

```python title="minibatch.py"
"""Mini-batch GraphSAGE with NeighborLoader: each batch is a sampled subgraph around its seeds."""
import copy

import torch
import torch.nn.functional as F
from torch_geometric import seed_everything
from torch_geometric.loader import NeighborLoader

from metrics import score, show
from models import GNN
from pyg_data import load_data
from train_nodes import class_weights


def loaders(data, num_neighbors=(10, 10), batch_size=256):
    train_loader = NeighborLoader(data, num_neighbors=list(num_neighbors), batch_size=batch_size,
                                  input_nodes=data.train_mask, shuffle=True)
    # For evaluation sample every neighbour (-1), so scores do not depend on the sample.
    all_loader = NeighborLoader(data, num_neighbors=[-1, -1], batch_size=1024, shuffle=False)
    return train_loader, all_loader


@torch.no_grad()
def predict(model, loader, num_nodes):
    model.eval()
    p = torch.zeros(num_nodes)
    for batch in loader:
        out = model(batch.x, batch.edge_index)[:batch.batch_size]   # seeds come first
        p[batch.n_id[:batch.batch_size]] = F.softmax(out, dim=1)[:, 1]
    return p


def train_minibatch(data, epochs=30, seed=0, num_neighbors=(10, 10)):
    seed_everything(seed)
    model = GNN("sage", data.num_features)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    w = class_weights(data.y[data.train_mask])
    train_loader, all_loader = loaders(data, num_neighbors)
    best_ap, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            opt.zero_grad()
            out = model(batch.x, batch.edge_index)[:batch.batch_size]
            loss = F.cross_entropy(out, batch.y[:batch.batch_size], weight=w)
            loss.backward()
            opt.step()
        p = predict(model, all_loader, data.num_nodes)
        val_ap = score(data.y[data.val_mask], p[data.val_mask])["AP"]
        if val_ap > best_ap:
            best_ap, best_state = val_ap, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, predict(model, all_loader, data.num_nodes)


if __name__ == "__main__":
    seed_everything(0)
    data = load_data()
    train_loader, _ = loaders(data)
    batch = next(iter(train_loader))
    print(f"one batch: {batch.batch_size} seed nodes, {batch.num_nodes} nodes in the sampled "
          f"subgraph, {batch.num_edges} edges")
    model, p = train_minibatch(data)
    show("sage, NeighborLoader", score(data.y[data.test_mask], p[data.test_mask]))
```

The loop is the full-batch loop with one change: the loss is computed on the seed rows of
each batch. Evaluation runs over every node in batches of 1,024 with all neighbours, writing
each batch's seed predictions back into a full-length tensor through `n_id`.

```bash title="terminal"
python minibatch.py
```

```text title="output"
one batch: 256 seed nodes, 3878 nodes in the sampled subgraph, 18156 edges
sage, NeighborLoader        AP 0.743  ROC-AUC 0.965  P@50 0.740  R@50 0.685
```

The first line shows the explosion in miniature: 256 seeds pull in 3,878 of the 4,000
accounts. On RingWatch, sampling saves almost nothing; on a production graph the same code
keeps memory flat. The mini-batch model scores AP 0.743, in line with the full-batch SAGE
(0.715). Mini-batch training takes many small, noisy steps per epoch instead of one exact
step, and on small graphs it often generalises a little better; on one split, the difference
is within noise.

### Choosing batch size and fan-out

Start from memory: the subgraph per batch holds roughly `batch_size x (1 + k1 + k1 x k2)` nodes
at most, and every node carries a hidden vector per layer. Halving `k2` usually costs less
accuracy than halving `k1`, because first-hop neighbours carry the most signal. Larger batches
give smoother gradients, but on graphs with heavy overlap between neighbourhoods they also
recompute the same neighbours many times. For link prediction, `LinkNeighborLoader` does the
same sampling around both endpoints of a batch of edges, and can draw negative pairs for you
(its `neg_sampling` argument).

## Other ways to scale

Neighbour sampling is the workhorse, but not the only tool:

- **Graph partitioning (Cluster-GCN).** Split the graph into dense clusters and train on one
  or a few clusters per batch. Edges between clusters are dropped in each batch. PyG has
  `ClusterData` and `ClusterLoader`.
- **Subgraph sampling (GraphSAINT).** Sample whole subgraphs by random walks or edges and
  correct the loss for the sampling bias.
- **Precomputed propagation (SGC, SIGN).** Compute `A x`, `A^2 x`, ... once, offline, then
  train a plain MLP on those columns. It is very fast, because training no longer touches
  the graph.
- **Systems tricks.** Keep features on CPU or disk and move only the batch to GPU, cache hot
  nodes, use several sampler workers (`num_workers` on the loader).

### Inference has its own cost

Scoring every account each night with a two-layer model needs every account's two-hop
neighbourhood. Layer-wise inference (compute layer 1 for all nodes, store it, then layer 2)
avoids recomputing shared neighbours and is how large deployments score whole graphs. For
real-time scoring of one new account, sampled neighbourhoods and cached neighbour embeddings
are the usual answer.

### Pitfalls

1. **Forgetting to slice to the seeds.** Computing the loss over all rows trains on sampled
   neighbours too, including validation and test accounts. Always use `[:batch.batch_size]`.
2. **Evaluating with sampling.** Scores then change from run to run. Evaluate with full or
   large neighbourhoods, and fix the seed.
3. **Fan-out list length different from the number of layers.** With `[10]` and a two-layer
   model, the sampled subgraph reaches only one hop, so the neighbours' first-layer vectors
   are computed without their own neighbours and the second layer adds little. Use one
   entry per layer.

### Key takeaways

- Memory in a GNN grows with the neighbourhood, which explodes with depth and hubs;
  neighbour sampling caps it at about batch size times the fan-outs.
- With NeighborLoader, seeds come first: use `out[:batch.batch_size]` and `batch.n_id`.
- Train with sampling, evaluate with full or large neighbourhoods, and know the alternatives:
  Cluster-GCN, GraphSAINT and precomputed propagation.
