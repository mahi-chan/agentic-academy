---
title: "PyG Data objects and message passing from scratch"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Build a PyTorch Geometric Data object with features, edge_index, labels and split masks"
  - "Write one round of message passing by hand with index_add_, then with PyG's MessagePassing class"
  - "Explain aggregation, permutation invariance and how stacking layers widens the receptive field"
resources:
  - title: "Introduction by Example"
    url: "https://pytorch-geometric.readthedocs.io/en/latest/get_started/introduction.html"
    type: documentation
    source: "PyTorch Geometric"
    note: "The Data class, mini-batches and a first GCN in PyG's own words."
  - title: "A Gentle Introduction to Graph Neural Networks"
    url: "https://distill.pub/2021/gnn-intro/"
    type: article
    source: "Distill (Google Research)"
    note: "The 'passing messages between parts of the graph' section has interactive diagrams of exactly this lesson."
videos:
  - youtubeId: "JtDgmmQ60x8"
    title: "Pytorch Geometric tutorial: Introduction to Pytorch geometric"
    channel: "Antonio Longa"
    note: "A first look at PyG's Data object and layers."
  - youtubeId: "tGXovxQ7hKU"
    title: "Pytorch Geometric tutorial: Aggregation Functions in GNNs"
    channel: "Antonio Longa"
    note: "Sum, mean, max and more: why the choice of aggregation matters."
exercises:
  - title: "Sum, mean or max?"
    prompt: |
      Change MeanSAGE so the aggregation is a constructor argument, and compare the three
      choices on one node. Build a layer with aggr="sum", one with aggr="mean" and one with
      aggr="max", and print the first three numbers of propagate(edge_index, x=x) for the
      busiest account (the one with the highest degree). Explain why sum grows with degree
      while mean and max do not.
    hint: "Pass aggr through to super().__init__(aggr=aggr). torch_geometric.utils.degree(edge_index[1], num_nodes) gives each node's degree."
    solution: |
      ```python title="ex_aggr.py"
      import torch
      from torch_geometric.nn import MessagePassing
      from torch_geometric.utils import degree

      from pyg_data import load_data


      class Neighbours(MessagePassing):
          def __init__(self, aggr):
              super().__init__(aggr=aggr)

          def forward(self, x, edge_index):
              return self.propagate(edge_index, x=x)


      data = load_data()
      deg = degree(data.edge_index[1], data.num_nodes)
      hub = int(deg.argmax())
      print("busiest account", hub, "with", int(deg[hub]), "neighbours")
      for aggr in ["sum", "mean", "max"]:
          out = Neighbours(aggr)(data.x, data.edge_index)
          print(f"{aggr:<5}", [round(v, 2) for v in out[hub, :3].tolist()])
      ```

      ```text title="output"
      busiest account 3912 with 288 neighbours
      sum   [1.45, -20.18, -12.83]
      mean  [0.01, -0.07, -0.04]
      max   [1.08, 4.22, 3.65]
      ```

      Sum adds one message per neighbour, so it is exactly degree times the mean: 288 times
      larger for this hub, and only once or twice the mean for a quiet account. Unnormalised,
      those scales can swamp training. Mean is a fixed-size summary regardless of degree, and max picks the most
      extreme neighbour on each feature. Sum is the most expressive (it can count), which is
      why GIN uses it for graph classification in module 5; mean is the safe default for
      skewed degrees like these.
quiz:
  - question: "In PyG, what does edge_index of shape [2, 64514] hold for RingWatch?"
    options:
      - "Source and target node ids for 64,514 directed edges: each of the 32,257 undirected links stored once in each direction"
      - "A dense adjacency matrix with 2 rows"
      - "The two classes of each node"
    answer: 0
    explanation: "Row 0 holds sources and row 1 targets. An undirected link is stored as two directed edges so that messages flow both ways, which is why 32,257 links become 64,514 columns."
  - question: "Why must the aggregation in a GNN layer be permutation invariant (sum, mean, max)?"
    options:
      - "A node's neighbours have no natural order, so the result must not depend on the order the edges are listed in"
      - "It makes training faster"
      - "PyTorch cannot sort tensors"
    answer: 0
    explanation: "Shuffling the rows of edge_index describes the same graph. An order-dependent aggregator, such as concatenating neighbours, would give different outputs for the same graph."
  - question: "After two message-passing layers, which nodes can influence an account's output?"
    options:
      - "Every node within two hops: its neighbours and their neighbours"
      - "Only its direct neighbours"
      - "Every node in the graph"
    answer: 0
    explanation: "Each layer pulls information one hop. Two layers reach two hops. In RingWatch, a two-hop neighbourhood is already large (a few hundred to a few thousand accounts), which is why deep GNNs are rarely needed here and why module 4 samples neighbours."
---

Every graph neural network in this course, and almost every one in the literature, is built
from one operation: **message passing**. Each node gathers vectors from its neighbours,
combines them, and updates its own vector. In this lesson you move the RingWatch data into
PyTorch Geometric and write that operation three ways, until it holds no mystery.

## The PyG Data object

PyG represents one graph as a `torch_geometric.data.Data` object, a bag of tensors with a few
agreed names:

| Attribute | Shape | Meaning |
|---|---|---|
| `x` | [num_nodes, num_features] | node feature matrix |
| `edge_index` | [2, num_edges] | source and target ids, `torch.long` |
| `edge_attr` | [num_edges, num_edge_features] | optional edge features |
| `y` | [num_nodes] or [num_graphs] | labels |

You can attach anything else, such as the boolean `train_mask`, `val_mask` and `test_mask`
used for transductive node classification.

`pyg_data.py` builds that object. The node inputs are the account columns plus three simple
payment statistics per account (count sent, mean sent, mean received), standardised. No
PageRank, triangles or neighbour averages: the point is to let the GNN find the structure
itself.

```python title="pyg_data.py"
"""Turn the RingWatch tables into one PyTorch Geometric Data object."""
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from features import tabular_features
from graph import load, node_split


def node_inputs(accounts, payments):
    """Account columns plus simple per-account payment stats. No graph algorithms here:
    the GNN has to find the structure itself."""
    X = tabular_features(accounts)
    n = len(accounts)
    sent = payments.groupby("src")["amount"]
    got = payments.groupby("dst")["amount"]
    X["log_n_sent"] = np.log1p(sent.size().reindex(range(n), fill_value=0)).to_numpy()
    X["log_mean_sent"] = np.log1p(sent.mean().reindex(range(n), fill_value=0)).to_numpy()
    X["log_mean_got"] = np.log1p(got.mean().reindex(range(n), fill_value=0)).to_numpy()
    X = (X - X.mean()) / X.std().replace(0, 1)          # standardise every column
    return torch.tensor(X.to_numpy(), dtype=torch.float)


def to_pyg(accounts, payments, split):
    x = node_inputs(accounts, payments)
    edge_index = torch.tensor(payments[["src", "dst"]].to_numpy().T, dtype=torch.long)
    edge_index = to_undirected(edge_index, num_nodes=len(accounts))   # also removes duplicates
    data = Data(x=x, edge_index=edge_index, y=torch.tensor(accounts["is_fraud"].to_numpy()))
    for name, idx in split.items():
        mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        mask[torch.as_tensor(idx)] = True
        data[f"{name}_mask"] = mask
    return data


def load_data(seed=0, split_fn=node_split):
    accounts, payments, _ = load()
    return to_pyg(accounts, payments, split_fn(accounts, seed=seed))


if __name__ == "__main__":
    data = load_data()
    print(data)
    print(f"undirected: {data.is_undirected()}, self-loops: {data.has_self_loops()}, "
          f"isolated nodes: {data.has_isolated_nodes()}")
    print(f"train {int(data.train_mask.sum())}, val {int(data.val_mask.sum())}, "
          f"test {int(data.test_mask.sum())}, fraud share {data.y.float().mean():.3f}")
```

```bash title="terminal"
python pyg_data.py
```

```text title="output"
Data(x=[4000, 13], edge_index=[2, 64514], y=[4000], train_mask=[4000], val_mask=[4000], test_mask=[4000])
undirected: True, self-loops: False, isolated nodes: False
train 2399, val 800, test 801, fraud share 0.067
```

`to_undirected` adds the reverse of every payment and removes duplicates, so 36,456 directed
payments become 64,514 directed edges: the 32,257 unique links from module 1, once in each
direction. The checks matter: an isolated node would get no messages, and self-loops change
what some layers compute.

## One round of message passing

Write `h_i` for node i's vector. One layer computes, for every node at once:

1. **Message**: each edge (j to i) carries a message, here simply `h_j`.
2. **Aggregate**: node i combines all incoming messages with a permutation-invariant function
   (sum, mean or max). Neighbours have no order, so the result must not depend on one.
3. **Update**: node i combines its own vector with the aggregate, through learned weights and
   a non-linearity.

GraphSAGE with mean aggregation writes this as

`h_i' = W_self · h_i + W_nbr · mean(h_j for j in neighbours(i))`

and a two-layer GNN simply does it twice, so each node sees two hops.

## message_passing.py

```python title="message_passing.py"
"""Message passing three ways: by hand with index_add_, with PyG's MessagePassing, and SAGEConv."""
import torch
from torch_geometric.nn import MessagePassing, SAGEConv
from torch_geometric.utils import degree


def mean_aggregate(x, edge_index):
    """For every node, the mean of its neighbours' feature vectors."""
    src, dst = edge_index                      # messages flow from src to dst
    out = torch.zeros_like(x).index_add_(0, dst, x[src])
    deg = degree(dst, num_nodes=x.size(0)).clamp(min=1)
    return out / deg.unsqueeze(1)


class MeanSAGE(MessagePassing):
    """h_i' = W_self h_i + W_nbr mean_{j in N(i)} h_j  (GraphSAGE with mean aggregation)."""

    def __init__(self, in_dim, out_dim):
        super().__init__(aggr="mean")          # PyG does the scatter for us
        self.lin_self = torch.nn.Linear(in_dim, out_dim)
        self.lin_nbr = torch.nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x, edge_index):
        return self.lin_self(x) + self.lin_nbr(self.propagate(edge_index, x=x))

    def message(self, x_j):                    # x_j: the features of the sending node of each edge
        return x_j


if __name__ == "__main__":
    from pyg_data import load_data

    data = load_data()
    x, ei = data.x, data.edge_index
    by_hand = mean_aggregate(x, ei)
    torch.manual_seed(0)
    layer = MeanSAGE(data.num_features, 8)
    # Copy our weights into PyG's SAGEConv: the two layers must agree exactly.
    ref = SAGEConv(data.num_features, 8, aggr="mean")
    with torch.no_grad():
        ref.lin_l.weight.copy_(layer.lin_nbr.weight)
        ref.lin_r.weight.copy_(layer.lin_self.weight)
        ref.lin_l.bias.copy_(layer.lin_self.bias)
    print("neighbour mean of node 0, first 4 inputs:", [round(v, 3) for v in by_hand[0, :4].tolist()])
    print("MeanSAGE matches by-hand mean:",
          torch.allclose(layer.propagate(ei, x=x), by_hand, atol=1e-6))
    print("MeanSAGE matches SAGEConv:", torch.allclose(layer(x, ei), ref(x, ei), atol=1e-5))
    fraud = data.y == 1
    print(f"fraud share among neighbours: fraud accounts "
          f"{mean_aggregate(data.y.float().unsqueeze(1), ei)[fraud].mean():.3f}, "
          f"normal accounts {mean_aggregate(data.y.float().unsqueeze(1), ei)[~fraud].mean():.3f}")
```

Three implementations of the same idea:

- **`mean_aggregate`** is the whole trick in four lines. `x[src]` copies the sender's features
  onto every edge; `index_add_(0, dst, ...)` adds each edge's row into its receiver's row;
  dividing by the in-degree turns the sum into a mean. No loops, no dense matrix: this is a
  *scatter* operation, and it scales to millions of edges.
- **`MeanSAGE`** subclasses PyG's `MessagePassing`. You declare the aggregation
  (`aggr="mean"`), write `message()` for what each edge sends (`x_j` means "the `x` of the
  source node", and `x_i` would be the target's), and call `propagate()`. PyG does the
  gathering and scattering. This is how you write a custom layer: messages that use edge
  features, attention weights or both are a few more lines in `message()`.
- **`SAGEConv`** is PyG's built-in layer. Copying our weights into it gives an identical
  output, which proves the formula above is exactly what it computes.

```bash title="terminal"
python message_passing.py
```

```text title="output"
neighbour mean of node 0, first 4 inputs: [0.068, -0.055, -0.086, 0.19]
MeanSAGE matches by-hand mean: True
MeanSAGE matches SAGEConv: True
fraud share among neighbours: fraud accounts 0.306, normal accounts 0.066
```

The last line is the reason any of this works. Aggregating the *labels* over neighbours (here
only for inspection; models never get labels as inputs) shows that 30.6% of a fraud
account's neighbours are fraud against 6.6% for normal accounts. When a GNN mixes in
neighbour features, it mixes in evidence from accounts that are much more likely to share
the label.

### A worked example by hand

Take the five-account graph from module 1 and give each account a single feature: ana 1,
ben 2, cai 3, dev 4, eli 5. One round of mean aggregation gives cai the mean of ana, ben and dev,
(1 + 2 + 4) / 3 = 2.33, and gives eli the value of its only neighbour, dev, which is 4. A SAGE
layer with one-number weights `W_self = 1` and `W_nbr = 0.5` would then output 3 + 0.5 x 2.33 =
4.17 for cai and 5 + 0.5 x 4 = 7 for eli. A second layer repeats this on the new values, so
eli's output now depends on cai through dev, two hops away. Working one tiny example like this
by hand is the fastest way to debug a custom layer: build the five-node graph in PyG, run your
layer, and compare.

## How GCN differs

The Graph Convolutional Network (Kipf and Welling, 2017) is the most cited GNN layer. It
uses a *symmetric normalised* sum, and folds the node itself in as a self-loop:

`h_i' = W · sum over j in neighbours(i) ∪ {i} of h_j / sqrt(deg(i) · deg(j))`

Two consequences show up in the next lesson. The node's own vector and its neighbours' share
one weight matrix, so the model cannot easily say "my own features matter more than my
neighbours' ". And messages from hubs are scaled down by `sqrt(deg(j))`. GraphSAGE keeps
separate weights for self and neighbours; GAT learns a weight for every edge.

## Depth, receptive field and over-smoothing

Each layer adds one hop. In a graph where the median account has 14 neighbours, two hops
already reach hundreds of accounts, and three hops reach most of the graph. Stacking many
layers causes **over-smoothing**: repeated averaging pulls every node's vector towards the
same value, and the model can no longer tell nodes apart. Two or three layers is the usual
choice for node classification, and RingWatch uses two.

### Key takeaways

- A PyG `Data` object holds `x`, `edge_index` (2 x E, both directions for undirected
  graphs), `y` and any masks you add.
- Message passing is message, permutation-invariant aggregation and update; in code it is a
  gather (`x[src]`) and a scatter (`index_add_`).
- Subclass `MessagePassing` and write `message()` to build custom layers; GCN, GraphSAGE and
  GAT differ mainly in how they weight and normalise messages.
