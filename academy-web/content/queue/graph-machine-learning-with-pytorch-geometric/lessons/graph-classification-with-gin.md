---
title: "Graph classification: is this cluster a ring?"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Turn candidate clusters of accounts into a dataset of small graphs with induced subgraphs"
  - "Batch many graphs with PyG's DataLoader and pool node vectors into one vector per graph"
  - "Train a GIN classifier with a group-aware split and check what signal it actually uses"
resources:
  - title: "How Powerful are Graph Neural Networks? (GIN)"
    url: "https://arxiv.org/abs/1810.00826"
    type: paper
    source: "Xu, Hu, Leskovec and Jegelka, 2019"
    note: "Why sum aggregation and an MLP per layer make GIN as expressive as the Weisfeiler-Lehman test."
  - title: "Introduction by Example: mini-batches"
    url: "https://pytorch-geometric.readthedocs.io/en/latest/get_started/introduction.html"
    type: documentation
    source: "PyTorch Geometric"
    note: "How DataLoader stacks graphs into one big disconnected graph with a batch vector."
videos:
  - youtubeId: "Uqc3O3-oXxM"
    title: "Pytorch Geometric tutorial: Graph pooling DIFFPOOL"
    channel: "Antonio Longa"
    note: "Learned hierarchical pooling, the next step after the global pooling used here."
exercises:
  - title: "Features or structure?"
    prompt: |
      Retrain the ring classifier twice on the same group split: once as is, and once with
      every node's features replaced by a constant (torch.ones(num_nodes, 1)), so the model
      can only use the shape of each cluster. Compare ROC-AUC and AP on the held-out rings.
      What does the result tell you about the negatives?
    hint: "Clone the graphs (g.clone()) before overwriting g.x, so the original list is untouched."
    solution: |
      ```python title="ex_structure.py"
      import torch
      from sklearn.metrics import average_precision_score, roc_auc_score
      from torch_geometric import seed_everything

      from graph import load
      from pyg_data import load_data
      from rings import candidate_clusters, group_split, predict_clusters, train_ring_classifier

      seed_everything(0)
      data = load_data()
      accounts, _, _ = load()
      train, test = group_split(candidate_clusters(data, accounts))
      y = torch.cat([g.y for g in test])
      for name, keep_x in [("features + structure", True), ("structure only", False)]:
          tr = [g.clone() for g in train]
          te = [g.clone() for g in test]
          if not keep_x:
              for g in tr + te:
                  g.x = torch.ones(g.num_nodes, 1)       # every account looks the same
          p = predict_clusters(train_ring_classifier(tr), te)
          print(f"{name:<22} ROC-AUC {roc_auc_score(y, p):.3f}  AP {average_precision_score(y, p):.3f}")
      ```

      ```text title="output"
      features + structure   ROC-AUC 0.993  AP 0.990
      structure only         ROC-AUC 0.995  AP 0.991
      ```

      Structure alone does just as well. That is a warning, not a triumph: the negatives are
      one-hop neighbourhoods, which are star-shaped (one centre linked to everyone), while ring
      candidates contain loops. GIN can tell a star from a loop perfectly, so the task is
      easier than real triage, where the candidates that reach an investigator are dense,
      suspicious-looking clusters. The fix is harder negatives: dense normal groups, clusters
      found by the same community detection used in production, or mixes of two rings. The
      capstone shows the consequence: the classifier scores almost every real candidate 1.0.
quiz:
  - question: "How does PyG's DataLoader batch 32 small graphs?"
    options:
      - "It stacks them into one large disconnected graph and adds a batch vector saying which graph each node belongs to"
      - "It pads every graph to the same number of nodes"
      - "It runs the model 32 times, once per graph"
    answer: 0
    explanation: "Node features are concatenated, edge indices are offset so they do not collide, and batch[i] gives node i's graph. Because no edges cross graphs, message passing stays inside each graph, and pooling with the batch vector gives one row per graph."
  - question: "Why does group_split hold out whole rings instead of splitting candidates at random?"
    options:
      - "Each ring yields ten overlapping candidates; a random split would test on near-copies of training graphs and overstate accuracy"
      - "Random splits are not allowed in scikit-learn"
      - "It makes the training set larger"
    answer: 0
    explanation: "Candidates from the same ring share most of their accounts. Grouping by ring makes the test ask the real question: can the model recognise a ring it has never seen?"
  - question: "GIN uses sum aggregation and sum pooling (with mean pooling alongside). Why sum?"
    options:
      - "Sum keeps counts: a cluster with ten tightly linked members differs from one with three, while a mean can hide that"
      - "Sum is the only differentiable aggregation"
      - "Mean pooling does not work with batches"
    answer: 0
    explanation: "Mean and max lose information about multiplicity, so different graphs can look the same. The GIN paper proves sum aggregation with an MLP is as discriminative as the Weisfeiler-Lehman graph isomorphism test, the most a standard message-passing GNN can be."
---

Investigators do not review accounts one by one. Rules, community detection and analysts
produce **candidate clusters**: groups of accounts that look connected. The question then
becomes: *is this whole cluster a ring?* That is **graph classification**: one label per small
graph. It is the same task as predicting whether a molecule is toxic, and it needs one new
ingredient, pooling.

## Building a dataset of clusters

There are only 30 rings, too few to train on. `candidate_clusters` builds a realistic
dataset around them:

- **Positives**: for each ring, ten candidates that keep a random 60 to 100% of its members
  and add up to three random normal accounts. Real candidates are never exactly the ring.
- **Negatives**: 600 groups of 5 to 12 accounts grown from the one-hop neighbourhood of a
  random normal account.

Each candidate becomes its own `Data` object: the member accounts' features (the same
13 inputs as module 3) and the **induced subgraph**, only the links among members, relabelled
to `0 ... n-1` with `torch_geometric.utils.subgraph`. Each graph also stores which ring it
came from in `group`, so the split can keep a ring's candidates together.

## Pooling: from nodes to one vector

Message passing gives a vector per node. A graph classifier needs one vector per graph, so a
**readout** (pooling) function combines all node vectors of a graph:

- `global_mean_pool`: the average member, independent of cluster size.
- `global_add_pool`: the sum, which grows with the number of members and with how strongly
  they are activated. It can count.
- `global_max_pool`: the most extreme member on each feature.

RingWatch concatenates sum and mean pooling. Learned hierarchical pooling (DiffPool,
SAGPool, TopKPool) coarsens the graph step by step, which helps for large graphs with
meaningful sub-structures; for clusters of 5 to 15 nodes, global pooling is enough.

## GIN: the most expressive simple GNN

The Graph Isomorphism Network (Xu et al., 2019) updates each node as
`h_i' = MLP((1 + eps) · h_i + sum of h_j over neighbours)`. Two choices make it strong at
telling graph shapes apart: **sum** aggregation keeps counts (mean and max can make different
neighbourhoods look identical) and the **MLP** inside each layer can model any function of
that sum. GIN is as powerful as the Weisfeiler-Lehman isomorphism test, the ceiling for
standard message-passing GNNs, and it is the usual first choice for graph classification.

## rings.py

```python title="rings.py"
"""Graph classification: given a candidate cluster of accounts, is it a fraud ring?"""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric import seed_everything
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_add_pool, global_mean_pool
from torch_geometric.utils import k_hop_subgraph, subgraph

from graph import load
from pyg_data import load_data


def cluster_graph(data, members, label, group):
    members = torch.as_tensor(sorted(set(members)), dtype=torch.long)
    ei, _ = subgraph(members, data.edge_index, relabel_nodes=True, num_nodes=data.num_nodes)
    return Data(x=data.x[members], edge_index=ei, y=torch.tensor([label]), group=group,
                members=members)


def candidate_clusters(data, accounts, per_ring=10, n_negative=600, seed=0):
    """Positives: most of a real ring plus a few outsiders. Negatives: groups grown around a
    normal account. Every candidate remembers which ring (group) it came from."""
    rng = np.random.default_rng(seed)
    graphs = []
    rings = accounts[accounts["ring_id"] >= 0].groupby("ring_id")["account_id"].apply(list)
    normal = accounts.loc[accounts["is_fraud"] == 0, "account_id"].to_numpy()
    for ring, members in rings.items():
        for _ in range(per_ring):
            keep = rng.choice(members, size=max(4, int(len(members) * rng.uniform(0.6, 1.0))),
                              replace=False)
            outsiders = rng.choice(normal, size=int(rng.integers(0, 4)), replace=False)
            graphs.append(cluster_graph(data, list(keep) + list(outsiders), 1, int(ring)))
    for i in range(n_negative):
        seed_node = int(rng.choice(normal))
        hood, _, _, _ = k_hop_subgraph(seed_node, 1, data.edge_index, num_nodes=data.num_nodes)
        hood = hood.numpy()
        size = min(len(hood), int(rng.integers(5, 13)))
        members = [seed_node] + list(rng.choice(hood[hood != seed_node], size - 1, replace=False))
        graphs.append(cluster_graph(data, members, 0, -1 - i))
    return graphs


def group_split(graphs, test_share=0.3, seed=0):
    """Hold out whole rings: no ring appears in both train and test."""
    rng = np.random.default_rng(seed)
    groups = np.array(sorted({g.group for g in graphs}))
    test_groups = set(rng.choice(groups, int(len(groups) * test_share), replace=False))
    train = [g for g in graphs if g.group not in test_groups]
    test = [g for g in graphs if g.group in test_groups]
    return train, test


class RingClassifier(torch.nn.Module):
    def __init__(self, in_dim, hidden=64):
        super().__init__()
        mlp = lambda i: torch.nn.Sequential(torch.nn.Linear(i, hidden), torch.nn.ReLU(),
                                            torch.nn.Linear(hidden, hidden))
        self.conv1, self.conv2 = GINConv(mlp(in_dim)), GINConv(mlp(hidden))
        self.head = torch.nn.Linear(2 * hidden, 2)

    def forward(self, x, edge_index, batch):
        h = F.relu(self.conv1(x, edge_index))
        h = F.relu(self.conv2(h, edge_index))
        # Sum pooling counts (how many tight-knit members), mean pooling describes the typical one.
        return self.head(torch.cat([global_add_pool(h, batch), global_mean_pool(h, batch)], dim=1))


@torch.no_grad()
def predict_clusters(model, graphs):
    model.eval()
    out = []
    for b in DataLoader(graphs, batch_size=128):
        out.append(F.softmax(model(b.x, b.edge_index, b.batch), dim=1)[:, 1])
    return torch.cat(out)


def train_ring_classifier(train, epochs=60, seed=0):
    seed_everything(seed)
    model = RingClassifier(train[0].num_features)
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    for epoch in range(epochs):
        model.train()
        for b in DataLoader(train, batch_size=32, shuffle=True):
            opt.zero_grad()
            F.cross_entropy(model(b.x, b.edge_index, b.batch), b.y).backward()
            opt.step()
    return model


def main():
    seed_everything(0)
    data = load_data()
    accounts, _, _ = load()
    graphs = candidate_clusters(data, accounts)
    train, test = group_split(graphs)
    batch = next(iter(DataLoader(train, batch_size=32, shuffle=True)))
    print(f"candidates {len(graphs)} ({sum(int(g.y) for g in graphs)} rings); "
          f"train {len(train)}, test {len(test)}")
    print(f"one batch: {batch.num_graphs} graphs, {batch.num_nodes} nodes, batch vector {tuple(batch.batch.shape)}")
    y = torch.cat([g.y for g in test])
    density = torch.tensor([g.num_edges / max(1, g.num_nodes * (g.num_nodes - 1)) for g in test])
    print(f"density alone on held-out rings:   ROC-AUC {roc_auc_score(y, density):.3f}  "
          f"AP {average_precision_score(y, density):.3f}")
    model = train_ring_classifier(train)
    p = predict_clusters(model, test)
    print(f"GIN classifier on held-out rings:  ROC-AUC {roc_auc_score(y, p):.3f}  "
          f"AP {average_precision_score(y, p):.3f}")
    torch.save(model.state_dict(), "data/ring_classifier.pt")


if __name__ == "__main__":
    main()
```

How the batching works: `DataLoader(graphs, batch_size=32)` stacks 32 graphs into one big
graph with no edges between them. `b.batch` is a vector with one entry per node saying which
of the 32 graphs it belongs to; the pooling functions use it to produce 32 rows. You write
the model as if for one graph, and batching is free.

```bash title="terminal"
python rings.py
```

```text title="output"
candidates 900 (300 rings); train 630, test 270
one batch: 32 graphs, 262 nodes, batch vector (262,)
density alone on held-out rings:   ROC-AUC 0.591  AP 0.415
GIN classifier on held-out rings:  ROC-AUC 0.993  AP 0.990
```

### Inside one batch

The second line of the output describes one training batch: 32 graphs with 262 nodes between
them, about eight accounts per candidate, and a batch vector of the same length. Inside the
model, `x` has 262 rows, `edge_index` holds the links of all 32 graphs with ids offset so they
do not collide, and `global_add_pool(h, batch)` returns 32 rows. `torch.cat` of the sum and the
mean gives each graph a 128-number summary, and the head turns it into two logits. The labels
`b.y` are already one per graph, because each `Data` object stored `y` as a one-element tensor.

## Reading the result

- **Density alone**, the share of possible links present, scores ROC-AUC 0.591. Rings are
  not simply denser than ordinary neighbourhoods.
- **GIN** separates held-out rings almost perfectly, ROC-AUC 0.993, on rings it never saw
  during training.

Before celebrating, do the exercise. It shows the model can reach the same score from the
*shape* of each cluster alone, because the negatives are star-shaped one-hop neighbourhoods
while ring candidates contain loops. Easy negatives produce impressive numbers that do not
transfer to the clusters a real pipeline produces. You will see the effect in the capstone,
and fixing it is one of the capstone's stretch goals.

### Choosing the readout

Sum pooling can count, which matters when "how many members are involved" is part of the
answer, but its scale grows with graph size, so very different sizes can make training uneven.
Mean pooling is size-free but cannot tell a cluster of three suspicious accounts from one of
twelve. Concatenating both, as here, is a cheap and common compromise. Attention-based pooling
(`AttentionalAggregation` in PyG) learns which members matter most, which helps when a few
nodes, such as the cash-out accounts, decide the label.

### Graph classification beyond fraud

The same code, with different `candidate_clusters`, classifies molecules (atoms as nodes,
bonds as edges, `TUDataset` and `MoleculeNet` in PyG), programs (abstract syntax trees),
or social groups. For molecules, add edge features with layers that accept them (`GINEConv`)
and use scaffold splits, the chemistry version of the group split.

### Key takeaways

- Graph classification needs a readout: pool node vectors into one vector per graph with
  sum, mean or max pooling and the batch vector.
- PyG's DataLoader batches graphs as one disconnected graph, so the model code stays simple.
- Split by group (ring, molecule scaffold) to avoid near-duplicates across train and test,
  and check what signal the model uses: easy negatives make any classifier look perfect.
