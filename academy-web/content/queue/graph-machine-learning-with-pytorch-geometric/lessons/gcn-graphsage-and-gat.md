---
title: "GCN, GraphSAGE and GAT for node classification"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Build two-layer GCN, GraphSAGE and GAT models with PyG's GCNConv, SAGEConv and GATConv"
  - "Train full-batch node classifiers with masks, class weights and early stopping on validation AP"
  - "Compare the models with a no-graph MLP control and explain why they differ"
resources:
  - title: "Inductive Representation Learning on Large Graphs (GraphSAGE)"
    url: "https://arxiv.org/abs/1706.02216"
    type: paper
    source: "Hamilton, Ying and Leskovec, 2017"
    note: "Separate self and neighbour weights, sampled neighbourhoods and inductive learning."
  - title: "Introduction by Example"
    url: "https://pytorch-geometric.readthedocs.io/en/latest/get_started/introduction.html"
    type: documentation
    source: "PyTorch Geometric"
    note: "Its 'Learning Methods on Graphs' section trains a GCN with the same mask-based loop."
videos:
  - youtubeId: "Ghw-fp_2HFM"
    title: "Pytorch Geometric tutorial: Convolutional Layers - Spectral methods"
    channel: "Antonio Longa"
    note: "Where the GCN normalisation comes from."
  - youtubeId: "CwsPoa7z2c8"
    title: "Pytorch Geometric tutorial: Graph attention networks (GAT) implementation"
    channel: "Antonio Longa"
    note: "Attention coefficients and multi-head GAT layers in PyG."
exercises:
  - title: "How deep should RingWatch go?"
    prompt: |
      Write a DeepSAGE model that stacks a given number of SAGEConv layers (each followed by
      ReLU and dropout) before the linear head, and train it with train() for 1, 2, 3 and 4
      layers. Print the test scores. Then think about what you would need to do before
      trusting the winner.
    hint: "Use torch.nn.ModuleList to hold a variable number of layers; dims = [in_dim] + [hidden] * layers."
    solution: |
      ```python title="ex_depth.py"
      import torch
      import torch.nn.functional as F
      from torch_geometric.nn import SAGEConv

      from metrics import score, show
      from pyg_data import load_data
      from train_nodes import fraud_probability, train


      class DeepSAGE(torch.nn.Module):
          def __init__(self, in_dim, layers, hidden=64):
              super().__init__()
              dims = [in_dim] + [hidden] * layers
              self.convs = torch.nn.ModuleList(SAGEConv(a, b) for a, b in zip(dims[:-1], dims[1:]))
              self.head = torch.nn.Linear(hidden, 2)

          def forward(self, x, edge_index):
              for conv in self.convs:
                  x = F.dropout(F.relu(conv(x, edge_index)), 0.3, training=self.training)
              return self.head(x)


      data = load_data()
      for layers in [1, 2, 3, 4]:
          torch.manual_seed(0)
          model, epoch, _ = train(DeepSAGE(data.num_features, layers), data)
          p = fraud_probability(model, data)
          show(f"{layers} layer(s)", score(data.y[data.test_mask], p[data.test_mask]))
      ```

      ```text title="output"
      1 layer(s)                  AP 0.687  ROC-AUC 0.947  P@50 0.700  R@50 0.648
      2 layer(s)                  AP 0.738  ROC-AUC 0.957  P@50 0.640  R@50 0.593
      3 layer(s)                  AP 0.801  ROC-AUC 0.968  P@50 0.760  R@50 0.704
      4 layer(s)                  AP 0.802  ROC-AUC 0.967  P@50 0.760  R@50 0.704
      ```

      One layer sees only direct neighbours and scores lowest. Three layers score clearly
      higher than two on this split, and four add nothing. Before switching the project to
      three layers you would pick the depth on the validation set, not the test set, and
      repeat it over several seeds (module 6 shows how much a single split can move). Note
      also that this two-layer model scores a little differently from the GNN class
      (0.738 against 0.715) only because it applies dropout after the second layer too:
      small details move single-split numbers.
quiz:
  - question: "Why does the course train an MLP on the same inputs as the GNNs?"
    options:
      - "It is a control: the only difference is the graph, so the gap between MLP and GNN measures what message passing adds"
      - "MLPs are always the best model on graphs"
      - "PyG requires an MLP before any GNN"
    answer: 0
    explanation: "Same features, same training loop, same split; the MLP just ignores edge_index. SAGE beats it by more than 0.2 AP, which can only come from the neighbours."
  - question: "GraphSAGE beats GCN by a wide margin on RingWatch. Which difference best explains it?"
    options:
      - "SAGE keeps separate weights for a node's own vector and its neighbours' mean, so a ring member's own evidence is not washed out by its many normal neighbours"
      - "SAGE uses attention"
      - "GCN cannot use node features"
    answer: 0
    explanation: "About 70% of a fraud account's neighbours are normal. GCN mixes self and neighbours with one weight matrix and a normalised sum, so the account's own signal is diluted. SAGE's separate self weight lets the model decide how much each part matters."
  - question: "Why does train() keep the weights from the epoch with the best validation AP?"
    options:
      - "Training loss keeps falling while the model starts to memorise the training accounts; validation AP tells you when to stop"
      - "The last epoch is always the worst"
      - "PyG resets weights after every epoch"
    answer: 0
    explanation: "This is early stopping. It uses the validation mask only, so the test accounts stay untouched until the final report."
---

You now have the pieces: a PyG `Data` object and a clear picture of message passing. In this
lesson you train the three classic GNN layers on RingWatch and compare them with the
hand-made-feature baseline from module 2 (test AP 0.630) and with a network that ignores the
graph entirely.

## Three layers, three ideas

**GCN** (`GCNConv`, Kipf and Welling 2017) averages the node and its neighbours with
symmetric degree normalisation and a single weight matrix. It is simple and fast, and it
assumes neighbours are similar to the node (homophily).

**GraphSAGE** (`SAGEConv`, Hamilton et al. 2017) transforms the node's own vector and the
aggregated neighbour vector with *separate* weights and adds them. It was designed for large,
changing graphs: it is inductive (it works on unseen nodes) and pairs naturally with
neighbour sampling, which module 4 uses.

**GAT** (`GATConv`, Veličković et al. 2018) learns an **attention** weight for every edge:
a small network scores how relevant neighbour j is to node i, the scores are normalised with
a softmax over i's neighbours, and the messages are mixed with those weights. Several
**heads** run in parallel and their outputs are concatenated. Attention lets a ring member
listen more to its ring-mates than to the shop it buys groceries from.

## models.py

One class builds any of the three with the same shape: conv, ReLU, dropout, conv, ReLU, then
a linear head with two outputs (normal, fraud). The `MLP` is the control: identical inputs
and depth, no graph.

```python title="models.py"
"""Two-layer GCN, GraphSAGE and GAT models for node classification."""
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


class GNN(torch.nn.Module):
    """conv -> ReLU -> dropout -> conv, then a linear head with 2 outputs (normal, fraud)."""

    def __init__(self, kind, in_dim, hidden=64, dropout=0.3, heads=4):
        super().__init__()
        if kind == "gcn":
            self.conv1, self.conv2 = GCNConv(in_dim, hidden), GCNConv(hidden, hidden)
        elif kind == "sage":
            self.conv1, self.conv2 = SAGEConv(in_dim, hidden), SAGEConv(hidden, hidden)
        elif kind == "gat":
            self.conv1 = GATConv(in_dim, hidden // heads, heads=heads)
            self.conv2 = GATConv(hidden, hidden // heads, heads=heads)
        else:
            raise ValueError(kind)
        self.head = torch.nn.Linear(hidden, 2)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        return self.head(x)


class MLP(torch.nn.Module):
    """The same network with no graph: a control that shows what message passing adds."""

    def __init__(self, in_dim, hidden=64, dropout=0.3):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 2))

    def forward(self, x, edge_index=None):
        return self.net(x)
```

For GAT, `hidden // heads` channels per head times 4 heads keeps the hidden size at 64, so
all models have a comparable width.

## train_nodes.py

Full-batch training: every epoch runs the model over the whole graph (all 4,000 accounts and
64,514 edges, which is tiny for a GPU and fine for a CPU), but the loss uses only the
training accounts. Test accounts still pass messages; their labels are never used. That is
the transductive setup from module 1.

```python title="train_nodes.py"
"""Full-batch node classification: train on train_mask, pick the epoch on val, report test."""
import copy

import torch
import torch.nn.functional as F

from metrics import score, show
from models import GNN, MLP
from pyg_data import load_data


def class_weights(y):
    """Weight the rare fraud class up so the loss does not ignore it."""
    counts = torch.bincount(y, minlength=2).float()
    return counts.sum() / (2 * counts)


def fraud_probability(model, data):
    model.eval()
    with torch.no_grad():
        return F.softmax(model(data.x, data.edge_index), dim=1)[:, 1]


def train(model, data, epochs=300, lr=0.01, weight_decay=5e-4, patience=50):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    w = class_weights(data.y[data.train_mask])
    best_ap, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask], weight=w)
        loss.backward()
        opt.step()
        p = fraud_probability(model, data)
        val_ap = score(data.y[data.val_mask], p[data.val_mask])["AP"]
        if val_ap > best_ap:
            best_ap, best_state, best_epoch = val_ap, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model, best_epoch, best_ap


def make_model(kind, in_dim):
    return MLP(in_dim) if kind == "mlp" else GNN(kind, in_dim)


def main():
    data = load_data()
    for kind in ["mlp", "gcn", "sage", "gat"]:
        torch.manual_seed(0)
        model, epoch, val_ap = train(make_model(kind, data.num_features), data)
        p = fraud_probability(model, data)
        show(f"{kind} (best epoch {epoch})", score(data.y[data.test_mask], p[data.test_mask]))


if __name__ == "__main__":
    main()
```

Three details carry most of the weight:

- **Class weights.** With 6.7% fraud, plain cross-entropy is minimised by predicting
  "normal" almost everywhere. `class_weights` makes each class contribute equally to the loss.
- **Early stopping on validation AP.** After every step the model scores the validation
  accounts; the best weights are kept and training stops after 50 epochs without improvement.
- **Weight decay and dropout** regularise a model that has only about 160 fraud examples to
  learn from.

```bash title="terminal"
python train_nodes.py
```

```text title="output"
mlp (best epoch 6)          AP 0.488  ROC-AUC 0.894  P@50 0.480  R@50 0.444
gcn (best epoch 142)        AP 0.532  ROC-AUC 0.911  P@50 0.500  R@50 0.463
sage (best epoch 51)        AP 0.715  ROC-AUC 0.953  P@50 0.700  R@50 0.648
gat (best epoch 185)        AP 0.706  ROC-AUC 0.946  P@50 0.680  R@50 0.630
```

## What the comparison shows

| Model | Test AP | What it sees |
|---|---|---|
| GBM on account columns | 0.149 | the account alone, no payment stats |
| MLP | 0.488 | the account and its payment stats |
| GBM, columns + hand-made graph features | 0.630 | your best guesses about the graph |
| GCN | 0.532 | learned, normalised neighbour mixing |
| GAT | 0.706 | learned attention over neighbours |
| GraphSAGE | 0.715 | learned self and neighbour weights |

- **The MLP** already beats the account-columns baseline because the three payment
  statistics carry money-flow signal. It peaks at epoch 6 and then overfits.
- **GraphSAGE and GAT beat the hand-made baseline** (0.715 and 0.706 against 0.630), with
  no PageRank, triangles or neighbour averages supplied. They learned which neighbourhood
  patterns matter from the labels.
- **GCN is the weakest GNN**, barely above the MLP. RingWatch is only partly homophilous:
  about 70% of a fraud account's neighbours are normal customers it pays for groceries and
  rent. GCN blends the account with all of them using one weight matrix, which dilutes the
  account's own evidence. SAGE's separate self weight, and GAT's per-edge attention, avoid
  that. When neighbours often differ from the node (heterophily), prefer layers that keep
  the node's own signal separate.

A caution before you crown a winner: these are single runs on one split, with 54 fraud
accounts in the test set. A difference of 0.01 between SAGE and GAT is noise. Module 6 reruns
the comparison over five seeds.

### Looking inside GAT

GAT's attention weights are tempting to read as explanations: "the model flagged this account
because it attended to these three ring-mates". You can get them by calling a
`GATConv` layer as `conv(x, edge_index, return_attention_weights=True)`, which also returns the
edges and one weight per edge and head. Treat them as a hint, not proof. Attention is spread over several
heads and two layers, the head and the next layer can undo it, and research has shown that
attention weights and feature importance often disagree. For investigator-facing explanations,
module 6 uses something more direct: the actual facts (payments and shared devices) around a
flagged cluster.

### When a GNN is the wrong tool

If the inputs alone already separate the classes, a GNN adds cost and little else; the MLP
control tells you that quickly. If the graph is very noisy (random links unrelated to the
label), message passing can even hurt, because it mixes in neighbours that carry no signal.
And if the label is defined by a long-range pattern, such as money passing through ten hops,
two layers cannot see it at all. Test the MLP, check homophily as in module 1, and think about
the distance your signal travels before choosing a model.

### Practical tips

- Standardise node features, as `node_inputs` does. GNN layers are linear maps underneath
  and badly scaled columns slow training down.
- Start with two layers and a hidden size of 32 to 128. Go deeper only if validation says so
  (the exercise tests this).
- If GPU memory runs out on a big graph, do not shrink the model first: switch to
  mini-batches with `NeighborLoader`, the subject of the next lesson.

### Key takeaways

- `GCNConv`, `SAGEConv` and `GATConv` drop into the same model; they differ in how they
  weight and normalise neighbour messages.
- Train with masks, class weights and early stopping on validation AP; test accounts pass
  messages but their labels stay hidden.
- On RingWatch, GraphSAGE and GAT beat the hand-made-feature baseline with raw inputs only;
  GCN suffers because many neighbours of a fraud account are normal.
