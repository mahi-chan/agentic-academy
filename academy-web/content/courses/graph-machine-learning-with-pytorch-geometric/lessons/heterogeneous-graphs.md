---
title: "Heterogeneous graphs: accounts, devices and payments"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Model several node and edge types with PyG's HeteroData and add reverse edges with ToUndirected"
  - "Turn a homogeneous GNN into a heterogeneous one with to_hetero and lazy input sizes"
  - "Measure what a second node type adds and compare it with a hand-made feature built from the same data"
resources:
  - title: "Heterogeneous Graph Learning"
    url: "https://pytorch-geometric.readthedocs.io/en/latest/notes/heterogeneous.html"
    type: documentation
    source: "PyTorch Geometric"
    note: "HeteroData, ToUndirected, to_hetero, HeteroConv and lazy initialisation with -1, all used in hetero.py."
videos:
  - youtubeId: "GtPoGehuKYY"
    title: "Pytorch Geometric tutorial: Metapath2Vec"
    channel: "Antonio Longa"
    note: "Embeddings for heterogeneous graphs with typed random walks: node2vec's idea, one step further."
exercises:
  - title: "Can one hand-made device feature do the same job?"
    prompt: |
      For each account, compute max_device_users: the largest number of accounts on any
      device it uses. Print its average for normal and fraud accounts, add it to the
      columns-plus-graph features and score the gradient-boosted baseline on the usual split.
      Compare with the heterogeneous GNN.
    hint: "devices.groupby('device_id')['account_id'].transform('size') gives the users of each row's device; then take the max per account."
    solution: |
      ```python title="ex_device_feature.py"
      import pandas as pd

      from baseline import fit_and_score
      from features import graph_features, tabular_features
      from graph import build_graph, load, node_split
      from metrics import show

      accounts, payments, devices = load()
      G = build_graph(accounts, payments)
      users = devices.groupby("device_id")["account_id"].transform("size")
      shared = devices.assign(users=users).groupby("account_id")["users"].max()
      X = pd.concat([tabular_features(accounts),
                     graph_features(G, accounts, payments).reset_index(drop=True)], axis=1)
      X["max_device_users"] = shared.reindex(accounts["account_id"]).fillna(1).to_numpy()
      y = accounts["is_fraud"].to_numpy()
      print(X.groupby(y)["max_device_users"].mean().round(2).to_dict())
      show("GBM + max_device_users", fit_and_score(X, y, node_split(accounts))[0])
      ```

      ```text title="output"
      {0: 1.2, 1: 3.3}
      GBM + max_device_users      AP 0.754  ROC-AUC 0.942  P@50 0.720  R@50 0.667
      ```

      Fraud accounts share a device with about 3.3 accounts at most, against 1.2 for normal
      accounts, and that single column lifts the baseline from 0.630 to 0.754, above the
      heterogeneous GNN on this split (0.710). A well-chosen hand-made feature can be very
      strong when you know the pattern. The GNN found the device signal without being told;
      in production the two are combined: hand-made features become GNN inputs. A fair
      comparison between the two needs several seeds, which module 6 sets up.
quiz:
  - question: "Why does hetero.py apply T.ToUndirected() to the HeteroData object?"
    options:
      - "It adds a reverse edge type (device, rev_uses, account) so devices can send messages back to accounts"
      - "It removes the device nodes"
      - "It merges the two node types into one"
    answer: 0
    explanation: "Messages flow from source to target type. With only (account, uses, device), devices would learn from accounts but accounts would never hear from devices. The reverse type closes the loop: account to device to account is how shared-device signal reaches an account in two layers."
  - question: "What does to_hetero(SAGE(), h.metadata(), aggr='sum') do?"
    options:
      - "It copies each layer once per edge type and sums, at each node type, the messages arriving over the different edge types"
      - "It converts the heterogeneous graph into a homogeneous one"
      - "It trains one separate model per node type"
    answer: 0
    explanation: "Each relation gets its own weights, because a payment means something different from a device login. Messages to the same node type from different relations are then combined, here by sum."
  - question: "Why do the SAGEConv layers use (-1, -1) as their input size?"
    options:
      - "Accounts have 13 features and devices 1, so input sizes differ per edge type; -1 lets PyG infer each one on the first forward pass"
      - "-1 means the layer has no weights"
      - "It turns off message passing"
    answer: 0
    explanation: "This is lazy initialisation. You must run one forward pass (under torch.no_grad()) before creating the optimiser, so the weights exist when the optimiser collects them."
---

Real fraud graphs have more than one kind of node. Accounts pay accounts, but they also log in
from devices, use cards, ship to addresses and connect from IP ranges. Each relation carries
different evidence: two accounts paying each other is ordinary, two "unrelated" accounts
logging in from the same phone is not. A **heterogeneous graph** keeps the types apart, and a
heterogeneous GNN learns separate weights per relation.

## The RingWatch heterogeneous graph

Until now `devices.csv` sat unused. Here it becomes a second node type:

| Node type | Count | Features |
|---|---|---|
| `account` | 4,000 | the 13 inputs from module 3, plus labels and masks |
| `device` | 5,232 | one column: log of how many accounts use it |

| Edge type | Count | Meaning |
|---|---|---|
| `(account, pays, account)` | 64,514 | payments, both directions |
| `(account, uses, device)` | 5,768 | logins |
| `(device, rev_uses, account)` | 5,768 | added by `ToUndirected` |

PyG stores this in `HeteroData`, indexed by node type (`h["account"].x`) and by edge type as
a (source, relation, target) triple (`h["account", "uses", "device"].edge_index`).
`h.metadata()` returns the list of node types and edge types, which models use to build
one set of weights per relation.

Devices have hardly any features. That is fine: a device's value is in *who uses it*. After
one layer a device's vector summarises its accounts; after two layers each account has heard
from the other accounts on its devices. That is the shared-device pattern, learned through
the account to device to account **meta-path**.

### Meta-paths

A **meta-path** is a sequence of relation types, such as account, uses, device, rev_uses,
account. Before heterogeneous GNNs, people built features or random walks along chosen
meta-paths: metapath2vec, for example, runs node2vec-style walks that must follow a meta-path
and trains skip-gram on them (the video above covers it). A two-layer heterogeneous GNN
follows every meta-path of length two at once and learns how much each one matters, so you no
longer have to choose them by hand. Meta-paths are still a useful way to *think* about a
heterogeneous graph: ask which two-step paths would connect two accounts in the same ring, and
check that your graph has the relations to form them.

## to_hetero: reuse your homogeneous model

Writing a separate layer per relation by hand is tedious. `torch_geometric.nn.to_hetero`
takes an ordinary model written for one node type and rewrites it: every layer is duplicated
per edge type, and messages arriving at a node type over different relations are combined
(`aggr="sum"` here). Two rules make a model convertible:

- Use **lazy input sizes**, `SAGEConv((-1, -1), hidden)`, because each relation has its own
  source and target feature sizes. The tuple form says source and target sizes may differ.
- Run **one forward pass** before building the optimiser, so the lazy weights exist.

The explicit alternative is `HeteroConv({edge_type: layer, ...})`, which lets you pick a
different layer per relation, such as GAT for payments and SAGE for devices.

## hetero.py

```python title="hetero.py"
"""A heterogeneous graph: accounts pay accounts and use devices. One GNN learns over both."""
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
from torch_geometric import seed_everything
from torch_geometric.data import HeteroData
from torch_geometric.nn import SAGEConv, to_hetero

from graph import load
from metrics import score, show
from pyg_data import load_data
from train_nodes import class_weights


def to_hetero_data(data, devices):
    h = HeteroData()
    h["account"].x = data.x
    h["account"].y = data.y
    for name in ["train_mask", "val_mask", "test_mask"]:
        h["account"][name] = data[name]
    n_dev = int(devices["device_id"].max()) + 1
    users = devices.groupby("device_id").size().reindex(range(n_dev), fill_value=0).to_numpy()
    h["device"].x = torch.tensor(np.log1p(users), dtype=torch.float).unsqueeze(1)  # accounts per device
    h["account", "pays", "account"].edge_index = data.edge_index
    h["account", "uses", "device"].edge_index = torch.tensor(
        devices[["account_id", "device_id"]].to_numpy().T, dtype=torch.long)
    return T.ToUndirected()(h)          # adds ("device", "rev_uses", "account")


class SAGE(torch.nn.Module):
    """A plain two-layer GraphSAGE; to_hetero makes one copy of each layer per edge type."""

    def __init__(self, hidden=64):
        super().__init__()
        self.conv1 = SAGEConv((-1, -1), hidden)    # -1: input sizes are inferred per node type
        self.conv2 = SAGEConv((-1, -1), hidden)
        self.head = torch.nn.Linear(hidden, 2)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, 0.3, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        return self.head(x)


def train_hetero(h, epochs=300, patience=50, seed=0):
    seed_everything(seed)
    model = to_hetero(SAGE(), h.metadata(), aggr="sum")
    acc = h["account"]
    with torch.no_grad():
        model(h.x_dict, h.edge_index_dict)          # one pass to create the lazy weights
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    w = class_weights(acc.y[acc.train_mask])
    best, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(h.x_dict, h.edge_index_dict)["account"]
        F.cross_entropy(out[acc.train_mask], acc.y[acc.train_mask], weight=w).backward()
        opt.step()
        p = hetero_probability(model, h)
        val_ap = score(acc.y[acc.val_mask], p[acc.val_mask])["AP"]
        if val_ap > best:
            best, best_state, best_epoch = val_ap, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def hetero_probability(model, h):
    model.eval()
    return F.softmax(model(h.x_dict, h.edge_index_dict)["account"], dim=1)[:, 1]


def main():
    _, _, devices = load()
    h = to_hetero_data(load_data(), devices)
    print(h)
    model = train_hetero(h)
    p = hetero_probability(model, h)
    acc = h["account"]
    show("hetero sage (+devices)", score(acc.y[acc.test_mask], p[acc.test_mask]))
    split = np.where(acc.train_mask, "train", np.where(acc.val_mask, "val", "test"))
    pd.DataFrame({"account_id": range(len(p)), "fraud_score": p.numpy().round(4),
                  "split": split}).to_csv("data/scores.csv", index=False)


if __name__ == "__main__":
    main()
```

`main` also saves each account's fraud score, with the split it belonged to, to
`data/scores.csv`. Module 6 turns those scores into an investigator queue.

```bash title="terminal"
python hetero.py
```

```text title="output"
HeteroData(
  account={
    x=[4000, 13],
    y=[4000],
    train_mask=[4000],
    val_mask=[4000],
    test_mask=[4000],
  },
  device={ x=[5232, 1] },
  (account, pays, account)={ edge_index=[2, 64514] },
  (account, uses, device)={ edge_index=[2, 5768] },
  (device, rev_uses, account)={ edge_index=[2, 5768] }
)
hetero sage (+devices)      AP 0.710  ROC-AUC 0.959  P@50 0.700  R@50 0.648
```

## Reading the result

On this split the heterogeneous model scores AP 0.710, about the same as homogeneous
GraphSAGE (0.715). That looks like the devices add nothing, and a single split would let you
conclude exactly that. Module 6 runs both models over five seeds: the heterogeneous model
averages 0.769 against 0.714, and holds up better when whole rings are held out. One split
is one sample of 54 test frauds; it can hide a real improvement as easily as invent one.

The exercise adds a twist: one hand-made device column lifts the gradient-boosted baseline to
0.754 on this split. When you know a pattern, encode it; use the GNN to find what you did not
think of, and feed it your best hand-made features as inputs.

### Mini-batches on heterogeneous graphs

Everything from module 4 carries over. `NeighborLoader` accepts a `HeteroData` object,
`input_nodes=("account", train_mask)` for the seeds, and either one fan-out list for all
relations or a dictionary keyed by edge type, so you can sample many payments but only a few
device logins. Each batch is a `HeteroData` subgraph, and the seed accounts come first in
`batch["account"]`, with `batch["account"].batch_size` telling you how many.

### Design choices that matter in heterogeneous graphs

1. **What is a node and what is an attribute?** Country could be a node type (accounts
   linked through a shared country) or a column. Make something a node when sharing it is
   rare and meaningful (a device, a card, a delivery address), and a column when it is common
   (a country shared by thousands carries no ring signal).
2. **Hub nodes.** A public Wi-Fi IP used by 10,000 accounts links them all and drowns the
   signal. Cap degrees, drop or down-weight such hubs, or sample neighbours per relation
   (`NeighborLoader` accepts a dictionary of fan-outs per edge type).
3. **Relation-specific layers.** `to_hetero` gives each relation its own weights but the same
   layer type. Use `HeteroConv` when relations behave very differently, and consider
   attention-based models (HGT, `HGTConv`) for many relation types.
4. **Leakage through new node types.** A node type such as "investigation case" whose edges
   are created *because* accounts were flagged would leak labels into the structure. Only add
   relations that exist before the label is known.

### Key takeaways

- `HeteroData` keeps typed nodes and (source, relation, target) edge types;
  `ToUndirected` adds reverse relations so messages flow both ways.
- `to_hetero` turns a homogeneous model with lazy `(-1, -1)` inputs into one with weights per
  relation; `HeteroConv` gives per-relation control.
- Shared devices are a strong ring signal; whether a GNN or a hand-made feature captures it
  better is an empirical question that needs more than one split.
