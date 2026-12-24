---
title: "Link prediction with negative sampling and honest edge splits"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Frame link prediction as scoring node pairs, with an encoder for nodes and a decoder for pairs"
  - "Split edges with RandomLinkSplit so supervision edges are never also message-passing edges, and train with fresh negative samples"
  - "Measure the leak that comes from letting the encoder see test links, and compare with classic heuristics"
resources:
  - title: "Introduction by Example"
    url: "https://pytorch-geometric.readthedocs.io/en/latest/get_started/introduction.html"
    type: documentation
    source: "PyTorch Geometric"
    note: "Transforms such as RandomLinkSplit are applied to Data objects in the same way."
  - title: "Inductive Representation Learning on Large Graphs (GraphSAGE)"
    url: "https://arxiv.org/abs/1706.02216"
    type: paper
    source: "Hamilton, Ying and Leskovec, 2017"
    note: "The encoder used here; the paper also trains unsupervised embeddings with a link-style loss."
videos:
  - youtubeId: "m1G7oS9hmwE"
    title: "Pytorch Geometric tutorial: Edge analysis"
    channel: "Antonio Longa"
    note: "Link prediction with an encoder, a decoder and negative sampling in PyG."
exercises:
  - title: "How good are the classic heuristics?"
    prompt: |
      Score the honest test pairs with four NetworkX heuristics, computed on the train and
      validation links only (test_d.edge_index): Jaccard coefficient, Adamic-Adar, resource
      allocation and preferential attachment. Print the AP of each. Which family wins, and what
      does that say about how links form in RingWatch?
    hint: "Each NetworkX function takes (G, pairs) and yields (u, v, score) triples."
    solution: |
      ```python title="ex_heuristics.py"
      import networkx as nx
      from sklearn.metrics import average_precision_score

      from links import split_links
      from pyg_data import load_data

      data = load_data()
      _, _, test_d = split_links(data)
      G = nx.Graph()
      G.add_nodes_from(range(test_d.num_nodes))
      G.add_edges_from(test_d.edge_index.t().tolist())     # train + val links only
      pairs = test_d.edge_label_index.t().tolist()
      y = test_d.edge_label.numpy()
      for name, fn in [("Jaccard", nx.jaccard_coefficient), ("Adamic-Adar", nx.adamic_adar_index),
                       ("resource allocation", nx.resource_allocation_index),
                       ("preferential attachment", nx.preferential_attachment)]:
          s = [p for _, _, p in fn(G, pairs)]
          print(f"{name:<24} AP {average_precision_score(y, s):.3f}")
      ```

      ```text title="output"
      Jaccard                  AP 0.808
      Adamic-Adar              AP 0.819
      resource allocation      AP 0.817
      preferential attachment  AP 0.667
      ```

      The three shared-neighbour scores land close together, around 0.81 to 0.82, and
      preferential attachment (degree times degree) is far behind. Links in RingWatch form
      inside communities and rings, so having friends in common predicts a link much better
      than both accounts being busy. Always run these heuristics: they cost nothing, and a GNN
      that cannot beat them is not worth deploying.
quiz:
  - question: "RandomLinkSplit returns val_d.edge_index and test_d.edge_index that are larger than train_d.edge_index. Why?"
    options:
      - "At validation time the encoder may also use the training links, and at test time the training and validation links, but never the links being scored"
      - "Validation and test data are given extra random edges"
      - "It is a bug in PyG"
    answer: 0
    explanation: "Each stage passes messages over everything known before it and scores held-out links it has not seen. The test links themselves are only in edge_label_index, never in edge_index."
  - question: "Why does the training loop call negative_sampling every epoch instead of fixing one set of negatives?"
    options:
      - "Fresh negatives show the model many different non-links, so it cannot memorise a fixed set of easy pairs"
      - "PyG deletes negatives after each epoch"
      - "It makes the positives change too"
    answer: 0
    explanation: "Almost every pair of accounts is a non-link, so there are far more negatives than any fixed sample covers. add_negative_train_samples=False tells RandomLinkSplit not to fix them, and the loop draws new ones each step."
  - question: "The leaky model, whose encoder sees the test links, scores AP 0.936 against 0.900 for the honest one. What exactly leaked?"
    options:
      - "Each test link was a message-passing edge, so the two accounts' embeddings were built partly from each other, which gives away that they are linked"
      - "The test labels were used as node features"
      - "The model was trained on the test set for more epochs"
    answer: 0
    explanation: "If u and v are linked in the graph the encoder uses, u's embedding includes v's features and vice versa, so their dot product is high. The model is partly reading the answer from the input. The same leak inflates Adamic-Adar, because the test link adds shared neighbours."
---

So far every model labelled nodes. **Link prediction** asks a different question: given two
nodes, is there (or will there be) an edge between them? It powers friend suggestions and
product recommendations, completes knowledge graphs, and in fraud work it finds hidden
connections: two accounts that do not pay each other on paper but behave as if they were
linked. It also has the most common, and most expensive, evaluation mistake in graph ML.

## Encoder and decoder

The standard recipe has two parts:

- An **encoder** turns every node into a vector `z`, here a two-layer GraphSAGE.
- A **decoder** scores a pair from the two vectors. The simplest is the dot product
  `score(u, v) = z_u · z_v`, read as a logit. Other choices are an MLP on `[z_u, z_v]` or
  on `z_u * z_v`.

Training is binary classification over pairs: real links (positives) should score high and
non-links (negatives) low.

### Negative sampling

There are about 8 million possible pairs of RingWatch accounts and only 32,257 links. You
cannot train on every non-link, so each step samples a fresh batch of random pairs that are
not links, as many as the positives. PyG's `negative_sampling(edge_index, num_nodes,
num_neg_samples)` does exactly this. It is the same trick skip-gram used in module 2.

## Splitting edges honestly

Here is the subtle part. For node classification you hide *labels*. For link prediction the
labels are the *edges themselves*, and edges are also the input the encoder uses. If a link
you score at test time is also an edge the encoder passes messages over, the model can read
the answer from its input.

`torch_geometric.transforms.RandomLinkSplit` handles this. It holds out 10% of links for
validation and 10% for test, and returns three `Data` objects:

| Object | `edge_index` (message passing) | `edge_label_index` (pairs to score) |
|---|---|---|
| `train_d` | train links | train links (negatives sampled in the loop) |
| `val_d` | train links | validation links + as many sampled non-links |
| `test_d` | train + validation links | test links + as many sampled non-links |

With `is_undirected=True` both directions of a link go to the same split, so the reverse edge
cannot leak.

A second, deeper version of the problem: within training, PyG's default uses the same
training links both to pass messages and as positives. Some setups go further and split the
training links into message-passing edges and supervision edges (`disjoint_train_ratio`), so
the model never scores a link it also used as input. It is worth trying when a model looks
too good during training.

## links.py

```python title="links.py"
"""Link prediction: which pairs of accounts will (or secretly do) pay each other?"""
import networkx as nx
import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric import seed_everything
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import negative_sampling

from pyg_data import load_data


def split_links(data, seed=0):
    seed_everything(seed)
    split = T.RandomLinkSplit(num_val=0.1, num_test=0.1, is_undirected=True,
                              add_negative_train_samples=False)   # we sample fresh ones each epoch
    return split(data)


class LinkModel(torch.nn.Module):
    """GraphSAGE encoder over the account columns plus a learned vector per account."""

    def __init__(self, in_dim, num_nodes, hidden=64, emb_dim=32):
        super().__init__()
        self.emb = torch.nn.Embedding(num_nodes, emb_dim)     # who-pays-whom is not in the columns
        self.conv1 = SAGEConv(in_dim + emb_dim, hidden)
        self.conv2 = SAGEConv(hidden, hidden)

    def encode(self, x, edge_index):
        h = torch.cat([x, self.emb.weight], dim=1)
        return self.conv2(F.relu(self.conv1(h, edge_index)), edge_index)

    def decode(self, z, pairs):
        return (z[pairs[0]] * z[pairs[1]]).sum(dim=-1)     # dot product = link score (logit)


def evaluate(model, d, message_edges):
    model.eval()
    with torch.no_grad():
        z = model.encode(d.x, message_edges)
        s = model.decode(z, d.edge_label_index).sigmoid()
    y = d.edge_label.numpy()
    return roc_auc_score(y, s), average_precision_score(y, s)


def train_links(train_d, val_d, epochs=200, seed=0, message_edges=None):
    """message_edges: the edges the encoder may pass messages over (train edges by default)."""
    seed_everything(seed)
    model = LinkModel(train_d.num_features, train_d.num_nodes)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    mp = train_d.edge_index if message_edges is None else message_edges
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        z = model.encode(train_d.x, mp)
        pos = train_d.edge_label_index
        neg = negative_sampling(train_d.edge_index, num_nodes=train_d.num_nodes,
                                num_neg_samples=pos.size(1))
        logits = torch.cat([model.decode(z, pos), model.decode(z, neg)])
        labels = torch.cat([torch.ones(pos.size(1)), torch.zeros(neg.size(1))])
        F.binary_cross_entropy_with_logits(logits, labels).backward()
        opt.step()
    return model


def adamic_adar_scores(d, message_edges):
    """A classic heuristic: shared neighbours, each weighted by 1 / log(its degree)."""
    G = nx.Graph()
    G.add_nodes_from(range(d.num_nodes))
    G.add_edges_from(message_edges.t().tolist())
    pairs = d.edge_label_index.t().tolist()
    s = [p for _, _, p in nx.adamic_adar_index(G, pairs)]
    y = d.edge_label.numpy()
    return roc_auc_score(y, s), average_precision_score(y, s)


def main():
    data = load_data()
    train_d, val_d, test_d = split_links(data)
    print(f"message-passing edges: train {train_d.edge_index.size(1)}, "
          f"val {val_d.edge_index.size(1)}, test {test_d.edge_index.size(1)}")
    print(f"test pairs to score: {test_d.edge_label_index.size(1)} "
          f"({int(test_d.edge_label.sum())} real links, the rest sampled non-links)")
    auc, ap = adamic_adar_scores(test_d, test_d.edge_index)
    print(f"{'Adamic-Adar heuristic':<36}AUC {auc:.3f}  AP {ap:.3f}")
    model = train_links(train_d, val_d)
    auc, ap = evaluate(model, val_d, val_d.edge_index)
    print(f"{'GraphSAGE, validation':<36}AUC {auc:.3f}  AP {ap:.3f}")
    auc, ap = evaluate(model, test_d, test_d.edge_index)
    print(f"{'GraphSAGE, honest test':<36}AUC {auc:.3f}  AP {ap:.3f}")
    # The classic mistake: let the encoder see every edge, including the ones it is tested on.
    leaky = train_links(train_d, val_d, message_edges=data.edge_index)
    auc, ap = evaluate(leaky, test_d, data.edge_index)
    print(f"{'GraphSAGE, leaky (sees test links)':<36}AUC {auc:.3f}  AP {ap:.3f}")
    auc, ap = adamic_adar_scores(test_d, data.edge_index)
    print(f"{'Adamic-Adar, leaky':<36}AUC {auc:.3f}  AP {ap:.3f}")


if __name__ == "__main__":
    main()
```

Three choices to notice:

- The encoder input is the account columns **plus a learned vector per account**
  (`torch.nn.Embedding`). Who pays whom is mostly about hidden communities, which the
  columns do not describe. An earlier version without the embedding (trained for 100 epochs) reached only about 0.66
  test AUC, below the heuristic. Learned node vectors make the model transductive, like
  node2vec: fine here, wrong for brand-new accounts.
- `seed_everything` fixes Python's, NumPy's and PyTorch's random generators together.
  `RandomLinkSplit` and `negative_sampling` draw from them, and without it the split changes
  on every run.
- The leaky model is trained and evaluated with `data.edge_index`, the full graph,
  including validation and test links, as its message-passing edges.

```bash title="terminal"
python links.py
```

```text title="output"
message-passing edges: train 51614, val 51614, test 58064
test pairs to score: 6450 (3225 real links, the rest sampled non-links)
Adamic-Adar heuristic               AUC 0.819  AP 0.819
GraphSAGE, validation               AUC 0.868  AP 0.898
GraphSAGE, honest test              AUC 0.872  AP 0.900
GraphSAGE, leaky (sees test links)  AUC 0.928  AP 0.936
Adamic-Adar, leaky                  AUC 0.842  AP 0.842
```

## What the numbers say

- **Adamic-Adar**, a one-line heuristic, scores AP 0.819. It counts shared neighbours,
  weighting rare (low-degree) ones more.
- **The honest GraphSAGE** scores AP 0.900 on validation and test alike: it beats the
  heuristic by learning from features, embeddings and two hops of structure.
- **The leaky GraphSAGE** jumps to 0.936, and the leaky heuristic also rises (0.842).
  Nothing about the models changed; only the evaluation became dishonest. On real data the
  gap is often far larger, because test links that form triangles become trivially easy.

### Other decoders and losses

The dot product assumes that linked accounts have similar vectors. That fits payments inside
a community, but not every relation is symmetric or similarity-based: a customer pays a shop,
and two customers who both pay the same shop need not pay each other. An MLP decoder on
`[z_u, z_v, z_u * z_v]` can learn asymmetric and non-similarity patterns, at the cost of
scoring pairs more slowly (a dot product lets you search all pairs with fast nearest-neighbour
indexes). Binary cross-entropy treats each pair alone; ranking losses such as BPR, met in
recommender systems, compare one real link with one sampled negative and fit questions of the
form "which counterpart is most likely?". Whatever you choose, keep the evaluation the same so
the comparison is fair.

### More link-prediction pitfalls

1. **Easy negatives.** Random pairs are usually far apart and easy to reject. Real
   questions ("which of this account's two-hop neighbours will it pay?") are harder. Report
   ranking metrics such as Hits@K or MRR against hard negatives drawn near the source node.
2. **Time.** If links have timestamps, split by time: train on payments before a date and
   predict the ones after it. Random edge splits let the model learn from the future.
3. **Degree bias.** Hubs appear in many positives, so a model can do well just by scoring
   busy accounts high. Preferential attachment, in the exercise, shows how far that gets.
4. **Features that contain the link.** A node feature such as "number of payments to account
   v" makes the task trivial. Build features only from message-passing edges.

### Key takeaways

- Link prediction = encoder (node vectors) + decoder (pair score), trained on positives and
  freshly sampled negatives.
- `RandomLinkSplit` keeps the links you score out of the graph the encoder sees; breaking
  that rule inflated AP from 0.900 to 0.936 here.
- Always compare with shared-neighbour heuristics like Adamic-Adar, and prefer time-based
  splits and hard negatives when the question allows.
