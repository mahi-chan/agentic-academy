---
title: "Hand-made graph features and an honest baseline"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Compute structural, money-flow and neighbourhood features for every node with NetworkX and pandas"
  - "Choose metrics that fit a rare positive class: average precision and precision at an investigation budget"
  - "Train a gradient-boosted baseline and measure how much the graph features add"
resources:
  - title: "NetworkX algorithms reference"
    url: "https://networkx.org/documentation/stable/tutorial.html"
    type: documentation
    source: "NetworkX"
    note: "PageRank, clustering, triangles and core numbers are all one function call each."
  - title: "CS224W lecture 2 slides: traditional methods for ML on graphs"
    url: "https://snap.stanford.edu/class/cs224w-2021/"
    type: course
    source: "Stanford CS224W"
    note: "The course page links the slides on node-level features such as centrality, clustering and graphlets."
videos:
  - youtubeId: "kxzSFocwMT0"
    title: "Web search 3: introduction to PageRank"
    channel: "Victor Lavrenko"
    note: "A clear lecture on the random-surfer idea behind the pagerank feature."
exercises:
  - title: "Which features does the model lean on?"
    prompt: |
      Fit the columns-plus-graph model with fit_and_score and run scikit-learn's
      permutation_importance on the validation accounts, scoring with average precision.
      Print the six most important features. Use the validation set, not the test set: you
      are still making modelling decisions.
    hint: "fit_and_score returns (scores, model). permutation_importance(model, X_val, y_val, scoring='average_precision', n_repeats=5, random_state=0)."
    solution: |
      ```python title="ex_importance.py"
      import pandas as pd
      from sklearn.inspection import permutation_importance

      from baseline import fit_and_score
      from features import graph_features, tabular_features
      from graph import build_graph, load, node_split

      accounts, payments, _ = load()
      G = build_graph(accounts, payments)
      y = accounts["is_fraud"].to_numpy()
      split = node_split(accounts)
      X = pd.concat([tabular_features(accounts),
                     graph_features(G, accounts, payments).reset_index(drop=True)], axis=1)
      _, model = fit_and_score(X, y, split)
      val = split["val"]
      imp = permutation_importance(model, X.iloc[val], y[val], scoring="average_precision",
                                   n_repeats=5, random_state=0)
      print(pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False).head(6).round(3))
      ```

      ```text title="output"
      repeat_pairs       0.119
      nbr_log_age        0.105
      log_age            0.075
      sent_mean          0.063
      night_share        0.055
      nbr_night_share    0.041
      dtype: float64
      ```

      Repeated pairs and the neighbours' average age lead. The neighbourhood average barely
      moved in the medians, yet the model leans on it heavily: trees combine it with other
      columns in ways a median cannot show. Permutation importance on correlated features
      splits credit between them, so read it as a rough ranking, not a precise share.
quiz:
  - question: "Only 6.7% of accounts are fraud. Why does the course report average precision (AP) rather than accuracy?"
    options:
      - "A model that calls every account normal is 93% accurate and useless; AP measures how well the frauds are ranked at the top"
      - "Accuracy cannot be computed for graph models"
      - "AP is always higher than accuracy"
    answer: 0
    explanation: "With rare positives, accuracy rewards doing nothing. AP summarises precision across all thresholds for the positive class, and a random model scores about the base rate (0.067 here). ROC-AUC is reported too, but it looks flattering on imbalanced data because it counts the huge number of easy negatives."
  - question: "What does P@50 = 0.64 mean for the investigators?"
    options:
      - "If they review the 50 test accounts with the highest scores, 32 of them are fraud"
      - "64% of all fraud accounts are found"
      - "The model is 64% accurate on 50 accounts chosen at random"
    answer: 0
    explanation: "Precision at a budget answers the operational question: how much of the team's limited review time lands on real fraud. Recall at the same budget (R@50) says what share of the test fraud they would catch."
  - question: "The features nbr_log_age and nbr_night_share average the neighbours' own columns. Why are they a preview of graph neural networks?"
    options:
      - "A GNN layer does the same thing, aggregate neighbour features, but learns how to transform and combine them for the task"
      - "They use the labels of the neighbours"
      - "They are computed with a neural network"
    answer: 0
    explanation: "Averaging a neighbour feature is one fixed step of message passing. A GNN learns the transformation before and after aggregation, stacks several hops, and is trained end to end, instead of you guessing which averages matter."
---

Before any neural network, build the baseline a careful data scientist would build: turn the
graph into columns and use a strong tabular model. This baseline is not a straw man. On many
real fraud and risk problems, hand-made graph features plus gradient boosting are what ship.
A GNN has to beat it to earn its place.

## Three families of graph features

**Structural features** describe a node's position in the graph, ignoring what the nodes are:

- **Degree**: how many distinct counterparts; **weighted degree**: how many payments.
- **PageRank**: importance from being linked to by important nodes. It picks out hubs.
- **Clustering coefficient** and **triangle count**: how many of a node's neighbours are
  linked to each other. Tight groups form triangles.
- **Core number**: the largest k such that the node survives in the k-core, the subgraph
  where every node has at least k neighbours. Dense groups sit in high cores.
- **Average neighbour degree**: whether a node hangs around hubs or around quiet accounts.

**Money-flow features** come back to the raw payments, because the graph view has thrown
away amounts and directions: the mean and largest payment sent, the mean received, and the
number of counterparts paid more than once (rings repeat transfers).

**Neighbourhood aggregates** average the neighbours' own columns: the mean log-age and night
share of the people an account deals with. Keep an eye on this family. It is exactly one hop
of message passing, written by hand.

### Why these features should catch rings

Think about what a ring member's neighbourhood looks like compared with an ordinary customer's.
The customer pays a handful of popular accounts in their own community, once or twice each.
The ring member does the same as camouflage, *and* pays seven to eleven ring-mates two or three
times each in loops, *and* pays one or two cash-out accounts larger sums. So the ring member
has a few more counterparts (degree), noticeably more repeated pairs (repeat_pairs), larger
mean payments (sent_mean, got_mean), and neighbours who are, on average, a little younger and
more active at night (because 30% of them are ring-mates). No one column is decisive, but a
tree model can combine "many repeated pairs, with larger amounts, among younger neighbours"
into a strong rule. Writing down this kind of story before you compute features is a good
habit: it tells you which features to build and which results would surprise you.

## metrics.py: score like an investigator

Fraud is rare, so accuracy is meaningless: calling everyone normal is 93% accurate. RingWatch
uses ranking metrics for the positive class, plus the question the investigation team
actually asks: *if we review the top 50 accounts, how many are fraud?*

```python title="metrics.py"
"""Scores for a fraud model: ranking quality and what an investigator team would find."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

BUDGET = 50   # accounts the investigators can review from the test set


def score(y_true, y_score, budget=BUDGET):
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    top = np.argsort(-y_score)[:budget]
    hits = y_true[top].sum()
    return {
        "AP": average_precision_score(y_true, y_score),
        "ROC-AUC": roc_auc_score(y_true, y_score),
        f"P@{budget}": hits / budget,
        f"R@{budget}": hits / y_true.sum(),
    }


def show(name, s):
    print(f"{name:<28}" + "  ".join(f"{k} {v:.3f}" for k, v in s.items()))
```

- **AP (average precision)**: the area under the precision-recall curve. A random ranking
  scores the base rate, about 0.067. This is the headline metric for the whole course.
- **ROC-AUC**: the chance a random fraud account outranks a random normal one. Useful, but
  it looks good on imbalanced data because there are so many easy negatives.
- **P@50 and R@50**: precision and recall among the 50 highest-scored test accounts. The test
  set holds 54 fraud accounts, so a perfect model would have P@50 = 1.0 and R@50 = 0.93.

## features.py

```python title="features.py"
"""Hand-made features for every account: its own columns plus what the graph says about it."""
import networkx as nx
import numpy as np
import pandas as pd

from graph import FEATURES


def tabular_features(accounts):
    X = accounts[FEATURES].copy()
    X["log_age"] = np.log1p(X.pop("age_days"))
    X = pd.get_dummies(X, columns=["country"], dtype=float)
    return X


def graph_features(G, accounts, payments):
    """Structure, money flow and neighbourhood summaries, one row per account."""
    nodes = accounts["account_id"].to_numpy()
    f = pd.DataFrame(index=nodes)
    f["degree"] = pd.Series(dict(G.degree()))
    f["n_payments"] = pd.Series(dict(G.degree(weight="n_payments")))
    f["pagerank"] = pd.Series(nx.pagerank(G, weight="n_payments"))
    f["clustering"] = pd.Series(nx.clustering(G))
    f["triangles"] = pd.Series(nx.triangles(G))
    f["core_number"] = pd.Series(nx.core_number(G))
    f["avg_neighbor_degree"] = pd.Series(nx.average_neighbor_degree(G))
    # Money flow from the raw payments: rings move larger sums and repeat them.
    sent = payments.groupby("src")["amount"]
    got = payments.groupby("dst")["amount"]
    f["sent_mean"] = sent.mean()
    f["sent_max"] = sent.max()
    f["got_mean"] = got.mean()
    f["repeat_pairs"] = pd.Series({n: sum(d["n_payments"] > 1 for _, _, d in G.edges(n, data=True))
                                   for n in nodes})
    # Neighbourhood summaries: the average of the neighbours' own columns.
    age = np.log1p(accounts.set_index("account_id")["age_days"])
    night = accounts.set_index("account_id")["night_share"]
    f["nbr_log_age"] = pd.Series({n: age[list(G[n])].mean() for n in nodes})
    f["nbr_night_share"] = pd.Series({n: night[list(G[n])].mean() for n in nodes})
    return f.fillna(0.0)


if __name__ == "__main__":
    from graph import build_graph, load
    accounts, payments, _ = load()
    G = build_graph(accounts, payments)
    f = graph_features(G, accounts, payments)
    print(f.groupby(accounts["is_fraud"].to_numpy()).median().T.round(3))
```

```bash title="terminal"
python features.py
```

```text title="output"
                           0        1
degree                14.000   18.000
n_payments            15.000   22.000
pagerank               0.000    0.000
clustering             0.124    0.110
triangles             11.000   18.000
core_number           10.000   10.000
avg_neighbor_degree   23.714   22.864
sent_mean             49.345   60.055
sent_max             135.290  176.820
got_mean              46.938   61.505
repeat_pairs           1.000    2.000
nbr_log_age            6.412    6.277
nbr_night_share        0.205    0.219
```

The medians tell a clear story about money (fraud accounts send and receive roughly twice as
much per payment, and repeat more pairs) and a muddier one about structure. Fraud accounts
have a few more counterparts and triangles; clustering is slightly lower; the neighbourhood
averages barely move. Medians hide interactions, though, and that is what a tree model is
for.

## baseline.py

`fit_and_score` is reused by every non-neural model in the course. It trains a
`HistGradientBoostingClassifier` on the training accounts, with `class_weight="balanced"` so
the rare class is not ignored, and scores the test accounts.

```python title="baseline.py"
"""Baselines: a gradient-boosted model on account columns, then with graph features added."""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from features import graph_features, tabular_features
from graph import build_graph, load, node_split
from metrics import score, show


def fit_and_score(X, y, split, seed=0):
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                           class_weight="balanced", random_state=seed)
    model.fit(X.iloc[split["train"]], y[split["train"]])
    return score(y[split["test"]], model.predict_proba(X.iloc[split["test"]])[:, 1]), model


def main():
    accounts, payments, _ = load()
    G = build_graph(accounts, payments)
    y = accounts["is_fraud"].to_numpy()
    split = node_split(accounts)
    tab = tabular_features(accounts)
    gra = graph_features(G, accounts, payments)
    both = pd.concat([tab, gra.reset_index(drop=True)], axis=1)
    print(f"test accounts {len(split['test'])}, fraud among them {y[split['test']].sum()}")
    for name, X in [("account columns", tab), ("graph features", gra.reset_index(drop=True)),
                    ("columns + graph", both)]:
        s, _ = fit_and_score(X, y, split)
        show(name, s)


if __name__ == "__main__":
    main()
```

```bash title="terminal"
python baseline.py
```

```text title="output"
test accounts 801, fraud among them 54
account columns             AP 0.149  ROC-AUC 0.727  P@50 0.180  R@50 0.167
graph features              AP 0.487  ROC-AUC 0.892  P@50 0.500  R@50 0.463
columns + graph             AP 0.630  ROC-AUC 0.919  P@50 0.640  R@50 0.593
```

## What the numbers say

- **Account columns alone** reach AP 0.149, a little better than random (0.067). The
  generator made them weak on purpose, as fraudsters do in real life: each account looks
  roughly normal.
- **Graph features alone** jump to AP 0.487. The relationships carry most of the signal.
- **Both together** reach AP 0.630, and 32 of the top 50 accounts are fraud. This is the bar.

### Computing features at scale

NetworkX is pure Python and comfortable up to a few hundred thousand edges; `features.py`
takes about two seconds here. Triangle counts and PageRank on a graph with a billion edges need
other tools: igraph or graph-tool on one machine, cuGraph on a GPU (NetworkX 3.x can dispatch
some algorithms to it through its backend system), or Spark and GraphFrames on a cluster. The
features themselves stay the same, which is one reason hand-made graph features remain popular
in production: they fit the batch pipelines that tabular models already use.

### Pitfalls that make baselines lie

1. **Features computed with labels.** A feature like "share of neighbours known to be fraud"
   is powerful, and dangerous: computed with *all* labels it leaks the test answers into
   training. Module 6 measures how much that inflates the score.
2. **Features computed on the future.** Here all payments are used for every account,
   which is fine for a snapshot study. In production, features must be computed only from
   data available at scoring time, or the model learns from payments that had not happened
   yet.
3. **One split, one number.** AP on 54 test frauds moves by several points between random
   splits. Treat 0.63 as "around 0.6"; module 6 runs five seeds and reports the spread.
4. **Tuning on the test set.** Choose features and settings on the validation accounts, as
   in the exercise, and look at the test set once.

### Key takeaways

- Structural, money-flow and neighbourhood features turn the graph into columns that any
  tabular model can use.
- For rare positives, report AP and precision at the review budget, never accuracy.
- Hand-made graph features lift AP from 0.149 to 0.630 here. That is the baseline every
  later model in the course must beat.
