---
title: "Evaluation pitfalls and an honest scorecard"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Report graph-model results as a mean and spread over several seeds instead of one split"
  - "Build a ring-aware split that holds out whole rings, and explain what a random node split overstates"
  - "Detect label leakage through neighbour features and choose thresholds from scores that are not calibrated"
resources:
  - title: "Inductive Representation Learning on Large Graphs (GraphSAGE)"
    url: "https://arxiv.org/abs/1706.02216"
    type: paper
    source: "Hamilton, Ying and Leskovec, 2017"
    note: "Its inductive evaluation, on nodes and graphs unseen in training, is the model for the ring-aware split."
  - title: "CS224W: Machine Learning with Graphs"
    url: "https://web.stanford.edu/class/cs224w/"
    type: course
    source: "Stanford University"
    note: "The course's slides on GNN training and evaluation cover transductive and inductive splits for every task level."
exercises:
  - title: "What does a score of 0.5 mean?"
    prompt: |
      Load data/scores.csv (written by hetero.py) and the true labels. For the test accounts,
      print how many there are, how many are fraud and the mean predicted probability. Then
      count how many accounts each of the thresholds 0.5, 0.9 and 0.99 would flag, and how many
      of those are fraud. Is the model's probability a probability?
    hint: "Merge scores with accounts on account_id and filter split == 'test'."
    solution: |
      ```python title="ex_thresholds.py"
      import pandas as pd

      accounts = pd.read_csv("data/accounts.csv")
      scores = pd.read_csv("data/scores.csv").merge(accounts[["account_id", "is_fraud"]])
      test = scores[scores["split"] == "test"]
      print(f"test accounts {len(test)}, real fraud {test['is_fraud'].sum()}, "
            f"mean predicted probability {test['fraud_score'].mean():.3f}")
      for t in [0.5, 0.9, 0.99]:
          flagged = test[test["fraud_score"] >= t]
          print(f"threshold {t:<4}: flags {len(flagged):>3}, of which fraud {flagged['is_fraud'].sum():>2}")
      ```

      ```text title="output"
      test accounts 801, real fraud 54, mean predicted probability 0.128
      threshold 0.5 : flags  91, of which fraud 44
      threshold 0.9 : flags  37, of which fraud 28
      threshold 0.99: flags  11, of which fraud 10
      ```

      The mean predicted probability is 0.128, nearly twice the real fraud rate of 0.067, and
      only about half of the accounts above 0.5 are fraud. Class weights trade calibration for
      ranking: the model ranks well but its outputs are not probabilities. Choose thresholds
      from the review budget (the top 50) or from precision measured on validation, and if
      you need real probabilities, calibrate on the validation set, for example with
      isotonic regression.
quiz:
  - question: "SAGE scores 0.714 ± 0.016 with a random node split but 0.628 ± 0.063 when whole rings are held out. Which number should you report to the fraud team?"
    options:
      - "The ring-aware one: new rings appear all the time, and the model must catch rings it has never seen"
      - "The random-split one, because it is higher"
      - "Neither, because the standard deviations overlap"
    answer: 0
    explanation: "With a random split, most test fraud accounts have ring-mates in training, so the model is partly recognising known rings. The ring-aware split asks the production question. Report both if you like, but plan with the harder one."
  - question: "A feature 'share of neighbours known to be fraud' raises AP to 0.962 when computed from all labels, and to 0.787 from training labels only. What is going on?"
    options:
      - "The all-labels version reads the test answers through the neighbours; the train-labels version is a legitimate, strong feature"
      - "Both versions leak equally"
      - "Neither version is useful"
    answer: 0
    explanation: "Neighbour labels are powerful when they come only from accounts whose labels you would really know at scoring time. Built from every label, the feature tells the model which test accounts sit among other fraud accounts, including test fraud accounts."
  - question: "Why does the scorecard rerun every model over five seeds?"
    options:
      - "With 54 test frauds, one split's AP can move by several points; the mean and standard deviation show which differences are real"
      - "Each seed trains on more data"
      - "PyG requires five seeds"
    answer: 0
    explanation: "Seed 0 alone made heterogeneous SAGE look no better than SAGE (0.710 against 0.715). Over five seeds it is ahead by 0.055 on random splits and 0.076 on ring-aware ones, with spreads of 0.02 to 0.07."
---

You now have half a dozen models and a table of single-split numbers. Before anyone acts on
them, check whether they hold up. Graph data breaks the assumption behind most evaluation
habits, that rows are independent, and the result is scores that are too good. This lesson
builds RingWatch's honest scorecard and shows three pitfalls with real numbers.

## Pitfall 1: one split is one sample

The test set has 801 accounts and 54 frauds. Move a handful of frauds in or out and AP moves
by several points. In module 2 the gradient-boosted baseline scored 0.630 on seed 0; over
five seeds it averages 0.548. The fix is cheap: rerun with several split seeds (and model
seeds) and report the mean and standard deviation. Differences smaller than the spread are
not differences.

## Pitfall 2: the test set knows the training set

Graph nodes are not independent. A random node split puts most of each ring's members in
training and a couple in test. The model can learn "accounts that look like ring 7's
members, linked to ring 7's members" and score ring 7's test accounts well. That is real
learning, but it answers the question *can you find the rest of a ring you already know
about?* The fraud team's question is *can you find a ring nobody has found yet?*

A **ring-aware split** answers that by sending each ring whole to train, validation or test.
Normal accounts are still split at random. Add `ring_split` to `graph.py`:

```python title="graph.py"
def ring_split(accounts, seed=0, frac=(0.6, 0.2)):
    """Like node_split, but every ring goes whole into train, validation or test."""
    rng = np.random.default_rng(seed)
    rings = rng.permutation(accounts.loc[accounts["ring_id"] >= 0, "ring_id"].unique())
    a, b = int(frac[0] * len(rings)), int((frac[0] + frac[1]) * len(rings))
    part = {r: "train" for r in rings[:a]} | {r: "val" for r in rings[a:b]} | {r: "test" for r in rings[b:]}
    normal = node_split(accounts[accounts["is_fraud"] == 0], seed=seed, frac=frac)
    idx = {}
    for name in ["train", "val", "test"]:
        fraud_ids = accounts.loc[accounts["ring_id"].map(part) == name, "account_id"].to_numpy()
        idx[name] = np.sort(np.concatenate([normal[name], fraud_ids]))
    return idx
```

`pyg_data.load_data` already takes `split_fn`, so every model can be trained on either split.
The same idea goes by other names elsewhere: a **group split** (patients, users), a
**scaffold split** (molecules), a **time split** (anything that happens in order). In
production, a time split is often the most honest of all: train on rings found before a date
and test on rings found after it.

## Pitfall 3: labels that leak through the graph

The most powerful feature in fraud detection is often "how many of this account's neighbours
are known fraud". It is legitimate when it uses only labels you would really have at scoring
time. Computed from *all* labels, it tells the model which test accounts sit among test
frauds. The scorecard measures both versions.

## evaluate.py

```python title="evaluate.py"
"""An honest scorecard: several seeds, a ring-aware split, and a leakage check."""
import numpy as np
import pandas as pd
import torch

from baseline import fit_and_score
from features import graph_features, tabular_features
from graph import build_graph, load, node_split, ring_split
from hetero import hetero_probability, to_hetero_data, train_hetero
from metrics import score
from pyg_data import load_data
from train_nodes import fraud_probability, make_model, train

SEEDS = [0, 1, 2, 3, 4]


def neighbour_fraud_share(G, accounts, known):
    """Share of each account's neighbours whose label we know to be fraud."""
    fraud = set(accounts.loc[accounts["account_id"].isin(known) & (accounts["is_fraud"] == 1),
                             "account_id"])
    return pd.Series([np.mean([n in fraud for n in G[a]]) for a in accounts["account_id"]])


def run_all(split_fn, seed, accounts, payments, devices, hand):
    y = accounts["is_fraud"].to_numpy()
    split = split_fn(accounts, seed=seed)
    rows = {"GBM: columns + graph": fit_and_score(hand, y, split, seed)[0]["AP"]}
    data = load_data(seed=seed, split_fn=split_fn)
    for kind in ["mlp", "gcn", "sage"]:
        torch.manual_seed(seed)
        model, _, _ = train(make_model(kind, data.num_features), data)
        p = fraud_probability(model, data)
        rows[kind.upper()] = score(data.y[data.test_mask], p[data.test_mask])["AP"]
    h = to_hetero_data(data, devices)
    p = hetero_probability(train_hetero(h, seed=seed), h)
    rows["hetero SAGE (+devices)"] = score(data.y[data.test_mask], p[data.test_mask])["AP"]
    return rows


def main():
    accounts, payments, devices = load()
    G = build_graph(accounts, payments)
    hand = pd.concat([tabular_features(accounts),
                      graph_features(G, accounts, payments).reset_index(drop=True)], axis=1)
    table = {}
    for name, fn in [("random split", node_split), ("ring-aware split", ring_split)]:
        runs = pd.DataFrame([run_all(fn, s, accounts, payments, devices, hand) for s in SEEDS])
        table[name] = runs.mean().map("{:.3f}".format) + " ± " + runs.std().map("{:.3f}".format)
    print("test AP over 5 seeds (mean ± std)")
    print(pd.DataFrame(table).to_string())

    # Leakage check: a neighbour-label feature built from every label, or from train labels only.
    y = accounts["is_fraud"].to_numpy()
    split = node_split(accounts, seed=0)
    for name, known in [("all labels (leaky)", accounts["account_id"]),
                        ("train labels only", split["train"])]:
        X = hand.assign(nbr_fraud_share=neighbour_fraud_share(G, accounts, known))
        print(f"GBM + neighbour fraud share from {name:<20} AP "
              f"{fit_and_score(X, y, split)[0]['AP']:.3f}")


if __name__ == "__main__":
    main()
```

It trains five models on two splits over five seeds (50 runs), then runs the leakage check.
It takes a few minutes on a laptop CPU.

```bash title="terminal"
python evaluate.py
```

```text title="output"
test AP over 5 seeds (mean ± std)
                         random split ring-aware split
GBM: columns + graph    0.548 ± 0.059    0.459 ± 0.067
MLP                     0.440 ± 0.057    0.411 ± 0.069
GCN                     0.596 ± 0.062    0.455 ± 0.074
SAGE                    0.714 ± 0.016    0.628 ± 0.063
hetero SAGE (+devices)  0.769 ± 0.042    0.704 ± 0.045
GBM + neighbour fraud share from all labels (leaky)   AP 0.962
GBM + neighbour fraud share from train labels only    AP 0.787
```

## Reading the scorecard

- **The ranking is stable**: heterogeneous SAGE > SAGE > GCN and GBM > MLP on both splits.
  Message passing beats both the no-graph control and the hand-made features.
- **The single-split surprises fade**: seed 0 made heterogeneous SAGE look no better than
  SAGE; over five seeds it is ahead by 0.055 on random splits and 0.076 on ring-aware ones.
- **Ring-aware scores are lower for every model**, by 0.03 to 0.14 AP. GCN drops most
  (0.141). The MLP drops least (0.029) only because it never used the graph to begin with.
  Among the graph models, heterogeneous SAGE degrades least (0.065): shared devices are a
  pattern that transfers to rings the model has never seen.
- **The leak is enormous**: neighbour fraud share from all labels gives AP 0.962, a model that
  would collapse in production. The same feature from training labels only gives 0.787, a
  genuinely strong and legitimate result. That is label propagation in one column, and a
  reminder that a simple, honest feature can rival a GNN.

## More pitfalls to check on any graph project

1. **Features computed on the whole graph.** PageRank, embeddings and neighbour averages
   computed on a graph that includes future edges, or test links, carry information from the
   test period. Compute them from what is known at scoring time.
2. **Uncalibrated scores.** Class weights and focal losses rank well but inflate
   probabilities, as the exercise shows. Choose thresholds from the review budget or from
   validation precision, or calibrate on validation.
3. **Tuning on test.** Every choice in this course (depth, fan-out, features) was meant for
   validation. If you tuned on the test numbers in the exercises, your test score is now
   optimistic too. Keep a final holdout you look at once.
4. **Selective labels.** In real fraud data, only investigated accounts have labels, and
   investigations follow the old model's alerts. New models then look worse on fraud the old
   model missed simply because nobody labelled it. Synthetic data with known labels, like
   RingWatch, is one way to study this; random audits are the production fix.

### A checklist before you report a graph model

- Which unit does the model need to generalise to (accounts, rings, time periods, new
  graphs), and does the split hold that unit out?
- Was every feature, embedding and message-passing edge available at prediction time, without
  test labels and without test links?
- Were choices made on validation, with the test set used once?
- Are results reported over several seeds, with the spread, against a non-graph control and a
  strong hand-made baseline?
- Do the metrics match the decision (AP and precision at the review budget here), and are
  thresholds set from validation rather than from a raw 0.5?

### Key takeaways

- Report mean and spread over several seeds; a difference smaller than the spread is noise.
- Split by the unit you need to generalise to (whole rings, users, molecules, time); random
  node splits overstate performance on new rings for every model.
- Neighbour-label features are strong and legitimate from training labels only, and badly
  leaky from all labels: 0.787 against 0.962 here.
