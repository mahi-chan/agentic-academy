---
title: "The RingWatch transaction graph in NetworkX"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Set up the RingWatch project and generate the seeded accounts, payments and devices"
  - "Build an undirected, weighted account graph from raw payments with NetworkX"
  - "Measure size, density, degree and clustering, and split accounts into train, validation and test sets"
resources:
  - title: "NetworkX reference: algorithms"
    url: "https://networkx.org/documentation/stable/tutorial.html"
    type: documentation
    source: "NetworkX"
    note: "Graph creation, attributes, degree and connected components, all used in graph.py."
videos:
  - youtubeId: "ZpbLPvH356E"
    title: "Graph Analysis with Networkx and Python - Creating and Inspecting Graphs"
    channel: "BugBytes"
    note: "Creating graphs, adding attributes and inspecting degree and neighbours in NetworkX."
exercises:
  - title: "Do fraud accounts know each other?"
    prompt: |
      Using build_graph, compute for every account the share of its neighbours that are fraud
      accounts. Print the average share for fraud accounts and for normal accounts. Then take
      the members of ring 0 and check how many links run inside the ring and whether the ring
      is connected on its own.
    hint: "G[n] gives the neighbours of n; G.subgraph(nodes) keeps only the links among nodes; nx.is_connected checks connectivity."
    solution: |
      ```python title="ex_neighbours.py"
      import networkx as nx
      import numpy as np
      from graph import build_graph, load

      accounts, payments, devices = load()
      G = build_graph(accounts, payments)
      fraud = {n for n, f in G.nodes(data="is_fraud") if f}
      share = {n: np.mean([m in fraud for m in G[n]]) for n in G}
      print(f"fraud neighbours of fraud accounts:  {np.mean([share[n] for n in fraud]):.3f}")
      print(f"fraud neighbours of normal accounts: {np.mean([share[n] for n in G if n not in fraud]):.3f}")
      ring = accounts.loc[accounts["ring_id"] == 0, "account_id"].tolist()
      sub = G.subgraph(ring)
      print(f"ring 0: {len(ring)} accounts, {sub.number_of_edges()} links inside, "
            f"connected: {nx.is_connected(sub)}")
      ```

      ```text title="output"
      fraud neighbours of fraud accounts:  0.306
      fraud neighbours of normal accounts: 0.066
      ring 0: 11 accounts, 26 links inside, connected: True
      ```

      About 31% of a fraud account's neighbours are fraud, against 7% for normal accounts
      (the base rate). This is **homophily**: linked nodes tend to share labels. It is the
      property every method in this course exploits, and it is why a GNN that mixes in
      neighbour information can beat a model that looks at accounts one at a time.
quiz:
  - question: "Why does graph.py turn the payments table into one undirected edge per pair of accounts?"
    options:
      - "Rings move money both ways around loops, so the question is who is linked, and the payment count and total become edge weights"
      - "NetworkX cannot store directed graphs"
      - "Undirected graphs always give better models"
    answer: 0
    explanation: "For finding rings, a link in either direction matters, and repeated payments are summarised as weights (n_payments, total). A directed multigraph keeps more detail; it is a modelling choice, not a library limit, since nx.DiGraph and nx.MultiDiGraph exist."
  - question: "The average clustering of fraud accounts (0.114) is lower than for all accounts (0.136). What does that tell you?"
    options:
      - "A single textbook graph statistic does not separate rings here, so you need several signals or a learned model"
      - "Fraud accounts are not connected to each other"
      - "The data generator has a bug"
    answer: 0
    explanation: "Normal customers pay inside tight communities, which creates many triangles. Ring members also have ordinary payments, which dilute their clustering. The rings are still dense among themselves (26 links inside ring 0), but one global number does not show it, which is why module 2 combines many features."
---

Time to meet the data. In this lesson you set up the project folder, generate the RingWatch
data with a seeded script, and turn six months of payments into a graph you can measure.
Every later module imports from the files you write here, so take the time to read them.

## Set up the project

Make one folder for the whole course and install the pinned libraries. Everything runs on a
laptop CPU; the slowest script in the course takes about a minute per model.

```text title="requirements.txt"
numpy==2.5.5
pandas==3.1.2
scipy==1.18.1
scikit-learn==1.10.0
networkx==3.7
gensim==4.4.0
torch==2.15.0
torch_geometric==2.8.1
```

```bash title="terminal"
mkdir ringwatch && cd ringwatch
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

These are the versions every output in this course was produced with, on Python 3.13. Since
PyG 2.3, `pip install torch_geometric` needs nothing but PyTorch. One script in module 4
(`minibatch.py`, which uses `NeighborLoader`) also needs a neighbour-sampling backend:
`pyg_lib` or `torch_sparse`. Install them with the wheel command on PyG's installation page
for your PyTorch and CUDA version. If no prebuilt wheel exists yet for your PyTorch version,
`pip install torch_sparse` builds it from source, which takes several minutes.

## Generate the data

Real fraud data is private and its labels are incomplete: nobody knows every ring. So
RingWatch generates its own, with the ground truth known exactly. Read the generator before
running it; knowing how the rings were planted helps you reason about what each model can
and cannot pick up.

```python title="make_data.py"
"""Generate the RingWatch data: accounts, devices and six months of payments.

Everything comes from one seeded random generator, so every run writes the same files
and the fraud labels are known exactly.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_ACCOUNTS = 4000
N_COMMUNITIES = 40          # normal customers pay mostly inside their own community
N_RINGS = 30                # fraud rings of 6 to 12 accounts
DAYS = 180
OUT = Path("data")


def make_accounts(rng):
    community = rng.integers(0, N_COMMUNITIES, N_ACCOUNTS)
    acc = pd.DataFrame({
        "account_id": np.arange(N_ACCOUNTS),
        "age_days": (rng.gamma(2.0, 400, N_ACCOUNTS) + 1).astype(int),
        "kyc_level": rng.choice([0, 1, 2], N_ACCOUNTS, p=[0.15, 0.45, 0.40]),
        "country": rng.choice(6, N_ACCOUNTS, p=[0.55, 0.15, 0.1, 0.1, 0.05, 0.05]),
        "n_cards": rng.poisson(1.2, N_ACCOUNTS) + 1,
        "night_share": rng.beta(2, 8, N_ACCOUNTS).round(3),
        "is_fraud": 0,
        "ring_id": -1,
    })
    # Pick ring members from accounts with no ring yet. Rings span communities, as real
    # rings recruit members wherever they can.
    free = rng.permutation(N_ACCOUNTS)
    start = 0
    for ring in range(N_RINGS):
        size = int(rng.integers(6, 13))
        members = free[start:start + size]
        start += size
        acc.loc[members, "ring_id"] = ring
        acc.loc[members, "is_fraud"] = 1
    fraud = acc["is_fraud"] == 1
    n = int(fraud.sum())
    # Fraud accounts are a little younger, verified less and active at night more. The
    # shift is deliberately small: on their own, these columns are a weak signal.
    acc.loc[fraud, "age_days"] = (rng.gamma(1.6, 330, n) + 1).astype(int)
    acc.loc[fraud, "kyc_level"] = rng.choice([0, 1, 2], n, p=[0.30, 0.45, 0.25])
    acc.loc[fraud, "night_share"] = rng.beta(2.6, 7, n).round(3)
    acc.loc[fraud, "n_cards"] = rng.poisson(1.6, n) + 1
    return acc, community


def make_payments(rng, acc, community):
    rows = []
    members_of = {c: np.flatnonzero(community == c) for c in range(N_COMMUNITIES)}
    # A few popular accounts (shops, landlords, family hubs) in each community get many payments.
    pull = rng.pareto(1.5, N_ACCOUNTS) + 1
    for a in range(N_ACCOUNTS):
        for _ in range(rng.poisson(9)):
            if rng.random() < 0.8:
                pool = members_of[community[a]]
            else:
                pool = np.arange(N_ACCOUNTS)
            p = pull[pool] / pull[pool].sum()
            b = int(rng.choice(pool, p=p))
            if b != a:
                rows.append((a, b, rng.lognormal(3.5, 1.0), int(rng.integers(0, DAYS))))
    # Rings move money in loops between members and out to one or two cash-out members.
    for ring, grp in acc[acc["ring_id"] >= 0].groupby("ring_id"):
        m = grp["account_id"].to_numpy()
        cash_out = rng.choice(m, size=min(2, len(m)), replace=False)
        for _ in range(int(rng.integers(2, 4))):          # a few rounds of circular transfers
            order = rng.permutation(m)
            day = int(rng.integers(0, DAYS - 10))
            for x, y in zip(order, np.roll(order, -1)):
                rows.append((int(x), int(y), rng.lognormal(4.2, 0.6), day + int(rng.integers(0, 3))))
        for x in m:                                       # pay a cash-out account
            y = int(rng.choice(cash_out))
            if y != x:
                rows.append((int(x), y, rng.lognormal(4.6, 0.6), int(rng.integers(0, DAYS))))
    pay = pd.DataFrame(rows, columns=["src", "dst", "amount", "day"])
    pay["amount"] = pay["amount"].round(2)
    return pay.sort_values(["day", "src"]).reset_index(drop=True)


def make_devices(rng, acc):
    rows = []
    first_device = {}
    next_dev = 0
    for a in acc["account_id"]:
        first_device[int(a)] = next_dev
        for _ in range(1 + (rng.random() < 0.3)):     # one or two own devices
            rows.append((int(a), next_dev))
            next_dev += 1
    # Families and flatmates share a device now and then.
    for _ in range(N_ACCOUNTS // 10):
        a, b = rng.choice(N_ACCOUNTS, 2, replace=False)
        rows.append((int(b), first_device[int(a)]))
    # Rings run their members from a handful of shared phones and laptops.
    for ring, grp in acc[acc["ring_id"] >= 0].groupby("ring_id"):
        shared = np.arange(next_dev, next_dev + int(rng.integers(2, 4)))
        next_dev += len(shared)
        for a in grp["account_id"]:
            if rng.random() < 0.8:
                rows.append((int(a), int(rng.choice(shared))))
    dev = pd.DataFrame(rows, columns=["account_id", "device_id"]).drop_duplicates()
    return dev.reset_index(drop=True)


def main():
    rng = np.random.default_rng(SEED)
    acc, community = make_accounts(rng)   # communities stay hidden, as in real data
    pay = make_payments(rng, acc, community)
    dev = make_devices(rng, acc)
    OUT.mkdir(exist_ok=True)
    acc.to_csv(OUT / "accounts.csv", index=False)
    pay.to_csv(OUT / "payments.csv", index=False)
    dev.to_csv(OUT / "devices.csv", index=False)
    print(f"accounts {len(acc):,}  payments {len(pay):,}  device links {len(dev):,}")
    print(f"fraud accounts {acc['is_fraud'].sum():,} ({acc['is_fraud'].mean():.1%}) in {N_RINGS} rings")
    print(f"devices {dev['device_id'].nunique():,}, shared by 2+ accounts: "
          f"{(dev.groupby('device_id').size() >= 2).sum():,}")


if __name__ == "__main__":
    main()
```

What the generator plants:

- **Normal customers** belong to one of 40 hidden communities and make about nine payments
  each, 80% inside their community, mostly to a few popular accounts (shops, landlords). The
  community labels are *not* saved: real data never comes with them.
- **Thirty fraud rings** of 6 to 12 accounts, drawn from across communities. Each ring runs
  two or three rounds of circular transfers (A pays B pays C ... pays A) and pays one or two
  cash-out members. Ring members also keep their ordinary payments, as camouflage.
- **Account columns** shift only slightly for fraud: a little younger, a little less
  verified, a little more night activity. On purpose, these columns alone are a weak signal.
- **Devices**: everyone has one or two; families share some; each ring works from two or
  three shared phones, which 80% of members use.

```bash title="terminal"
python make_data.py
```

```text title="output"
accounts 4,000  payments 36,456  device links 5,768
fraud accounts 269 (6.7%) in 30 rings
devices 5,228, shared by 2+ accounts: 434
```

## From payments to a graph

`graph.py` loads the three files and builds the account graph. Payments are collapsed to one
undirected edge per pair of accounts, with the number of payments and the total as edge
attributes, and the account columns and label as node attributes. It also holds the
train/validation/test split that every model uses.

```python title="graph.py"
"""Load the RingWatch files and turn payments into a NetworkX graph."""
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

DATA = Path("data")
FEATURES = ["age_days", "kyc_level", "country", "n_cards", "night_share"]


def load():
    accounts = pd.read_csv(DATA / "accounts.csv")
    payments = pd.read_csv(DATA / "payments.csv")
    devices = pd.read_csv(DATA / "devices.csv")
    return accounts, payments, devices


def pair_table(payments):
    """One row per unordered pair of accounts that paid each other, with counts and totals."""
    a = np.minimum(payments["src"], payments["dst"])
    b = np.maximum(payments["src"], payments["dst"])
    pairs = payments.assign(a=a, b=b).groupby(["a", "b"]).agg(
        n_payments=("amount", "size"), total=("amount", "sum")).reset_index()
    return pairs


def build_graph(accounts, payments):
    """Undirected account graph: an edge wherever two accounts paid each other at least once."""
    G = nx.Graph()
    G.add_nodes_from(accounts["account_id"])
    pairs = pair_table(payments)
    G.add_weighted_edges_from(pairs[["a", "b", "n_payments"]].itertuples(index=False), weight="n_payments")
    nx.set_edge_attributes(G, dict(zip(zip(pairs["a"], pairs["b"]), pairs["total"].round(2))), "total")
    for col in FEATURES + ["is_fraud"]:
        nx.set_node_attributes(G, dict(zip(accounts["account_id"], accounts[col])), col)
    return G


def node_split(accounts, seed=0, frac=(0.6, 0.2)):
    """Stratified random split of accounts into train, validation and test index arrays."""
    rng = np.random.default_rng(seed)
    idx = {"train": [], "val": [], "test": []}
    for _, grp in accounts.groupby("is_fraud"):
        ids = rng.permutation(grp["account_id"].to_numpy())
        a, b = int(frac[0] * len(ids)), int((frac[0] + frac[1]) * len(ids))
        idx["train"] += list(ids[:a]); idx["val"] += list(ids[a:b]); idx["test"] += list(ids[b:])
    return {k: np.sort(np.array(v)) for k, v in idx.items()}


def describe(G):
    degrees = np.array([d for _, d in G.degree()])
    comps = list(nx.connected_components(G))
    print(f"nodes {G.number_of_nodes():,}  edges {G.number_of_edges():,}  "
          f"density {nx.density(G):.4f}")
    print(f"degree: median {np.median(degrees):.0f}, mean {degrees.mean():.1f}, max {degrees.max()}")
    print(f"connected components {len(comps)}, largest has {max(map(len, comps)):,} nodes")


if __name__ == "__main__":
    accounts, payments, devices = load()
    G = build_graph(accounts, payments)
    describe(G)
    fraud = [n for n, f in G.nodes(data="is_fraud") if f]
    sub = G.subgraph(fraud)
    print(f"edges among fraud accounts {sub.number_of_edges():,}; "
          f"average clustering fraud {nx.average_clustering(G, fraud):.3f} "
          f"vs all {nx.average_clustering(G):.3f}")
```

A few design decisions worth noticing:

- `pair_table` orders each pair as (smaller id, larger id) before grouping, so a payment
  from 7 to 3 and one from 3 to 7 land on the same edge.
- `node_split` is **stratified**: it splits fraud and normal accounts separately, so the
  test set has the same 6.7% fraud rate as the whole data. With only 269 fraud accounts, an
  unstratified split can easily leave the test set with too few positives to measure.
- The split returns index arrays and never touches the graph. This is a transductive
  setup: test accounts stay in the graph, only their labels are held out.

```bash title="terminal"
python graph.py
```

```text title="output"
nodes 4,000  edges 32,257  density 0.0040
degree: median 14, mean 16.1, max 288
connected components 1, largest has 4,000 nodes
edges among fraud accounts 772; average clustering fraud 0.114 vs all 0.136
```

## Reading the numbers

- **Density 0.004** means 0.4% of all possible pairs are linked. That is typical: the
  adjacency matrix would be 16 million cells with 64,514 ones (each edge counted both ways).
  Always store graphs sparsely.
- **Degree** is skewed: the median account has 14 counterparts, but popular accounts reach
  288. Hubs matter for GNNs too: a hub's neighbourhood is huge, which is one reason module 4
  samples neighbours instead of using them all.
- **One connected component** means messages can travel between any two accounts in a few
  hops. That is great for learning, and a warning for evaluation: test accounts are only ever
  a few hops from training accounts.
- **Clustering** is lower for fraud accounts than for the average account. Communities of
  normal customers form many triangles; ring loops form fewer, and ring members' ordinary
  payments dilute what they do form. The rings are still dense *among themselves* (772 links
  between 269 fraud accounts, about 5.7 per account), but a single global statistic does not
  show it. This is the pattern for the whole course: no single feature catches rings, so you
  need many signals, or a model that learns which neighbourhood patterns matter.

## How close is this to real fraud?

The generator is a simplification, and it is worth knowing where. Real rings evolve: members
join and leave, and money moves through chains as well as loops. Real labels are partial and
late: only investigated accounts are labelled, often months after the fact. Real graphs mix
many relations (cards, addresses, IP ranges, merchants) and are millions of times larger. What
RingWatch keeps is the core difficulty: fraud accounts that look ordinary one by one, whose
signal sits in who they deal with, at a fraud rate low enough that accuracy is meaningless.
Every method in the course carries over; the scale and the evaluation get harder.

## Pitfalls to avoid from day one

1. **Do not use `ring_id` or `is_fraud` as features.** They are labels. Module 6 shows a
   subtler version of the same leak, through neighbour labels.
2. **Fix every seed.** The generator, the split and every model take a seed, so your numbers
   match the ones shown here. When you change something, change one thing at a time.
3. **Keep the raw tables.** The graph is a view of the payments. Edge weights, directions and
   time all come from the payments table, and later modules go back to it.

### Key takeaways

- RingWatch is a seeded synthetic payment network with 4,000 accounts, 36,456 payments and
  30 planted rings, so every model can be scored against a known truth.
- `build_graph` collapses payments into an undirected weighted graph; `node_split` makes a
  stratified train/validation/test split of accounts.
- The data shows homophily (fraud accounts link to fraud accounts), but no single graph
  statistic separates rings, which motivates the rest of the course.
