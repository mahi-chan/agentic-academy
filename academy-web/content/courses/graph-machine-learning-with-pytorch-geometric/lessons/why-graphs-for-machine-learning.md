---
title: "Why graphs: when the relationships carry the signal"
type: concept
estimatedMinutes: 40
objectives:
  - "Recognise problems where links between records carry more signal than the records themselves"
  - "Represent a graph as an edge list, an adjacency matrix and node and edge feature tables"
  - "Tell node-, edge- and graph-level tasks apart, and transductive from inductive settings"
resources:
  - title: "A Gentle Introduction to Graph Neural Networks"
    url: "https://distill.pub/2021/gnn-intro/"
    type: article
    source: "Distill (Google Research)"
    note: "Interactive diagrams of graph data, the three task levels and message passing."
  - title: "NetworkX tutorial"
    url: "https://networkx.org/documentation/stable/tutorial.html"
    type: documentation
    source: "NetworkX"
    note: "Nodes, edges, attributes and the built-in algorithms used in this course."
videos:
  - youtubeId: "zCEYiCxrL_0"
    title: "An Introduction to Graph Neural Networks: Models and Applications"
    channel: "Microsoft Research"
    note: "A lecture-length overview of why graph structure matters and where GNNs are used. Watch the first half before module 3."
quiz:
  - question: "A bank wants to know whether a single account is part of a fraud ring. Which task level is that?"
    options:
      - "Node-level: one prediction per account"
      - "Edge-level: one prediction per payment"
      - "Graph-level: one prediction per whole graph"
    answer: 0
    explanation: "Each account is a node, and we want a label for each node. Asking whether two accounts will pay each other would be edge-level; asking whether a whole cluster is a ring would be graph-level, and the course does all three."
  - question: "Why is an edge list usually stored instead of a dense adjacency matrix?"
    options:
      - "Real graphs are sparse, so a dense N x N matrix is almost all zeros and too big to hold"
      - "Adjacency matrices cannot represent undirected graphs"
      - "Edge lists are always faster to multiply"
    answer: 0
    explanation: "The RingWatch graph has 4,000 accounts and about 32,000 links: a dense matrix has 16 million cells, of which 0.4% are filled. A 2 x E edge list (PyG's edge_index) or a sparse matrix stores only the links."
  - question: "In a transductive setting, what does the model see during training?"
    options:
      - "The whole graph, including the test nodes and their links, but not the test labels"
      - "Only the training nodes, with every test node removed"
      - "The test labels, but not the test features"
    answer: 0
    explanation: "Transductive learning trains and predicts on one fixed graph: test nodes are present and pass messages, only their labels are hidden. Inductive learning must handle nodes or whole graphs that were never seen, such as accounts opened next week."
---

Most machine learning courses start from a table: one row per customer, one column per
feature, and a model that treats each row on its own. That works when each row carries its
own signal. It breaks down when the signal sits *between* the rows. A single payment of 150
between two accounts says little. The same payment, repeated in a loop through eight
accounts that log in from the same two phones, says a lot. Graph machine learning is the set
of methods that learn from those relationships directly.

This course builds one project from start to finish: **RingWatch**, a fraud-ring detector
for a payment app. You start with a seeded script that generates 4,000 accounts, six months
of payments and the devices each account logs in from, with 30 hidden fraud rings whose
members you know. You will go from hand-made graph features to node2vec embeddings, to
graph neural networks in PyTorch Geometric, to link prediction, ring-level graph
classification and a heterogeneous graph, and finish with an honest evaluation and a
GraphRAG-style case file for investigators.

## Where graphs show up

A graph is a set of **nodes** (also called vertices) and **edges** (links) between pairs of
them. Once you look for them, they are everywhere in data work:

| Domain | Nodes | Edges | Typical question |
|---|---|---|---|
| Payments and fraud | accounts, cards, devices | payments, logins | which accounts belong to a ring? |
| Recommendations | users, items | clicks, purchases | what will this user buy next? |
| Chemistry | atoms | bonds | is this molecule toxic? |
| Knowledge bases | entities | typed relations | which drug interacts with which protein? |
| Code and documents | functions, pages | calls, links | which page answers this question? |

Fraud rings are a textbook case because fraudsters work hard to make each account look
normal on its own. A ring member has a believable age, a verified phone and ordinary
shopping. What it cannot hide easily is *who it is connected to*: money moving in circles,
devices shared across supposedly unrelated people, and cash flowing to the same exit
accounts.

## Three ways to write a graph down

Every graph library stores the same information in one of a few shapes. Here is a five-account
graph in NetworkX, written three ways.

```python title="first_graph.py"
import networkx as nx
import numpy as np

# Five accounts and who paid whom.
G = nx.Graph()
G.add_edges_from([("ana", "ben"), ("ben", "cai"), ("cai", "ana"), ("cai", "dev"), ("dev", "eli")])
G.nodes["ana"]["age_days"] = 30      # node features live on the nodes
G["cai"]["dev"]["amount"] = 120.0    # edge features live on the edges

print("nodes:", list(G.nodes))
print("edges:", list(G.edges))
print("degree:", dict(G.degree))
print("neighbours of cai:", list(G["cai"]))

A = nx.to_numpy_array(G, nodelist=sorted(G))
print("adjacency matrix (rows and columns in order", sorted(G), "):")
print(A.astype(int))

edge_index = np.array([[sorted(G).index(u) for u, v in G.edges],
                       [sorted(G).index(v) for u, v in G.edges]])
print("edge list as a 2 x E array:\n", edge_index)
print("triangles:", nx.triangles(G))
```

```text title="output"
nodes: ['ana', 'ben', 'cai', 'dev', 'eli']
edges: [('ana', 'ben'), ('ana', 'cai'), ('ben', 'cai'), ('cai', 'dev'), ('dev', 'eli')]
degree: {'ana': 2, 'ben': 2, 'cai': 3, 'dev': 2, 'eli': 1}
neighbours of cai: ['ben', 'ana', 'dev']
adjacency matrix (rows and columns in order ['ana', 'ben', 'cai', 'dev', 'eli'] ):
[[0 1 1 0 0]
 [1 0 1 0 0]
 [1 1 0 1 0]
 [0 0 1 0 1]
 [0 0 0 1 0]]
edge list as a 2 x E array:
 [[0 0 1 2 3]
 [1 2 2 3 4]]
triangles: {'ana': 1, 'ben': 1, 'cai': 1, 'dev': 0, 'eli': 0}
```

- **Adjacency lists** (NetworkX's internal form): each node maps to its neighbours. Good for
  walking the graph and for classic algorithms.
- **The adjacency matrix** `A`: an N x N matrix with `A[i, j] = 1` when i and j are linked.
  It makes the maths clean (a GCN layer is, at heart, `A @ X @ W`), but a dense matrix is
  wasteful: real graphs are **sparse**, with each node linked to a tiny share of the others.
- **The edge list**: a 2 x E integer array of (source, target) pairs. This is exactly
  PyTorch Geometric's `edge_index`. An undirected edge is stored twice, once each way, so
  messages can flow in both directions.

Alongside the structure come **feature tables**: a node feature matrix `X` of shape
(N, F) with one row per node (account age, verification level), and optionally edge features
of shape (E, D) (amount, count, time). Labels can sit on nodes, edges or whole graphs.

### Directed, weighted, multi- and heterogeneous graphs

Payments have a direction: A paid B. For detecting rings you often drop the direction and
keep an undirected edge with a weight (how many payments, how much money). Both are valid
modelling choices; what matters is that you make them on purpose. Some graphs allow several
edges between the same pair (a **multigraph**: every payment as its own edge). Others have
several **node and edge types**, such as accounts that *pay* accounts and *use* devices.
Those are **heterogeneous graphs**, the subject of module 5.

## The three task levels

Graph problems come in three sizes, and RingWatch uses all of them:

1. **Node-level**: predict a label for each node. *Is this account in a fraud ring?*
   Modules 2 to 4 do this.
2. **Edge-level** (link prediction): predict whether an edge exists or will appear, or a
   property of it. *Will these two accounts transact? Is this payment suspicious?* Module 4.
3. **Graph-level**: predict a label for a whole (small) graph. *Is this cluster of 10
   accounts a ring?* Module 5. Molecules are the classic example.

## Transductive and inductive

A second axis matters just as much for evaluation. In a **transductive** setting there is
one fixed graph. All nodes, including the ones you will be scored on, are present during
training; only their labels are hidden. Classic semi-supervised node classification works
this way. In an **inductive** setting the model must work on nodes, edges or graphs it has
never seen: a new account opened tomorrow, or a molecule that was never synthesised.

The distinction changes what counts as cheating. In a transductive setup it is fine for a
test account to pass messages to its neighbours. It is not fine for any feature to use the
test labels, and in link prediction it is not fine for the edges you are trying to predict
to be in the graph the model learns from. Module 4 and module 6 show how easy both mistakes
are, and how much they inflate your scores.

## Why not just flatten the graph into a table?

You can, and in module 2 you will. Count each account's neighbours, its triangles, its
PageRank, the average age of its neighbours, and feed those columns to gradient boosting.
That is a strong baseline and often the right production answer. The limits show up quickly:
you have to guess which summaries matter, each one looks only a fixed distance away, and
the features do not adapt to the task. Node embeddings (node2vec) learn a vector per node
from the structure without labels; graph neural networks go further and learn, end to end,
how to combine each node's own features with its neighbours' for the task at hand.

### Key takeaways

- Use graphs when the relationships between records carry signal that each record alone
  hides; fraud rings, recommendations and molecules are classic cases.
- A graph is an edge list (or adjacency structure) plus feature tables for nodes and edges.
  Real graphs are sparse, so libraries store edges, not dense matrices.
- Tasks come at node, edge and graph level, and the setting is transductive or inductive;
  both choices decide how you must split the data.
