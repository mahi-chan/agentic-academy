---
title: "Knowledge graphs and LLMs: GraphRAG for investigators"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Model entities, typed relations and facts as a knowledge graph and serialise a subgraph as LLM context"
  - "Explain GraphRAG: entity extraction, community detection, community summaries, and global versus local search"
  - "Build GraphRAG-style case contexts for RingWatch: Louvain communities over flagged accounts and devices, plus local neighbourhood retrieval"
resources:
  - title: "GraphRAG: Unlocking LLM discovery on narrative private data"
    url: "https://www.microsoft.com/en-us/research/blog/graphrag-unlocking-llm-discovery-on-narrative-private-data/"
    type: article
    source: "Microsoft Research"
    note: "The original description of LLM-built knowledge graphs, community summaries and whole-dataset questions."
  - title: "GraphRAG project page"
    url: "https://www.microsoft.com/en-us/research/project/graphrag/"
    type: documentation
    source: "Microsoft Research"
    note: "Links the paper and the follow-ups (DRIFT search, LazyGraphRAG)."
videos:
  - youtubeId: "2o0Q85JUZNk"
    title: "Graph RAG Simply Explained"
    channel: "codebasics"
    note: "A plain-language walk through why retrieval over a graph helps where chunk retrieval struggles."
exercises:
  - title: "How good is the retrieval step?"
    prompt: |
      An LLM can only summarise what retrieval hands it. Measure the community step on its
      own: for thresholds 0.8, 0.9 and 0.95, run candidate_rings and count how many
      candidates are mostly (at least half) one real ring, and how many of the 30 rings are
      found. Which threshold would you choose, and what does each failure mode cost?
    hint: "Map 'acct:123' back to 123 with int(a.split(':')[1]) and look up ring_id in accounts.csv."
    solution: |
      ```python title="ex_retrieval.py"
      import pandas as pd

      from graph import load
      from graphrag import build_knowledge_graph, candidate_rings

      accounts, payments, devices = load()
      kg = build_knowledge_graph(accounts, payments, devices, pd.read_csv("data/scores.csv"))
      truth = accounts.set_index("account_id")["ring_id"]
      for threshold in [0.8, 0.9, 0.95]:
          rings = candidate_rings(kg, threshold)
          tops = [truth[[int(a.split(":")[1]) for a in r]].value_counts() for r in rings]
          pure = [t for t in tops if t.index[0] >= 0 and t.iloc[0] / t.sum() >= 0.5]
          found = {t.index[0] for t in pure}
          print(f"threshold {threshold}: {len(rings)} candidates, {len(pure)} mostly one real ring, "
                f"{len(found)} of 30 rings found")
      ```

      ```text title="output"
      threshold 0.8: 24 candidates, 19 mostly one real ring, 19 of 30 rings found
      threshold 0.9: 24 candidates, 22 mostly one real ring, 22 of 30 rings found
      threshold 0.95: 19 candidates, 19 mostly one real ring, 19 of 30 rings found
      ```

      At 0.8 more normal accounts are flagged and Louvain mixes them into candidates, so fewer
      candidates are clean. At 0.95 every candidate is clean but fewer rings are found. 0.9
      finds the most rings (22 of 30) with two impure candidates, which is why it is the
      default. An impure candidate wastes an investigator's hour; a missed ring keeps
      stealing. Remember that these scores include training accounts, so on truly new data
      expect fewer rings found.
quiz:
  - question: "In GraphRAG, what are community summaries used for?"
    options:
      - "Answering whole-dataset questions (global search): the LLM reads pre-written summaries of each community instead of thousands of raw chunks"
      - "Training the GNN"
      - "Replacing the knowledge graph after indexing"
    answer: 0
    explanation: "Questions like 'what are the main schemes in this data?' have no single matching chunk. GraphRAG pre-summarises each detected community and maps the question over those summaries, then combines the partial answers. Entity-focused questions use local search instead."
  - question: "Why does case_prompt tell the model to use only the listed facts and cite account ids?"
    options:
      - "It grounds the answer in retrieved data, so an investigator can check every claim against the graph"
      - "LLMs cannot read numbers"
      - "It makes the prompt shorter"
    answer: 0
    explanation: "An LLM will happily invent plausible fraud stories. Restricting it to the retrieved facts and asking for ids turns its summary into something you can verify, and makes missing evidence visible as a retrieval problem rather than a hallucination."
  - question: "What is the main difference between RingWatch's knowledge graph and the one Microsoft's GraphRAG builds?"
    options:
      - "RingWatch builds it from structured tables; GraphRAG uses an LLM to extract entities and relations from unstructured text"
      - "RingWatch's graph has no edges"
      - "GraphRAG cannot detect communities"
    answer: 0
    explanation: "The indexing step differs, the rest is the same: communities, summaries, and local retrieval around entities. With structured data you skip the expensive and error-prone extraction step; with documents, extraction is the step to evaluate most carefully."
---

Your models now flag accounts and score clusters. Investigators still need to understand
*why* a cluster looks like a ring before they freeze money: who paid whom, which devices are
shared, how old the accounts are. Large language models are good at turning facts into a
readable case summary, and very good at inventing facts. **GraphRAG** is the pattern that
connects the two: retrieve the right part of a graph, hand it to the LLM as context, and ask
for an answer grounded in it.

## Knowledge graphs in one page

A **knowledge graph** stores facts as typed nodes and typed, directed relations: (acct:84,
USES, dev:112), (acct:84, PAID, acct:1538). It is a heterogeneous graph whose purpose is to be
queried, by people, by graph query languages such as Cypher or SPARQL, and now by LLMs.

Two families of machine learning work on knowledge graphs:

- **Knowledge graph embeddings** (TransE, DistMult, RotatE and others) learn vectors for
  entities and relations so that true triples score high, and predict missing links, such as
  a drug that likely interacts with a protein. This is link prediction from module 4 with
  typed edges; PyG ships several of these models in `torch_geometric.nn.kge`.
- **Retrieval for LLMs**: use the graph to pick the facts an LLM should see. That is
  GraphRAG.

## How GraphRAG works

Microsoft Research's GraphRAG (2024) targets a weakness of chunk-based RAG: questions that
need many scattered pieces of a corpus, or the whole of it, such as "what are the main
themes here?". Its indexing pipeline:

1. **Extract** entities and relationships from every text chunk with an LLM, building a
   knowledge graph of the corpus.
2. **Detect communities** in that graph with a hierarchical clustering algorithm (Leiden in
   Microsoft's implementation), from broad communities down to small ones.
3. **Summarise** each community with the LLM into a short report that links back to sources.

At query time there are two main modes:

- **Global search**: map the question over community reports, collect partial answers, and
  reduce them into one. It suits whole-dataset questions.
- **Local search**: find the entities the question is about, gather their graph
  neighbourhood (related entities, relations and source text), and answer from that. It
  suits questions about a specific thing.

Follow-ups refine the cost and coverage trade-off (DRIFT search mixes the two modes;
LazyGraphRAG defers the expensive summaries to query time). Other "graph RAG" systems skip
extraction altogether and let an LLM write Cypher queries against an existing graph
database.

## RingWatch's GraphRAG

RingWatch already has a structured graph, so the expensive extraction step is unnecessary.
`graphrag.py` follows the rest of the pattern:

- **Build** a `MultiDiGraph` knowledge graph: account nodes with age, KYC level and the
  heterogeneous model's fraud score; device nodes; PAID edges with counts and totals; USES
  edges.
- **Detect communities** with Louvain (`nx.community.louvain_communities`, a close relative
  of Leiden) over the accounts that score at least 0.9 and the devices they use. Each
  community of three or more accounts is a **candidate ring**.
- **Serialise** a candidate's subgraph into short, citable sentences with `facts`.
- **Retrieve locally** around one account with `local_context` (its neighbours and their
  devices), for the investigator's follow-up question "what else is this account tied to?".
- **Prompt**: `case_prompt` asks for a judgement grounded only in the facts, citing ids.

```python title="graphrag.py"
"""A small knowledge graph of accounts, devices and model scores, used GraphRAG-style:
detect communities, write a context for each, and retrieve facts around one account."""
import os

import networkx as nx
import pandas as pd

from graph import load, pair_table


def build_knowledge_graph(accounts, payments, devices, scores):
    """Typed nodes (account, device) and typed edges (PAID, USES) with their facts as attributes."""
    kg = nx.MultiDiGraph()
    s = scores.set_index("account_id")["fraud_score"]
    for row in accounts.itertuples():
        kg.add_node(f"acct:{row.account_id}", type="account", age_days=row.age_days,
                    kyc_level=row.kyc_level, country=row.country,
                    fraud_score=float(s[row.account_id]))
    for d in devices["device_id"].unique():
        kg.add_node(f"dev:{d}", type="device")
    for r in pair_table(payments).itertuples():
        kg.add_edge(f"acct:{r.a}", f"acct:{r.b}", type="PAID", n_payments=r.n_payments,
                    total=round(r.total, 2))
    for r in devices.itertuples():
        kg.add_edge(f"acct:{r.account_id}", f"dev:{r.device_id}", type="USES")
    return kg


def candidate_rings(kg, threshold=0.9, seed=0):
    """Louvain communities on the flagged accounts and the devices they use."""
    flagged = [n for n, d in kg.nodes(data=True) if d.get("fraud_score", 0) >= threshold]
    hood = set(flagged) | {v for n in flagged for _, v, t in kg.out_edges(n, data="type") if t == "USES"}
    sub = nx.Graph()
    sub.add_nodes_from(sorted(hood))     # sorted: set order changes between runs, Louvain's result too
    sub.add_edges_from(sorted((u, v) for u, v in kg.subgraph(hood).edges()))
    comms = nx.community.louvain_communities(sub, seed=seed)
    rings = [sorted(n for n in c if n.startswith("acct:")) for c in comms]
    return sorted((r for r in rings if len(r) >= 3), key=len, reverse=True)


def facts(kg, nodes, max_facts=60):
    """The edges among `nodes`, written as short sentences an LLM can read and cite."""
    nodes = set(nodes)
    lines = []
    for n in sorted(nodes):
        d = kg.nodes[n]
        if d["type"] == "account":
            lines.append(f"{n} is an account, {d['age_days']} days old, KYC level {d['kyc_level']}, "
                         f"model fraud score {d['fraud_score']:.2f}.")
    for u, v, d in kg.edges(data=True):
        if u in nodes and v in nodes:
            if d["type"] == "PAID":
                n = d["n_payments"]
                lines.append(f"{u} and {v} exchanged {n} payment{'s' * (n != 1)}, total {d['total']:.2f}.")
            else:
                lines.append(f"{u} uses device {v}.")
    return lines[:max_facts]


def with_devices(kg, accounts):
    return set(accounts) | {v for a in accounts for _, v, t in kg.out_edges(a, data="type") if t == "USES"}


def local_context(kg, account, hops=1):
    """Local search: the account, its neighbours within `hops`, and the devices they use."""
    und = kg.to_undirected(as_view=True)
    near = nx.single_source_shortest_path_length(und, account, cutoff=hops)
    return facts(kg, with_devices(kg, [n for n in near if n.startswith("acct:")]))


def case_prompt(ring, context):
    return ("You are helping a fraud investigator. Using only the facts below, say whether these "
            "accounts look like a coordinated ring, which facts support that, and what to check next. "
            "Cite account ids.\n\nAccounts: " + ", ".join(ring) + "\n\nFacts:\n- " + "\n- ".join(context))


def ask_llm(prompt):
    """Plug in your LLM client here. With no client configured, return None and the caller
    prints the prompt instead, so the pipeline runs offline."""
    if not os.environ.get("RINGWATCH_LLM"):
        return None
    raise NotImplementedError("call your LLM provider's SDK here and return the text")


def main():
    accounts, payments, devices = load()
    scores = pd.read_csv("data/scores.csv")
    kg = build_knowledge_graph(accounts, payments, devices, scores)
    print(f"knowledge graph: {kg.number_of_nodes():,} nodes, {kg.number_of_edges():,} edges")
    rings = candidate_rings(kg)
    truth = accounts.set_index("account_id")["ring_id"]
    print(f"candidate rings from Louvain: {len(rings)}")
    for r in rings[:5]:
        ids = [int(a.split(':')[1]) for a in r]
        top = truth[ids].value_counts()
        print(f"  {len(r):>2} accounts, most common true ring {top.index[0]} "
              f"({top.iloc[0]} of {len(r)})")
    ring = rings[0]
    context = facts(kg, with_devices(kg, ring))
    prompt = case_prompt(ring, context)
    answer = ask_llm(prompt)
    print("\n" + (answer or prompt[:900] + "\n..."))
    print(f"\nlocal context for {ring[0]}: {len(local_context(kg, ring[0]))} facts")


if __name__ == "__main__":
    main()
```

One reproducibility detail: Louvain's result depends on the order nodes and edges are added,
and Python sets of strings change order between runs. `candidate_rings` sorts them before
building the graph, so the communities repeat.

```bash title="terminal"
python graphrag.py
```

```text title="output"
knowledge graph: 9,228 nodes, 38,025 edges
candidate rings from Louvain: 24
  15 accounts, most common true ring 7 (11 of 15)
  11 accounts, most common true ring 24 (7 of 11)
  11 accounts, most common true ring 26 (8 of 11)
  11 accounts, most common true ring 12 (8 of 11)
  11 accounts, most common true ring 5 (9 of 11)

You are helping a fraud investigator. Using only the facts below, say whether these accounts look like a coordinated ring, which facts support that, and what to check next. Cite account ids.

Accounts: acct:1521, acct:1725, acct:1845, acct:1921, acct:2396, acct:2728, acct:2863, acct:2986, acct:3472, acct:3803, acct:3929, acct:657, acct:674, acct:79, acct:849

Facts:
- acct:1521 is an account, 402 days old, KYC level 2, model fraud score 1.00.
- acct:1725 is an account, 595 days old, KYC level 1, model fraud score 1.00.
- acct:1845 is an account, 151 days old, KYC level 2, model fraud score 0.95.
- acct:1921 is an account, 798 days old, KYC level 1, model fraud score 0.99.
- acct:2396 is an account, 166 days old, KYC level 2, model fraud score 0.99.
- acct:2728 is an account, 88 days old, KYC level 1, model fraud score 1.00.
- acct:2863 is an account, 380 days old, KYC level 1, model frau
...

local context for acct:1521: 60 facts
```

## Plugging in an LLM

`ask_llm` returns `None` unless you configure a client, so the pipeline runs offline and prints
the prompt. To generate summaries, replace its body with your provider's SDK call. With the
Anthropic Python SDK (`pip install anthropic`, an `ANTHROPIC_API_KEY` in the environment) it
looks like the sketch below; the model name is read from an environment variable because
model names change, so pick a current one from your provider's model list. This sketch was
not run for the course, since no outputs here depend on an LLM.

```python title="ask_llm with the Anthropic SDK (sketch)"
import os

import anthropic


def ask_llm(prompt):
    if not os.environ.get("RINGWATCH_LLM"):
        return None
    client = anthropic.Anthropic()
    msg = client.messages.create(model=os.environ["RINGWATCH_LLM"], max_tokens=800,
                                 messages=[{"role": "user", "content": prompt}])
    return msg.content[0].text
```

Before trusting the summaries, evaluate them like any model: check that every cited id is in
the context, that no fact is invented, and that the judgement agrees with an investigator on a
sample of cases.

## GNNs and LLMs together

The two families meet in more places than retrieval. GNN scores, such as the fraud score here,
become facts in the context. GNN-based retrievers learn which subgraph to fetch for a question
instead of using fixed hops. And text attributes, such as a merchant's description or a
payment memo, can be embedded with a language model and used as node features for a GNN. The
RingWatch pipeline uses the simplest combination: the GNN decides what is suspicious, the
graph decides what is relevant, and the LLM only writes, from facts it is given.

## Pitfalls specific to graphs plus LLMs

1. **Context that is too big.** A two-hop neighbourhood of a hub is thousands of facts.
   `facts` caps the list at 60; better systems rank facts by relevance (model scores, edge
   weights, recency) before truncating.
2. **Retrieval sets the ceiling.** If Louvain merges two rings or misses members, no prompt
   can recover them. Measure retrieval on its own, as the exercise does.
3. **Prompt injection through data.** Account names, memos and documents in a knowledge graph
   are untrusted text. Keep them clearly marked as data in the prompt and never let the
   model act on instructions inside them.
4. **Private data.** Case files contain personal financial data. Send them only to an LLM
   deployment your organisation has approved for that data.

### Key takeaways

- A knowledge graph is a typed, queryable heterogeneous graph; KG embeddings do typed link
  prediction, GraphRAG uses the graph to choose LLM context.
- GraphRAG = extract a graph, detect communities, summarise them; answer with global search
  over summaries or local search around entities.
- With structured data you skip extraction: communities over flagged accounts become
  candidate rings, and their facts become grounded, citable case prompts.
