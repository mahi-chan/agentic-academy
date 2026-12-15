---
title: "Modeling code as a graph"
type: concept
estimatedMinutes: 25
objectives:
  - "Contrast semantic retrieval with graph queries"
  - "Describe a symbol and call graph"
  - "Know when structure beats similarity"
videos:
  - youtubeId: "yI0f-tK7BDw"
    title: "GraphRAG: Beyond Search"
    channel: "Microsoft Research"
---

Retrieval finds code that looks similar to a query. That is powerful, but it cannot answer a question like "what breaks if I change this function?" — that is a question about relationships, not similarity. For structure, you need a graph.

## Similarity vs structure

Embedding search is fuzzy and semantic: "show me code about authentication." A graph is exact and relational: "show me every function that calls validate_token." An agent that edits code needs both — one to find where to look, the other to understand the blast radius of a change.

## What the graph contains

Model the codebase as nodes and edges. Nodes are symbols: functions, classes, methods, modules. Edges are relationships: calls, imports, inherits-from, references. With that graph you can walk from a function to everything that depends on it, or from a bug to every path that could reach it.

## Two queries that pay for the graph

- find_references: every place a symbol is used — essential before renaming or deleting.
- who_calls: every caller of a function — essential before changing its signature.

### Key takeaways

- Retrieval answers "what looks relevant"; a graph answers "what is connected".
- Nodes are symbols; edges are calls, imports and references.
- find_references and who_calls make safe edits possible.
