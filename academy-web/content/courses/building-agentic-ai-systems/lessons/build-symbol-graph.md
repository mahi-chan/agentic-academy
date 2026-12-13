---
title: "Build a symbol graph with tree-sitter"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Parse source with tree-sitter"
  - "Extract symbols and call edges"
  - "Add graph-aware tools to the agent"
---

To build the graph you first need to parse code into structure. Tree-sitter is a fast parser that turns source into a concrete syntax tree you can walk — and it works the same way across dozens of languages.

```python title="graph.py"
from tree_sitter_languages import get_parser

parser = get_parser("python")
tree = parser.parse(pathlib.Path(path).read_bytes())
# Walk tree.root_node to collect function defs and call sites,
# then store edges as caller -> callee.
edges = extract_call_edges(tree.root_node)
```

## From tree to graph

Walk the syntax tree and record two things: every definition (a function or class node becomes a symbol node) and every call site (a call node becomes an edge from the enclosing function to the callee). Store nodes and edges in any graph structure — even a pair of dictionaries works to start.

## Turn the graph into tools

Expose two new tools: find_references(symbol) returns every edge pointing at a symbol, and who_calls(function) returns every caller. Now the agent can combine both kinds of knowledge — semantic retrieval to find where to look, graph traversal to understand what a change touches.

## Milestone 5

Ask the agent "if I change the signature of X, what do I need to update?" It should call who_calls, list the callers, and reason about each. When graph answers are correct and the agent uses them alongside search, milestone 5 is complete.

### Key takeaways

- Tree-sitter parses many languages into a walkable syntax tree.
- Definitions become nodes; call sites become edges.
- Graph tools plus retrieval give the agent both structure and meaning.
