---
title: "Planner, coder and reviewer in LangGraph"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Compose agents into a LangGraph graph"
  - "Share one state object across nodes"
  - "Route control flow with a condition"
---

LangGraph lets you declare the team as an explicit graph: add nodes, connect them with edges, and compile. Here is the whole orchestration for a plan, edit, review loop.

```python title="graph_app.py"
from langgraph.graph import StateGraph, END

g = StateGraph(CopilotState)
g.add_node("planner", planner)
g.add_node("coder", coder)
g.add_node("reviewer", reviewer)
g.set_entry_point("planner")
g.add_edge("planner", "coder")
g.add_edge("coder", "reviewer")
g.add_conditional_edges(
    "reviewer",
    lambda s: "coder" if s.changes_requested else END,
)
app = g.compile()
```

## How it reads

- CopilotState is the shared object — task, plan, diff, verdict. Each node is a function that takes state and returns an updated state.
- Fixed edges run planner then coder then reviewer.
- The conditional edge is the loop: if the reviewer requests changes, control returns to the coder; otherwise the graph ends.

## Guard against infinite loops

A reviewer that never approves will loop forever. Track an attempt count in state and force an end after, say, three rounds — returning the best attempt with a note. Bounded iteration is the difference between a demo and a service.

## Milestone 6

Give the graph a real task — "add input validation to this endpoint." It should produce a plan, a diff, and a review verdict, looping until the reviewer is satisfied or the cap is reached. That is milestone 6: Repo Copilot is now a multi-agent system.

### Key takeaways

- A LangGraph graph = nodes (agents) + edges (control flow) + shared state.
- A conditional edge turns review into an iterative loop.
- Always bound the loop with an attempt cap.
