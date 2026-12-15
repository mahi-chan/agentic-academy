---
title: "Trace and evaluate with Langfuse"
type: handsOn
estimatedMinutes: 40
objectives:
  - "Add tracing with one callback"
  - "Inspect a trace"
  - "Build a task-success eval set"
videos:
  - youtubeId: "h5hqelg0_wc"
    title: "RAG Observability and Evaluations with Langfuse"
    channel: "Langfuse"
---

Langfuse gives you tracing and evaluation with very little code. Because LangGraph is built on LangChain, you can attach a single callback handler and every prompt, tool call, and agent step is recorded automatically.

```python title="trace.py"
from langfuse.langchain import CallbackHandler

handler = CallbackHandler()
result = app.invoke(task, config={"callbacks": [handler]})
# In Langfuse: inspect the trace, then score whether the tests passed
# to build a task-success metric across your eval set.
```

## What you get for free

Open the run in Langfuse and you'll see the planner, coder and reviewer nested as spans, each with its inputs, outputs, latency and token cost. That view alone will explain most "why did it do that?" moments. Set your keys as LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_HOST in the environment; the handler picks them up.

## From traces to an eval set

Collect a handful of tasks with a clear pass condition — for a coding agent, "the tests pass" is a perfect automatic score. Run the whole set headless, record a pass or fail per task, and track the percentage over time. When you change a prompt, re-run the set and watch the number. That is your regression guard.

## Milestone 7

Every run traced in Langfuse, plus a small eval set that reports a task-success score you can re-run on demand. That's milestone 7 — Repo Copilot is now observable and measurable.

### Key takeaways

- One callback handler traces the whole multi-agent run.
- "Tests pass" is an ideal automatic success metric for a code agent.
- Re-run the eval set after every change to catch regressions.
