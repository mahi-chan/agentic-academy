---
title: "Wrap the agent in a FastAPI multi-tenant API"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Expose the agent over HTTP"
  - "Scope each request to a tenant"
  - "Ship the finished capstone"
videos:
  - youtubeId: "0sOvCWFmrtA"
    title: "Python API Development - Comprehensive Course for Beginners"
    channel: "freeCodeCamp.org"
---

Final milestone. We put a small FastAPI layer in front of the graph so Repo Copilot can be called over HTTP by anyone you authorise.

```python title="api.py"
from fastapi import FastAPI

api = FastAPI()

@api.post("/copilot/{tenant}/run")
def run(tenant: str, task: Task):
    ctx = tenant_context(tenant)  # scoped repo, store, keys, traces
    return app.invoke(task.dict(), config=ctx)
```

## Reading the endpoint

- The tenant is part of the URL, so every call is scoped from the start.
- tenant_context builds an isolated config: that tenant's repo, its vector index, its keys, and a trace tag. It is passed straight into the graph you already built.
- app.invoke is the same compiled LangGraph from module 6 — the agent core is untouched.

## Before you deploy

Add authentication so only valid tenants can call in, per-tenant rate limits, and a timeout on the graph run. Keep the Langfuse handler wired so production traces keep flowing. Then containerise and deploy to any host that runs Python.

## Milestone 8 — and the finish line

> When a POST returns the agent's work for a scoped tenant, with traces visible in production, you're done. Repo Copilot now plans, retrieves, edits, tests, reviews, and serves — a portfolio-ready system you built one milestone at a time.

### Key takeaways

- A thin FastAPI layer exposes the unchanged agent over HTTP.
- Put the tenant in the request and build an isolated context from it.
- Add auth, limits, timeouts and tracing before shipping.
