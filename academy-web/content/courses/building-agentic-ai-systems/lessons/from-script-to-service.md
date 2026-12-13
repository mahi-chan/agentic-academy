---
title: "From script to service"
type: concept
estimatedMinutes: 25
objectives:
  - "Separate agent logic from the API boundary"
  - "Explain multi-tenant isolation"
  - "List what changes when you go to production"
---

A script that runs on your laptop is not a product. To let other people — or other systems — use Repo Copilot, you wrap it in a service. The agent logic doesn't change; you add a boundary around it that handles requests, isolation and observability.

## Keep the core untouched

Good services separate the agent from the API. The graph you built stays exactly as it is; a thin web layer receives a request, calls the graph, and returns the result. This separation means you can test the agent without a server and swap the server without touching the agent.

## Multi-tenant isolation

Once more than one user or project is served, each request must be scoped. A tenant is a customer or a repository; its identity travels with the request and scopes everything: which files the agent may read, which vector index it searches, which API keys it uses, and where its traces go. Isolation is not optional — one tenant must never see another's code or data.

## What else changes in production

- Concurrency: many requests at once, so the agent must be safe to run in parallel.
- Limits: timeouts, retries, and per-tenant rate limits so one caller can't starve the rest.
- Secrets: keys come from the environment or a vault, never from code.

### Key takeaways

- Keep agent logic separate from the API boundary.
- Scope every request to a tenant: files, index, keys and traces.
- Production adds concurrency, limits and secret management.
