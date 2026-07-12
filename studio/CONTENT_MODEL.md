# Content model & rationale

This model treats a course as structured data about learning, not as pages.

## The document graph

```
                    course
      ┌───────────────┼───────────────────────────┐
      │ modules[] (ordered)          capstone (ref)│
      ▼                                             ▼
   module ──── milestone (ref) ───────────────►  project
      │ lessons[] (ordered)          milestones[] (ordered)
      ▼
   lesson ──── resources[] (ref) ──► resource

  Taxonomy (referenced from course + resource):
     topic (hierarchical: self-reference `parent`)
     skill (flat)
     technology (faceted dimension)
  People: person (reusable authors / instructors)
```

The learning path lives in `course.modules[] → module.lessons[]`. The build path
lives in `project.milestones[]`, and each `module` references the one
`projectMilestone` you complete after it.

## Decisions

1. Content is data, not pages — semantic field names, no layout in the model.
2. Sequence is array order (single source of truth), not a presentational `order` number.
3. References vs embedding — reusable things (resource, person, taxonomy, module, lesson, milestone) are references; document-specific things (seo, codeBlock) are embedded.
4. Layered taxonomy — hierarchical `topic`, flat `skill`, faceted `technology`, each an independent dimension.
5. No over-abstraction — `objectives`, `acceptanceCriteria`, `prerequisites` are plain string arrays.

## The module → milestone buildup

| Module | You learn | You build (milestone) |
|---|---|---|
| 1. Foundations of agents & LLMs | The agent loop | Minimal repo Q&A CLI |
| 2. Structured outputs & tool schemas | Schema-constrained actions | A validated structured-action layer |
| 3. Environment tooling | The agent-computer interface | Real file / search / test tools |
| 4. Retrieval & RAG | Semantic retrieval for code | A `search_code` tool over embeddings |
| 5. Knowledge graphs | Code as a graph | `who_calls` / `find_references` graph tools |
| 6. Multi-agent orchestration | Specialized agents with shared state | Planner → Coder → Reviewer in LangGraph |
| 7. Evaluation & the data flywheel | Tracing and scoring runs | Langfuse traces + a task-success eval set |
| 8. Scaling & deployment | Script → multi-tenant service | A deployable FastAPI agent API |

Finish all eight and the capstone is done: a traced, multi-agent codebase
assistant served over HTTP.
