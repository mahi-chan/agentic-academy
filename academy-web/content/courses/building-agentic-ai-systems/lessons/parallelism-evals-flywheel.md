---
title: "Parallelism, evals and the data flywheel"
type: concept
estimatedMinutes: 25
objectives:
  - "Distinguish tracing from evaluation"
  - "Describe the data flywheel"
  - "See where parallelism helps"
videos:
  - youtubeId: "GL0XhAj5LPE"
    title: "LLM Evals: Common Mistakes"
    channel: "Hamel Husain"
---

A multi-agent system has a lot of moving parts, and you cannot improve what you cannot see. Two practices make an agent trustworthy: tracing, which records what happened, and evaluation, which scores whether it was any good.

## Tracing vs evaluation

A trace is the story of a single run: every prompt, tool call, and agent step, with timings and inputs and outputs. It answers "what did it do?" Evaluation is a score across many runs against known-good expectations. It answers "did it work, and is it getting better or worse?" You need both — traces to debug one case, evals to trust the system as a whole.

## The data flywheel

These two combine into a loop that compounds. Real runs produce traces. Interesting traces — especially failures — become new cases in your evaluation set. The eval set then catches regressions the next time you change a prompt or a tool. Every week of use makes your test suite sharper and your agent more reliable. That is the data flywheel, and it is how serious agents are built.

## Where parallelism fits

Independent work should run at the same time. If the planner needs three separate lookups that don't depend on each other, fire them concurrently rather than one after another. Parallelising independent retrievals is the easiest large win on latency.

### Key takeaways

- Traces explain one run; evals score many runs.
- Failures become eval cases — that loop is the data flywheel.
- Run independent work concurrently to cut latency.
