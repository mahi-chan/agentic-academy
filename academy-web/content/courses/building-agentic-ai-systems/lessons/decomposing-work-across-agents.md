---
title: "Decomposing work across agents"
type: concept
estimatedMinutes: 25
objectives:
  - "Explain why one agent gets overloaded"
  - "Describe agents as graph nodes with shared state"
  - "Sketch a planner-coder-reviewer team"
videos:
  - youtubeId: "sal78ACtGTc"
    title: "What's next for AI agentic workflows ft. Andrew Ng of AI Fund"
    channel: "Sequoia Capital"
---

Up to now Repo Copilot has been a single agent with a growing pile of tools and instructions. That works until the instructions start to conflict — plan carefully, but also write code fast, but also review your own work critically. Asking one prompt to do all three at once makes it mediocre at each. The fix is specialisation.

## A team of focused agents

Split the job into roles, each with a tight prompt: a planner that breaks the task into steps, a coder that implements one step, and a reviewer that checks the result against the goal. Each role is easy to write, easy to test, and easy to inspect when something goes wrong.

## Nodes, edges and shared state

The clean way to wire a team is a graph. Each agent is a node. Edges decide who runs next. A single shared state object travels through the graph carrying the task, the current plan, the latest diff, and the reviewer's verdict. Agents don't call each other directly; they read and write shared state, which keeps the flow inspectable.

## Five patterns worth knowing

Multi-agent design reuses a small set of shapes. Prompt chaining runs steps in a fixed sequence, each building on the last. Routing classifies the input and hands it to a specialist. Parallelization runs independent subtasks at once, or the same task several times and votes. Orchestrator-workers has a lead agent break a task into subtasks it can't predict in advance and farm them out — the natural fit for a code change that touches an unknown number of files. Evaluator-optimizer pairs a generator with a critic that loops until the work is good enough.

Repo Copilot's team combines two of these: the planner is an orchestrator deciding what the coder should do, and the coder-plus-reviewer is an evaluator-optimizer loop. You don't need a heavy framework to get here — a graph of a few nodes over shared state is enough.

## Loops are a feature

> The reviewer should be able to send work back to the coder. A graph makes that natural: an edge from reviewer to coder, taken only when changes are requested. Iteration until the change passes is exactly what a good human review does.

### Key takeaways

- Split a tangled single agent into focused specialists.
- Model the team as a graph: agents are nodes, edges are control flow, state is shared.
- Let the reviewer loop back to the coder until the work is right.
