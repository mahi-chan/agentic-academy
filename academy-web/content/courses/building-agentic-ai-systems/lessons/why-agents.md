---
title: "Why agents? LLM strengths and limits"
type: concept
estimatedMinutes: 25
objectives:
  - "Explain what LLMs are genuinely good and bad at"
  - "Describe an agent as a goal, tools and a loop"
  - "Know when NOT to reach for an agent"
videos:
  - youtubeId: "F8NKVhkZZWI"
    title: "What are AI Agents?"
    channel: "IBM Technology"
  - youtubeId: "D7_ipDqhtwk"
    title: "How We Build Effective Agents: Barry Zhang, Anthropic"
    channel: "AI Engineer"
---

Before you build an agent, you need a clear-eyed picture of what a large language model actually is — and what it is not. Getting this right saves you from the two most common failures: trusting the model where you shouldn't, and bolting on machinery you don't need.

## What an LLM really is

A language model is a next-token predictor. Given some text, it produces the most plausible continuation, one token at a time. That single mechanism is enough to follow instructions, translate between formats, summarise, classify, draft code, and reason step by step when you ask it to think out loud. For anything shaped like "turn this text into that text," a well-prompted model is often the whole solution.

## Three limits you cannot prompt away

- No memory. Every call starts blank. If the model should "remember" something, you have to send it again in the next request.
- No actions. It can describe how to read a file or call an API, but it cannot do either. Something outside the model has to actually run the action.
- No guarantee of truth. Because it predicts plausible text, it will produce confident, wrong answers when it doesn't know. Fluency is not accuracy.

## What an agent adds

An agent is the pattern that turns a text predictor into something that gets things done. The recipe is small: give the model a goal, a set of tools it may call, and a loop. On each turn the model chooses an action, your code runs it, and you feed the result back. The model reads that result and chooses the next action, and so on until the goal is met or a stopping rule trips.

That loop is the entire idea. Everything else in this course — structured outputs, real tools, retrieval, multiple cooperating agents, evaluation, deployment — is a refinement of these three ingredients: goal, tools, loop.

## Workflows vs. agents

It helps to name two shapes of agentic system. In a workflow, the model and its tools are orchestrated along a fixed path you wrote in code — predictable and consistent, ideal for well-defined tasks. In an agent, the model directs its own process, choosing tools and steps dynamically — the right choice when the path can't be known ahead of time. Most real systems mix the two; reach for the agent end of the spectrum only when that flexibility earns its cost in latency and unpredictability.

Either way, the unit you build on is the augmented LLM: a model given three powers — retrieval to pull in knowledge, tools to take actions, and memory to carry state you supply. Repo Copilot is exactly this: a model augmented with code-reading tools, wrapped in a loop.

## The rule that keeps you sane

> Start with the simplest thing that could work. Add a tool only when the model needs information or an action it cannot produce itself. Add a second agent only when one agent's instructions get too tangled to follow. Complexity is paid for in reliability and debugging time — spend it deliberately.

### Key takeaways

- An LLM is a stateless next-token predictor: strong at transforming text, unable to remember, act, or guarantee facts on its own.
- An agent = goal + tools + a loop that runs a tool and feeds the result back until the goal is met.
- Reach for tools, then for multiple agents, only when the simpler version genuinely falls short.
