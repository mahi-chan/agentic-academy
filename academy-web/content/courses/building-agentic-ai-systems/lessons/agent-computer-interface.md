---
title: "The agent-computer interface"
type: concept
estimatedMinutes: 25
objectives:
  - "Define the agent-computer interface (ACI)"
  - "Explain why tool quality dominates model quality"
  - "Apply the design checklist to your own tools"
videos:
  - youtubeId: "kx6314HoVPI"
    title: "How Coding Agents Work: SWE-agent & Claude Code | Stanford CS329Z Lecture 15 with John Yang"
    channel: "Stanford Online"
---

The set of tools you expose to a model is its agent-computer interface, or ACI. It is the surface through which the agent perceives and changes the world, and it is the highest-leverage part of the whole system. Good tools make a mediocre model useful; bad tools make a great model useless.

## Design tools for a literal reader

Treat the model like a careful but very literal junior engineer who only knows what your descriptions tell them. That mindset produces a short checklist you can apply to every tool.

- Clear names. read_file beats fetch; run_tests beats execute. The name should telegraph the effect.
- Small surface area. A handful of sharp tools beats twenty overlapping ones. Every extra tool is another decision the model can get wrong.
- Helpful errors. When a tool fails, return a message the model can reason about ("file not found: config.py"), not a stack trace. The error is an observation that steers the next step.
- Right-sized output. Return what the model needs and no more. A tool that dumps a 5,000-line file wastes context and buries the signal.

## Consolidate tools, keep responses lean

Two refinements separate toy tools from good ones. First, consolidate: prefer one tool that does the useful thing over three the agent must chain. A search_code tool beats a list_files then read_file dance, just as a get_customer_context tool beats fetching a customer, their orders and their notes separately. Fewer, sharper tools mean fewer wrong turns.

Second, protect the context window. A tool that returns a whole file or every match floods the model with noise. Paginate, filter and truncate by default, return high-signal fields (a name and path, not a raw UUID), and steer with the error message when you cut something off. And poka-yoke the inputs — shape parameters so mistakes are hard: requiring absolute file paths, for example, removes a whole class of errors an agent makes once it has changed directory.

## Why this beats a bigger model

> You will get more reliability from spending an hour improving a tool's description and error messages than from swapping in a larger model. The interface is where most agent failures actually live.

### Key takeaways

- The ACI is the set of tools an agent can call — its window onto the world.
- Clear names, few tools, helpful errors, right-sized output.
- Tool design usually matters more than model size.
