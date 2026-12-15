---
title: "From free text to structured actions"
type: concept
estimatedMinutes: 25
objectives:
  - "Explain why free-text answers break in production"
  - "Describe the schema bottleneck"
  - "Recognise structured output as the foundation of tool use"
videos:
  - youtubeId: "4rFVLMBwjGY"
    title: "Python + AI: Function calling & structured outputs"
    channel: "Microsoft Reactor"
---

In the last module the model answered in prose. Prose is fine for a human reader and a disaster for a program. If the model sometimes says "I'll read config.py" and sometimes "let me check the config," your code has no reliable way to know what to do next. To let an agent act, you first have to make its decisions machine-readable.

## The schema bottleneck

The fix is to force the model's output through a narrow, well-defined shape — a schema. Instead of free text, the model must emit a structured action: a tool name plus typed arguments, for example {"tool": "read_file", "path": "config.py"}. Your code can validate that shape and execute it deterministically. The model still does the thinking; the schema just constrains how it hands the decision to you.

## Why this unlocks everything

Once actions are structured, three things become possible: you can route each action to real code, you can validate arguments before running anything, and you can log every decision for debugging and evaluation later. Modern model APIs support this directly through tool use (also called function calling): you describe your tools as schemas, and the model returns a structured tool call you can trust to have the right fields.

## The golden rule

> Never act on unvalidated output. If the model returns something that doesn't fit the schema, reject it or ask it to try again — do not guess what it meant. A single unchecked field is how agents delete the wrong file.

### Key takeaways

- Free text can't be acted on reliably; structured actions can.
- A schema is a bottleneck that turns a decision into a typed, validated object.
- Validate before you execute — always.
