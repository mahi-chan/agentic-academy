---
title: "Define and validate tool schemas"
type: handsOn
estimatedMinutes: 35
objectives:
  - "Write a tool schema"
  - "Pass tools to the model and read a tool call"
  - "Validate arguments before running them"
videos:
  - youtubeId: "cVEJaWgiudU"
    title: "Anthropic function calling for structured LLM outputs"
    channel: "LangChain"
---

Let's give Repo Copilot a vocabulary of actions. Each action is described by a schema: a name, a plain-English description the model reads, and a JSON Schema for its inputs.

## A tool schema

```json title="read_file.tool.json"
{
  "name": "read_file",
  "description": "Read a file from the repository.",
  "input_schema": {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "required": ["path"]
  }
}
```

The description is not decoration — it is the model's only instruction on when and how to use the tool. Write it the way you'd write a docstring for a careful junior engineer: what it does, what the argument means, and any limits.

## The validate-then-run loop

1. Pass the list of tools to the model alongside the user's request.
1. The model replies with a tool_use block containing the tool name and structured input.
1. Validate that input against the schema. If it fails, return an error message to the model and let it retry — never run a half-valid call.
1. If it passes, run the matching function and send the result back as the next message.

## Milestone 2

Define three tools — read_file, list_dir and search — and a small dispatcher that validates the model's chosen call and routes it. You don't have to implement the tools for real yet (that's the next module); returning a stub result is enough to see the model pick tools and pass typed arguments.

### Key takeaways

- A tool = name + description (for the model) + input schema (for your validator).
- The description quality is the single biggest lever on whether tool calls succeed.
- Validate, then run. Reject or repair anything that doesn't match.
