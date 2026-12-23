---
title: "Writing an agent loop"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Turn an MCP tool listing into the tool definitions a model API expects"
  - "Write the loop that sends tool calls to the server and results back to the model"
  - "Gate destructive tools behind an approval step and test the loop without a real model"
resources:
  - title: "Building effective agents"
    url: "https://www.anthropic.com/research/building-effective-agents"
    type: article
    source: "Anthropic"
    note: "When to use workflows and when to use agents, and the patterns between them."
  - title: "How to implement tool use"
    url: "https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools"
    type: documentation
    source: "Anthropic"
    note: "The tool_use and tool_result message format that the loop in this lesson follows."
videos:
  - youtubeId: "8wNTVbiQKm0"
    title: "Build a Claude Agent Loop with a Hard Cost Cap in Python"
    channel: "The AI Pulse"
quiz:
  - question: "When the model asks for three tools in one reply, how should the loop send the results back?"
    options:
      - "All three tool_result blocks in one user message, each with the matching tool_use_id"
      - "One user message per result, in any order"
      - "Only the last result, since it is the newest"
    answer: 0
    explanation: "Results for one turn go back together in a single message, each matched to its call by id."
  - question: "What is the point of the ScriptedModel?"
    options:
      - "It replays fixed replies so the loop, the server and the approval gate can be tested quickly, for free and with the same result every time"
      - "It is a smaller model that runs on a laptop"
      - "It records a real model's answers for later billing"
    answer: 0
    explanation: "A stand-in model makes the host code testable. The real model is plugged in through the same respond() method in the next lesson."
---

So far you have looked at DeskMate from a client that you drove by hand. A host does the same
thing, except that a model decides which tools to call. In this lesson you write that host part: an
agent loop that connects a model to any MCP server. The loop itself is under fifty lines, and it is the core of
every agent framework you will meet.

## The shape of the loop

The loop repeats four steps until the model stops asking for tools:

1. Send the conversation and the tool definitions to the model.
2. If the reply asks for tools, run each call against the MCP server.
3. Append the model's reply and the tool results to the conversation.
4. Go back to step 1. If the reply is a plain answer, return it.

Two more rules make it safe. A step limit stops a model that keeps calling tools forever. And an
approval check runs before any tool the server marked as destructive.

## The code

Save this as `agent.py`:

```python title="agent.py"
"""A small agent loop: a model picks DeskMate tools, the loop runs them over MCP."""
import asyncio
import io
import json
from typing import Callable, Protocol

from mcp import Client


class Model(Protocol):
    def respond(self, system: str, messages: list[dict], tools: list[dict]) -> dict: ...


async def tools_for_model(client: Client) -> tuple[list[dict], set[str]]:
    """Turn MCP tool listings into the tool format the Messages API expects."""
    listed = (await client.list_tools()).tools
    tools = [{"name": t.name, "description": t.description or "", "input_schema": t.input_schema} for t in listed]
    risky = {t.name for t in listed if t.annotations and t.annotations.destructive_hint}
    return tools, risky


async def run_agent(
    model: Model,
    client: Client,
    task: str,
    approve: Callable[[str, dict], bool],
    max_steps: int = 8,
    verbose: bool = True,
) -> str:
    system = client.instructions or "You are a helpdesk assistant."
    tools, risky = await tools_for_model(client)
    messages: list[dict] = [{"role": "user", "content": task}]
    for step in range(1, max_steps + 1):
        reply = model.respond(system, messages, tools)
        messages.append({"role": "assistant", "content": reply["content"]})
        if reply["stop_reason"] != "tool_use":
            return "".join(b["text"] for b in reply["content"] if b["type"] == "text")
        results = []
        for block in reply["content"]:
            if block["type"] != "tool_use":
                continue
            name, args = block["name"], block["input"]
            if name in risky and not approve(name, args):
                text, is_error = "The user declined this action. Do not retry it.", True
            else:
                out = await client.call_tool(name, args)
                text = "\n".join(c.text for c in out.content if c.type == "text")
                is_error = bool(out.is_error)
            if verbose:
                print(f"step {step}: {name}({json.dumps(args)}) -> error={is_error}: {" ".join(text.split())[:80]}")
            results.append({"type": "tool_result", "tool_use_id": block["id"], "content": text, "is_error": is_error})
        # every result for this turn goes back in one user message
        messages.append({"role": "user", "content": results})
    return "Stopped: step limit reached."


class ScriptedModel:
    """A stand-in model for tests: replays a fixed list of replies and records what it saw."""

    def __init__(self, replies: list[dict]):
        self.replies = list(replies)
        self.seen: list[list[dict]] = []

    def respond(self, system: str, messages: list[dict], tools: list[dict]) -> dict:
        self.seen.append(json.loads(json.dumps(messages, default=str)))
        return self.replies.pop(0)


def tool_use(id_: str, name: str, args: dict, say: str = "") -> dict:
    content = ([{"type": "text", "text": say}] if say else []) + [
        {"type": "tool_use", "id": id_, "name": name, "input": args}
    ]
    return {"stop_reason": "tool_use", "content": content}


def final(text: str) -> dict:
    return {"stop_reason": "end_turn", "content": [{"type": "text", "text": text}]}


SCRIPT = [
    tool_use("t1", "get_ticket", {"ticket_id": 2}, "Let me read the ticket."),
    tool_use("t2", "search_articles", {"query": "vpn drops home router"}),
    tool_use("t3", "resolve_ticket", {"ticket_id": 2, "note": "Sent the vpn-slow article: switch to TCP mode."}),
    final("Ticket 2 matches the 'VPN is slow or drops' article: switch the client to TCP mode."),
]


async def main() -> None:
    import seed
    from server import mcp

    for label, decision in (("1. User says no to resolving", False), ("2. User approves", True)):
        seed.main(out=io.StringIO())  # fresh database for each run, quietly
        print(label)
        model = ScriptedModel(SCRIPT)
        async with Client(mcp) as client:
            answer = await run_agent(model, client, "Ticket 2: find the fix and close it.", lambda n, a: decision)
            status = (await client.call_tool("get_ticket", {"ticket_id": 2})).structured_content["status"]
        print("answer:", answer)
        print("ticket 2 status:", status)
        print("model calls:", len(model.seen), "| messages in last call:", len(model.seen[-1]))
        print()


if __name__ == "__main__":
    asyncio.run(main())
```

### From MCP tools to model tools

`tools_for_model` lists the server's tools and reshapes each one into a dictionary with `name`,
`description` and `input_schema`, which is the format the Messages API uses. The schema passes
through unchanged, because both sides use JSON Schema. It also collects the names of tools whose
annotations say `destructive_hint`. This is the payoff for declaring annotations in module 2: the
host can decide what needs approval without a hard-coded list.

The system prompt comes from `client.instructions`, the text the server sent when it connected. A
server that serves many hosts can put its ground rules there once.

### Running the calls

The model's reply is a list of content blocks. Text blocks are the model talking; `tool_use` blocks
are requests, each with an id, a tool name and arguments. For each request the loop either asks
`approve` or goes straight to `client.call_tool`. The result's text content and `is_error` flag go
into a `tool_result` block with the same id. All results for a turn go back together in one user
message.

A declined call is not an exception. It is a result with `is_error: True` and a clear sentence,
"The user declined this action. Do not retry it.", so the model can tell the user what happened.
This matches how real hosts work: the model is told no and carries on.

### A model you control

`Model` is a protocol with one method, `respond`. Anything with that method can drive the loop.
`ScriptedModel` is the simplest possible one: it replays a list of replies and records every
conversation it was sent. With it you can test the loop with no network, no cost and the same
answer every time. The helpers `tool_use` and `final` build replies in the same shape the real API
returns.

## Run it

The script runs the same four-step scenario twice. The model reads ticket 2, searches the knowledge
base, tries to resolve the ticket, then answers. The first time the user says no; the second time
they approve.

```text title="output"
1. User says no to resolving
step 1: get_ticket({"ticket_id": 2}) -> error=False: { "id": 2, "title": "VPN drops every five minutes at home", "category": "network
step 2: search_articles({"query": "vpn drops home router"}) -> error=False: { "slug": "vpn-slow", "title": "VPN is slow or drops", "category": "network", "s
step 3: resolve_ticket({"ticket_id": 2, "note": "Sent the vpn-slow article: switch to TCP mode."}) -> error=True: The user declined this action. Do not retry it.
answer: Ticket 2 matches the 'VPN is slow or drops' article: switch the client to TCP mode.
ticket 2 status: open
model calls: 4 | messages in last call: 7

2. User approves
step 1: get_ticket({"ticket_id": 2}) -> error=False: { "id": 2, "title": "VPN drops every five minutes at home", "category": "network
step 2: search_articles({"query": "vpn drops home router"}) -> error=False: { "slug": "vpn-slow", "title": "VPN is slow or drops", "category": "network", "s
step 3: resolve_ticket({"ticket_id": 2, "note": "Sent the vpn-slow article: switch to TCP mode."}) -> error=False: { "id": 2, "title": "VPN drops every five minutes at home", "category": "network
answer: Ticket 2 matches the 'VPN is slow or drops' article: switch the client to TCP mode.
ticket 2 status: resolved
model calls: 4 | messages in last call: 7
```

Read the two runs side by side. The first three steps are identical, because they are read-only
and need no approval. At step 3 the first run returns the decline as an error, and the ticket stays
open; in the second run the server resolves it. The last line shows the conversation grew to seven
messages: the task, then three pairs of model reply and tool results, which is what the model would
have to read on its final call. Long agent runs grow like this every turn, which is why tools should
return short results.

## Design choices worth copying

**Approve by annotation, not by name.** New destructive tools are covered the moment a server adds
them, without changing the host.

**Errors are data.** Tool errors, validation errors and declines all reach the model as results.
The loop only raises for problems that make the run meaningless, such as losing the connection.

**Cap the steps.** Eight steps is plenty for DeskMate. A cap protects you from a model that loops
on a failing tool and from runaway costs. Production hosts usually cap tokens and time as well.

**Keep the host in charge.** The model proposes; the loop decides. Everything that reaches another
system goes through one place, `run_agent`, which is where you add logging, rate limits and policy.

## What is missing

This loop is deliberately small. It does not stream responses, run calls in parallel, compact long
conversations or retry on network errors. Libraries add those, and Anthropic's SDK has a tool runner
that writes the loop for you. Writing it once yourself is still worth it, because when an agent
misbehaves you will know exactly where to look. In the next lesson you plug in a real model.
