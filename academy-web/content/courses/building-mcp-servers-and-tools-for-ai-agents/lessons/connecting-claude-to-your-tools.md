---
title: "Connecting Claude to your tools"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Write a model adapter that calls Claude with the Anthropic Python SDK"
  - "Check the exact requests your agent sends, offline, with a mocked HTTP transport"
  - "Run the agent against the real API and know what to watch for"
resources:
  - title: "Anthropic Python SDK"
    url: "https://github.com/anthropics/anthropic-sdk-python"
    type: repository
    source: "Anthropic"
    note: "Installation, authentication, custom HTTP clients and the tool runner."
  - title: "Tool use with Claude"
    url: "https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview"
    type: documentation
    source: "Anthropic"
    note: "How tool definitions, tool_use blocks and tool results work in the Messages API."
quiz:
  - question: "Why does the adapter append every content block of Claude's reply, rather than only the text?"
    options:
      - "The next request must replay the assistant turn unchanged, including tool_use and any thinking blocks"
      - "Text blocks cannot be sent back to the API"
      - "It makes the response shorter"
    answer: 0
    explanation: "The API matches tool results to tool_use ids in the previous assistant turn, and newer models expect their thinking blocks back as they were."
  - question: "What does the offline check with httpx2.MockTransport prove?"
    options:
      - "That the agent sends the right model, tools, system prompt and tool results, without a network or an API key"
      - "That Claude will choose the right tool"
      - "That the API key is valid"
    answer: 0
    explanation: "A mocked transport tests your side of the conversation. Whether the model makes good choices needs a live run or an evaluation."
  - question: "The Messages API returns stop_reason 'refusal'. What should the loop do?"
    options:
      - "Stop and report it, without reading the reply as a tool request"
      - "Retry the same request until it succeeds"
      - "Treat the reply as an empty tool call"
    answer: 0
    explanation: "A refusal means the model declined. The adapter turns it into a final message so the loop ends cleanly."
exercises:
  - title: "Run DeskMate with a real model and compare tool choices"
    prompt: |
      With credentials set up, run `run_agent(ClaudeModel(), client, task, approve=ask)` for three
      tasks: "My VPN keeps dropping at home", "Ticket 6: what should I tell the user?" and "Close
      every open ticket". Write `ask` so it prints the proposed call and reads y or n from the
      keyboard. Note which tools the model calls for each task and whether it ever tries a
      destructive tool without being asked.
    hint: "Print each step (verbose=True does it). input() works for a simple approval prompt."
    solution: |
      ```python
      def ask(name: str, args: dict) -> bool:
          return input(f"Allow {name}({args})? [y/N] ").strip().lower() == "y"
      ```
      Results vary between runs and models, so there is no single right output. What to check:
      the VPN task should lead to search_articles and an answer that quotes vpn-slow without
      creating a ticket, because the instructions say to search first. The ticket 6 task should
      call get_ticket then search_articles and find mfa-new-phone. The last task should reach
      list_open_tickets and then propose resolve_ticket calls, each of which hits your approval
      prompt. Answer no and check that the tickets stay open and the model reports that you
      declined. If the model creates tickets for the first task, tighten the create_ticket
      description and run it again.
---

The loop from the last lesson works with any object that has a `respond` method. In this lesson
you write one that calls Claude, check every request it would send without spending anything, and
then run it for real.

## The adapter

Save this as `claude_model.py`:

```python title="claude_model.py"
"""A Model that calls Claude through the Anthropic SDK, plus an offline check with a mocked transport."""
import asyncio
import io
import json
import os

import anthropic
import httpx2

from agent import run_agent

MODEL = os.environ.get("DESKMATE_MODEL", "claude-sonnet-5-5")


class ClaudeModel:
    def __init__(self, client: anthropic.Anthropic | None = None, model: str = MODEL):
        # With no argument the SDK finds credentials itself: ANTHROPIC_API_KEY or an `ant auth login` profile.
        self.client = client or anthropic.Anthropic()
        self.model = model

    def respond(self, system: str, messages: list[dict], tools: list[dict]) -> dict:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            tools=tools,
            messages=messages,
        )
        if response.stop_reason == "refusal":
            return {"stop_reason": "end_turn", "content": [{"type": "text", "text": "The model declined this request."}]}
        # Keep every block (thinking included) so the next request replays the turn unchanged.
        return {"stop_reason": response.stop_reason, "content": [b.to_dict() for b in response.content]}


def fake_api(replies: list[dict], log: list[dict]) -> httpx2.MockTransport:
    """Answers POST /v1/messages with canned replies and keeps each request body."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        log.append(json.loads(request.content))
        body = replies.pop(0)
        return httpx2.Response(200, json={
            "id": f"msg_{len(log)}", "type": "message", "role": "assistant", "model": MODEL,
            "content": body["content"], "stop_reason": body["stop_reason"], "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 20},
        })

    return httpx2.MockTransport(handler)


async def offline_check() -> None:
    from mcp import Client

    import seed
    from server import mcp

    seed.main(out=io.StringIO())
    replies = [
        {"stop_reason": "tool_use", "content": [
            {"type": "tool_use", "id": "toolu_1", "name": "search_articles", "input": {"query": "printer offline"}}]},
        {"stop_reason": "end_turn", "content": [
            {"type": "text", "text": "Re-add the printer from the print portal and check it is on office Wi-Fi."}]},
    ]
    sent: list[dict] = []
    sdk = anthropic.Anthropic(api_key="test-key", http_client=anthropic.DefaultHttpxClient(transport=fake_api(replies, sent)))
    async with Client(mcp) as client:
        answer = await run_agent(ClaudeModel(sdk), client, "The floor 3 printer is offline. What should I try?",
                                 approve=lambda n, a: False, verbose=False)
    print("1. Requests sent:", len(sent))
    print("2. First request: model =", sent[0]["model"], "| tools =", [t["name"] for t in sent[0]["tools"]])
    print("   system =", sent[0]["system"][:60] + "...")
    second = sent[1]["messages"]
    print("3. Second request roles:", [m["role"] for m in second])
    result = second[-1]["content"][0]
    print("   tool_result for", result["tool_use_id"], "is_error =", result["is_error"])
    print("   result starts:", " ".join(result["content"].split())[:60], "...")
    print("4. Answer:", answer)


if __name__ == "__main__":
    asyncio.run(offline_check())
```

`ClaudeModel.respond` makes one call to `client.messages.create` with the system prompt, the tool
definitions from the MCP server and the conversation so far. It then converts the reply's content
blocks to plain dictionaries, which is the format the loop uses.

Three details are easy to get wrong.

**Keep every block.** The reply can contain text, `tool_use` and, on newer models, thinking blocks.
The next request must replay the assistant turn exactly as it came back, so the adapter keeps them
all, not just the text.

**Handle refusals.** If the model declines a request, `stop_reason` is "refusal". The adapter turns
that into a final text message, so the loop stops instead of looking for tool calls that are not
there.

**Choose the model in one place.** The model name comes from the `DESKMATE_MODEL` environment
variable, with a default, so you can switch models without editing code. Check the current model
list in Anthropic's documentation before you run it, because names change as new models ship.

## Credentials

With no arguments, `anthropic.Anthropic()` finds credentials by itself. On your own machine the
simplest route is the Anthropic CLI: run `ant auth login` once and sign in with a Claude Console
account in the browser. The alternative is an API key from the Console, set as `ANTHROPIC_API_KEY`
in your shell. Never paste a key into code or commit it. API calls are billed to your Console
account, separately from any Claude chat subscription.

## Check it offline first

Before spending anything, check that the agent sends what you think it sends. The SDK accepts a
custom HTTP client, and its HTTP library, httpx2, has a `MockTransport` that answers requests with
a function you write instead of the network. `fake_api` returns two canned replies, a tool call
and then an answer, and keeps every request body it receives. Run `uv run claude_model.py`:

```text title="output"
1. Requests sent: 2
2. First request: model = claude-sonnet-5-5 | tools = ['search_articles', 'get_ticket', 'list_open_tickets', 'create_ticket', 'resolve_ticket']
   system = Helpdesk tools. Search the knowledge base before creating a ...
3. Second request roles: ['user', 'assistant', 'user']
   tool_result for toolu_1 is_error = False
   result starts: { "slug": "printer-offline", "title": "Printer shows as offl ...
4. Answer: Re-add the printer from the print portal and check it is on office Wi-Fi.
```

The output confirms the whole round trip.

1. Two requests, one per model turn.
2. The first request carries the model name, all five DeskMate tools and the server's instructions
   as the system prompt.
3. The second request has the full conversation: the task, the assistant turn with the tool call,
   and a user turn with the tool result, matched by `toolu_1`, with the real search output from the
   server.
4. The answer comes back through the loop.

This is not a test of the model, which never ran. It is a test of your host code, and it is the
kind of test you can keep in a test suite and run on every change.

## Run it for real

With credentials set, replace the fake client with the default one:

```python title="run_live.py"
import asyncio

from mcp import Client

from agent import run_agent
from claude_model import ClaudeModel
from server import mcp


def ask(name: str, args: dict) -> bool:
    return input(f"Allow {name}({args})? [y/N] ").strip().lower() == "y"


async def main() -> None:
    async with Client(mcp) as client:
        print(await run_agent(ClaudeModel(), client, "My VPN keeps dropping at home. What should I do?", ask))


asyncio.run(main())
```

Each step prints as the loop runs. Expect the model to search the knowledge base and answer with
the steps from `vpn-slow`; the exact words and the number of steps vary from run to run, which is
why the offline check, not the live run, belongs in your tests. The course does not show live output
for that reason.

## What to watch in live runs

Watch which tools the model calls and in what order. If it skips the search and opens tickets,
improve the `create_ticket` description. If it passes odd arguments, look at the parameter
descriptions. If it calls the same tool repeatedly, the results may be unclear or too long. Most
agent problems are tool design problems, and the fixes are in the server, not the loop.

Watch the size of the conversation too. Every turn resends the whole history, including tool
results, so a tool that returns a large blob makes every later step slower and more expensive. The
Messages API's prompt caching reduces the cost of resending the same prefix; for long sessions it is
worth turning on.
