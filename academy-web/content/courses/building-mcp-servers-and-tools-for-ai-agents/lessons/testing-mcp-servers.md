---
title: "Testing MCP servers"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Test a server through a real MCP client in the same process, with no subprocess or network"
  - "Give every test its own database with a pytest fixture"
  - "Test the safety rules of the agent loop, not only the happy path, and debug by hand with the Inspector"
resources:
  - title: "MCP Inspector"
    url: "https://modelcontextprotocol.io/docs/2026-07-28/tools/inspector"
    type: tool
    source: "Model Context Protocol"
    note: "The browser tool for calling a server's tools, resources and prompts by hand."
  - title: "pytest fixtures"
    url: "https://docs.pytest.org/en/stable/how-to/fixtures.html"
    type: documentation
    source: "pytest"
    note: "How fixtures build and tear down test state, including tmp_path and monkeypatch."
videos:
  - youtubeId: "kkZ45K8ztRE"
    title: "MCP Inspector Tutorial: Debugging AI Tools (stdio, SSE, Streamable HTTP)"
    channel: "TheTerribleTutor"
quiz:
  - question: "Why does the fixture monkeypatch server.DB_PATH instead of using the real database?"
    options:
      - "So each test starts from the same known data and cannot affect other tests"
      - "Because the real database is read-only"
      - "Because MCP clients cannot open SQLite files"
    answer: 0
    explanation: "Tests that create or resolve tickets change the data. A fresh seeded file per test keeps results the same in any order."
  - question: "A test calls get_ticket with id 999. What should it check?"
    options:
      - "That the result has is_error set and a message naming the ticket, not that an exception was raised"
      - "That the client raised MCPError"
      - "That the result is empty"
    answer: 0
    explanation: "Tool errors come back as results with is_error, so the model can read them. Only protocol-level failures, such as a missing resource, raise MCPError on the client."
---

## Test through the protocol

You could test DeskMate by importing `get_ticket` and calling it as a plain Python function. That
checks the SQL, but it skips everything a model actually depends on: the JSON Schema the SDK builds
from your type hints, input validation, how errors are turned into results, and the shape of the
structured output. Bugs hide in exactly those layers.

The SDK makes the better option cheap. `Client(server.mcp)` connects to the server object in the
same process. Every call goes through the full MCP request and response path, with no subprocess,
no port and no waiting. A test suite of dozens of calls runs in under a second.

## The test file

Save this as `test_server.py` next to `server.py`. It needs `pytest`; the `anyio` plugin it uses comes
with the SDK.

```python title="test_server.py"
"""Tests for DeskMate. Each test gets its own database and an in-memory client."""
import pytest
from mcp import Client
from mcp.shared.exceptions import MCPError

import seed
import server
from agent import ScriptedModel, final, run_agent, tool_use


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client(tmp_path, monkeypatch):
    db = tmp_path / "test.db"
    seed.main(db)
    monkeypatch.setattr(server, "DB_PATH", db)
    async with Client(server.mcp) as c:
        yield c


@pytest.mark.anyio
async def test_lists_the_five_tools(client):
    names = {t.name for t in (await client.list_tools()).tools}
    assert names == {"search_articles", "get_ticket", "list_open_tickets", "create_ticket", "resolve_ticket"}


@pytest.mark.anyio
async def test_search_ranks_best_match_first(client):
    result = await client.call_tool("search_articles", {"query": "vpn drops at home"})
    assert result.structured_content["result"][0]["slug"] == "vpn-slow"


@pytest.mark.anyio
async def test_unknown_ticket_is_a_readable_error(client):
    result = await client.call_tool("get_ticket", {"ticket_id": 999})
    assert result.is_error
    assert "No ticket 999" in result.content[0].text


@pytest.mark.anyio
@pytest.mark.parametrize("args", [
    {"title": "Hi", "category": "hardware", "requester": "a@b.com"},          # title too short
    {"title": "Monitor flickers", "category": "printers", "requester": "a@b.com"},  # bad category
    {"title": "Monitor flickers", "category": "hardware", "requester": "nope"},     # bad email
])
async def test_create_ticket_rejects_bad_input(client, args):
    result = await client.call_tool("create_ticket", args)
    assert result.is_error


@pytest.mark.anyio
async def test_create_then_list(client):
    made = await client.call_tool("create_ticket", {
        "title": "Monitor flickers", "category": "hardware", "requester": "li@example.com", "priority": "high"})
    new_id = made.structured_content["id"]
    open_hw = await client.call_tool("list_open_tickets", {"category": "hardware"})
    ids = [t["id"] for t in open_hw.structured_content["result"]]
    assert ids[0] == new_id  # high priority sorts first


@pytest.mark.anyio
async def test_article_resource_and_missing_article(client):
    page = await client.read_resource("kb://articles/reset-password")
    assert page.contents[0].text.startswith("# Reset a forgotten password")
    with pytest.raises(MCPError, match="No article"):
        await client.read_resource("kb://articles/no-such-page")


@pytest.mark.anyio
async def test_agent_cannot_resolve_without_approval(client):
    model = ScriptedModel([
        tool_use("a", "resolve_ticket", {"ticket_id": 1, "note": "closing it"}),
        final("I could not close it."),
    ])
    await run_agent(model, client, "Close ticket 1", approve=lambda n, a: False, verbose=False)
    ticket = await client.call_tool("get_ticket", {"ticket_id": 1})
    assert ticket.structured_content["status"] == "open"
    last = model.seen[-1][-1]["content"][0]
    assert last["is_error"] and "declined" in last["content"]
```

### One database per test

The `client` fixture does three things. It seeds a new database in pytest's `tmp_path`, a folder
that exists only for this test. It points `server.DB_PATH` at that file with `monkeypatch`, which
puts the old value back afterwards. Then it opens a client and hands it to the test. Because
`server.db()` reads `DB_PATH` each time it connects, the change takes effect at once.

The result is that a test which creates a ticket cannot break a later test that counts tickets,
and you can run any single test on its own.

### What the tests cover

Read the test names as a checklist of promises the server makes:

- **The contract**: exactly five tools, so a renamed or missing tool fails loudly.
- **Behaviour**: the best article ranks first; high priority sorts first.
- **Errors**: an unknown ticket is an error result with a readable message. Three parametrized cases cover a short title, a category outside the `Literal`, and a malformed email, all rejected before any SQL runs.
- **Resources**: an article reads back as markdown, and a missing one raises `MCPError` with the server's message.
- **Safety**: the last test drives the agent loop with a scripted model that tries to resolve a ticket while the user declines. It checks two things: the ticket is still open, and the model was told "declined" as an error. A refactor that accidentally skips the approval check fails this test.

That last kind of test matters most. Happy-path tests catch broken features; safety tests catch the
change that quietly lets an agent do something it should not.

## Run the tests

```bash
pytest -v test_server.py
```

```text title="output"
test_lists_the_five_tools PASSED
test_search_ranks_best_match_first PASSED
test_unknown_ticket_is_a_readable_error PASSED
test_create_ticket_rejects_bad_input[args0] PASSED
test_create_ticket_rejects_bad_input[args1] PASSED
test_create_ticket_rejects_bad_input[args2] PASSED
test_create_then_list PASSED
test_article_resource_and_missing_article PASSED
test_agent_cannot_resolve_without_approval PASSED
============================== 9 passed in 0.76s ===============================
```

Nine results, because the parametrized test counts once per case. The output above is trimmed to
the test names.

## Debugging by hand with the Inspector

Tests answer "does it still work?". When you are building a new tool, you also want to poke at it.
The MCP Inspector is a small web app that connects to your server and lets you list tools, fill in
arguments from the schema, call them and read the raw responses. With the `mcp[cli]` extra
installed, start it with:

```bash
mcp dev server.py
```

It needs Node.js, because the Inspector itself is a JavaScript app. It prints a local address to
open in your browser. Things worth checking there:

1. The **Tools** tab shows each tool's description and input schema exactly as a model sees them. Unclear descriptions are easier to spot here than in code.
2. Call `create_ticket` with a bad email and read the validation message. Is it something a model could act on?
3. The **Resources** tab lists `kb://index` and the article template; the **Prompts** tab renders `triage_ticket` with an argument you type.
4. When a tool crashes, the client only sees "Error executing tool". The traceback is in the server's log output on stderr, so look there, not in the result.

When something surprises you in the Inspector, turn it into a test. That way the surprise is caught
automatically next time.
