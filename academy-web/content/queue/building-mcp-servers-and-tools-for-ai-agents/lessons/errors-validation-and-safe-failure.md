---
title: "Errors, validation and safe failure"
type: handsOn
estimatedMinutes: 45
objectives:
  - "Tell expected errors (ToolError) from crashes and know what the model sees for each"
  - "Read the validation errors the SDK produces from your schema"
  - "Write error messages that help a model recover on its next call"
resources:
  - title: "MCP tools specification: error handling"
    url: "https://modelcontextprotocol.io/specification/2026-07-28/server/tools"
    type: documentation
    source: "Model Context Protocol"
    note: "The difference between protocol errors and tool results with isError set."
  - title: "pydantic: validation errors"
    url: "https://pydantic.dev/docs/validation/latest/errors/validation_errors/"
    type: documentation
    source: "pydantic"
    note: "Every error type that appears in the SDK's argument validation messages."
quiz:
  - question: "A tool raises sqlite3.OperationalError because the database file is missing. What does the model see?"
    options:
      - "Only 'Error executing tool get_ticket'; the details are logged on the server"
      - "The full traceback, including the file path"
      - "Nothing; the call hangs until it times out"
    answer: 0
    explanation: "Any exception other than ToolError, ResourceError or a protocol error counts as a crash. The SDK hides its message from the client, which keeps paths and secrets out of the model's context."
  - question: "Which message helps a model recover best after it asks for ticket 99, which does not exist?"
    options:
      - "No ticket 99. Use list_open_tickets to see valid numbers."
      - "Error 404"
      - "KeyError: 99"
    answer: 0
    explanation: "A good tool error says what was wrong and what to do next, in words the model can act on."
  - question: "Why is a failed tool call returned as a result with is_error set rather than as a protocol error?"
    options:
      - "So the model can read it and try again; protocol errors are for broken requests like an unknown method"
      - "Because JSON-RPC has no error responses"
      - "So that the host never shows it to anyone"
    answer: 0
    explanation: "Tool failures are part of the conversation: the model sees them and adjusts. Protocol errors signal that the exchange itself went wrong."
exercises:
  - title: "Make search_articles fail helpfully on an unknown category"
    prompt: |
      Add an optional `category: Category | None = None` filter to `search_articles`. Then add a
      case to `errors.py` that passes "printers" and look at the message. Is it good enough for a
      model to fix its call, or would you add anything?
    hint: "Because the type is a Literal, you do not need any new checking code."
    solution: |
      Filter the rows with `if category and row["category"] != category: continue`, or add a
      WHERE clause. Passing "printers" returns `is_error: True` with the pydantic message "Input
      should be 'account', 'network', 'hardware', 'access', 'email' or 'software'", which lists
      every valid value. That is enough for a model to correct itself, so no extra code is needed.
      The one improvement worth making is in the description: say that "printer problems" belong
      to the hardware category, so the model picks the right value the first time.
---

Tools fail. Users ask for tickets that do not exist, models pass arguments of the wrong type, and
databases go missing. What matters is what the model sees when it happens, because the model is the
one that has to decide what to do next. This lesson runs DeskMate through seven failures and reads
the results.

## Two kinds of failure

The 2.x SDK draws one clear line.

- **Expected failures** are ones you saw coming, like an unknown ticket number. Raise `ToolError`
  with a message for the model. The call returns `is_error: True` with your message, and the server
  logs it at INFO level without a traceback.
- **Crashes** are anything else: a bug, a missing file, a network timeout. The SDK catches the
  exception, logs the full traceback at ERROR level, and returns `is_error: True` with only
  "Error executing tool" and the tool's name.

The SDK also produces errors of its own. Arguments that fail the schema return a validation message,
and a call to a tool that does not exist returns "Unknown tool". Neither reaches your function.

Hiding crash details is a safety feature. A traceback can contain file paths, connection strings or
data from other users, and anything in a tool result ends up in the model's context and possibly in
front of the user. If you want the model to know something about a failure, say it on purpose with
`ToolError`.

## Run the failures

`errors.py` calls DeskMate with six bad requests, then breaks the database on purpose by swapping
the `db` function for one that raises, to show a crash:

```python title="errors.py"
"""What a model sees when a tool call goes wrong."""
import asyncio

from mcp import Client

from server import mcp

CASES = [
    ("1. Unknown ticket (ToolError)", "get_ticket", {"ticket_id": 99}),
    ("2. Bad argument (schema)", "get_ticket", {"ticket_id": 0}),
    ("3. Wrong category (Literal)", "list_open_tickets", {"category": "printers"}),
    ("4. Bad email (pattern)", "create_ticket",
     {"title": "Monitor flickers", "category": "hardware", "requester": "not-an-email"}),
    ("5. Query too vague (ToolError)", "search_articles", {"query": "it is on"}),
    ("6. Unknown tool", "delete_everything", {}),
]


async def main() -> None:
    async with Client(mcp) as client:
        for label, name, args in CASES:
            result = await client.call_tool(name, args)
            text = result.content[0].text if result.content else ""
            print(label)
            print("is_error:", result.is_error)
            print(text.strip()[:300])
            print()


asyncio.run(main())


async def crash() -> None:
    """A bug inside the tool: the database file is missing."""
    import sqlite3

    import server

    def broken():
        raise sqlite3.OperationalError("unable to open database file /srv/deskmate.db")

    original, server.db = server.db, broken
    try:
        async with Client(mcp) as client:
            result = await client.call_tool("get_ticket", {"ticket_id": 1})
            print("7. Crash inside the tool (any other exception)")
            print("is_error:", result.is_error)
            print(result.content[0].text)
    finally:
        server.db = original


asyncio.run(crash())
```

Run `uv run errors.py 2>server.log`, which keeps the server's log lines in a file:

```text title="output"
1. Unknown ticket (ToolError)
is_error: True
Error executing tool get_ticket: No ticket 99. Use list_open_tickets to see valid numbers.

2. Bad argument (schema)
is_error: True
Error executing tool get_ticket: 1 validation error for get_ticketArguments
ticket_id
  Input should be greater than or equal to 1 [type=greater_than_equal, input_value=0, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/greater_than_equal

3. Wrong category (Literal)
is_error: True
Error executing tool list_open_tickets: 1 validation error for list_open_ticketsArguments
category
  Input should be 'account', 'network', 'hardware', 'access', 'email' or 'software' [type=literal_error, input_value='printers', input_type=str]
    For further information visit https://errors.pydanti

4. Bad email (pattern)
is_error: True
Error executing tool create_ticket: 1 validation error for create_ticketArguments
requester
  String should match pattern '^[^@\s]+@[^@\s]+\.[a-z]{2,}$' [type=string_pattern_mismatch, input_value='not-an-email', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/str

5. Query too vague (ToolError)
is_error: True
Error executing tool search_articles: The query needs at least one word of three or more letters.

6. Unknown tool
is_error: True
Unknown tool: delete_everything

7. Crash inside the tool (any other exception)
is_error: True
Error executing tool get_ticket
```

Go through them in order.

1. The unknown ticket is a `ToolError`, so the model gets the whole sentence, including the hint to
   call `list_open_tickets`. That hint is the most useful part: it turns a dead end into a next step.
2. Ticket 0 fails `Field(ge=1)`. The model sees the pydantic message, which names the argument, the
   rule and the value it sent.
3. "printers" is not in the `Category` literal, and the message lists all six valid values. Nobody
   wrote that message; it came free with the type.
4. The bad email fails the pattern. Regular expressions make poor error messages, so if models often
   get this wrong, add an example address to the parameter's description.
5. "it is on" has no word of three or more letters, so the tool's own check raises `ToolError`.
   Validation in the schema handles shape; checks in the function handle meaning.
6. A tool that does not exist is rejected by the SDK before anything runs.
7. The crash shows only "Error executing tool get_ticket". The path in the exception stays on the
   server. Open `server.log` and you will find the traceback there, which is where you want it.

## Writing messages for a model

A tool error is a message to the model, so write it like one. Say what was wrong, in terms of the
arguments the model sent. Say what to do instead: another tool, a valid range, an example. Keep it
to a sentence or two, because a long error pushes useful context out. Do not include secrets, stack
traces or other users' data. And keep errors stable: a model that learns "No ticket N" means "check
the list" will use that pattern again.

## Validation is your first line of defence

It is tempting to treat argument validation as a convenience. In an agent system it is a safety
boundary. The arguments come from a model, and the model's context may contain text written by
anyone who can file a ticket. Strict types, limits, enums and patterns mean that whatever the model
was talked into, the database only ever receives well-formed values. Module 5 builds on this with
approval gates and scopes, but the cheapest protection is a tight schema.

## Check the logs, too

The server logs every rejected call at INFO. In development, tail the log while you try a host; a
burst of "rejected arguments" for one tool usually means its description or schema is confusing the
model, and a clearer description fixes more than any amount of retry logic.
