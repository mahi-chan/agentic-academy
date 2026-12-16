---
title: "Packaging and connecting to hosts"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Package the server with pyproject.toml so it installs as a command"
  - "Prove the installed command works the way a host will start it"
  - "Connect the server to a desktop host and avoid the stdout mistake that breaks stdio"
resources:
  - title: "Connect to local MCP servers"
    url: "https://modelcontextprotocol.io/docs/2026-07-28/develop/connect-local-servers"
    type: documentation
    source: "Model Context Protocol"
    note: "How desktop hosts find and start local servers from a config file."
  - title: "Writing your pyproject.toml"
    url: "https://packaging.python.org/en/latest/guides/writing-pyproject-toml/"
    type: documentation
    source: "Python Packaging User Guide"
    note: "Project metadata, dependencies, optional extras and console scripts."
quiz:
  - question: "Why does server.main() print the seeding report to stderr?"
    options:
      - "Under stdio, stdout carries the protocol's JSON messages, so any other text there corrupts them"
      - "Because stderr is faster than stdout"
      - "Because desktop hosts hide stdout from the user"
    answer: 0
    explanation: "The client reads stdout line by line as JSON-RPC. A stray 'articles 10' line is not valid JSON, so the client logs a parse error. Logs and reports belong on stderr."
  - question: "What does the [project.scripts] entry deskmate-server = \"server:main\" do?"
    options:
      - "Installing the package creates a deskmate-server command that calls main() in server.py"
      - "It runs the server every time Python starts"
      - "It uploads the server to PyPI"
    answer: 0
    explanation: "pip writes a small launcher into the environment's bin folder. A host then only needs the command name, not the path to your source file."
exercises:
  - title: "Write the host config by hand"
    prompt: |
      Desktop hosts that support local MCP servers read a JSON file with an `mcpServers` object.
      Write the entry that starts the installed `deskmate-server` command with its database in a
      fixed folder of your choice. Then explain in one sentence why the command should be given as
      a full path.
    hint: "Each server has a command, optional args and an optional env object. `which deskmate-server` prints the full path."
    solution: |
      ```json
      {
        "mcpServers": {
          "deskmate": {
            "command": "/home/you/venvs/deskmate/bin/deskmate-server",
            "args": [],
            "env": {"DESKMATE_DB": "/home/you/deskmate/desk.db"}
          }
        }
      }
      ```
      A desktop app does not load your shell profile or activate your virtual environment, so a bare
      command name may not be found; the full path always is.
---

## From a script to a command

So far you have started DeskMate with `python server.py`. That works on your machine, in your
folder, with your virtual environment active. A host has none of that. It starts a process from a
command line in its config, from its own working folder, with a bare environment. Packaging closes
that gap: once installed, the server is a command with a known name and its dependencies in place.

## pyproject.toml

Save this next to `server.py` and `seed.py`:

```toml title="pyproject.toml"
[project]
name = "deskmate"
version = "0.1.0"
description = "A helpdesk MCP server over SQLite"
requires-python = ">=3.10"
dependencies = ["mcp[cli]>=2.3"]

[project.optional-dependencies]
agent = ["anthropic>=2"]
test = ["pytest", "anyio"]

[project.scripts]
deskmate-server = "server:main"

[build-system]
requires = ["setuptools>=69"]
build-backend = "setuptools.build_meta"

[tool.setuptools]
py-modules = ["server", "seed"]
```

Four parts matter:

- **dependencies** lists only what the server needs to run: `mcp[cli]`. The `[cli]` extra adds the `mcp` command used for the Inspector and for installing into a desktop app.
- **optional-dependencies** keeps the rest separate. `pip install -e ".[agent,test]"` adds the Anthropic SDK and pytest for development; a host that only runs the server never downloads them.
- **scripts** creates the `deskmate-server` command, which calls `main()` in `server.py`.
- **py-modules** tells setuptools that the package is two plain modules, not a folder.

`main()` is small but does real work. It seeds the database if the file in `DESKMATE_DB` does not
exist yet, then runs the server over stdio. That way a brand-new install works on first launch.

Install it in editable mode while developing, so changes to `server.py` take effect without
reinstalling:

```bash
pip install -e .
```

## Check it the way a host will

Do not assume the command works because `pip` finished. `check_installed.py` finds the command on
the PATH and starts it as a host would: as a stdio subprocess, from a different folder, with a fresh
database path in its environment.

```python title="check_installed.py"
"""Start the installed deskmate-server command the way a desktop host would, from another folder."""
import asyncio
import os
import shutil
import tempfile

from mcp import Client, StdioServerParameters


async def main() -> None:
    command = shutil.which("deskmate-server")
    db = os.path.join(tempfile.mkdtemp(), "desk.db")
    params = StdioServerParameters(command=command, env={"DESKMATE_DB": db})
    async with Client(params) as client:
        tools = [t.name for t in (await client.list_tools()).tools]
        open_now = (await client.call_tool("list_open_tickets", {})).structured_content["result"]
    print("command found:", os.path.basename(command))
    print("tools:", ", ".join(tools))
    print("open tickets in a fresh database:", len(open_now))
    print("database created:", os.path.exists(db))


asyncio.run(main())
```

```text title="output"
command found: deskmate-server
tools: search_articles, get_ticket, list_open_tickets, create_ticket, resolve_ticket
open tickets in a fresh database: 7
database created: True
```

All five tools answered, the fresh database was created and seeded with seven open tickets, and
nothing depended on the current folder.

## The stdout mistake

An early version of `main()` called the seeder with its default output, which is stdout. Under
stdio that is fatal in a quiet way. stdout is the protocol channel: the client reads it line by line
and parses each line as a JSON-RPC message. The seeder's first line was "articles 10", and the
client logged this:

```text title="output"
pydantic_core._pydantic_core.ValidationError: 1 validation error for union[JSONRPCRequest,JSONRPCNotification,JSONRPCResponse,JSONRPCError]
  Invalid JSON: expected value at line 1 column 1 [type=json_invalid, input_value='articles 10', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/json_invalid
```

The SDK client survived and carried on, but a stricter host might drop the connection, and the
error message does not mention your print statement at all. The fix is one argument, `out=sys.stderr`,
and the rule is general: in a stdio server, every log line, progress report and debug print goes to
stderr. The logging setup at the top of `server.py` already sends logs there.

## Connecting to hosts

Each host has its own way to register a local server, but they all need the same three things: a
command, its arguments and its environment.

- **Claude desktop app.** `mcp install server.py` adds an entry to the app's config file for you. Run `mcp install --help` to see its options, such as `--env-var DESKMATE_DB=...` and `--with-editable .`. It starts the server through `uv`, so install `uv` first. You can also write the entry by hand, as in the exercise. Restart the app after changing the file.
- **Claude Code.** `claude mcp add` registers a server from the terminal; the command to run goes after `--`. Options change between versions, so check `claude mcp add --help` before you copy an example.
- **Your own agent.** You already have one: the loop from module 4 accepts `StdioServerParameters` with the installed command.

When a host shows no tools, check in this order: does the command path exist, does it start by hand,
does anything print to stdout, and does the host's log show an error from the server's stderr.

## What you built

DeskMate is now a real MCP server: tools with honest annotations, readable errors, resources and a
prompt, two transports with scoped tokens, an agent loop with an approval gate, a test suite, and a
package that installs as one command. The capstone asks you to extend it with your own data.
