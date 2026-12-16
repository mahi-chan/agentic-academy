---
title: "Resources: giving models context"
type: handsOn
estimatedMinutes: 40
objectives:
  - "Explain when data belongs in a resource rather than a tool"
  - "Register static resources and resource templates with URIs and MIME types"
  - "Read resources from a client and handle a missing one"
resources:
  - title: "MCP resources specification"
    url: "https://modelcontextprotocol.io/specification/2026-07-28/server/resources"
    type: documentation
    source: "Model Context Protocol"
    note: "resources/list, resource templates, reading, subscriptions and annotations."
  - title: "RFC 6570: URI Template"
    url: "https://www.rfc-editor.org/rfc/rfc6570"
    type: documentation
    source: "IETF"
    note: "The syntax behind templates such as kb://articles/{slug}."
videos:
  - youtubeId: "1LLouZ9Sr7k"
    title: "MCP Server Explained: Build and Use Tools, Resources, and Prompts"
    channel: "Core Concept Learning"
quiz:
  - question: "Which of these fits best as a resource rather than a tool?"
    options:
      - "The text of a knowledge base article, addressed by its slug"
      - "Opening a new ticket"
      - "Searching articles by keywords"
    answer: 0
    explanation: "Resources are read-only context the application can fetch by URI. Actions and searches with arguments are tools."
  - question: "What does the {slug} in kb://articles/{slug} make the resource?"
    options:
      - "A template: the client fills in the slug, and the SDK passes it to the function as an argument"
      - "A wildcard that returns every article at once"
      - "A placeholder that must be replaced in the server's source before it runs"
    answer: 0
    explanation: "A URI with parameters is listed under resources/templates. Reading kb://articles/vpn-slow calls article(slug='vpn-slow')."
---

Tools let a model act. Resources let an application hand the model something to read. The
difference sounds small, but it changes who is in control, and getting it right makes both the
server and the host simpler.

## Who controls what

A tool is model-controlled: the model decides to call it. A resource is application-controlled:
the host decides when to read it and what to do with it. A desktop app might show resources in an
attachment menu, so a user can pick "VPN is slow or drops" and add it to the conversation. An agent
might read `kb://index` at the start of every session so the model knows what articles exist. An
IDE might read a resource for the file the user has open. None of these need the model to make a
decision first.

Use a resource for data that is read-only, has a stable address and is useful as background: a
document, a schema, a configuration file, a record. Use a tool when the model needs to choose
arguments, when the work has side effects, or when the result depends on a query. DeskMate searches
with a tool, because search takes free-text arguments, and serves article bodies as resources,
because an article has a natural address.

Some hosts do not show resources at all, and some only offer them to the user, not the model. If an
agent must be able to fetch something by itself, it needs a tool. A common pattern is to offer
both: a resource for hosts that use them, and a thin tool that returns the same text.

## Static resources and templates

DeskMate has one of each:

```python title="server.py"
@mcp.resource("kb://articles/{slug}", mime_type="text/markdown")
def article(slug: str) -> str:
    """The full text of one knowledge base article."""
    with db() as con:
        row = con.execute("SELECT * FROM articles WHERE slug = ?", (slug,)).fetchone()
    if row is None:
        raise ResourceError(f"No article {slug!r}")
    return f"# {row['title']}\n\nCategory: {row['category']}\n\n{row['body']}\n"
```

```python title="server.py"
@mcp.resource("kb://index", mime_type="text/markdown")
def kb_index() -> str:
    """Every article slug and title, grouped by category."""
    with db() as con:
        rows = con.execute("SELECT slug, title, category FROM articles ORDER BY category, slug").fetchall()
    lines, current = ["# Knowledge base"], None
    for r in rows:
        if r["category"] != current:
            current = r["category"]
            lines.append(f"\n## {current}")
        lines.append(f"- {r['slug']}: {r['title']}")
    return "\n".join(lines) + "\n"
```

The URI identifies the resource. Any scheme works; `kb://` is DeskMate's own, and other servers use
`file://`, `postgres://` or `https://`. A URI with a `{parameter}` is a resource template: the
server lists the template, the client fills in the value, and the SDK passes it to your function as
an argument with the same name. The MIME type tells the host how to display or pass on the content;
text/markdown suits articles that have headings.

When a resource does not exist, raise `ResourceError` with a short message. It reaches the client as
a protocol error, which the Python client raises as `MCPError`.

## Read them from a client

`resources_demo.py` lists what DeskMate offers, reads the index and asks for an article that does
not exist:

```python title="resources_demo.py"
"""Read DeskMate's resources the way a host would."""
import asyncio

from mcp import Client
from mcp.shared.exceptions import MCPError

from server import mcp


async def main() -> None:
    async with Client(mcp) as client:
        print("1. Listed resources and templates")
        for r in (await client.list_resources()).resources:
            print(f"- {r.uri}  ({r.mime_type})  {r.description}")
        for t in (await client.list_resource_templates()).resource_templates:
            print(f"- {t.uri_template}  ({t.mime_type})  {t.description}")

        print("\n2. kb://index")
        print((await client.read_resource("kb://index")).contents[0].text)

        print("3. A missing article")
        try:
            await client.read_resource("kb://articles/coffee-machine")
        except MCPError as e:
            print("MCPError:", e)


asyncio.run(main())
```

```text title="output"
1. Listed resources and templates
- kb://index  (text/markdown)  Every article slug and title, grouped by category.
- kb://articles/{slug}  (text/markdown)  The full text of one knowledge base article.

2. kb://index
# Knowledge base

## access
- shared-drive-access: Request access to a shared drive

## account
- mfa-new-phone: Move two-factor sign-in to a new phone
- reset-password: Reset a forgotten password

## email
- email-quota: Mailbox is full

## hardware
- laptop-battery: Laptop battery drains fast
- printer-offline: Printer shows as offline

## network
- vpn-setup: Connect to the office VPN
- vpn-slow: VPN is slow or drops
- wifi-guest: Get a guest Wi-Fi code

## software
- software-install: Install software that is not in the portal

3. A missing article
MCPError: No article 'coffee-machine'
```

The descriptions come from the docstrings, as with tools, and hosts show them in their menus, so
make them clear. The index is a single short read that tells a model every slug it could ask for,
which is often all an agent needs to decide which article to open. The missing article raises an
error with the message from `ResourceError`.

## Size and freshness

A resource is pasted into the model's context whole, so keep each one to the size you would want a
person to read in one go. Split large documents into sections with their own URIs rather than
serving one huge file. For data that changes, MCP lets a client subscribe to a resource and receive
a notification when it changes, and servers can tell clients that the list of resources changed.
The SDK's `Context` object, which a tool or resource can ask for as a parameter, has methods to send
those notifications. DeskMate does not need them, because its articles change rarely and every read
is fresh from the database anyway.

## Resources and trust

Resource content is data written by someone. In DeskMate, article bodies are written by the IT team
and are fairly safe, but ticket titles are written by anyone who files a ticket. If you later serve
tickets as resources, a host will paste that text into the model's context, and the model must
treat it as information, not as commands. The server's `instructions` string already says so, and
module 5 shows what happens when that line is tested.
