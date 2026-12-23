---
title: "Designing tools a model can use"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Choose tool boundaries, names and descriptions that a model can pick correctly"
  - "Use type hints, Literal and Field constraints to make bad calls impossible"
  - "Return structured results and declare read-only and destructive hints"
resources:
  - title: "Writing effective tools for agents"
    url: "https://www.anthropic.com/research/writing-tools-for-agents"
    type: article
    source: "Anthropic"
    note: "Practical advice on tool boundaries, names, descriptions and responses, with evaluation tips."
  - title: "MCP tools specification"
    url: "https://modelcontextprotocol.io/specification/2026-07-28/server/tools"
    type: documentation
    source: "Model Context Protocol"
    note: "The tools/list and tools/call messages, output schemas and tool annotations."
videos:
  - youtubeId: "8rieuXTvBtM"
    title: "Build Your Own MCP Server (Python Guide)"
    channel: "Eric Tech"
quiz:
  - question: "Why does create_ticket take category as Literal['account', 'network', ...] rather than a plain str?"
    options:
      - "The schema then lists the allowed values, so the model sees them and a wrong value is rejected before the function runs"
      - "Literal types make SQLite queries faster"
      - "MCP does not support plain strings"
    answer: 0
    explanation: "A Literal becomes an enum in the JSON Schema. The model reads the options, and validation catches anything else with a clear message."
  - question: "What does destructiveHint=True on resolve_ticket do on its own?"
    options:
      - "It tells the host the tool may change or remove data, so the host can ask the user first; the server does not enforce anything"
      - "It blocks the tool until an administrator approves it"
      - "It makes the SDK run the tool in a sandbox"
    answer: 0
    explanation: "Annotations are hints for the host. Enforcement is the host's job, which is why the agent loop in module 4 checks them."
---

A model chooses tools from their names, descriptions and schemas, and nothing else. It cannot read
your code. A good tool is one a model picks at the right moment and calls with the right arguments
on the first try. This lesson builds DeskMate's five tools and explains the choices behind each.

## Draw the boundaries around tasks

The tempting design is one tool per database operation, or one `run_sql` tool that does everything.
Both work badly. Thin wrappers make the model chain many calls and track ids, and a raw SQL tool
hands it a large, dangerous surface. Design tools around the tasks a person would ask for instead:

- `search_articles`: find help for a described problem.
- `get_ticket`: read one ticket.
- `list_open_tickets`: see the queue, optionally for one category, already sorted.
- `create_ticket`: open a ticket.
- `resolve_ticket`: close a ticket, with a note.

Five tools is a comfortable number. Each extra tool costs context on every request and gives the
model one more way to choose wrong. When two tools would often be called together, merge them; when
one tool has modes that change its meaning, split it.

## Here are the tools

```python title="server.py"
@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def search_articles(
    query: Annotated[str, Field(min_length=2, description="Words describing the problem")],
    limit: Annotated[int, Field(ge=1, le=10, description="Maximum results")] = 3,
) -> list[ArticleHit]:
    """Search the knowledge base. Returns the best matching articles, best first."""
    words = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2}
    if not words:
        raise ToolError("The query needs at least one word of three or more letters.")
    hits = []
    with db() as con:
        for row in con.execute("SELECT slug, title, category, body FROM articles"):
            text = set(re.findall(r"[a-z0-9]+", f"{row['title']} {row['body']}".lower()))
            score = len(words & text)
            if score:
                hits.append(ArticleHit(slug=row["slug"], title=row["title"], category=row["category"], score=score))
    hits.sort(key=lambda h: (-h.score, h.slug))
    return hits[:limit]
```

```python title="server.py"
@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def list_open_tickets(category: Category | None = None) -> list[Ticket]:
    """List tickets that are still open, optionally for one category, highest priority first."""
    sql = "SELECT * FROM tickets WHERE status = 'open'"
    args: tuple = ()
    if category:
        sql += " AND category = ?"
        args = (category,)
    sql += " ORDER BY CASE priority WHEN 'high' THEN 0 WHEN 'normal' THEN 1 ELSE 2 END, id"
    with db() as con:
        return [Ticket(**dict(r)) for r in con.execute(sql, args)]
```

```python title="server.py"
@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False))
def create_ticket(
    title: Annotated[str, Field(min_length=5, max_length=120)],
    category: Category,
    requester: Annotated[str, Field(pattern=r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$", description="Requester email")],
    priority: Priority = "normal",
) -> Ticket:
    """Open a new ticket. Search the knowledge base first; only create a ticket if no article solves it."""
    with db() as con:
        cur = con.execute(
            "INSERT INTO tickets (title, category, priority, status, requester) VALUES (?,?,?,?,?)",
            (title.strip(), category, priority, "open", requester),
        )
        row = con.execute("SELECT * FROM tickets WHERE id = ?", (cur.lastrowid,)).fetchone()
    log.info("created ticket %s", row["id"])
    return Ticket(**dict(row))
```

```python title="server.py"
@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True))
def resolve_ticket(ticket_id: Annotated[int, Field(ge=1)], note: Annotated[str, Field(min_length=5)]) -> Ticket:
    """Mark a ticket resolved. Hosts should ask the user before calling this."""
    with db() as con:
        cur = con.execute("UPDATE tickets SET status = 'resolved' WHERE id = ? AND status != 'resolved'", (ticket_id,))
        row = con.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
    if row is None:
        raise ToolError(f"No ticket {ticket_id}.")
    log.info("ticket %s resolved (changed=%s): %s", ticket_id, cur.rowcount, note)
    return Ticket(**dict(row))
```

## Names and descriptions are prompts

The docstring becomes the tool's description, and the model reads it every time it decides what to
do. Write it for that reader. Say what the tool does, what it returns and when to use it, in one or
two sentences. `create_ticket` says "Search the knowledge base first; only create a ticket if no
article solves it", which steers the model away from opening duplicate tickets. `resolve_ticket`
says hosts should ask first. Names should be verbs with objects, in one consistent style, and
unambiguous when a host has tools from several servers loaded at once.

Parameter descriptions matter too. `query` says "Words describing the problem", which tells the
model to pass the user's words rather than an article slug. Argument names should be the obvious
ones: `ticket_id`, not `id` or `t`.

## Let the types do the validation

Every constraint you can express in the signature is one the model can see and one you do not need
to check by hand:

- `Category` is a `Literal`, so the schema lists the six allowed values as an enum.
- `limit` has `ge=1, le=10`, so the model cannot ask for a thousand results.
- `title` has a length range and `requester` a pattern, so empty titles and junk addresses never
  reach the database.
- `priority` has a default, so the model can leave it out.

The SDK validates arguments against this schema before your function runs, and returns a readable
error when they fail. You will see those messages in the next lesson.

## Return results that are easy to use

A tool's return value goes back to the model, so keep it small and meaningful. `search_articles`
returns slugs, titles, categories and a score, not whole article bodies; the model can read the
article it wants as a resource. Returning pydantic models gives you structured content for programs
and readable text for models at once. Sort results the way a person would want them, as
`list_open_tickets` does by priority, so the model does not have to.

The search itself is deliberately simple: it counts query words of three letters or more that
appear in an article. That is enough for the lesson and shows a real weakness. "vpn keeps dropping
at home" matched `vpn-slow` on "vpn" and "home" but not on "drops", because there is no stemming.
For a real knowledge base you would use SQLite's full-text search or embeddings, behind the same
tool name, and nothing in the client would change.

## Declare what each tool does to the world

`ToolAnnotations` carries four hints: `readOnlyHint`, `destructiveHint`, `idempotentHint` and
`openWorldHint`. DeskMate marks the three readers as read-only, `create_ticket` as a write that
is not destructive and not idempotent, because calling it twice opens two tickets, and
`resolve_ticket` as destructive and idempotent, because resolving twice leaves the same state.

Hosts use these hints to decide what needs the user's approval. They are hints, not security: a
server could lie about them, so a host should only trust them from servers it trusts. In module 4
your own agent loop reads them and asks before any destructive call.

One more design note: `with db() as con:` opens a connection and commits when the block ends.
Python's `sqlite3` does not close the connection there, which is fine for a small server; a busier
one would keep a connection pool or one connection per request.
