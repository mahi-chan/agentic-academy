---
title: "Transports and authorization"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Run the same server over stdio and Streamable HTTP and connect to both"
  - "Protect a remote server with bearer tokens and a token verifier"
  - "Enforce per-tool scopes so a read-only client cannot change data"
resources:
  - title: "MCP transports specification"
    url: "https://modelcontextprotocol.io/specification/2026-07-28/basic/transports"
    type: documentation
    source: "Model Context Protocol"
    note: "How stdio and Streamable HTTP carry messages, and the headers each request needs."
  - title: "MCP authorization specification"
    url: "https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization"
    type: documentation
    source: "Model Context Protocol"
    note: "OAuth 2.1 for remote servers: protected resource metadata, tokens and scopes."
videos:
  - youtubeId: "w4UO7MCobi0"
    title: "MCP transport layers: STDIO & Streamable HTTP"
    channel: "AgenticXLab"
  - youtubeId: "uANGKrLHZLs"
    title: "Build a Remote MCP Server with OAuth in Python (Scopes per Tool)"
    channel: "SystemDR - Scalable System Design "
quiz:
  - question: "When is stdio the right transport?"
    options:
      - "When the host runs the server on the same machine as a child process, for one user"
      - "When many users share one server over the network"
      - "Only for servers written in C"
    answer: 0
    explanation: "stdio is simple and needs no network or sign-in, but each host starts its own copy. Shared and remote servers use Streamable HTTP."
  - question: "A request reaches the secure server with no Authorization header. What happens?"
    options:
      - "HTTP 401 with a WWW-Authenticate header, before any MCP code runs"
      - "The server answers but hides the destructive tools"
      - "The request is queued until a token arrives"
    answer: 0
    explanation: "The SDK's bearer middleware rejects it at the HTTP layer and tells the client how to authenticate."
exercises:
  - title: "Add a tickets:create scope"
    prompt: |
      Expose `create_ticket` on the secure server, guarded by a new `tickets:create` scope. Issue
      three tokens (read, create, write) and show which of them can open a ticket. Then explain in
      two sentences why a scope check inside the tool is still needed when the server already
      requires `tickets:read` for every request.
    hint: "Wrap server.create_ticket the same way resolve_ticket is wrapped, calling require() first."
    solution: |
      ```python
      @secure.tool(annotations=server.ToolAnnotations(readOnlyHint=False, destructiveHint=False))
      def create_ticket(title: str, category: server.Category, requester: str,
                        priority: server.Priority = "normal") -> server.Ticket:
          """Open a new ticket. Needs the tickets:create scope."""
          require("tickets:create")
          return server.create_ticket(title, category, requester, priority)
      ```
      Only the token with `tickets:create` opens a ticket; the other two get "This action needs the
      tickets:create scope." The server-wide `required_scopes` only decides who may connect at all.
      Different tools carry different risks, so each one that changes data checks the scope it needs.
      Note that this wrapper drops the length and pattern limits on `title` and `requester`; copy
      the `Annotated` types from server.py to keep them.
---

Until now DeskMate has run inside the same process as its client. Real hosts reach servers over a
transport, and once a server is on a network, you have to decide who may call it and what each
caller may do. This lesson covers both.

## Two transports, one server

MCP defines two standard transports, and the messages are identical on both.

- **stdio:** the host starts the server as a child process and exchanges messages over its
  standard input and output. There is no network and no sign-in, because only the host can reach
  the process. Each host starts its own copy, which suits personal tools on one machine.
- **Streamable HTTP:** the server runs on its own and listens on a URL. Clients send each message
  as an HTTP POST, and the server can answer with plain JSON or stream several messages back as
  server-sent events. Many clients can share one server, and it can live anywhere. Older material
  mentions an HTTP plus SSE transport; Streamable HTTP replaced it.

`transports.py` connects to DeskMate both ways and asks the same questions:

```python title="transports.py"
"""Reach the same DeskMate server over stdio and over Streamable HTTP."""
import asyncio
import subprocess
import sys
import time

from mcp import Client, StdioServerParameters

PY = sys.executable


async def summary(client: Client, label: str) -> None:
    tools = [t.name for t in (await client.list_tools()).tools]
    hits = (await client.call_tool("search_articles", {"query": "mailbox full", "limit": 1})).structured_content
    print(label)
    print("  server:", client.server_info.name, "| protocol:", client.protocol_version)
    print("  tools:", len(tools), "| top hit:", hits["result"][0]["slug"])


async def main() -> None:
    # 1. stdio: the client starts the server as a child process and talks over its stdin/stdout.
    params = StdioServerParameters(command=PY, args=["server.py"])
    async with Client(params) as client:
        await summary(client, "1. stdio")

    # 2. Streamable HTTP: the server runs on its own; any number of clients connect by URL.
    proc = subprocess.Popen(
        [PY, "-c", "from server import mcp; mcp.run('streamable-http', host='127.0.0.1', port=8765)"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        time.sleep(2.5)
        async with Client("http://127.0.0.1:8765/mcp") as client:
            await summary(client, "2. Streamable HTTP at http://127.0.0.1:8765/mcp")
    finally:
        proc.terminate()
        proc.wait()


asyncio.run(main())
```

```text title="output"
1. stdio
  server: DeskMate | protocol: 2026-07-28
  tools: 5 | top hit: email-quota
2. Streamable HTTP at http://127.0.0.1:8765/mcp
  server: DeskMate | protocol: 2026-07-28
  tools: 5 | top hit: email-quota
```

The `Client` picks the transport from what you pass it: `StdioServerParameters` for a command to
start, a URL string for Streamable HTTP. Nothing in `server.py` changed between the two; `mcp.run()`
serves stdio, and `mcp.run("streamable-http", ...)` serves HTTP. That is why it pays to keep the
server free of transport details.

If your machine uses an HTTP proxy, set `NO_PROXY=127.0.0.1,localhost` before running the HTTP
part, or the request to the local server goes to the proxy instead.

## Who may call a remote server

A server on a network needs to know who is calling. MCP's answer for remote servers is OAuth 2.1:
the client gets an access token from an authorization server, such as your company's identity
provider, and sends it as `Authorization: Bearer <token>` on every request. The MCP server is a
resource server: it does not log anyone in, it only checks tokens. When a request has no valid
token, it answers 401 and points the client to its protected resource metadata, which says which
authorization server to use.

The SDK splits this into two pieces. `AuthSettings` says where tokens come from, the server's own
URL and which scopes every caller needs. A `TokenVerifier` checks each token and returns an
`AccessToken` with the client's id and scopes, or `None`.

`secure_server.py` builds a second server that reuses DeskMate's functions and adds both:

```python title="secure_server.py"
"""DeskMate over Streamable HTTP with bearer tokens and per-tool scopes.

Demo only: tokens come from an environment variable. In production, verify tokens
issued by your identity provider (a JWT library with the expected audience) instead.
"""
import hashlib
import hmac
import json
import os

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver.exceptions import ToolError

import server

URL = "http://127.0.0.1:8766/mcp"
# DESKMATE_TOKENS='{"<token>": ["tickets:read"], "<other>": ["tickets:read", "tickets:write"]}'
TOKENS = {
    hashlib.sha256(tok.encode()).hexdigest(): scopes
    for tok, scopes in json.loads(os.environ.get("DESKMATE_TOKENS", "{}")).items()
}


class StaticTokenVerifier:
    async def verify_token(self, token: str) -> AccessToken | None:
        digest = hashlib.sha256(token.encode()).hexdigest()
        for known, scopes in TOKENS.items():
            if hmac.compare_digest(known, digest):  # constant-time comparison
                return AccessToken(token=token, client_id=f"client-{known[:6]}", scopes=scopes, resource=URL)
        return None


def require(scope: str) -> None:
    token = get_access_token()
    if token is None or scope not in token.scopes:
        raise ToolError(f"This action needs the {scope} scope.")




def build():
    from mcp.server import MCPServer

    secure = MCPServer(
        "DeskMate (secure)",
        instructions=server.mcp.instructions,
        token_verifier=StaticTokenVerifier(),
        auth=AuthSettings(issuer_url="https://auth.example.com", resource_server_url=URL,
                          required_scopes=["tickets:read"]),
    )
    secure.tool(annotations=server.ToolAnnotations(readOnlyHint=True))(server.search_articles)
    secure.tool(annotations=server.ToolAnnotations(readOnlyHint=True))(server.get_ticket)

    @secure.tool(annotations=server.ToolAnnotations(readOnlyHint=False, destructiveHint=True))
    def resolve_ticket(ticket_id: int, note: str) -> server.Ticket:
        """Mark a ticket resolved. Needs the tickets:write scope."""
        require("tickets:write")
        return server.resolve_ticket(ticket_id, note)

    return secure


if __name__ == "__main__":
    build().run("streamable-http", host="127.0.0.1", port=8766)
```

The verifier here is deliberately simple: it compares a SHA-256 hash of the token against a small
table from an environment variable, using `hmac.compare_digest` so the comparison takes the same
time whether or not it matches. In production you would verify a signed JWT from your identity
provider instead, checking the issuer, the expiry and the audience, which must be this server's
URL. The structure of the server stays the same.

## Scopes per tool

`required_scopes=["tickets:read"]` applies to every request. Tools that change data need more, so
`resolve_ticket` calls `require("tickets:write")` first. `get_access_token()` returns the token
for the current request, which the SDK keeps in a context variable, so any tool can check it.

`secure_client.py` starts the server with two random tokens, one read-only and one read-write, and
tries three callers:

```python title="secure_client.py"
"""Call the secure server with no token, a read-only token and a read-write token."""
import asyncio
import json
import os
import secrets
import subprocess
import sys
import time

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

URL = "http://127.0.0.1:8766/mcp"


def connect(token: str | None) -> Client:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return Client(streamable_http_client(URL, http_client=httpx2.AsyncClient(headers=headers, timeout=30)))


async def main() -> None:
    reader, writer = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
    env = dict(os.environ, DESKMATE_TOKENS=json.dumps({reader: ["tickets:read"], writer: ["tickets:read", "tickets:write"]}))
    proc = subprocess.Popen([sys.executable, "secure_server.py"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(2.5)
        print("1. No token")
        r = httpx2.post(URL, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        print("  HTTP", r.status_code, "| WWW-Authenticate:", r.headers.get("www-authenticate", "")[:70])

        print("2. Read-only token")
        async with connect(reader) as c:
            print("  get_ticket(3):", (await c.call_tool("get_ticket", {"ticket_id": 3})).structured_content["title"])
            res = await c.call_tool("resolve_ticket", {"ticket_id": 3, "note": "printer re-added"})
            print("  resolve_ticket(3): is_error =", res.is_error, "|", res.content[0].text)

        print("3. Read-write token")
        async with connect(writer) as c:
            res = await c.call_tool("resolve_ticket", {"ticket_id": 3, "note": "printer re-added"})
            print("  resolve_ticket(3): is_error =", res.is_error, "| status =", res.structured_content["status"])
    finally:
        proc.terminate()
        proc.wait()


asyncio.run(main())
```

```text title="output"
1. No token
  HTTP 401 | WWW-Authenticate: Bearer error="invalid_token", error_description="Authentication requir
2. Read-only token
  get_ticket(3): Printer on floor 3 offline
  resolve_ticket(3): is_error = True | Error executing tool resolve_ticket: This action needs the tickets:write scope.
3. Read-write token
  resolve_ticket(3): is_error = False | status = resolved
```

1. With no token the request never reaches MCP. The SDK's middleware answers 401 with a
   `WWW-Authenticate` header that tells the client what it needs.
2. The read-only token can read ticket 3, but resolving it fails with the scope message. The model
   gets a clear reason it can pass on to the user.
3. The read-write token resolves the ticket.

The client sends the token by passing its own `httpx2.AsyncClient` with an `Authorization` header to
`streamable_http_client`. A full OAuth client would fetch and refresh tokens itself; the SDK has a
provider for that, and desktop hosts handle the browser sign-in for you.

## Other things a remote server needs

Run it behind HTTPS, never plain HTTP, outside your own machine. Bind to `127.0.0.1` when only local
clients should reach it; binding to all interfaces exposes it to your network. The SDK's transport
security settings can check the `Host` and `Origin` headers, which protects local servers from
DNS rebinding attacks by web pages. Limit request sizes and rates. And log who called what, with
the client id from the token, because once a model is calling your tools, an audit trail is how you
find out what happened.
