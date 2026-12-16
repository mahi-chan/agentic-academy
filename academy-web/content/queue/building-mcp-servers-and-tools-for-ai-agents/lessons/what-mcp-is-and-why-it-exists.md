---
title: "What MCP is and why it exists"
type: concept
estimatedMinutes: 35
objectives:
  - "Explain the problem MCP solves for AI applications and tool builders"
  - "Name the three roles (host, client, server) and the three server primitives (tools, resources, prompts)"
  - "Describe what happens on the wire when a model calls a tool"
resources:
  - title: "Model Context Protocol introduction"
    url: "https://modelcontextprotocol.io/docs/2026-07-28/getting-started/intro"
    type: documentation
    source: "Model Context Protocol"
    note: "The official overview of the protocol, its roles and its primitives."
  - title: "MCP architecture overview"
    url: "https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture"
    type: documentation
    source: "Model Context Protocol"
    note: "Hosts, clients, servers, the data layer and the transport layer, with message examples."
videos:
  - youtubeId: "tzrwxLNHtRY"
    title: "Model Context Protocol Clearly Explained | MCP Beyond the Hype"
    channel: "codebasics"
  - youtubeId: "BYR7Q1TBPDg"
    title: "MCP in 30 Minutes | Model Context Protocol Explained (Animated, 26 Quizzes)"
    channel: "Shriram Vasudevan"
quiz:
  - question: "Who decides when a tool is called in an MCP setup?"
    options:
      - "The model, through the host application, which then sends the call to the server"
      - "The server, whenever its data changes"
      - "The user always types the tool name by hand"
    answer: 0
    explanation: "Tools are model-controlled: the model asks for a call, the host decides whether to allow it, and the client sends tools/call to the server. The server only answers."
  - question: "Which MCP primitive fits a read-only page of reference text that the application chooses to show the model?"
    options:
      - "A tool"
      - "A resource"
      - "A prompt"
    answer: 1
    explanation: "Resources are application-controlled context identified by a URI. Tools are actions the model chooses, and prompts are templates the user picks."
---

Large language models are good at reading and writing text, and almost useless on their own for
real work. To answer "what is the status of ticket 42?" a model needs to reach a ticket system. To
say "your VPN fix is in article vpn-slow" it needs the knowledge base. Every assistant that is
useful at work is a model plus a set of connections to other systems.

Before MCP, every application built those connections its own way. A chat app wrote a GitHub
integration, an IDE wrote another, a support tool wrote a third, and each one described the same
operations in its own format. If you ran a service and wanted it available to five AI products,
you wrote five integrations and kept five in step. This is the old M times N problem: M
applications and N services need M times N pieces of glue.

The Model Context Protocol, MCP, replaces that glue with one standard. Anthropic published it as an
open specification in late 2024, and it is now supported by most major AI applications and
developer tools. A service writes one MCP server. Any application that speaks MCP can use it.
M times N becomes M plus N, the same trick that USB played for devices and the Language Server
Protocol played for code editors.

## The three roles

MCP talks about three roles, and keeping them apart makes everything else easier.

- **Host:** the application the person uses, such as a desktop chat app, an IDE or your own
  agent. The host owns the model, the conversation and the decision about what the model may do.
- **Client:** a connection object inside the host. Each client talks to one server.
  A host connected to three servers has three clients.
- **Server:** a program that offers capabilities, such as DeskMate, the helpdesk server you build
  in this course. A server knows nothing about which model is on the other side.

That last point is the heart of the design. Your server never sees a prompt or calls a model. It
answers well-defined requests. That makes servers easy to test, easy to reuse and safe to run with
narrow permissions.

## What a server offers

A server can offer three kinds of thing, called primitives. The difference is who controls them.

- **Tools** are actions with typed inputs, such as `search_articles` or `create_ticket`. The
  model decides when to call them. Each tool has a name, a description and a JSON Schema for its
  arguments, and it can return structured results.
- **Resources** are pieces of context identified by a URI, such as `kb://articles/vpn-slow`.
  The application decides when to read them, often because the user attached them or because the
  host wants background for the model.
- **Prompts** are reusable message templates with arguments, such as "triage ticket N". The user
  usually picks them, often from a slash-command menu.

Clients can offer capabilities back to servers too. With sampling a server can ask the host's model
for a completion, with elicitation it can ask the user a question, and with roots the host tells
the server which folders it may work in. This course focuses on the server side, which is where
most of the work is.

## What happens on the wire

MCP messages are JSON-RPC 2.0: small JSON objects with a method name, parameters and an id. Since
protocol version 2026-07-28, MCP is stateless: every request carries its own protocol version and
client capabilities in a `_meta` field, so a server never relies on earlier messages. A typical
exchange looks like this:

1. The client sends `server/discover`. The server replies with the protocol versions it supports,
   its capabilities, its name and optional instructions for the model. The SDK used in this course
   does this automatically and uses version 2026-07-28; with an older server it falls back to the
   `initialize` handshake that earlier versions required.
2. The client asks `tools/list`, `resources/list` and `prompts/list` to learn what is offered.
3. The host passes the tool names, descriptions and schemas to the model.
4. When the model asks for a tool, the host checks it and the client sends `tools/call` with the
   arguments. The server runs the function and returns content, structured data and an `isError`
   flag.
5. The host gives the result to the model, which may call more tools or answer the user.

The messages travel over a transport. With **stdio** the host starts the server as a child process
and writes messages to its standard input. With **Streamable HTTP** the server runs on its own and
clients connect to a URL, which is how remote and shared servers work. The messages are the same
either way, so a server written for one transport runs on the other with a one-line change.

## Why this matters for agents

An agent is a model in a loop: it reads the task, calls a tool, reads the result and decides what
to do next. MCP gives that loop a standard way to discover tools, call them and get errors back in
a form the model can read. It also gives the host a place to enforce rules. A tool marked as
destructive can require the user's approval, a server can be given only the scopes it needs, and
everything a tool returns can be treated as data rather than as instructions.

The rest of the course builds DeskMate step by step: a server with five tools, two resources and a
prompt, an agent loop that drives it, a remote version with sign-in, and tests and packaging so you
can hand it to a colleague.
