---
title: "Semantic retrieval for code"
type: concept
estimatedMinutes: 25
objectives:
  - "Explain why retrieval beats stuffing the context window"
  - "Describe how embedding search works"
  - "Know what RAG means for a codebase"
videos:
  - youtubeId: "rw1YfQQttfo"
    title: "Embeddings & Vector Databases Explained"
    channel: "LearnThatStack"
---

Your agent cannot hold a whole codebase in its context window, and even when it fits, dumping everything in wastes tokens and scatters the model's attention. The answer is retrieval: fetch only the few snippets relevant to the task, and give the model those.

## Why keyword search isn't enough

Grep finds exact strings. But the question "where do we validate tokens?" should surface the auth module even if that file never contains the word "token" — it might say credential, session, or JWT. You need search by meaning, not by spelling.

## Embeddings, in one paragraph

An embedding model turns a chunk of text into a vector — a list of numbers — such that pieces with similar meaning land near each other in space. Embed every chunk of the codebase once and store the vectors. At query time, embed the question and return the chunks whose vectors are closest. That is semantic search, and combining it with a generation step is retrieval-augmented generation (RAG).

## Chunking is half the battle

How you split the code matters as much as the model. Chunk by function or class rather than by fixed line counts, so each vector represents one coherent idea. Attach the file path and line range to every chunk — the agent needs to know where a snippet came from to act on it.

### Key takeaways

- Retrieve a few relevant snippets instead of pasting the whole repo.
- Embeddings enable search by meaning; keyword search only matches spelling.
- Chunk by function or class and keep file + line metadata.
