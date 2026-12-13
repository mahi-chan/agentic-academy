---
title: "Index the repo with embeddings and Chroma"
type: handsOn
estimatedMinutes: 45
objectives:
  - "Chunk and embed a repository"
  - "Store vectors in Chroma"
  - "Expose retrieval as a search_code tool"
---

We'll build the index. Chroma is a small vector database that stores each chunk's text, its embedding, and any metadata, and answers nearest-neighbour queries for you.

```python title="retrieval.py"
import chromadb, pathlib

col = chromadb.Client().create_collection("repo")
for path in repo_files:
    text = pathlib.Path(path).read_text()
    for i, chunk in enumerate(chunk_code(text)):
        col.add(ids=[f"{path}:{i}"], documents=[chunk],
                metadatas=[{"path": path}])

def search_code(query, k=5):
    return col.query(query_texts=[query], n_results=k)
```

## What each part does

- create_collection makes a store. Chroma embeds documents for you with a default model, so you can start without wiring an embedding API.
- Each chunk is added with a unique id (path plus index) and a metadata dict carrying its file path, so results are traceable.
- search_code embeds the query and returns the k closest chunks. Wrap it as a tool and the agent can call it like any other.

## Make the agent retrieve first

A common mistake is to let the agent guess before it looks. In the tool descriptions, nudge it to search_code before answering questions about unfamiliar code. Retrieval is cheap; a wrong edit is expensive.

## Milestone 4

Index a real repo, then ask a question whose answer lives in a file with different wording than the question. If search_code surfaces the right snippet with its path, you've hit milestone 4 — the agent now retrieves before it reasons.

### Key takeaways

- A vector store indexes chunks once and answers similarity queries fast.
- Keep path metadata so every result is traceable to a location.
- Prompt the agent to retrieve before it answers.
