---
title: "Shipping and monitoring a RAG system"
type: concept
estimatedMinutes: 70
objectives:
  - "Separate index building from serving, and save and load indexes so start-up is fast"
  - "Decide what to log for each answer and which numbers to watch in production"
  - "Protect a RAG system against leaking restricted documents and against instructions hidden in documents"
  - "Plan how the index stays fresh as documents change"
resources:
  - title: "bm25s on GitHub"
    url: "https://github.com/xhluca/bm25s"
    type: tool
    source: "Xing Han Lu"
    note: "Covers saving and loading BM25 indexes."
  - title: "Faiss indexes"
    url: "https://www.github.com/facebookresearch/faiss/wiki/Faiss-indexes"
    type: documentation
    source: "FAISS wiki"
    note: "Index types and their memory use, useful when sizing a service."
quiz:
  - question: "Why build indexes in a separate job instead of when the service starts?"
    options:
      - "Embedding thousands of chunks takes minutes and should not delay start-up or run once per server"
      - "FAISS indexes cannot be built in a web server"
      - "It makes answers more accurate"
    answer: 0
    explanation: "Building is slow and only needs to happen when documents change. Serving should load a saved index in seconds."
  - question: "A user without HR access asks about salary bands, and the HR documents are in the index. Where should access control be enforced?"
    options:
      - "In the system prompt, by asking the model not to reveal HR documents"
      - "In retrieval, by filtering out chunks the user may not see before anything reaches the model"
      - "In the user interface, by hiding the citations"
    answer: 1
    explanation: "Anything that reaches the model can end up in an answer. Prompts are not security boundaries. Filter by permission in the search itself."
  - question: "Weekly monitoring shows the share of 'could not find' answers rising. What is the most likely cause to check first?"
    options:
      - "The language model got worse"
      - "Users are asking about topics the documents do not cover, or new documents were not ingested"
      - "The reranker is too slow"
    answer: 1
    explanation: "Rising 'not found' rates usually mean a content gap or a stale index. Read a sample of those questions: they tell you which documents to add or re-ingest."
exercises:
  - title: "Write a launch checklist"
    prompt: |
      Write a one-page launch checklist for DocsQA in your company or a team you
      know. Cover: who may see which documents and how retrieval enforces it,
      how often documents are re-ingested and by whom, what is logged and for
      how long, which three numbers you will watch weekly, and what the
      assistant says when it cannot answer.
    hint: "For each line, ask what would go wrong on the first day if you skipped it."
    solution: |
      A good checklist names a person or job for each item. For example:
      access groups copied from the document system into chunk metadata and
      filtered in both searches; nightly re-ingestion of changed files with a
      report of failures; logs of question, chunk ids, answer, citations,
      latency and tokens kept for 30 days without personal data; weekly
      review of 'not found' rate, thumbs-down rate and cost per answer; a
      fallback message pointing to the right team.
videos:
  - youtubeId: "h5hqelg0_wc"
    title: "RAG Observability and Evaluations with Langfuse"
    channel: "Langfuse"
---

A notebook that answers eight questions is not a product. Shipping RAG means the index
is built reliably, the service starts quickly, every answer can be traced, the right
people see only the right documents, and someone notices when quality drifts. None of
this needs new algorithms. It needs a few habits, which this lesson walks through, and
it ties together everything the capstone asks you to deliver.

## Build once, serve many times

Split the system into two programs. The **indexer** loads documents, chunks them, embeds
them and writes the indexes to disk. It runs when documents change. The **service**
loads the saved indexes at start-up and only embeds the incoming question. Both FAISS
and bm25s can save and load their indexes:

```python title="persist_demo.py"
"""Build the indexes once, save them, and load them at start-up instead of rebuilding."""
from pathlib import Path

import bm25s
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from ingest import load_chunks
from retrieve import EMBED_MODEL, chunk_text

out = Path("data/index")
out.mkdir(parents=True, exist_ok=True)
chunks = load_chunks()
texts = [chunk_text(c) for c in chunks]

# Build and save (run this when documents change).
model = SentenceTransformer(EMBED_MODEL)
vecs = np.asarray(model.encode_document(texts, normalize_embeddings=True), dtype="float32")
dense = faiss.IndexFlatIP(vecs.shape[1])
dense.add(vecs)
faiss.write_index(dense, str(out / "dense.faiss"))

sparse = bm25s.BM25()
sparse.index(bm25s.tokenize(texts, stopwords="en", show_progress=False), show_progress=False)
sparse.save(str(out / "bm25"))

# Load (run this when the service starts). Row i in both indexes is chunks[i].
dense = faiss.read_index(str(out / "dense.faiss"))
sparse = bm25s.BM25.load(str(out / "bm25"))
print(f"Loaded {dense.ntotal} vectors and a BM25 index over {len(chunks)} chunks")
```

Save `chunks.jsonl` alongside the indexes and treat the three files as one versioned
unit. The row number in each index must match the line number in the chunks file, so
never rebuild one without the others. Record the embedding model name with them too:
loading vectors made by a different model gives silent nonsense.

## Keep the index fresh

Documents change. A policy updated last week but not re-ingested produces confident,
cited, wrong answers, which is worse than no answer. Decide how changes reach the index:

- **Full rebuild** on a schedule is simplest and fine for up to tens of thousands of
  chunks.
- **Incremental updates** re-embed only changed documents. Keep a hash of each file to
  detect changes, delete that document's old chunks and add the new ones. With HNSW,
  which cannot remove vectors, this means rebuilding the affected index or using an
  index type that supports removal.

Show the document's last-updated date next to each citation, so users can judge
freshness themselves.

## Access control belongs in retrieval

If some documents are restricted, store an access label with every chunk and filter by
the user's permissions inside both searches, before fusion and reranking. Never rely on
the system prompt to keep restricted text out of answers; anything that reaches the
model can appear in an answer. With FAISS, a simple approach is one index per access
group, or over-fetching and filtering, checking that enough results survive.

## Treat documents as untrusted input

Documents can contain text that looks like instructions, whether by accident or on
purpose. Claude's search result blocks and tool results mark retrieved text as content,
and a clear system prompt helps, but defence in depth is wiser: keep the assistant's
tools read-only, do not let retrieved text trigger actions, and review documents from
outside your organisation before indexing them.

## Log every answer

For each request, log the question, the retrieved chunk ids and scores, the answer, the
citations, the model names, latency per stage and token usage from `response.usage`.
With that record you can answer "why did it say that?" for any complaint, and you can
turn real failures into new evaluation questions. Apply your organisation's privacy rules:
questions can contain personal data, so set a retention period and limit who can read
the logs.

## What to watch

Three numbers catch most problems early:

- **Not-found rate**: the share of answers saying the information is missing. A rise
  points to content gaps or a stale index.
- **User feedback**: a thumbs-up and thumbs-down on each answer, with the thumbs-down
  cases read every week.
- **Cost and latency per answer**: tokens and seconds, split by stage, so you know
  whether retrieval, reranking or generation is the bottleneck.

Re-run the evaluation set on every change to models, prompts or chunking, and on a
schedule, because the documents change even when the code does not.

## Cost levers

Most cost is in the language model call. The biggest levers are sending fewer, better
chunks (reranking helps here), using a smaller model where evaluation shows it is good
enough, keeping effort low for simple questions, and prompt caching: a long, fixed system
prompt and tool list can be cached across requests so repeated input is billed at a much
lower rate. Measure before and after each change with the same evaluation set.

### Key takeaways

- Separate indexing from serving, and version chunks, indexes and embedding model
  together.
- Enforce access control in retrieval, not in the prompt.
- Log enough to explain every answer, and watch not-found rate, feedback and cost.
- Re-ingest on a schedule and re-run the evaluation set on every change.
