---
title: "How retrieval-augmented generation works"
type: concept
estimatedMinutes: 50
objectives:
  - "Explain the retrieve, augment and generate stages and what each one is responsible for"
  - "Decide when RAG is the right tool and when a long-context prompt or fine-tuning fits better"
  - "Name the common ways a RAG system fails and which stage causes each one"
resources:
  - title: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
    url: "https://arxiv.org/abs/2005.11401"
    type: paper
    source: "Lewis et al., NeurIPS 2020"
    note: "The paper that named RAG. Read the introduction and section 2 for the core idea."
  - title: "Citations"
    url: "https://platform.claude.com/docs/en/build-with-claude/citations"
    type: documentation
    source: "Anthropic"
    note: "How Claude cites passages you give it, used from module 4 on."
quiz:
  - question: "Your whole knowledge base is 40 pages and changes once a month. What is the simplest design that works?"
    options:
      - "A vector database with hybrid search and a reranker"
      - "Put all 40 pages in the prompt, with prompt caching, and skip retrieval"
      - "Fine-tune a model on the 40 pages"
    answer: 1
    explanation: "Forty pages fit easily in a modern context window. Caching makes repeated questions cheap. Retrieval earns its complexity only when the corpus is too big, changes too often, or costs too much to send every time."
  - question: "The assistant gives a confident answer with the wrong number, and the right passage was not among the retrieved chunks. Which stage failed first?"
    options:
      - "Generation"
      - "Retrieval"
      - "Evaluation"
    answer: 1
    explanation: "The model never saw the right passage, so the first fix is in retrieval. A second fix belongs in generation: the model should have said it could not find the answer instead of guessing."
  - question: "Why does RAG make it easier to keep answers up to date than fine-tuning?"
    options:
      - "Because embeddings never change"
      - "Because updating the index is enough; the model's weights do not need retraining"
      - "Because RAG models are smaller"
    answer: 1
    explanation: "Knowledge lives in the documents and the index. When a policy changes you re-ingest that document, and the next answer uses the new text."
videos:
  - youtubeId: "T-D1OfcDW1M"
    title: "What is Retrieval-Augmented Generation (RAG)?"
    channel: "IBM Technology"
  - youtubeId: "00Q0G84kq3M"
    title: "RAG vs. Fine Tuning"
    channel: "IBM Technology"
---

A language model only knows what was in its training data, and that data stops at a
cutoff date and never included your company's private documents. Ask it about your
leave policy and it will either refuse or, worse, invent a plausible answer.
Retrieval-augmented generation (RAG) fixes this by looking up relevant passages first
and handing them to the model together with the question. The model then answers from
the text in front of it, and can point to the passage it used.

This course builds one RAG system from start to finish: a question-answering assistant
over a company handbook that cites its sources. You will build every stage yourself, in
small Python files, so you understand what frameworks hide. By the end you can measure
how good it is and change one stage at a time with evidence.

## The three stages

**Retrieve.** Turn the question into a search over your documents and return a short list
of the most relevant passages, called chunks. Search can be lexical (matching words, as
BM25 does), semantic (comparing embeddings, which capture meaning), or both. A reranker
can then re-score the best candidates more carefully.

**Augment.** Put those chunks into the prompt in a clear structure, with a source label for
each, plus instructions: answer only from the passages, quote numbers exactly, and say so
when the answer is not there.

**Generate.** The model writes the answer. With Claude's search result blocks it also
returns citations: which passage supports which sentence. Your application shows those
citations so a reader can check the claim in one click.

Behind these sits an offline step, **ingestion**: load documents, clean them, split them
into chunks, embed them and build indexes. Ingestion runs when documents change, not on
every question.

## Why not just ask the model, or put everything in the prompt?

Models with one-million-token context windows can read a lot. If your whole corpus fits
comfortably, the simplest design is to put all of it in the prompt and use prompt caching
so repeat questions are cheap. Many teams reach for a vector database when a cached
prompt would have done the job with less to maintain.

RAG earns its complexity when one or more of these is true:

- **The corpus is large.** Thousands of documents do not fit, and sending even a tenth of
  them on every question is slow and expensive.
- **It changes often.** Re-indexing one changed file is cheaper than rebuilding a giant
  cached prompt.
- **Access differs by user.** Retrieval can filter chunks by permission before the model
  sees anything. A single shared prompt cannot.
- **You need sources.** Retrieval gives every answer a short list of passages to cite and
  audit.

Fine-tuning is a different tool. It teaches a model a style, a format or a skill. It is a
poor way to add facts that change, because every update means another training run and
the model still cannot tell you where a fact came from.

## How RAG systems fail

Most RAG bugs fall into a few groups. Learn to name them now, because the evaluation
module measures each one separately.

- **The right text was never indexed.** A scanned PDF produced no text, a table came out as
  a jumble, or a file type was skipped. No retriever can find what is not there.
- **Bad chunks.** A chunk cut a rule in half, or lost the heading that said which policy it
  belongs to. "Up to 5 days carry over" means little without "annual leave" next to it.
- **Retrieval missed.** The question used different words from the document ("holiday"
  against "annual leave"), or an exact code or name that embeddings blur.
- **The answer ignored the context.** The model mixed in outside knowledge, misread a
  number, or answered a question the passages do not cover instead of saying so.
- **The question needed several lookups.** "Can I work abroad while on probation?" needs
  the remote work rules and the probation rules. A single search may find only one.

Each module of this course targets one of these: ingestion and chunking in module 2,
retrieval in modules 3 and 4, grounded generation in module 4, measurement in module 5 and
multi-step questions in module 6.

## The project you will build

Throughout the course you work on **DocsQA**, a small but complete codebase:

| File | Stage | Module |
|---|---|---|
| `make_corpus.py` | Sample handbook | 1 |
| `ingest.py` | Load, clean, chunk | 2 |
| `retrieve.py` | Dense, BM25, hybrid, rerank | 3, 4 |
| `generate.py` | Cited answers with Claude | 4 |
| `evaluate.py` | Retrieval metrics and an LLM judge | 5 |
| `agent.py` | Agentic multi-step retrieval | 6 |

The sample handbook is five short policy documents written by a script, so every lesson
runs on a laptop without downloading a dataset. Once it works, the capstone asks you to
point the same code at a real document set of your choice.

## A mental model to keep

Think of the model as a careful reader who has never seen your documents and who only
reads what you put on the desk. Retrieval decides what lands on the desk. Augmentation
decides how it is laid out and what the instructions say. Generation is the reading and
writing. When an answer is wrong, ask in order: was the right page on the desk, was it
laid out clearly, and did the reader use it? That order is also the order of the
cheapest fixes.

### Key takeaways

- RAG retrieves passages first and makes the model answer from them, with citations.
- If the corpus fits in context and changes rarely, a cached long prompt may be simpler.
- Most failures start before generation: missing text, bad chunks or missed retrieval.
- Measure each stage separately so you know which one to fix.
