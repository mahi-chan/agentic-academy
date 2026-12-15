---
title: "Your first RAG pipeline in one file"
type: handsOn
estimatedMinutes: 75
objectives:
  - "Set up a Python project with uv and the five libraries used in this course"
  - "Build a working retrieve, augment and generate loop with BM25 and Claude in under 50 lines"
  - "Spot the weaknesses of a naive pipeline so the later modules have a clear target"
resources:
  - title: "Installing uv"
    url: "https://docs.astral.sh/uv/getting-started/installation/"
    type: documentation
    source: "Astral"
    note: "Install options for macOS, Linux and Windows."
  - title: "bm25s on GitHub"
    url: "https://github.com/xhluca/bm25s"
    type: tool
    source: "Xing Han Lu"
    note: "The fast BM25 library used for lexical search throughout the course."
exercises:
  - title: "Make the assistant admit what it does not know"
    prompt: |
      Ask `first_rag.py` three questions that the handbook does not answer
      (for example about a company car, gym membership and a pension match).
      Record what it says. Then change the system prompt so it always answers
      "I could not find that in the handbook." when the passages do not
      contain the answer, and run the same three questions again.
    hint: "Give the model an exact sentence to use. Vague instructions such as 'be careful' are easy to ignore."
    solution: |
      ```python
      system=(
          "Answer using only the numbered passages and cite them like [1]. "
          "If the passages do not contain the answer, reply exactly: "
          "I could not find that in the handbook."
      )
      ```
      A fixed sentence is also easy to detect in code, which you will use in
      module 5 to score how often the assistant correctly declines.
quiz:
  - question: "In first_rag.py, why does the search function drop hits with a BM25 score of 0?"
    options:
      - "A score of 0 means no query word appears in the chunk, so it cannot help the answer"
      - "BM25 scores of 0 crash the Claude API"
      - "It makes the index smaller"
    answer: 0
    explanation: "BM25 only rewards shared terms. A zero score means the chunk shares no (non stopword) term with the question, so passing it to the model only adds noise."
  - question: "Why are the passages numbered and labelled with their file name in the prompt?"
    options:
      - "Claude requires numbered input"
      - "So the model can cite a specific passage and a person can check it"
      - "To make the prompt shorter"
    answer: 1
    explanation: "Labels give the model something concrete to cite. In module 4 you replace this home-made format with search result blocks, which give you machine-readable citations."
  - question: "The question 'How long is maternity leave?' gets no relevant passage although the handbook covers it. What is the most likely cause?"
    options:
      - "The model is too small"
      - "The handbook says 'parental leave' and 'birth parents', so lexical search finds no shared word"
      - "max_tokens is too low"
    answer: 1
    explanation: "This is the vocabulary mismatch problem. Lexical search needs shared words. Embeddings, added in module 3, match on meaning and fix this case."
videos:
  - youtubeId: "sVcwVQRHIc8"
    title: "Learn RAG From Scratch – Python AI Tutorial from a LangChain Engineer"
    channel: "freeCodeCamp.org"
  - youtubeId: "qN_2fnOPY-M"
    title: "Local Retrieval Augmented Generation (RAG) from Scratch (step by step tutorial)"
    channel: "Daniel Bourke"
---

The quickest way to understand RAG is to build the smallest version that works and
then watch where it breaks. In this lesson you set up the project you will grow for
the rest of the course, generate a sample handbook, and write a complete pipeline in a
single file: split documents into paragraphs, search them with BM25, and ask Claude to
answer from the top results. It is deliberately naive. Every later module replaces
one naive part with something better, and you will be able to measure the gain.

## Set up the project

This course uses [uv](https://docs.astral.sh/uv/) to manage Python and dependencies,
because it creates the virtual environment and lock file for you and is fast. If you
prefer pip and venv, the same package names work. Python 3.11 or newer is fine; the
code was tested on Python 3.13.

```bash
uv init docsqa
cd docsqa
uv add sentence-transformers faiss-cpu bm25s anthropic pypdf
```

That one command installs everything the course needs:

| Package | Used for | Module |
| --- | --- | --- |
| `bm25s` | Fast lexical (keyword) search | 1, 3 |
| `pypdf` | Reading text out of PDF files | 2 |
| `sentence-transformers` | Embedding models and cross-encoder rerankers | 3, 4 |
| `faiss-cpu` | Vector similarity search | 3 |
| `anthropic` | Calling Claude to write answers and judge them | 1, 4, 5, 6 |

`sentence-transformers` pulls in PyTorch, so the first install takes a few minutes.
The models in this course are small enough to run on a laptop CPU.

To call Claude you need credentials for the Claude API. The simplest route on your own
machine is the browser sign-in from the `ant` command line tool; an API key from the
Claude Console works too. The Python client picks up either one with no code changes.

```bash
ant auth login   # or set ANTHROPIC_API_KEY
```

## Create a sample handbook

Real document sets are messy, private or huge, which makes them poor teaching
material. The course uses a small, invented company handbook for a company called
Northwind instead. It has five short documents with precise facts (day counts,
amounts, deadlines) that are easy to check, which matters once you start measuring.
In the capstone you point the same code at documents you care about.

Save this as `make_corpus.py` and run it with `uv run make_corpus.py`.

```python title="make_corpus.py"
"""Write a small sample handbook so every lesson runs offline."""
from pathlib import Path

DOCS = {
    "leave-policy.md": """# Leave policy

## Annual leave
Full-time employees receive 20 days of paid annual leave per calendar year.
Leave accrues monthly at 1.67 days. Up to 5 unused days carry over to the
next year and expire on 31 March.

## Sick leave
Employees receive 10 days of paid sick leave per year. A doctor's note is
required for absences longer than 3 consecutive working days.

## Parental leave
Birth parents receive 16 weeks of fully paid leave. Non-birth parents receive
8 weeks of fully paid leave, which can be taken within 12 months of the birth
or adoption.
""",
    "expenses.md": """# Expenses and reimbursement

## What you can claim
Travel, accommodation and meals on business trips can be claimed. The daily
meal limit is 60 USD in most cities and 85 USD in high-cost cities listed in
the travel guide.

## How to claim
Submit claims in the finance portal within 30 days of the expense, with an
itemised receipt for every amount above 25 USD. Claims are paid with the next
monthly salary.

## Equipment
Home-office equipment up to 400 USD per year can be claimed with manager
approval. Laptops and phones are provided by IT and cannot be claimed.
""",
    "security.md": """# Information security

## Passwords and MFA
All accounts must use multi-factor authentication. Passwords must be at least
14 characters and are stored only in the company password manager.

## Reporting incidents
Report a lost device or suspected phishing to the security team within 1 hour
using the #security-help channel or security@northwind.example.

## Data classes
Data is classed as Public, Internal, Confidential or Restricted. Restricted
data, such as customer payment details, must never leave approved systems.
""",
    "remote-work.md": """# Remote and hybrid work

## Eligibility
Employees who have passed their 3-month probation can work remotely up to
3 days per week. Fully remote arrangements need director approval.

## Working from abroad
Working from another country is allowed for up to 20 working days per year,
and needs HR approval at least 2 weeks before travel because of tax rules.

## Core hours
Core collaboration hours are 10:00 to 15:00 in the employee's team time zone.
""",
    "onboarding.md": """# Onboarding

## First week
New starters receive their laptop on day one, meet their onboarding buddy and
complete security training within 5 working days.

## Probation
Probation lasts 3 months. A review meeting with the manager happens in week 6
and at the end of month 3.

## Learning budget
Every employee has a learning budget of 1,000 USD per year for courses,
books and conferences, approved by their manager.
""",
}

def main(out_dir: str = "data/handbook") -> None:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    for name, text in DOCS.items():
        (root / name).write_text(text, encoding="utf-8")
    print(f"Wrote {len(DOCS)} documents to {root}/")

if __name__ == "__main__":
    main()
```

You now have `data/handbook/` with five Markdown files. Each has a `#` title and `##`
sections. Keep that structure in mind: module 2 uses headings to make better chunks.

## The whole pipeline in one file

The script below does all three RAG stages. Read it top to bottom before running it.

```python title="first_rag.py"
"""A complete RAG pipeline in one file: BM25 search plus one Claude call."""
from pathlib import Path

import anthropic
import bm25s

# 1. Ingest: one chunk per paragraph, labelled with its file name.
chunks = []
for path in sorted(Path("data/handbook").glob("*.md")):
    for para in path.read_text(encoding="utf-8").split("\n\n"):
        if para.strip() and not para.startswith("# "):
            chunks.append({"source": path.name, "text": para.strip()})

# 2. Index: BM25 over the paragraph text.
retriever = bm25s.BM25()
retriever.index(bm25s.tokenize([c["text"] for c in chunks], stopwords="en"))


def search(question: str, k: int = 3) -> list[dict]:
    ids, scores = retriever.retrieve(bm25s.tokenize([question], stopwords="en"), k=k)
    return [chunks[int(i)] for i, s in zip(ids[0], scores[0]) if s > 0]


# 3. Augment and generate.
client = anthropic.Anthropic()


def ask(question: str) -> str:
    hits = search(question)
    context = "\n\n".join(f"[{i}] ({h['source']})\n{h['text']}" for i, h in enumerate(hits, 1))
    response = client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=2000,
        system=("Answer using only the numbered passages. Cite them like [1]. "
                "If they do not contain the answer, say you could not find it."),
        messages=[{"role": "user",
                   "content": f"<passages>\n{context}\n</passages>\n\nQuestion: {question}"}],
    )
    return "".join(b.text for b in response.content if b.type == "text")


if __name__ == "__main__":
    for q in ["How many sick days do I get?", "Can I claim a new laptop?",
              "Is there a company car scheme?"]:
        print(f"Q: {q}\nA: {ask(q)}\n")
```

Run it with `uv run first_rag.py`. Here is what each part does.

**Ingest.** Every paragraph becomes a chunk, tagged with the file it came from.
Splitting on blank lines is the simplest chunking rule there is. It works here because
the handbook paragraphs are short and self-contained. Headings are skipped because a
heading alone answers nothing.

**Index.** `bm25s.tokenize` lowercases the text, splits it into words and removes
English stopwords such as "the" and "of". `BM25().index` builds the scoring tables.
BM25 is the classic search engine formula: a chunk scores higher when it contains the
query's words, especially rare words, and it does not over-reward a word that repeats
many times or a chunk that is simply long.

**Retrieve.** `retrieve` returns two arrays shaped `(number of queries, k)`: chunk
positions and scores. We search one question at a time, so we take row `[0]`. Hits
with a score of zero share no word with the question and are dropped.

**Augment.** The top passages are numbered and wrapped in a `<passages>` tag, followed
by the question. Tags such as this make it clear to the model which text is reference
material and which is the request.

**Generate.** One call to `messages.create` with `claude-sonnet-5-5`, a good balance of
quality, speed and price for answering from given text. The system prompt tells the
model to use only the passages and to cite them. The response is a list of content
blocks; the loop keeps the text blocks and ignores any others, such as thinking blocks,
which current models can return.

## Read the answers critically

For "How many sick days do I get?" you should see an answer of 10 days with a citation
to the leave policy passage. That is the happy path. Now try the questions below and
note what happens to each:

- "How long is maternity leave?" The handbook says "parental leave" and "birth
  parents". BM25 needs the same words, so it may retrieve the wrong passage or nothing.
- "Can I claim a new laptop?" The answer depends on two facts in one paragraph
  (equipment up to 400 USD, but laptops come from IT). Does the model notice both?
- "Is there a company car scheme?" The handbook does not say. Does the model admit it,
  or does it guess?

These three questions map onto the main topics of the course. Vocabulary mismatch is a
retrieval problem that embeddings and hybrid search fix (module 3). Answers that need
the right part of a long passage depend on chunking (module 2) and ranking (module 4).
Guessing when the answer is missing is a generation problem, fixed with better
instructions, structured citations, and an evaluation set that includes unanswerable
questions (modules 4 and 5).

## Common setup problems

- **Authentication errors.** The client raises an authentication error when it finds no
  credentials. Run `ant auth login` again, or check that `ANTHROPIC_API_KEY` is set in
  the same shell.
- **Slow first install.** PyTorch is large. Later installs reuse uv's cache.
- **Empty results.** If every search returns nothing, check that you ran
  `make_corpus.py` from the project folder so `data/handbook/` exists.

### Key takeaways

- A working RAG pipeline is three small steps: search, build a prompt from the hits,
  and ask the model to answer only from them.
- Lexical search is fast and precise but fails when the question uses different words
  from the document.
- Tell the model exactly what to say when the passages do not contain the answer.
- Keep this file. You will compare every improvement in the course against it.
