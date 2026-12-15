---
title: "Chunking strategies that keep meaning intact"
type: handsOn
estimatedMinutes: 80
objectives:
  - "Split documents into heading-aware chunks with a size limit and overlap"
  - "Explain the trade-off between small and large chunks for search and for answer quality"
  - "Measure the effect of a chunking setting instead of guessing"
resources:
  - title: "bm25s on GitHub"
    url: "https://github.com/xhluca/bm25s"
    type: tool
    source: "Xing Han Lu"
    note: "Tokenizer, stopword and stemmer options used in the experiment."
exercises:
  - title: "Find the breaking point"
    prompt: |
      Add two more settings to `chunk_experiment.py`: 8 words with overlap 2,
      and 60 words with overlap 0. Before running, write down what you expect
      for hit@1 and hit@3. Then run it and explain any surprise in two
      sentences.
    hint: "Very small chunks cut facts in half. Zero overlap can split a sentence that sits on a window boundary."
    solution: |
      ```python
      for size, overlap in [(8, 2), (15, 5), (40, 10), (60, 0), (180, 30)]:
          settings[f"sections, {size} words, overlap {overlap}"] = sectioned(folder, size, overlap)
      ```
      With 8-word windows the phrase being checked is often split across two
      chunks, so the hit rate drops. On this small handbook 60 words with no
      overlap behaves like 180 words, because no section is longer than 60
      words. The lesson: an experiment only tells you about the documents you
      ran it on, so repeat it on your own data.
quiz:
  - question: "Why does ingest.py keep the parent heading in each chunk's section path?"
    options:
      - "It makes chunk ids unique"
      - "A paragraph such as 'Up to 5 days carry over' is ambiguous without knowing it is about annual leave"
      - "BM25 cannot index text without headings"
    answer: 1
    explanation: "Chunks are read out of context. The heading path restores the context that the paragraph relied on, both for search and for the model."
  - question: "What is the main cost of very large chunks?"
    options:
      - "They cannot be embedded"
      - "Each one mixes several topics, which blurs search and sends the model more irrelevant text per answer"
      - "They break citations"
    answer: 1
    explanation: "A big chunk is more likely to contain the answer, but it also contains a lot that is not the answer. Embedding a mixed chunk averages its topics, and every retrieved chunk costs tokens and attention."
  - question: "In the experiment, whole documents scored the best hit@1 on the sample handbook. Why is that not a reason to use whole documents as chunks in general?"
    options:
      - "The handbook documents are tiny; real documents run to dozens of pages and would flood the prompt"
      - "Whole documents cannot be cited"
      - "BM25 does not work on long text"
    answer: 0
    explanation: "Each handbook file is about 100 words, so a whole document is a reasonable chunk. A 40 page manual is not. The hit rate also ignores how much text the model has to read, which the metric cannot see."
videos:
  - youtubeId: "8OJC21T2SL4"
    title: "The 5 Levels Of Text Splitting For Retrieval"
    channel: "Greg Kamradt"
---

Chunking decides what the unit of search is. Too small, and a fact is cut in half or
loses the context that made it meaningful. Too large, and each chunk mixes many topics,
search becomes blurry, and every answer drags in pages of irrelevant text. There is no
universal best size, but there are good defaults and a simple way to check them on your
own documents, which is what this lesson covers.

## Three ideas that matter

**Respect structure first.** Headings, sections and list items are boundaries the
author chose. Splitting inside a section before you split across sections keeps related
sentences together. For Markdown and HTML this is easy because headings are marked up.
For PDFs, headings are just bigger text; you can often recover them from layout or a
table of contents, or fall back to page and paragraph boundaries.

**Cap the size with a window.** Some sections are long. Split them into windows of a
fixed number of words (or tokens) so no chunk is too big for the embedding model or the
prompt. Embedding models have an input limit, and text past it is cut off silently, so
a cap protects you from chunks that are only half indexed.

**Overlap the windows.** If a window boundary falls in the middle of the key sentence,
neither half may match the question. Repeating the last few dozen words of one window
at the start of the next makes that much less likely, at the cost of some duplicate text
in the index.

A sensible starting point for prose is 150 to 300 words per chunk with 10 to 20 percent
overlap, split along headings. Then measure.

## The ingestion module

This file is the ingestion code used for the rest of the course. It combines the
loading and cleaning from the previous lesson with heading-aware chunking, and saves
the result as JSON Lines so later steps can load it without re-reading the documents.

```python title="ingest.py"
"""Load documents, split them into heading-aware chunks and save chunks.jsonl."""
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Chunk:
    id: str
    doc: str
    section: str
    text: str


def load_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)
    return path.read_text(encoding="utf-8", errors="replace")


def clean(body: str) -> str:
    """Tidy one section body (headings are already split off)."""
    body = re.sub(r"-\n(?=[a-z])", "", body)              # re-join hyphenated words
    body = re.sub(r"(?<!\n)\n(?!\n|- |\d+\. )", " ", body)  # unwrap hard-wrapped lines
    body = re.sub(r"[ \t]+", " ", body)
    return re.sub(r"\n{3,}", "\n\n", body).strip()


def split_sections(text: str) -> list[tuple[str, str]]:
    """Return (heading path, body) pairs, keeping the parent heading in the path."""
    sections, path, body = [], [], []
    for line in text.replace("\r\n", "\n").split("\n"):
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            if body and "".join(body).strip():
                sections.append((" > ".join(path), "\n".join(body).strip()))
            level = len(m.group(1))
            path = path[: level - 1] + [m.group(2).strip()]
            body = []
        else:
            body.append(line)
    if body and "".join(body).strip():
        sections.append((" > ".join(path), "\n".join(body).strip()))
    return sections


def window(words: list[str], size: int, overlap: int) -> list[str]:
    if len(words) <= size:
        return [" ".join(words)]
    step = size - overlap
    return [" ".join(words[i : i + size]) for i in range(0, len(words) - overlap, step)]


def chunk_document(doc: str, text: str, size: int = 180, overlap: int = 30) -> list[Chunk]:
    chunks = []
    for section, body in split_sections(text):
        for piece in window(clean(body).split(), size, overlap):
            chunks.append(Chunk(id=f"{doc}#{len(chunks)}", doc=doc, section=section,
                                text=piece))
    return chunks


def ingest(folder: str = "data/handbook", out: str = "data/chunks.jsonl") -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(folder).glob("*")):
        if path.suffix.lower() in {".md", ".txt", ".pdf"}:
            chunks += chunk_document(path.stem, load_text(path))
    with open(out, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c)) + "\n")
    print(f"{len(chunks)} chunks from {folder} -> {out}")
    return chunks


def load_chunks(path: str = "data/chunks.jsonl") -> list[Chunk]:
    with open(path, encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]


if __name__ == "__main__":
    for c in ingest()[:3]:
        print(c.id, "|", c.section, "|", c.text[:60])
```

Run `uv run ingest.py`. On the sample handbook you get 15 chunks, one per section,
because no section is longer than the 180-word window. The first lines printed look like
`expenses#0 | Expenses and reimbursement > What you can claim | Travel, accommodation and
meals...`.

A few details are worth a closer look:

- `split_sections` tracks a heading path. When it meets a `##` heading it keeps the `#`
  title above it, so each chunk carries "Leave policy > Sick leave", not just "Sick
  leave".
- `clean` runs on each section body, after headings are separated, so a heading never
  gets merged into its first sentence.
- Chunk ids such as `leave-policy#1` are stable as long as the document and the
  settings do not change. The evaluation set in module 5 uses them to say which chunk
  answers which question. If you change chunk settings, regenerate the ids in the
  evaluation set too, or match on text instead, as the experiment below does.
- PDFs have no `#` headings, so a PDF becomes one section with an empty path and is
  split only by the window. Adding PDF heading detection is a good extension for the
  capstone.

## Measure, do not guess

The experiment below builds a BM25 index for several chunking settings and checks how
often the passage containing the answer lands in the top 1 and top 3 results. It
matches on a phrase only the right passage contains, so it works for any chunking
setting without relabelling.

```python title="chunk_experiment.py"
"""Compare chunking settings by how often BM25 puts the answer in the top k."""
from pathlib import Path

import bm25s

from ingest import Chunk, chunk_document, load_text

# Each question is paired with a phrase that only the right passage contains.
CHECKS = [
    ("How many sick days do I get?", "10 days of paid sick leave"),
    ("When do carried-over leave days expire?", "expire on 31 March"),
    ("What is the meal allowance in expensive cities?", "85 USD"),
    ("Do I need a receipt for a 40 dollar taxi?", "itemised receipt"),
    ("Who do I tell if I lose my phone?", "within 1 hour"),
    ("Can I work from Spain for a month?", "20 working days"),
    ("How much can I spend on courses and books?", "1,000 USD"),
]


def whole_documents(folder: Path) -> list[Chunk]:
    return [Chunk(id=p.stem, doc=p.stem, section="", text=load_text(p))
            for p in sorted(folder.glob("*.md"))]


def sectioned(folder: Path, size: int, overlap: int) -> list[Chunk]:
    chunks = []
    for p in sorted(folder.glob("*.md")):
        chunks += chunk_document(p.stem, load_text(p), size=size, overlap=overlap)
    return chunks


def hit_rate(chunks: list[Chunk], k: int = 1) -> float:
    texts = [f"{c.section}\n{c.text}" for c in chunks]
    index = bm25s.BM25()
    index.index(bm25s.tokenize(texts, stopwords="en", show_progress=False),
                show_progress=False)
    hits = 0
    for question, phrase in CHECKS:
        ids, _ = index.retrieve(bm25s.tokenize([question], stopwords="en",
                                                show_progress=False),
                                k=min(k, len(chunks)), show_progress=False)
        hits += any(phrase in chunks[int(i)].text for i in ids[0])
    return hits / len(CHECKS)


if __name__ == "__main__":
    folder = Path("data/handbook")
    settings = {"whole documents": whole_documents(folder)}
    for size, overlap in [(15, 5), (40, 10), (180, 30)]:
        settings[f"sections, {size} words, overlap {overlap}"] = sectioned(folder, size, overlap)
    print(f"{'setting':<34}{'chunks':>7}{'hit@1':>8}{'hit@3':>8}")
    for name, chunks in settings.items():
        print(f"{name:<34}{len(chunks):>7}{hit_rate(chunks, 1):>8.2f}{hit_rate(chunks, 3):>8.2f}")
```

Run `uv run chunk_experiment.py`. On the sample handbook you should see a table close to
this one:

```text
setting                            chunks   hit@1   hit@3
whole documents                         5    0.71    1.00
sections, 15 words, overlap 5          34    0.57    0.86
sections, 40 words, overlap 10         15    0.57    1.00
sections, 180 words, overlap 30        15    0.57    1.00
```

## Reading the results honestly

Three things stand out. First, 15-word windows lose a question at k=3: some facts are
split across windows and neither piece ranks well. Second, 40 and 180 words give the
same result because no section is longer than 40 words, so both settings produce the
same chunks. Third, whole documents look best at hit@1. That is a property of this tiny
handbook, where each document is about 100 words, and the metric does not count how
much text the model then has to read. On a real 40 page manual, whole-document chunks
would be useless.

The more interesting finding is in the misses. If you print the top hit for each
question, "Who do I tell if I lose my phone?" fails at every chunk size. The handbook
says "lost device" and "phones"; the question says "lose" and "phone". BM25 with this
tokenizer matches exact word forms only. No chunking setting fixes a vocabulary problem.
That is the job of the next module, which adds stemming, embeddings and hybrid search.

### Key takeaways

- Split along the author's structure first, then cap long sections with an overlapping
  window.
- Keep the heading path with each chunk; it restores context the paragraph lost.
- Measure chunking on your own documents with a small set of questions.
- When a miss does not change with chunk size, the problem is elsewhere, usually
  vocabulary.
