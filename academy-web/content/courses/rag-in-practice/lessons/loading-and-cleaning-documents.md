---
title: "Loading and cleaning documents"
type: handsOn
estimatedMinutes: 70
objectives:
  - "Extract text from Markdown, plain text and PDF files with pypdf, and know what it cannot read"
  - "Inspect a document set before indexing it and catch empty, scanned or garbled pages"
  - "Clean extracted text without destroying structure such as lists and headings"
  - "Decide which metadata to keep with every chunk so answers can be cited and filtered"
resources:
  - title: "Extract Text from a PDF"
    url: "https://pypdf.readthedocs.io/en/6.18.0/user/extract-text.html"
    type: documentation
    source: "pypdf"
    note: "Explains plain and layout extraction modes and why PDF text extraction is hard."
exercises:
  - title: "Audit a real folder"
    prompt: |
      Put five to ten documents you actually use (PDF manuals, exported web
      pages, notes) in `data/mine/` and run `inspect_docs.py data/mine`.
      For every file, write one line: usable as is, needs cleaning, or needs
      OCR. For one PDF, compare `extraction_mode="plain"` with
      `extraction_mode="layout"` and decide which you would index.
    hint: "Pages with fewer than 20 words are the first place to look. Open the original next to the extracted text."
    solution: |
      There is no single right answer; the point is the habit. A typical
      result: Markdown and text files are usable as is, born-digital PDFs
      need light cleaning (headers, footers, hyphenation), and scanned PDFs
      show near-zero word counts and need OCR before they are worth
      indexing. Layout mode usually wins for tables and multi-column pages;
      plain mode is better for flowing prose.
quiz:
  - question: "inspect_docs.py reports 0 words on every page of a 30 page PDF. What is the most likely reason?"
    options:
      - "The PDF is encrypted with a password"
      - "The pages are scanned images, so there is no text layer to extract"
      - "pypdf only reads the first page"
    answer: 1
    explanation: "pypdf reads the text layer that a PDF stores. A scanned document is a stack of images with no text layer, so it needs OCR first. pypdf does not do OCR."
  - question: "Why should cleaning keep line breaks that start a list item?"
    options:
      - "Lists are easier for the embedding model to read when items stay separate"
      - "pypdf requires them"
      - "It saves tokens"
    answer: 0
    explanation: "Merging list items into one run-on sentence blurs which condition belongs to which rule. Keeping structure helps both search and the model's answer."
  - question: "Which piece of metadata is essential for every chunk in a cited Q&A assistant?"
    options:
      - "The number of words"
      - "The source document and section, so the answer can point to where it came from"
      - "The embedding model's name"
    answer: 1
    explanation: "Citations need a source. Section titles also improve retrieval, because they carry context that the chunk text alone may lack."
---

Retrieval can only find what ingestion put into the index. If a PDF table came out as
a jumble of numbers, or a scanned contract produced no text at all, no embedding model
or prompt will recover it. Teams that skip this step often spend weeks tuning retrieval
for problems that were really ingestion problems. This lesson builds the habit of
looking at your text before you index it, and the small cleaning functions the rest of
the course relies on.

## Where text comes from

Different formats need different handling:

- **Markdown and plain text** are the easy case. Read them as UTF-8 and keep the
  headings, which are free structure.
- **HTML** needs the boilerplate removed: navigation, cookie banners and footers repeat
  on every page and pollute search. Keep the main article and its headings.
- **Born-digital PDFs**, exported from a word processor, contain a text layer. pypdf can
  read it, but a PDF stores positioned glyphs, not paragraphs, so words can come out
  split, merged or in the wrong order, especially around columns and tables.
- **Scanned PDFs and images** contain no text layer. They need optical character
  recognition (OCR) before anything else. pypdf does not do OCR.

pypdf offers two extraction modes. The default, `extraction_mode="plain"`, emits text
in content stream order and works well for flowing prose. `extraction_mode="layout"`
tries to reproduce the visual layout with spaces and blank lines, which often keeps
table columns and multi-column pages readable. Try both on a sample of your files.

## Inspect before you index

The script below prints, for every document in a folder, how many words each page
yields and a short cleaned preview. Pages with very few words are flagged, because they
are usually scanned images, cover pages or diagrams.

```python title="inspect_docs.py"
"""Check how much usable text each document gives before you index it."""
import re
import sys
from pathlib import Path

from pypdf import PdfReader


def pdf_pages(path: Path, mode: str = "plain") -> list[str]:
    reader = PdfReader(path)
    return [page.extract_text(extraction_mode=mode) or "" for page in reader.pages]


def clean(body: str) -> str:
    body = re.sub(r"-\n(?=[a-z])", "", body)              # re-join hyphenated words
    body = re.sub(r"(?<!\n)\n(?!\n|- |\d+\. )", " ", body)  # unwrap hard-wrapped lines
    body = re.sub(r"[ \t]+", " ", body)
    return re.sub(r"\n{3,}", "\n\n", body).strip()


def report(path: Path) -> None:
    if path.suffix.lower() == ".pdf":
        pages = pdf_pages(path)
    else:
        pages = [path.read_text(encoding="utf-8", errors="replace")]
    print(f"\n{path.name}: {len(pages)} page(s)")
    for number, text in enumerate(pages, 1):
        words = len(text.split())
        flag = "  <- little or no text: scanned page or image?" if words < 20 else ""
        print(f"  page {number}: {words} words{flag}")
    preview = clean("\n\n".join(pages))[:300]
    print("  preview:", preview.replace("\n", " / "))


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/handbook")
    for path in sorted(folder.glob("*")):
        if path.suffix.lower() in {".md", ".txt", ".pdf"}:
            report(path)
```

Run it on the sample handbook with `uv run inspect_docs.py`, and on any folder with
`uv run inspect_docs.py path/to/folder`. On the handbook every file is one "page"
because Markdown has no pages, and the word counts should be around 70 to 100.

Notice that the preview runs a heading straight into its first sentence ("## What you
can claim Travel, accommodation..."). The cleaning function unwraps single line breaks,
and a heading sits on its own line. That is why the real ingestion code in the next
lesson splits documents into sections first and cleans each section body separately.

## What the cleaning rules do

Each line of `clean` fixes one common artifact of extracted text:

1. **Hyphenated line ends.** PDFs often break words across lines as "reimburse-\nment".
   The first rule joins them when the next line starts with a lowercase letter.
2. **Hard-wrapped lines.** Text extracted from PDFs and some plain text files has a
   newline every 70 to 90 characters. The second rule turns a single newline into a
   space unless it starts a list item (`- ` or `1. `) or is part of a blank line, so
   paragraphs and lists survive.
3. **Repeated spaces and tabs** collapse to one space.
4. **Runs of blank lines** collapse to one blank line.

Be conservative. Every rule you add can damage some document somewhere, so add a rule
only after you have seen the problem in your own data, and re-run the inspection
afterwards. A useful trick is to keep a handful of "nasty" sample files and look at
their cleaned output whenever you change a rule.

## Headers, footers and repeated text

Long PDFs repeat a header and footer on every page: the document title, a
confidentiality notice, a page number. Left in, these lines appear in every chunk and
make unrelated chunks look similar to the search engine. A simple fix is to count how
often each short line appears across pages and drop lines that appear on more than half
of them. Apply the same idea to HTML navigation menus. Check the result by eye; some
repeated lines, such as a table header, carry meaning.

## Keep the right metadata

Every chunk needs to remember where it came from. The minimum for this course is:

- **doc**: the document's name, used in citations.
- **section**: the heading path, such as "Leave policy > Sick leave". It is shown to the
  user, and module 3 prepends it to the chunk text before embedding because it adds
  context the paragraph itself lacks.
- **id**: a stable identifier like `leave-policy#1`, used by the evaluation set to say
  which chunk should be found for a question.

Real systems often add a page number, a URL, a last-updated date and an access level.
Dates let you prefer the newest version of a policy. Access levels let you filter out
chunks a user is not allowed to see before anything reaches the model; module 6
returns to this.

## Pitfalls to watch for

- **Silent empties.** `extract_text()` can return an empty string for a page without
  raising an error. Count words, as the script does, so you notice.
- **Encoding errors.** Reading text with `errors="replace"` avoids crashes on odd bytes,
  but the replacement character can hide real problems. Search your chunks for it.
- **Tables.** A table flattened into one line of numbers is nearly useless. For
  table-heavy documents, consider layout mode, a dedicated table extractor, or writing
  each table row as a short sentence ("Meal limit, high-cost city: 85 USD").

### Key takeaways

- Most RAG quality problems start in ingestion, so inspect your text before indexing.
- pypdf reads a PDF's text layer; scanned documents need OCR first.
- Clean with a few conservative rules, and only for problems you have seen.
- Keep the document, section and a stable id with every chunk.
