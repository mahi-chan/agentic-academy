---
title: "Multimodal RAG: answering questions over your photos"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Combine image retrieval and a VLM into retrieval-augmented answers with image citations"
  - "Route aggregate questions to structured data extracted once, instead of to a model"
  - "Explain when page-image retrieval such as ColPali beats text extraction for documents"
resources:
  - title: "ColPali: Efficient Document Retrieval with Vision Language Models"
    url: "https://arxiv.org/abs/2407.01449"
    type: paper
    source: "Faysse et al., 2024"
    note: "Retrieves document pages by embedding the page images directly, with late interaction."
  - title: "Image-text-to-text task guide"
    url: "https://huggingface.co/docs/transformers/tasks/image_text_to_text"
    type: documentation
    source: "Hugging Face"
    note: "Multi-image prompts, the basis of sending several retrieved images in one call."
videos:
  - youtubeId: "_h6SN1WwnLs"
    title: "Optimizing ColPali for Retrieval at Scale, from Theory to Practice"
    channel: "Qdrant Vector Search"
    note: "How page-image retrieval works and what it takes to run it on a large document collection."
exercises:
  - title: "Measure the assistant end to end"
    prompt: |
      Write 10 questions about your receipts whose answers you know from labels.jsonl (for example
      "What did the Volt Electronics receipt from 2026-09-12 total?"), plus 3 questions the photos
      cannot answer. For each, record whether the right receipt was retrieved, whether the answer was
      right, and whether it was cited. For the 3 unanswerable ones, check that the assistant said it
      cannot tell. Which stage fails most: retrieval or reading?
    hint: "answer() returns 'retrieved' and 'sources' as well as the text, so you can score retrieval and citation separately."
    solution: |
      ```python
      from assistant import CANT_TELL, answer

      cases = [
          ("What did the Volt Electronics receipt from 2026-09-12 total?", "r000", "27.77"),
          # ... nine more (question, receipt id, expected text) from labels.jsonl
      ]
      unanswerable = ["What was the cashier's name on the cafe receipt?",
                      "Which receipt was paid with a gift card?",
                      "What is the phone number of Northside Grocers?"]

      for q, rid, expected in cases:
          out = answer(q)
          print(f"retrieved {rid in out['retrieved']!s:<5} right {expected in out['answer']!s:<5} "
                f"cited {rid in out['sources']!s:<5} {q}")
      for q in unanswerable:
          print("abstained" if CANT_TELL.lower() in answer(q)["answer"].lower() else "ANSWERED", q)
      ```

      With 60 receipts from only four shops, retrieval is the weak stage for questions that name a
      date: CLIP sees "a receipt from an electronics shop" and cannot read the date, so several Volt
      Electronics receipts compete for four slots. The fix is to retrieve over the extracted ledger
      as well (filter by merchant and date, then send those images) rather than over pixels alone.
      Separating retrieval, reading and citation is the most useful habit in RAG evaluation: each
      stage needs a different fix.
quiz:
  - question: "Why does answer() send \"How much did I spend at Blue Fern Cafe?\" to the ledger instead of the VLM?"
    options:
      - "The answer depends on every matching receipt, more than retrieval returns, and adding numbers is a job for code"
      - "The VLM cannot read cafe receipts"
      - "The ledger is faster to load than the index"
    answer: 0
    explanation: "Retrieval returns the top k images. An aggregate needs all of them, and a sum computed from extracted totals is exact and auditable."
  - question: "What do the numbered citations in the assistant's answers let you check?"
    options:
      - "Which retrieved images the model says it used, so a person can open them and verify"
      - "The model's confidence"
      - "How long retrieval took"
    answer: 0
    explanation: "Citations turn an answer into a claim about specific images. answer() also keeps the citations that point at real images only."
  - question: "When does ColPali-style page-image retrieval have the biggest advantage over extracting text first?"
    options:
      - "For documents whose meaning is in layout, tables, charts and figures that text extraction loses"
      - "For plain text files"
      - "For product photos with no text"
    answer: 0
    explanation: "ColPali embeds page images directly, so tables and figures are searchable without an OCR pipeline that flattens them."
---

Retrieval-augmented generation (RAG) answers a question by first finding relevant material and then
asking a model to answer from it. Multimodal RAG does the same with images: find the photos, then let
a VLM read them. This lesson finishes `assistant.py`, which combines everything in the course: the
index from module 3, the VLM from module 4, extraction from module 5 and the honesty rules from the
last lesson.

## Two routes to an answer

Not every question should go to a model. SnapShelf sends questions down one of two routes:

1. **Image route.** "Is there a red handbag in my photos?" or "What did the Volt Electronics receipt
   say about batteries?" Retrieve the top k images by text, send them to the VLM in one call, and ask
   for an answer that cites the image numbers.
2. **Ledger route.** "How much did I spend at Blue Fern Cafe?" The answer depends on every matching
   receipt, possibly dozens, more than any retrieval step returns, and the arithmetic should be exact.
   So receipts are extracted once into a ledger (JSON Lines), and the answer is computed from it.

The second route is the lesson many RAG systems learn late: when a question is about structured
facts, extract the structure once and query it, instead of asking a model to read and add up
documents every time.

## The assistant

```python title="assistant.py"
"""SnapShelf: search photos by text, read receipts into JSON, and answer questions over images."""
import json
import re
import sys
from pathlib import Path

from index import search_image, search_text

LEDGER = Path("index/ledger.jsonl")
RECEIPT_WORDS = re.compile(r"\b(receipts?|spent|spend|paid|bought|total|tax|price|cost)\b", re.I)
SPEND = re.compile(r"\bhow much\b.*\b(spen[dt]|paid|pay)\b", re.I)
CANT_TELL = "I can't tell from these photos."
ANSWER_PROMPT = (
    "You are SnapShelf, an assistant for a personal photo collection of products and receipts. "
    "The {n} images above are numbered [1] to [{n}] in the order shown. Answer the question using only what "
    "you can see in them, and cite the image numbers you used, like [2]. If they do not show the answer, "
    f"reply exactly: {CANT_TELL}\nQuestion: {{question}}"
)


def _ask(paths, prompt, backend):
    if backend == "api":
        from api import ask_api
        return ask_api(paths, prompt)
    from vlm import ask
    return ask(paths, prompt, max_new_tokens=300)


def build_ledger(backend="local"):
    """Extract every receipt once and keep the JSON, so totals come from data, not from a model's memory."""
    from data import load_receipts
    from extract import ExtractionError, extract_receipt

    LEDGER.parent.mkdir(exist_ok=True)
    rows = []
    for r in load_receipts():
        try:
            receipt, problems = extract_receipt(r["path"], backend)
            rows.append({"id": r["id"], "path": r["path"], **receipt.model_dump(), "problems": problems})
        except (ExtractionError, RuntimeError) as err:
            rows.append({"id": r["id"], "path": r["path"], "error": str(err)})
    LEDGER.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows


def load_ledger():
    return [json.loads(line) for line in LEDGER.read_text().splitlines()]


def answer_from_ledger(question):
    """Spending questions: add up extracted totals for the shops named in the question."""
    rows = [r for r in load_ledger() if "error" not in r]
    shops = {r["merchant"] for r in rows if r["merchant"].lower() in question.lower()}
    picked = [r for r in rows if not shops or r["merchant"] in shops]
    total = sum(r["total"] for r in picked)
    flagged = [r["id"] for r in picked if r["problems"]]
    where = " and ".join(sorted(shops)) if shops else "all shops"
    text = f"You spent {total:.2f} at {where} across {len(picked)} receipts."
    if flagged:
        text += f" Check {', '.join(flagged)}: their totals did not add up when read."
    return {"answer": text, "sources": [r["id"] for r in picked], "route": "ledger"}


def answer(question, k=4, backend="local"):
    if SPEND.search(question) and LEDGER.exists():
        return answer_from_ledger(question)
    kind = "receipt" if RECEIPT_WORDS.search(question) else "product"
    hits = search_text(question, k=k, kind=kind)
    reply = _ask([h["path"] for h in hits], ANSWER_PROMPT.format(n=len(hits), question=question), backend)
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", reply) if 1 <= int(n) <= len(hits)})
    return {"answer": reply, "sources": [hits[i - 1]["id"] for i in cited],
            "retrieved": [h["id"] for h in hits], "route": f"images:{kind}"}


def main(argv):
    if not argv or argv[0] not in ("search", "similar", "extract", "ledger", "ask"):
        print("usage: python assistant.py search|similar|extract|ledger|ask [text or path] [--api]")
        return
    cmd, rest = argv[0], " ".join(argv[1:])
    backend = "api" if "--api" in argv else "local"
    rest = rest.replace("--api", "").strip()
    if cmd == "search":
        for h in search_text(rest, k=8):
            print(f"{h['score']:.3f}  {h['id']:<8} {h['kind']:<8} {h['name']}")
    elif cmd == "similar":
        for h in search_image(rest, k=8, kind="product"):
            print(f"{h['score']:.3f}  {h['id']:<8} {h['name']}")
    elif cmd == "extract":
        from extract import extract_receipt
        receipt, problems = extract_receipt(rest, backend)
        print(receipt.model_dump_json(indent=2))
        print("checks:", "all totals add up" if not problems else "; ".join(problems))
    elif cmd == "ledger":
        rows = build_ledger(backend)
        print(f"ledger: {sum('error' not in r for r in rows)} of {len(rows)} receipts read, saved to {LEDGER}")
    elif cmd == "ask":
        out = answer(rest, backend=backend)
        print(out["answer"])
        print(f"route {out['route']}  sources {out['sources']}")


if __name__ == "__main__":
    main(sys.argv[1:] if len(sys.argv) > 1 else ["help"])
```

**Routing.** `SPEND` catches spending questions; if a ledger exists, they go to `answer_from_ledger`.
Otherwise `RECEIPT_WORDS` decides whether to search receipts or products, using the `kind` filter from
module 3. Simple regular expressions are a fine first router; log the questions that land on the wrong
route and improve it from real examples.

**The image route.** `answer` retrieves k images (4 by default), sends them in order with a prompt
that numbers them [1] to [k], tells the model to use only what it sees, to cite image numbers, and to
reply with one exact sentence when the images do not show the answer. The citations are then parsed
and mapped back to item ids. Citations that point outside 1 to k are dropped: a model that cites
image [7] of four has made something up.

**The ledger route.** `build_ledger` runs `extract_receipt` on every receipt and stores the fields with
any `check_totals` problems. `answer_from_ledger` finds shop names that appear in the question, adds
up their totals, cites every receipt it used, and names receipts whose totals did not add up when
read, so the user knows which numbers to double-check.

## Running it

```bash title="terminal"
python assistant.py search "black leather wallet"
python assistant.py ledger
python assistant.py ask "How much did I spend at Blue Fern Cafe?"
python assistant.py ask "Which receipt from Paper Lantern Books included a notebook?"
python assistant.py ask "Is there a striped shirt in my photos?"
```

`ledger` extracts all 60 receipts once (minutes on a GPU, longer on a CPU; add `--api` to use the
hosted backend). Answers then have this shape:

```text title="output"
You spent <amount> at Blue Fern Cafe across <n> receipts.
route ledger  sources ['r001', 'r003', ...]
```

```text title="output"
<an answer that cites images such as [2]>
route images:receipt  sources ['r0..']
```

Check the ledger answer against the truth with three lines of Python over `labels.jsonl`. If it is
off, the "Check ..." note tells you which receipts to look at.

## Choosing k and the image budget

More retrieved images raise the chance the right one is included and lower the chance the model reads
it well: every image costs tokens, and models get worse at picking one detail from many images.
Four is a sensible start for receipts at 1,024 pixels. Measure retrieval recall separately from answer
accuracy (the exercise does this) so you know which one to fix. If retrieval is the problem, improve
the index or add metadata filters. If reading is the problem, send fewer, larger images.

## Documents: when to skip OCR

For long documents such as reports, manuals and slide decks, there are two RAG designs:

- **Extract then embed:** OCR or parse each page into text, chunk it, embed the text, retrieve chunks.
  Mature and cheap, but tables, charts and layout get flattened or lost.
- **Embed the page images:** ColPali, from Faysse et al., runs a VLM over each page image and keeps one
  vector per patch. A query is matched against all patch vectors with late interaction (each query
  token finds its best-matching patch). The paper reports that this beats modern text pipelines on its
  ViDoRe benchmark while being simpler. The cost is many vectors per page, which is what vector
  databases have been optimising for.

SnapShelf's receipts are short and structured, so extraction plus a ledger is the better fit. For a
folder of PDFs with charts, page-image retrieval is worth trying.

## Pitfalls

- **Answering without retrieval.** If search returns nothing relevant, the VLM still answers from the
  wrong images. The exact "I can't tell from these photos." reply, and checking it, is the guard.
- **Trusting citations blindly.** A cited image is a claim, not proof. The capstone asks you to check a
  sample by hand.
- **Stale ledgers.** When receipts are added, extract them and append to the ledger, or the ledger
  route will give a confident, outdated total.

### Key takeaways

- Multimodal RAG retrieves images by text, sends a few to a VLM in one call, and asks for numbered
  citations and an exact abstention phrase.
- Route aggregate questions to structured data extracted once; code adds up numbers better than models.
- For documents rich in layout, page-image retrieval such as ColPali is an alternative to OCR pipelines.
