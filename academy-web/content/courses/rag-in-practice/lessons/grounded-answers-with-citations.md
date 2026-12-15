---
title: "Grounded answers with citations"
type: handsOn
estimatedMinutes: 85
objectives:
  - "Pass retrieved chunks to Claude as search result blocks and get machine-readable citations back"
  - "Write a system prompt that keeps answers grounded and handles missing information"
  - "Handle refusals, thinking blocks and token usage in the response"
resources:
  - title: "Citations"
    url: "https://platform.claude.com/docs/en/build-with-claude/citations"
    type: documentation
    source: "Anthropic"
    note: "Search result blocks, citation types and the fields each citation carries."
exercises:
  - title: "Show sources the way a user would want"
    prompt: |
      Change the `__main__` block of `generate.py` so it prints the answer
      with a numbered marker after each cited sentence, like "[1]", and then
      a numbered source list underneath with the document and the quoted
      text. Reuse the same number when two citations point to the same
      document.
    hint: "Walk the text blocks in order. Each text block carries its own citations list, so you know which piece of text each citation belongs to."
    solution: |
      ```python
      def render(response) -> str:
          numbers, out, notes = {}, [], []
          for block in response.content:
              if block.type != "text":
                  continue
              out.append(block.text)
              for cite in block.citations or []:
                  if cite.source not in numbers:
                      numbers[cite.source] = len(numbers) + 1
                      notes.append(f"[{numbers[cite.source]}] {cite.source}: \"{cite.cited_text}\"")
                  out.append(f" [{numbers[cite.source]}]")
          return "".join(out).strip() + "\n\n" + "\n".join(notes)
      ```
      Call it on the raw response object (return it from `answer` or call the
      API directly). Each cited span of text ends with its marker, and the
      list gives the reader something to check.
quiz:
  - question: "What is the main advantage of search result blocks over pasting chunks into the prompt as plain text?"
    options:
      - "They are cheaper"
      - "Claude returns structured citations that point to the exact block and quote the text it used"
      - "They allow longer chunks"
    answer: 1
    explanation: "With citations enabled, each cited span of the answer comes with the source, title and quoted text, so your code can show and verify sources instead of parsing [1] markers out of free text."
  - question: "Why does answer() check stop_reason before reading the text?"
    options:
      - "To detect when the model declined the request, so the app can show a clear message instead of an empty or partial answer"
      - "Because the text is empty until stop_reason is set"
      - "It is required by the SDK"
    answer: 0
    explanation: "Safety systems can decline a request with stop_reason 'refusal'. Checking first keeps the app from treating a refusal as an answer."
  - question: "Why can't this lesson's call also use structured outputs to return JSON?"
    options:
      - "Structured outputs only work with Haiku"
      - "Citations and structured outputs cannot be combined in one request; the API returns an error"
      - "JSON is not allowed in system prompts"
    answer: 1
    explanation: "Citations interleave quotes with text, which conflicts with a strict JSON schema. When you need both, keep citations for the answer and build your own structure in code from the returned blocks."
---

Retrieval gives you the right passages. Generation must now turn them into an answer
that is correct, uses only those passages, and shows where each claim came from. A
citation is what turns "the bot says" into "the handbook says, here", and it is the
fastest way for a user, or a reviewer, to catch a mistake. This lesson replaces the
home-made numbered passages from module 1 with Claude's built-in search result blocks,
which return structured citations you can display and check.

## Search result blocks

The Claude API accepts retrieved passages as content blocks of type `search_result`.
Each one has a `source` (any string you choose, such as a path or URL), a `title`, and
its text inside `content`. With `"citations": {"enabled": True}` on each block, Claude
cites the blocks it uses. In the response, each text block can carry a `citations`
list; for search results, every citation has the type `search_result_location` and
includes the `source`, the `title`, the `cited_text` it quoted, and the position of the
quote (`search_result_index`, `start_block_index`, `end_block_index`).

This design has two practical benefits. The quote is copied from your passage, not
paraphrased, so you can show it verbatim. And because the citation is attached to the
piece of answer text it supports, you know which sentence rests on which source.

## The generation module

```python title="generate.py"
"""Answer a question from retrieved chunks with Claude, returning cited sources."""
import os

import anthropic

from ingest import Chunk

ANSWER_MODEL = os.getenv("ANSWER_MODEL", "claude-sonnet-5-5")

SYSTEM = (
    "You answer questions about the company handbook using only the search results "
    "provided. If the results do not contain the answer, say you could not find it in "
    "the handbook and suggest who to ask. Keep answers short and specific, and quote "
    "numbers exactly as the handbook states them."
)


def as_search_results(hits: list[tuple[Chunk, float]]) -> list[dict]:
    return [
        {
            "type": "search_result",
            "source": f"handbook/{c.doc}.md",
            "title": c.section,
            "content": [{"type": "text", "text": c.text}],
            "citations": {"enabled": True},
        }
        for c, _ in hits
    ]


def answer(client: anthropic.Anthropic, question: str,
           hits: list[tuple[Chunk, float]]) -> dict:
    response = client.messages.create(
        model=ANSWER_MODEL,
        max_tokens=4000,
        system=SYSTEM,
        output_config={"effort": "medium"},
        messages=[{
            "role": "user",
            "content": as_search_results(hits) + [{"type": "text", "text": question}],
        }],
    )
    if response.stop_reason == "refusal":
        return {"answer": "The model declined to answer this question.", "sources": []}

    parts, sources = [], []
    for block in response.content:
        if block.type != "text":            # skip thinking blocks
            continue
        parts.append(block.text)
        for cite in block.citations or []:
            if cite.type == "search_result_location":
                sources.append({"source": cite.source, "quote": cite.cited_text})
    return {"answer": "".join(parts).strip(), "sources": sources,
            "usage": response.usage.model_dump()}


if __name__ == "__main__":
    from ingest import load_chunks
    from retrieve import Retriever

    client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY or an `ant auth login` profile
    retriever = Retriever(load_chunks())
    question = "How many sick days do I get, and when do I need a doctor's note?"
    result = answer(client, question, retriever.search(question))
    print(result["answer"])
    for s in result["sources"]:
        print(f"  - {s['source']}: \"{s['quote']}\"")
```

Run `uv run generate.py`. It retrieves chunks for a two-part question about sick leave
and prints the answer followed by each cited source and quote. You should see both
facts, 10 days and a doctor's note after 3 consecutive working days, each tied to the
sick leave passage.

## Reading the code

**The model.** `claude-sonnet-5-5` is a strong, fast model for answering from provided
text. The model name comes from an environment variable so you can try others without
code changes. In module 5 a cheaper model, `claude-haiku-5-5`, grades answers.

**Effort.** `output_config={"effort": "medium"}` asks the model for moderate depth of
reasoning. Answering from a few short passages rarely needs more, and lower effort
means faster, cheaper answers. Raise it if your evaluation shows the model missing
conditions spread across passages.

**The system prompt** gives four instructions: use only the search results, say so when
the answer is missing, keep answers short, and quote numbers exactly. The last one
matters more than it looks: a model that rounds "1.67 days" to "about 2 days" is wrong
in a way users act on.

**Refusals.** If a request is declined, the response has `stop_reason` set to
`"refusal"`. The code returns a clear message instead of an empty answer.

**Thinking blocks.** Current Claude models can return thinking blocks alongside text.
The loop keeps only text blocks, which is also where citations live.

**Usage.** `response.usage` reports input and output tokens. Keep it; module 6 uses it
to track cost per answer.

## Prompting for grounded answers

A few habits make answers more trustworthy:

- **Give the model a way out.** "If the results do not contain the answer, say so" is
  the single most effective instruction against invented answers. Pair it with an
  evaluation set that includes unanswerable questions, so you know it works.
- **Put the passages before the question.** Long material first, the request last,
  tends to work better than the reverse.
- **Do not ask for knowledge outside the passages** unless you want it, and if you do,
  ask the model to label it clearly as general knowledge.
- **Keep the system prompt stable.** If you later enable prompt caching, a fixed system
  prompt and tool list can be cached across requests.

One limitation to know: citations cannot be combined with structured outputs in the
same request. If your app needs JSON, keep citations for the answer and assemble the
JSON in your own code from the returned blocks, as `answer()` does with its dictionary.

### Key takeaways

- Pass chunks as search result blocks with citations enabled to get quotes tied to the
  text they support.
- Instruct the model to answer only from the results and to say when it cannot.
- Check for refusals, skip non-text blocks, and record token usage.
- Show citations to users; they are the cheapest way to catch a wrong answer.
