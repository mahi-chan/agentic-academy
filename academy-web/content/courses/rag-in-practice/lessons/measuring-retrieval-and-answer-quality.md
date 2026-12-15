---
title: "Measuring retrieval and answer quality"
type: handsOn
estimatedMinutes: 90
objectives:
  - "Compute recall@k, MRR and nDCG@k for retrieval and explain what each one rewards"
  - "Grade answers for correctness and faithfulness with an LLM judge that returns structured verdicts"
  - "Check the judge against human grades before trusting it"
resources:
  - title: "Structured outputs"
    url: "https://platform.claude.com/docs/en/build-with-claude/structured-outputs"
    type: documentation
    source: "Anthropic"
    note: "Used by the judge to return a validated verdict."
exercises:
  - title: "Run an A/B comparison"
    prompt: |
      Use `evaluate_retrieval` to compare three retrievers on your evaluation
      set: BM25 only, hybrid without reranking, and hybrid with reranking.
      Print one table with recall@4, MRR and nDCG@4 for each. Then write two
      sentences on which you would ship and why.
    hint: "evaluate_retrieval only needs an object with a search(question, k) method that returns (chunk, score) pairs. SparseIndex already has one."
    solution: |
      ```python
      from evaluate import evaluate_retrieval, load_eval
      from ingest import load_chunks
      from retrieve import Retriever, SparseIndex

      chunks, items = load_chunks(), load_eval()
      systems = {
          "bm25": SparseIndex(chunks),
          "hybrid": Retriever(chunks, rerank=False),
          "hybrid + rerank": Retriever(chunks, rerank=True),
      }
      for name, system in systems.items():
          m = evaluate_retrieval(system, items, k=4)
          print(f"{name:16} recall@4={m['recall@4']:.2f}  mrr={m['mrr']:.2f}  ndcg@4={m['ndcg@4']:.2f}")
      ```
      With a small set, differences of a few hundredths are noise. Ship the
      simplest system that wins clearly on the questions that matter, and look
      at the individual misses before deciding.
quiz:
  - question: "Retriever A puts the right chunk at rank 1 for half the questions and rank 4 for the other half. Retriever B puts it at rank 2 every time. Which has the higher MRR?"
    options:
      - "A, with MRR 0.625 against B's 0.5"
      - "B"
      - "They are equal"
    answer: 0
    explanation: "A: (1 + 1/4) / 2 = 0.625. B: 1/2 = 0.5. Both have recall@4 of 1.0, which is why it helps to report a rank-aware metric too."
  - question: "An answer is correct but contains one extra claim that is not in the retrieved passages. How should faithfulness be graded?"
    options:
      - "Faithful, because the answer is correct"
      - "Not faithful, because a claim is unsupported by the context, even if it happens to be true"
      - "It depends on the model"
    answer: 1
    explanation: "Faithfulness asks whether every claim is backed by the retrieved text. Unsupported claims are risky even when they are right this time, because the next one may not be."
  - question: "Why should you compare the LLM judge with your own grades on a sample?"
    options:
      - "To reduce cost"
      - "Because the judge can be systematically too lenient or too strict, and you need to know before trusting its numbers"
      - "Because structured outputs can be wrong JSON"
    answer: 1
    explanation: "A judge is a model with its own biases. Grading 20 to 30 answers yourself and checking agreement tells you whether its scores mean what you think."
videos:
  - youtubeId: "AMCmhRoKnSk"
    title: "How to align your LLM judge for better evaluations"
    channel: "CoreWeave"
---

With an evaluation set in place, you need numbers that tell you what changed. RAG has
two stages to score. Retrieval is scored against the relevant chunk ids: did the right
passage come back, and how high? Generation is scored against the reference answers:
is the answer correct, and is it supported by what was retrieved? Keeping the two apart
is what lets you find the stage to fix.

## Retrieval metrics

All three metrics below look at the ranked list of chunk ids a retriever returns for a
question and compare it with the relevant ids.

- **recall@k**: the share of relevant chunks that appear in the top k. With one relevant
  chunk per question, it is simply "was it in the top k?". It tells you whether the
  model had a chance to answer.
- **MRR** (mean reciprocal rank): for each question, 1 divided by the rank of the first
  relevant chunk, averaged. Rank 1 scores 1, rank 2 scores 0.5, rank 4 scores 0.25.
  It rewards putting the answer at the very top.
- **nDCG@k** (normalised discounted cumulative gain): like recall, but each hit is
  discounted by the logarithm of its rank and the total is divided by the best possible
  score. It handles questions with several relevant chunks gracefully.

Unanswerable questions have no relevant chunks, so they are skipped for retrieval
metrics and only scored on the answer.

## Answer metrics with an LLM judge

Checking free-text answers by string matching does not work: "ten days" and "10 days of
paid sick leave" are both right. A common, practical approach is an LLM judge: a second
model call that reads the question, the reference answer, the retrieved context and the
assistant's answer, and returns a verdict.

The judge in this course returns two things. **Correctness** compares the answer with
the reference: correct, partially correct or incorrect. **Faithfulness** checks that
every claim in the answer is supported by the retrieved context. An answer can be
correct but unfaithful (right by luck or from the model's own knowledge) or faithful but
incorrect (the retrieved passages were the wrong ones). Each combination points to a
different fix.

## The evaluation module

```python title="evaluate.py"
"""Score retrieval (recall@k, MRR) and answers (LLM judge) on a labelled eval set."""
import json
import math
import os
from typing import Literal

import anthropic
from pydantic import BaseModel

JUDGE_MODEL = os.getenv("JUDGE_MODEL", "claude-haiku-5-5")


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    return len(set(retrieved[:k]) & relevant) / len(relevant) if relevant else 0.0


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for rank, cid in enumerate(retrieved, start=1):
        if cid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(1 / math.log2(r + 1) for r, cid in enumerate(retrieved[:k], 1) if cid in relevant)
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


class Verdict(BaseModel):
    correctness: Literal["correct", "partially_correct", "incorrect"]
    faithful: bool          # every claim is supported by the context
    reason: str


JUDGE_PROMPT = """You grade answers from a handbook assistant.

<question>{question}</question>
<reference_answer>{reference}</reference_answer>
<retrieved_context>{context}</retrieved_context>
<answer>{answer}</answer>

correctness: compare the answer with the reference answer. Extra correct detail is fine;
a wrong number or a missing key condition is not.
faithful: true only if every factual claim in the answer is supported by the retrieved
context. An answer that says it could not find the information is faithful.
Give a one-sentence reason."""


def judge(client: anthropic.Anthropic, question: str, reference: str,
          context: str, answer_text: str) -> Verdict:
    response = client.messages.parse(
        model=JUDGE_MODEL,
        max_tokens=2000,
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(
            question=question, reference=reference, context=context, answer=answer_text)}],
        output_format=Verdict,
    )
    return response.parsed_output


def load_eval(path: str = "data/eval.jsonl") -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_retrieval(retriever, items: list[dict], k: int = 4) -> dict:
    rows = []
    for item in items:
        if not item["relevant"]:            # unanswerable questions have no relevant chunk
            continue
        ids = [c.id for c, _ in retriever.search(item["question"], k=k)]
        rel = set(item["relevant"])
        rows.append((recall_at_k(ids, rel, k), reciprocal_rank(ids, rel), ndcg_at_k(ids, rel, k)))
    n = len(rows)
    return {f"recall@{k}": sum(r[0] for r in rows) / n, "mrr": sum(r[1] for r in rows) / n,
            f"ndcg@{k}": sum(r[2] for r in rows) / n, "questions": n}


if __name__ == "__main__":
    from generate import answer
    from ingest import load_chunks
    from retrieve import Retriever

    items = load_eval()
    retriever = Retriever(load_chunks())
    print(evaluate_retrieval(retriever, items))

    client = anthropic.Anthropic()
    graded = []
    for item in items:
        hits = retriever.search(item["question"])
        result = answer(client, item["question"], hits)
        context = "\n\n".join(c.text for c, _ in hits)
        verdict = judge(client, item["question"], item["reference"], context, result["answer"])
        graded.append(verdict)
        print(f"{verdict.correctness:18} faithful={verdict.faithful!s:5}  {item['question']}")
    correct = sum(v.correctness == "correct" for v in graded) / len(graded)
    faithful = sum(v.faithful for v in graded) / len(graded)
    print(f"correct: {correct:.0%}  faithful: {faithful:.0%}  ({len(graded)} questions)")
```

Run `uv run evaluate.py`. It first prints the retrieval metrics, then grades every
question end to end and prints a line per question and a final line with the share of
answers judged correct and faithful. Your exact numbers depend on the models and the
run, so record them as your baseline.

Some details worth noticing:

- The judge uses `claude-haiku-5-5`, which is much cheaper than the answering model and
  is good at a narrow, well-specified grading task. Grading should cost a fraction of
  answering, or you will run evaluations less often than you should.
- `messages.parse` with `output_format=Verdict` returns a validated Pydantic object in
  `response.parsed_output`, so there is no fragile text parsing. The `Literal` type
  restricts correctness to three values.
- The judge prompt puts each input inside its own XML tag. That makes it clear which
  text is the answer under test and which is the reference.
- An answer that says it could not find the information counts as faithful. Combined
  with the reference answer for unanswerable questions, this rewards admitting
  ignorance.

## Trust, but check the judge

An LLM judge is a model with its own tendencies. It may be too lenient with answers that
sound confident, or too strict about wording. Before you rely on its numbers, grade 20
to 30 answers yourself, without looking at the judge's verdicts, then compare. If you
agree on nearly all of them, use the judge. If not, read the disagreements and tighten
the prompt, for example by spelling out that a wrong number makes an answer incorrect
even if everything else is right. Repeat this check whenever you change the judge model
or prompt.

## Reading results

Small evaluation sets are noisy. One question out of eight is 12.5 percentage points,
so a "drop" from 88% to 75% may be a single answer. Look at which questions changed and
why before celebrating or reverting. Track results over time in a simple CSV or
spreadsheet, together with the settings that produced them: chunk size, models,
candidate count and prompt version.

### Key takeaways

- Score retrieval and generation separately so you know which stage to fix.
- recall@k says whether the answer was retrievable; MRR and nDCG say how high it ranked.
- Use an LLM judge with structured output for correctness and faithfulness, on a
  cheaper model than the one being judged.
- Validate the judge against your own grades, and read individual changes, not just
  averages.
