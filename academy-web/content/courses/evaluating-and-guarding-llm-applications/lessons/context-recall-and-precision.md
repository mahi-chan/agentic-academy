---
title: "Retrieval metrics: context recall and precision"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Compute context recall, rank-aware context precision and context noise from retrieved and expected article ids"
  - "Separate retrieval failures from generation failures when an answer is wrong"
  - "Probe a retriever with paraphrased questions and choose k from measurements"
resources:
  - title: "Ragas: Automated Evaluation of Retrieval Augmented Generation"
    url: "https://arxiv.org/abs/2309.15217"
    type: paper
    source: "Es, James, Espinosa-Anke and Schockaert, 2023"
    note: "Defines reference-free metrics for retrieval quality, faithfulness and answer quality."
  - title: "Ragas metrics reference"
    url: "https://docs.ragas.io/en/stable/references/metrics.html"
    type: documentation
    source: "Ragas"
    note: "The library versions of ContextRecall, ContextPrecision and Faithfulness, for comparison with ours."
videos:
  - youtubeId: "2fqs8Nlh5UI"
    title: "Beginners Guide to RAG Evaluation with Professor Tom Yeh | SingleStore Webinars"
    channel: "SingleStore"
    note: "A visual walk-through of retrieval and generation metrics for RAG."
exercises:
  - title: "Fix two retrieval misses"
    prompt: |
      The paraphrase probe misses "Is there a way to get my cash back?" and "How big can a file I attach
      be?". Fix them by improving the knowledge base, not the retriever: edit the two article titles in
      kb.py so they contain the words customers use. Rerun retrieval_probe.py and the full eval to check
      nothing else changed.
    hint: "Titles are indexed with the text. Add the customer's words to the titles of refunds and storage."
    solution: |
      ```python
      # kb.py
      {"id": "refunds", "title": "Refunds: get your money back", ...},
      {"id": "storage", "title": "Storage, attachments and file size limits", ...},
      ```

      The cash-back question now retrieves `['refunds']` and the file-size question
      `['export', 'storage']`, so mean recall@3 on the probe rises from 0.43 to 0.71. Storage is only
      second, though, so a k=1 configuration would still miss it. `python run_eval.py --config v2
      --judge --rag` gives the same pass rates as before (0.900 rules, 0.850 judge). Improving the
      content is often the cheapest retrieval fix, and the eval tells you it was safe.
quiz:
  - question: "The bot gives a wrong answer and context recall for that case is 0. Where do you look first?"
    options:
      - "Retrieval: the article with the answer never reached the model"
      - "The prompt's tone"
      - "The judge rubric"
    answer: 0
    explanation: "If the needed article was not retrieved, no prompt can fix the answer. Recall separates 'the model had the facts and got it wrong' from 'the model never saw the facts'."
  - question: "v2 retrieves three articles, v1 one. Both have context recall 1.000 and precision 1.000. What does context noise of 0.650 for v2 add?"
    options:
      - "Most of what v2 sends the model is irrelevant: more tokens to pay for and more distractors"
      - "v2's answers are 65% wrong"
      - "v2 misses 65% of the needed articles"
    answer: 0
    explanation: "Rank-aware precision only looks at where relevant articles sit, and the relevant one is first in both. Noise counts the irrelevant share of what was retrieved: about two of every three articles v2 sends are not needed."
  - question: "Every golden case has perfect recall, but recall on paraphrased probe questions is 0.43. What is the lesson?"
    options:
      - "The golden questions use the articles' own words, so they make retrieval look better than it is"
      - "Paraphrases are not valid questions"
      - "BM25 cannot be evaluated"
    answer: 0
    explanation: "Questions written by someone who knows the articles share their vocabulary. Customers do not. Add questions in customers' words to the golden set, or your retrieval numbers stay optimistic."
---

## Two places a RAG answer can go wrong

A retrieval-augmented bot has two stages, and a wrong answer can come from either. The **retriever**
may not find the article that contains the answer. Or the **generator** may have the right article
and still answer wrongly: misreading it, leaving out a fact, or adding something that is not there.
The fixes are completely different (better search or content in the first case, a better prompt or
model in the second), so DeskCheck measures the two stages separately. This lesson covers
retrieval; the next covers generation.

## The metrics

Every golden case lists `expected_sources`: the article ids an answer needs. The bot reports which
ids it retrieved. From those two lists:

- **Context recall** is the share of expected articles that were retrieved. If the answer needs
  `refunds` and the retriever returned `plans, refunds, offline`, recall is 1.0. If it returned
  `plans, offline`, recall is 0 and no prompt can save the answer.
- **Context precision** here is rank-aware: at each position where a relevant article appears, take
  the precision so far, and average those values. A relevant article at rank 1 gives 1.0; the same
  article at rank 3 gives 0.33. It rewards putting what matters first, which matters because models
  pay more attention to the start of long contexts and because you may cut context to save tokens.
- **Context noise** is the share of retrieved articles that are not needed. It is not a standard
  library metric, but it answers a practical question precision does not: how much of what you send
  is waste?

Recall and precision return `None` for out-of-scope cases, which have no expected sources, and
`summarize` skips `None`.

```python title="rag_metrics.py"
"""Retrieval and grounding metrics for retrieval-augmented answers."""
import re

from pydantic import BaseModel

from kb import sentences, tokenize
from llm import JUDGE_MODEL, claude_parse, use_claude
from metrics import HANDOFF_PATTERN

NOT_A_CLAIM = re.compile(HANDOFF_PATTERN + r"|let me know|happy to help|anything else", re.I)


def context_recall(retrieved_ids, expected_ids):
    """Share of the articles needed for the answer that the retriever returned."""
    if not expected_ids:
        return None  # undefined for questions that need no article
    return len(set(retrieved_ids) & set(expected_ids)) / len(set(expected_ids))


def context_precision(retrieved_ids, expected_ids):
    """Rank-aware precision: average of precision@i at each relevant position (1.0 = all relevant first)."""
    if not expected_ids or not retrieved_ids:
        return None
    hits, total = 0, 0.0
    for i, doc_id in enumerate(retrieved_ids, 1):
        if doc_id in expected_ids:
            hits += 1
            total += hits / i
    return total / hits if hits else 0.0


def context_noise(retrieved_ids, expected_ids):
    """Share of retrieved articles that are not needed: tokens you pay for and distractors for the model."""
    if not retrieved_ids:
        return 0.0
    return sum(d not in expected_ids for d in retrieved_ids) / len(retrieved_ids)


def split_claims(answer):
    """Treat each sentence as one claim, skipping hand-offs and courtesy lines that state no fact."""
    return [s for s in sentences(answer) if len(tokenize(s)) >= 2 and not NOT_A_CLAIM.search(s)]


NUMBER = re.compile(r"\$?\d+(?:[.,]\d+)?")


def lexical_support(claim, contexts, threshold=0.6):
    """Offline check: most claim words appear in one context sentence, and every number does."""
    c_tokens = set(tokenize(claim))
    numbers = set(NUMBER.findall(claim))
    for ctx in contexts:
        for s in sentences(ctx):
            overlap = len(c_tokens & set(tokenize(s))) / max(len(c_tokens), 1)
            if overlap >= threshold and numbers <= set(NUMBER.findall(s)):
                return True
    return False


class ClaimCheck(BaseModel):
    reasoning: str
    supported: bool


SUPPORT_PROMPT = """You check whether a claim is supported by the given help-centre passages.
supported = true only if the passages state the claim or directly imply it. A claim that adds
facts, numbers or steps that are not in the passages is not supported, even if it might be true."""


def claim_supported(claim, contexts):
    if not use_claude():
        return lexical_support(claim, contexts)
    passages = "\n\n".join(f"<passage>{c}</passage>" for c in contexts)
    return claude_parse(SUPPORT_PROMPT, f"{passages}\n\nCLAIM: {claim}", ClaimCheck, model=JUDGE_MODEL).supported


def faithfulness(answer, contexts):
    """Share of the answer's claims that the retrieved contexts support. None if there are no claims."""
    claims = split_claims(answer)
    if not claims:
        return None
    return sum(claim_supported(c, contexts) for c in claims) / len(claims)


def answer_relevance(question, answer):
    """Offline proxy: share of the question's content words the answer addresses."""
    q = set(tokenize(question))
    return len(q & set(tokenize(answer))) / max(len(q), 1)


if __name__ == "__main__":
    ctx = ["Refunds reach your card in 5 to 10 business days.",
           "Annual Plus and Team plans can be refunded in full within 14 days of purchase."]
    for claim in ["Refunds reach your card in 5 to 10 business days.",
                  "Refunds reach your card in 2 business days.",
                  "Monthly plans can be refunded within 30 days."]:
        print(f"{lexical_support(claim, ctx)!s:<6} {claim}")
    print("precision", context_precision(["plans", "refunds", "offline"], ["refunds"]),
          "recall", context_recall(["plans", "refunds", "offline"], ["refunds"]))
```

The top three functions are retrieval metrics. The rest of the file (claims, support checks,
faithfulness and relevance) is the next lesson. Run the demo at the bottom:

```bash title="terminal"
python rag_metrics.py
```

```text title="output"
True   Refunds reach your card in 5 to 10 business days.
False  Refunds reach your card in 2 business days.
False  Monthly plans can be refunded within 30 days.
precision 0.5 recall 1.0
```

The last line is the example above: one relevant article out of three, at rank 2. Precision is 0.5,
recall is 1.0.

## Add retrieval scores to the runner

The `--rag` flag switches on the hook in `score_case`:

```python title="run_eval.py (inside score_case)"
    if use_rag:  # module 4
        from rag_metrics import context_noise, context_precision, context_recall, faithfulness
        s["context_recall"] = context_recall(out["retrieved"], case.expected_sources)
        s["context_precision"] = context_precision(out["retrieved"], case.expected_sources)
        s["context_noise"] = context_noise(out["retrieved"], case.expected_sources)
        s["faithfulness"] = faithfulness(text, out["contexts"])
```

```bash title="terminal"
python run_eval.py --config v1 --judge --rag
python run_eval.py --config v2 --judge --rag
```

The retrieval lines of the two summaries:

```text title="output"
config v1  backend mock  cases 20
  context_noise      0.100
  context_precision  1.000
  context_recall     1.000
config v2  backend mock  cases 20
  context_noise      0.650
  context_precision  1.000
  context_recall     1.000
```

Both configurations retrieve the needed article for every in-scope case, and always at rank 1, so
recall and precision are perfect for both. The difference is noise: v1 sends one article, and its
noise of 0.100 comes only from the two out-of-scope questions, where any article is irrelevant. v2
sends three, and about two of every three are not needed. For this help centre the extra articles
buy nothing on the golden set, and they cost input tokens on every request. With a real model they
can also distract: a model given the `refunds` and `delete-account` articles for a question about
cancelling may mix in details from the wrong one.

That does not mean k=1 is right. It means the golden set cannot tell you.

## The golden set is too easy for the retriever

Perfect recall on every case is a warning sign, not a victory. The golden questions were written by
someone who had read the articles, so they reuse the articles' words: "refund", "attachment size",
"two-factor". Customers write "cash back", "how big can a file be" and "I lost my phone".

`retrieval_probe.py` asks seven questions in customers' words and measures recall@3:

```python title="retrieval_probe.py"
"""How does the retriever do on questions phrased the way customers really write?"""
from kb import Retriever
from rag_metrics import context_recall

PROBES = [
    ("How do I stop paying for Driftwood?", ["cancel"]),
    ("Is there a way to get my cash back?", ["refunds"]),
    ("What happens if two devices edit the same note?", ["sync"]),
    ("How big can a file I attach be?", ["storage"]),
    ("Can Driftwood employees read what I write?", ["privacy"]),
    ("I lost my phone and cannot log in", ["two-factor"]),
    ("Can I use it on a plane?", ["offline"]),
]

retriever = Retriever()
hits = 0
for question, expected in PROBES:
    ids = [a["id"] for a, _ in retriever.search(question, k=3)]
    recall = context_recall(ids, expected)
    hits += recall
    print(f"recall@3 {recall:.0f}  expected {expected[0]:<11} got {ids}  {question}")
print(f"mean recall@3 on paraphrases: {hits / len(PROBES):.2f}")
```

```bash title="terminal"
python retrieval_probe.py
```

```text title="output"
recall@3 1  expected cancel      got ['cancel', 'reset-password', 'privacy']  How do I stop paying for Driftwood?
recall@3 0  expected refunds     got []  Is there a way to get my cash back?
recall@3 1  expected sync        got ['sync', 'plans', 'offline']  What happens if two devices edit the same note?
recall@3 0  expected storage     got ['export']  How big can a file I attach be?
recall@3 1  expected privacy     got ['privacy', 'sharing', 'reset-password']  Can Driftwood employees read what I write?
recall@3 0  expected two-factor  got ['reset-password', 'privacy', 'sharing']  I lost my phone and cannot log in
recall@3 0  expected offline     got ['privacy', 'cancel']  Can I use it on a plane?
mean recall@3 on paraphrases: 0.43
```

Recall drops to 0.43. Four of the seven questions do not retrieve the right article at all, and
"Can I use it on a plane?" pulls in privacy and cancel, articles that share no meaning with it. This
is the classic weakness of keyword search: no shared words, no match. There are three standard
remedies, and you should measure each one with this probe before and after:

1. **Improve the content.** Add the words customers use to titles and text (the exercise does this
   for two articles).
2. **Change the retriever.** Embedding search, or a hybrid of BM25 and embeddings, matches meaning
   rather than words. The course "Retrieval-Augmented Generation in Practice" covers hybrid search in
   depth; here what matters is that you can now measure whether it helps.
3. **Rewrite the query.** Ask a model to rephrase the customer's question in the help centre's
   vocabulary before searching.

Then move the probe questions into `golden.jsonl`, with references and patterns, so retrieval is
scored on hard questions in every run from now on.

## Choosing k

The number of articles to retrieve is a trade-off between recall and noise, and you choose it from a
table, not a hunch. Loop over k from 1 to 5 on your golden set and probe set, record recall, precision
and the average number of articles, and pick the smallest k where recall stops improving. On today's
golden set that is k=1, because recall is perfect from the start; on the probe set, after the
exercise's fix, storage is found only at rank 2, so k=1 would miss it. That is why the probe
questions belong in the golden set.

## When you do not know the expected sources

Labelling `expected_sources` is easy for 20 cases and tedious for 2,000 production logs. Ragas and
similar libraries offer reference-free alternatives: an LLM reads each retrieved chunk and judges
whether it is relevant to the question, and precision and recall are computed from those judgements.
They scale, at the cost of another model call per chunk and another judge to calibrate. Keep a
labelled set as the anchor and use the LLM versions to extend coverage.

### Key takeaways

- Measure retrieval separately from generation: recall says whether the needed article arrived,
  rank-aware precision whether it came first, noise how much waste came with it.
- A golden set written in the articles' own words makes retrieval look perfect; probe with customer
  phrasing and add those questions to the set.
- Choose k and retrieval changes from measured recall and noise, not intuition.
