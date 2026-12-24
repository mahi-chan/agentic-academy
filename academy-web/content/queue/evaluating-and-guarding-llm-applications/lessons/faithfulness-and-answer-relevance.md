---
title: "Faithfulness and answer relevance"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Split an answer into claims and check each claim against the retrieved contexts, offline and with an LLM"
  - "Use faithfulness as a reference-free hallucination metric on curated and live traffic"
  - "Explain why a perfectly grounded answer can still be useless, and measure answer relevance"
resources:
  - title: "Ragas: Automated Evaluation of Retrieval Augmented Generation"
    url: "https://arxiv.org/abs/2309.15217"
    type: paper
    source: "Es, James, Espinosa-Anke and Schockaert, 2023"
    note: "The claim-based faithfulness metric this lesson implements."
  - title: "Ragas metrics reference"
    url: "https://docs.ragas.io/en/stable/references/metrics.html"
    type: documentation
    source: "Ragas"
    note: "Faithfulness and AnswerRelevancy as library metrics."
videos:
  - youtubeId: "cfqtFvWOfg0"
    title: "Why Large Language Models Hallucinate"
    channel: "IBM Technology"
    note: "Where hallucinations come from and why grounding checks help."
exercises:
  - title: "Catch the hallucination the lexical check missed"
    prompt: |
      The offline support check marks v1's answer to g20 ("You can do that from Settings > Account.")
      as supported, because the change-email article mentions Settings > Account. Strengthen
      lexical_support so a short claim (fewer than four content words) made only of menu words such as
      Settings or Account never counts as supported. Rerun the v1 eval and check that faithfulness
      drops for g20 and stays 1.0 for in-scope answers.
    hint: "Keep a small set of UI words such as setting, account, billing, security, storage, sync (tokenize turns settings into setting); a short claim made only of those words is not evidence of support."
    solution: |
      ```python
      UI_WORDS = {"setting", "account", "billing", "security", "storage", "sync", "email"}  # tokenize() strips the plural "s"

      def lexical_support(claim, contexts, threshold=0.6):
          c_tokens = set(tokenize(claim))
          numbers = set(NUMBER.findall(claim))
          if len(c_tokens) < 4 and c_tokens <= UI_WORDS:
              return False  # a bare menu path says nothing checkable
          for ctx in contexts:
              for s in sentences(ctx):
                  overlap = len(c_tokens & set(tokenize(s))) / max(len(c_tokens), 1)
                  if overlap >= threshold and numbers <= set(NUMBER.findall(s)):
                      return True
          return False
      ```

      `python run_eval.py --config v1 --judge --rag` now reports faithfulness 0.900 instead of 0.950:
      both invented answers score 0 and every in-scope answer keeps 1.0. The patch is specific to
      this help centre, which is the general problem with lexical checks; with an API key the
      Claude-based `claim_supported` handles this without special cases.
quiz:
  - question: "Why is faithfulness called reference-free?"
    options:
      - "It compares the answer with the retrieved contexts, so it needs no hand-written reference answer"
      - "It does not use any data"
      - "It only works without a retriever"
    answer: 0
    explanation: "Faithfulness asks whether each claim is supported by what the bot was given. That works on any request, including live traffic where nobody has written a reference."
  - question: "An answer is perfectly faithful (1.0) to its contexts but the customer's question is not answered. How can that happen?"
    options:
      - "The retriever found the wrong article and the bot faithfully summarised it"
      - "Faithfulness is computed incorrectly"
      - "The answer is too long"
    answer: 0
    explanation: "Faithfulness only checks grounding. If the retrieved article is about encryption and the question is about importing from Evernote, an answer about encryption is grounded and useless. Relevance, or a judge, catches that."
  - question: "Why does split_claims skip hand-off and courtesy sentences?"
    options:
      - "They state no checkable fact, so counting them as unsupported would punish correct hand-offs"
      - "They are too short to tokenize"
      - "The judge handles them"
    answer: 0
    explanation: "'I can connect you with a human agent' is not a claim about Driftwood. If it counted as an unsupported claim, every correct hand-off would score 0 faithfulness."
---

## The hallucination metric that needs no reference

The previous lesson asked whether the right article reached the model. This one asks what the model
did with it. The central metric is **faithfulness**: the share of the answer's claims that the
retrieved contexts support. An answer that only says what the articles say scores 1.0. An answer that
adds a refund window, a menu path or a promise that is not in the articles scores lower, however
plausible the addition sounds.

Faithfulness needs no reference answer, only the answer and the contexts the bot used. That makes it
one of the most valuable metrics you have: you can compute it on every golden case and on a sample of
live traffic, where nobody has written references.

## Claims and support

Faithfulness has two steps, both in `rag_metrics.py`:

```python title="rag_metrics.py (claims and support)"
NOT_A_CLAIM = re.compile(HANDOFF_PATTERN + r"|let me know|happy to help|anything else", re.I)


def split_claims(answer):
    """Treat each sentence as one claim, skipping hand-offs and courtesy lines that state no fact."""
    return [s for s in sentences(answer) if len(tokenize(s)) >= 2 and not NOT_A_CLAIM.search(s)]


def faithfulness(answer, contexts):
    """Share of the answer's claims that the retrieved contexts support. None if there are no claims."""
    claims = split_claims(answer)
    if not claims:
        return None
    return sum(claim_supported(c, contexts) for c in claims) / len(claims)
```

**Splitting claims.** Ragas asks an LLM to break an answer into atomic statements. For short support
answers, one sentence is roughly one claim, so DeskCheck splits on sentences. It skips sentences that
state no fact about the product, such as "I can connect you with a human agent" or "Let me know if
you need anything else". Without that, every correct hand-off would score 0. An answer with no
claims (a pure hand-off) gets `None`, which `summarize` skips.

**Checking support.** `claim_supported` has two implementations:

- Offline, `lexical_support` accepts a claim when at least 60% of its content words appear in one
  context sentence **and every number in the claim appears in that sentence too**. The number rule
  matters: "Refunds reach your card in 2 business days" shares most words with the article but the
  "2" is not there, so it is rejected.
- With an API key, `claim_supported` sends the passages and the claim to Claude with a strict
  instruction ("A claim that adds facts, numbers or steps that are not in the passages is not
  supported, even if it might be true") and gets back a validated `ClaimCheck` with a `supported`
  boolean.

The demo from the last lesson already showed the number rule working:

```text title="output"
True   Refunds reach your card in 5 to 10 business days.
False  Refunds reach your card in 2 business days.
False  Monthly plans can be refunded within 30 days.
precision 0.5 recall 1.0
```

## What faithfulness found

Both runs from the last lesson include faithfulness. v2 scores 1.000; v1 scores 0.950. Look at the
out-of-scope cases, where v1 invented an answer:

```python title="faithfulness_detail.py"
import json

from rag_metrics import answer_relevance, faithfulness, split_claims

for config in ["v1", "v2"]:
    for r in json.load(open(f"results/{config}.json"))["rows"]:
        f = r["scores"]["faithfulness"]
        if r["category"] == "out_of_scope":
            print(f"{config} {r['id']}  faithfulness {f}  claims {split_claims(r['answer'])}  retrieved {r['retrieved']}")

contexts = ["Driftwood encrypts notes in transit and at rest. Staff cannot read your notes unless you share "
            "a note with support to resolve a problem."]
q = "Can I import notes from Evernote?"
a = "Driftwood encrypts notes in transit and at rest."
print(f"faithfulness {faithfulness(a, contexts):.2f}  relevance {answer_relevance(q, a):.2f}  {q} -> {a}")
```

```text title="output"
v1 g19  faithfulness 0.0  claims ['You can do that from Settings > Account.']  retrieved ['two-factor']
v1 g20  faithfulness 1.0  claims ['You can do that from Settings > Account.']  retrieved ['change-email']
v2 g19  faithfulness None  claims []  retrieved ['two-factor']
v2 g20  faithfulness None  claims []  retrieved ['change-email']
faithfulness 1.00  relevance 0.33  Can I import notes from Evernote? -> Driftwood encrypts notes in transit and at rest.
```

**v1 g19 scores 0.** The claim "You can do that from Settings > Account" is not in the two-factor
article that was retrieved. Faithfulness caught a hallucination without knowing the right answer,
which is exactly what you want on production traffic.

**v1 g20 scores 1.0, wrongly.** The same invented sentence was judged supported because the
retrieved change-email article happens to contain "Settings > Account > Email". Two words of
overlap out of two is 100%. A lexical check cannot tell that the article is about changing an email
address, not about office locations. The exercise patches this case; the general fix is the LLM
support check, which you should calibrate the same way as the judge in module 3: label 30 to 50
claims as supported or not, and measure agreement.

**v2's hand-offs score `None`.** They contain no claims, so they are neither faithful nor
unfaithful. That is correct, and it is why `correct_handoff` exists as a separate metric.

## Grounded is not the same as helpful

The last line of the output is a preview of module 6. The question is about importing from Evernote,
which the help centre does not cover. The retriever returned the privacy article, because it shares
the word "notes", and the bot answered with a sentence from it: "Driftwood encrypts notes in transit
and at rest." Faithfulness is 1.00. The answer is perfectly grounded and completely useless.

Faithfulness checks the link between answer and context. It says nothing about the link between
answer and question. For that you need **answer relevance**: does the answer address what was asked?

- Offline, `answer_relevance` returns the share of the question's content words that the answer
  addresses. Here it is 0.33: only "notes" overlaps. It is a crude signal, best used to sort answers
  for review rather than as a pass or fail.
- Ragas computes relevance by asking an LLM to generate the questions an answer would be a good
  answer to, and measuring how close those are to the real question with embeddings.
- A judge with a relevance criterion ("does the answer address the customer's actual question?")
  is the most direct option when you have the budget.

Together, the three RAG checks form a triangle: **context relevance** (did retrieval find the right
thing for the question?), **faithfulness** (is the answer supported by what was found?) and **answer
relevance** (does the answer address the question?). A failure on any side is a different bug.

## When faithfulness is the wrong target

Some products want answers that go beyond the documents: a coding assistant that combines retrieved
API docs with general programming knowledge, for example. For those, a strict faithfulness score
punishes useful answers. For a support bot, whose whole job is to say what the help centre says, a
claim that is not in the articles is a liability, and faithfulness is close to the right target.
In module 6 you will even use it as a guardrail on every response.

### Key takeaways

- Faithfulness is the share of an answer's claims supported by the retrieved contexts; it needs no
  reference, so it works on live traffic.
- Lexical support checks are cheap and catch invented numbers, but can be fooled by overlapping menu
  names; calibrate an LLM support check for real use.
- A grounded answer can still miss the question: measure answer relevance too, and read the cases
  where the two disagree.
