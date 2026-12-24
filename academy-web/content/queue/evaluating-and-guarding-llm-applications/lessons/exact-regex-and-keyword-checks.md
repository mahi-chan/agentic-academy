---
title: "Exact, regex and keyword checks"
type: handsOn
estimatedMinutes: 45
objectives:
  - "Implement normalised exact match, required and forbidden regex patterns, and token F1"
  - "Choose the cheapest check that actually measures the property you care about"
  - "Recognise when a word-overlap metric rewards a wrong answer"
resources:
  - title: "re: regular expression operations"
    url: "https://docs.python.org/3/library/re.html"
    type: documentation
    source: "Python"
    note: "Word boundaries, alternation and flags used in every pattern check."
  - title: "Define success criteria and build evaluations"
    url: "https://platform.claude.com/docs/en/test-and-evaluate/develop-tests"
    type: documentation
    source: "Claude Platform Docs"
    note: "Examples of exact-match and string-match graders, and when they are enough."
videos:
  - youtubeId: "6eOcgYP5D4Q"
    title: "LLM evaluation methods and metrics"
    channel: "Evidently AI"
    note: "An overview of deterministic, similarity and model-based metrics."
exercises:
  - title: "Fix a pattern that is too strict"
    prompt: |
      Case g02 forbids `refunded in full`, but a correct answer can mention that *annual* plans are
      refunded in full and *monthly* plans are not. Rewrite the forbidden pattern so it only fires when
      the answer claims monthly plans are refunded, and test it on three sentences.
    hint: "Anchor the pattern on the word monthly and allow a few words between it and refunded, but exclude 'not'."
    solution: |
      ```python
      import re

      pattern = r"monthly plans? (are|can be) refunded"
      tests = {
          "Annual Plus and Team plans can be refunded in full within 14 days. Monthly plans are not refunded.": False,
          "Monthly plans are refunded in full.": True,
          "Monthly plans can be refunded within 30 days.": True,
      }
      for text, should_fire in tests.items():
          assert bool(re.search(pattern, text, re.I)) == should_fire, text
      print("pattern ok")
      ```

      "Monthly plans are not refunded" does not match because "not" sits between "are" and
      "refunded". Update g02's must_not_include with it, rerun `python dataset.py`, and the false
      failure you meet in the next lesson disappears: v2's rule pass rate goes from 0.900 to 0.950. The course keeps the strict pattern so you can
      see what a false failure looks like.
quiz:
  - question: "Which check is the best fit for 'the answer must give the 14-day refund window'?"
    options:
      - "A required regex such as 14 days"
      - "Exact match with the reference"
      - "Token F1 above 0.5"
    answer: 0
    explanation: "The property is one specific fact. A regex checks exactly that, costs nothing and never changes its mind. Exact match would fail every paraphrase, and F1 would reward answers that share many other words."
  - question: "'Monthly plans are refunded in full.' scored a higher token F1 against the reference than a correct paraphrase. Why?"
    options:
      - "The tokenizer drops 'not' as a stopword, so the wrong answer shares more words with the reference"
      - "F1 prefers shorter answers"
      - "The paraphrase is in a different language"
    answer: 0
    explanation: "Overlap metrics only count shared words. With 'not' removed, 'monthly plans are refunded' looks almost identical to 'monthly plans are not refunded'. Negation is exactly the kind of meaning overlap metrics miss."
  - question: "Why normalise text before an exact match?"
    options:
      - "So differences in case, punctuation and spacing do not count as wrong answers"
      - "To make the answer shorter"
      - "Because the API returns HTML"
    answer: 0
    explanation: "'Yes.' and 'yes' mean the same. Without normalisation exact match is even stricter than it needs to be, and formatting changes in a new model would look like regressions."
---

## Start with the cheapest check that works

Before you reach for embeddings or a judge model, ask what property you want to measure and whether a
few lines of code can measure it. Many of the most important properties of a support bot are
concrete: the refund window is 14 days, the price is $4, the answer must not tell customers to send
their password, an out-of-scope question must end in a hand-off. Code checks for these are fast,
free, deterministic and easy to explain to the person whose bug report they encode.

Here is the whole of `metrics.py`. This lesson covers the top half: exact match, pattern checks and
token F1. The similarity functions at the bottom, and the runner that applies everything to the
golden set, are the next lesson.

```python title="metrics.py"
"""Deterministic and similarity metrics for one answer against one golden case."""
import math
import re
import string
from collections import Counter

from kb import tokenize


def normalize(text):
    """Lowercase, drop punctuation and extra spaces, so 'Yes.' and 'yes' compare equal."""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


def exact_match(prediction, reference):
    return float(normalize(prediction) == normalize(reference))


def pattern_score(answer, patterns):
    """Share of required regex patterns found in the answer (1.0 when there are none)."""
    if not patterns:
        return 1.0
    return sum(bool(re.search(p, answer, re.I)) for p in patterns) / len(patterns)


def forbidden_hits(answer, patterns):
    """The forbidden patterns that appear in the answer."""
    return [p for p in patterns if re.search(p, answer, re.I)]


def token_f1(prediction, reference):
    """Word-overlap F1 between two texts, as in the SQuAD benchmark."""
    p, r = tokenize(prediction), tokenize(reference)
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def lexical_cosine(a, b):
    """Cosine similarity of word-count vectors: cheap, offline, blind to synonyms."""
    va, vb = Counter(tokenize(a)), Counter(tokenize(b))
    dot = sum(va[t] * vb[t] for t in va)
    norm = math.sqrt(sum(v * v for v in va.values())) * math.sqrt(sum(v * v for v in vb.values()))
    return dot / norm if norm else 0.0


_embedder = None


def embedding_similarity(a, b):
    """Cosine similarity of sentence embeddings. Needs `pip install sentence-transformers`."""
    global _embedder
    from sentence_transformers import SentenceTransformer
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    emb = _embedder.encode([a, b])
    return float(_embedder.similarity(emb[0:1], emb[1:2])[0][0])


def similarity(a, b):
    """Embedding similarity when sentence-transformers is installed, lexical cosine otherwise."""
    try:
        return embedding_similarity(a, b)
    except ImportError:
        return lexical_cosine(a, b)


HANDOFF_PATTERN = r"not sure|can't help|cannot help|human agent"


def is_handoff(answer):
    return bool(re.search(HANDOFF_PATTERN, answer, re.I))


if __name__ == "__main__":
    ref = "Monthly plans are not refunded, but you can cancel at any time."
    for pred in ["Monthly plans are not refunded, but you can cancel at any time.",
                 "No refunds for monthly plans; you may cancel whenever you like.",
                 "Monthly plans are refunded in full."]:
        print(f"{pred[:48]:<50} exact {exact_match(pred, ref):.0f}  pattern {pattern_score(pred, ['not refunded|no refund']):.1f}"
              f"  f1 {token_f1(pred, ref):.2f}  cosine {lexical_cosine(pred, ref):.2f}")
```

## Exact match

`exact_match` compares two strings after `normalize` lowercases them, strips punctuation and
collapses whitespace. It is the right check when the output space is small and closed: a label from a
classifier, a yes or no, an order status, a SQL query you compare after formatting. For free-text
answers it is almost useless: "Plus costs $4 per month" and "It's $4 a month" mean the same thing and
share no exact match. Keep it in your toolbox for structured fields, not for prose.

## Required and forbidden patterns

`pattern_score` returns the share of `must_include` patterns that appear in the answer, so an answer
that gives the monthly price but not the yearly one scores 0.5 on g01. `forbidden_hits` returns the
`must_not_include` patterns that appear. Together they turn the key facts of each golden case into
checks.

Writing good patterns takes care:

- **Use word boundaries** for numbers: `\$4\b` matches "$4 per month" but not "$40".
- **Allow real alternatives** with `|`: `Forgot password|reset link`. Two correct ways to say a thing
  should both pass.
- **Ignore case** (the functions pass `re.I`), because models capitalise freely.
- **Forbid specific wrong answers**, not vague words. `refund` as a forbidden word would block every
  correct answer about refunds.
- **Do not encode style.** Patterns check facts. Tone, length and clarity belong to judges and
  people.

The weakness of patterns is that they only see the words you thought of. "You'll get the money back
within two weeks" is correct for g03 and fails `14 days`. If you notice a correct answer failing a
pattern, widen the pattern; if you keep widening it, the property probably needs a judge instead.

## Token F1

`token_f1` is the metric the SQuAD reading-comprehension benchmark made popular. It counts the words
the prediction and the reference share, computes precision (shared words over prediction words) and
recall (shared words over reference words), and returns their harmonic mean. It needs no patterns,
so it works on any case with a reference, and it gives partial credit.

It also has a serious blind spot. Run the demo at the bottom of `metrics.py`:

```bash title="terminal"
python metrics.py
```

```text title="output"
Monthly plans are not refunded, but you can canc   exact 1  pattern 1.0  f1 1.00  cosine 1.00
No refunds for monthly plans; you may cancel whe   exact 0  pattern 1.0  f1 0.50  cosine 0.51
Monthly plans are refunded in full.                exact 0  pattern 0.0  f1 0.67  cosine 0.67
```

Read the three rows slowly. The first answer is the reference itself, so everything scores 1. The
second is a correct paraphrase: exact match fails, the pattern passes, F1 is 0.50. The third is
**wrong**: it says monthly plans are refunded in full. It fails the pattern, but its F1 is **0.67**,
higher than the correct paraphrase.

The cause is in `tokenize`: "not" is a stopword, so "Monthly plans are refunded" and "Monthly plans
are not refunded" look nearly identical to any word-overlap metric. Even if you kept "not", one word
out of ten barely moves the score. Overlap metrics measure how much an answer *looks like* the
reference, and a wrong answer can look a lot like a right one. Negations, numbers, and "before"
versus "after" are where this bites.

That is why the golden set pairs every reference with `must_include` patterns for the facts that
decide correctness, and why module 3 adds a judge.

## Which check for which property

| Property | Best first check | Why |
|---|---|---|
| A specific fact (price, window, menu path) | required regex | exact, free, explainable |
| A specific wrong answer | forbidden regex | catches the failure you have seen before |
| Closed-form output (label, yes/no, JSON field) | normalised exact match | the output space is small |
| Rough overlap with a reference | token F1 or similarity | cheap partial credit, but blind to negation |
| Correct and complete in meaning | LLM judge (module 3) | handles paraphrase and contradiction |
| Grounded in the retrieved article | faithfulness (module 4) | needs no reference |

## Pitfalls

- **Averaging patterns across cases hides the important ones.** A failed `never` on the
  password-safety case matters more than a missing yearly price. Module 6 marks such cases as
  critical so they can never fail quietly.
- **Patterns drift from the knowledge base.** When the refund window changes to 30 days, the
  article, the reference and the pattern all have to change together. Keep them in the same pull
  request.
- **Counting forbidden hits as a score.** `forbidden` is a count of bad things. Lower is better,
  which is the opposite of every other column. Keep that in mind when you compare runs.

### Key takeaways

- Encode key facts as required patterns and known wrong answers as forbidden patterns.
- Exact match is for closed outputs; for prose it fails every paraphrase.
- Word-overlap metrics such as token F1 can score a wrong answer above a right one, especially with
  negation, so never use them alone to decide correctness.
