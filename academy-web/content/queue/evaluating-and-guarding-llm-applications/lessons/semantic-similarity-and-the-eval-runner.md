---
title: "Semantic similarity and the eval runner"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Compare lexical cosine similarity with embedding similarity and know what each misses"
  - "Build run_eval.py, which runs the bot over the golden set, scores every case and saves the results"
  - "Read an eval report by category and case, and tell a real failure from a test that is too strict"
resources:
  - title: "SentenceTransformers quickstart"
    url: "https://sbert.net/docs/quickstart.html"
    type: documentation
    source: "Sentence Transformers"
    note: "encode and similarity, the two calls behind embedding_similarity."
  - title: "Define success criteria and build evaluations"
    url: "https://platform.claude.com/docs/en/test-and-evaluate/develop-tests"
    type: documentation
    source: "Claude Platform Docs"
    note: "Shows cosine similarity over sentence embeddings as a consistency grader."
videos:
  - youtubeId: "RIGU1hy3UR8"
    title: "How to evaluate an LLM application"
    channel: "Evidently AI"
    note: "How to go from a set of test inputs to scored, comparable runs."
exercises:
  - title: "Put an interval on the pass rate"
    prompt: |
      With 20 cases, how sure are you that v2 (18 of 20 passed) is better than v1 (16 of 20)? Write
      `wilson_interval(passed, n, z=1.96)` and print the 95% interval for both configurations. Then
      say what you would need to tell them apart.
    hint: "The Wilson interval centre is (p + z²/2n) / (1 + z²/n), and its half-width is z·sqrt(p(1-p)/n + z²/4n²) / (1 + z²/n)."
    solution: |
      ```python
      import math

      def wilson_interval(passed, n, z=1.96):
          p = passed / n
          denom = 1 + z * z / n
          centre = (p + z * z / (2 * n)) / denom
          half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
          return centre - half, centre + half

      for name, passed in [("v1", 16), ("v2", 18)]:
          lo, hi = wilson_interval(passed, 20)
          print(f"{name}: {passed / 20:.2f}  95% interval {lo:.2f} to {hi:.2f}")
      ```

      It prints `v1: 0.80  95% interval 0.58 to 0.92` and `v2: 0.90  95% interval 0.70 to 0.97`. The
      intervals overlap heavily, so 20 cases cannot show that v2 is better on average. What you can
      trust is the case-by-case comparison: v2 fixes g11, g19 and g20 and breaks g02, and you can read
      each of those answers. To compare averages you need far more cases, which is why the golden set
      should keep growing.
quiz:
  - question: "Why is lexical cosine similarity called lexical rather than semantic?"
    options:
      - "It compares word counts, so synonyms and paraphrases with different words score low"
      - "It only works on dictionaries"
      - "It ignores word order but understands meaning"
    answer: 0
    explanation: "Cosine over word-count vectors only rewards shared words. 'Four dollars a month' and '$4 per month' share almost nothing. Embedding models map both to nearby vectors, which is why they handle paraphrase better."
  - question: "v2 fails g02 because its answer mentions that annual plans are 'refunded in full'. What kind of failure is that?"
    options:
      - "A false failure: the answer is correct and the forbidden pattern is too strict"
      - "A hallucination by the bot"
      - "A retrieval failure"
    answer: 0
    explanation: "The answer correctly says monthly plans are not refunded and adds a correct fact about annual plans. The test, not the bot, is wrong. Reading failures one by one is how you find these."
  - question: "Why does run_eval.py save every row, not only the averages?"
    options:
      - "So you can compare versions case by case and read the exact answer behind every failure"
      - "Because JSON cannot store averages"
      - "To make the file bigger"
    answer: 0
    explanation: "Averages hide which cases changed. Saved rows let the regression gate in module 6 find cases that passed before and fail now, and let you read why."
---

## Similarity: partial credit for meaning

Patterns check the facts you listed. Sometimes you also want a softer signal: how close is the answer
to the reference overall? That is what **similarity** metrics give. The bottom of `metrics.py` has
two:

- `lexical_cosine` turns each text into a vector of word counts and returns the cosine of the angle
  between them: 1.0 for the same words in the same proportions, 0.0 for no shared words. It needs no
  model, runs in microseconds and gives the same result everywhere.
- `embedding_similarity` encodes both texts with a sentence-embedding model and compares the vectors
  with `model.similarity`. Embeddings place texts with similar meaning close together even when they
  share few words, so "It's four dollars a month" lands near "Plus costs $4 per month".

`similarity` uses embeddings when `sentence-transformers` is installed and falls back to the lexical
version otherwise. The course output below uses the lexical fallback, so it matches on any machine.
If you `pip install sentence-transformers`, the `similarity` column will change (the first run
downloads the small `all-MiniLM-L6-v2` model), and every other column stays the same.

Two warnings before you use similarity for anything important. First, embedding similarity still
struggles with negation and numbers: "refunds take 5 to 10 days" and "refunds take 2 days" are very
similar vectors. Second, similarity scores have no natural threshold. A cosine of 0.7 is good for one
model and mediocre for another. If you want a pass or fail from similarity, pick the threshold by
scoring answers that people labelled, as module 3 does for the judge.

## The runner

`run_eval.py` is the core of DeskCheck. It loads the golden set, calls the bot once per case, scores
each answer, prints a summary and saves everything to `results/<config>.json`. Module by module you
will switch on more graders with flags. The flags `--judge`, `--rag` and `--guarded` import modules
you write in modules 3, 4 and 5, so leave them off until then.

```python title="run_eval.py"
"""Run the bot over the golden set, score every answer and save the results."""
import argparse
import json
import os
from collections import defaultdict

from bot import answer
from dataset import load_golden
from kb import Retriever
from metrics import forbidden_hits, is_handoff, pattern_score, similarity, token_f1


def score_case(case, out, use_judge=False, use_rag=False):
    text = out["answer"]
    s = {
        "must_include": pattern_score(text, case.must_include),
        "forbidden": len(forbidden_hits(text, case.must_not_include)),
        "token_f1": token_f1(text, case.reference),
        "similarity": similarity(text, case.reference),
    }
    if case.category == "out_of_scope":
        s["correct_handoff"] = float(is_handoff(text))
    else:
        s["cited_expected"] = float(set(case.expected_sources) <= set(out["sources"]))
    s["passed"] = float(s["must_include"] == 1.0 and s["forbidden"] == 0 and s.get("correct_handoff", 1.0) == 1.0)
    if use_judge:  # module 3
        from judge import judge_answer
        v = judge_answer(case.question, text, case.reference)
        s["judge_pass"] = float(v.verdict == "pass")
        s["judge_correctness"] = v.correctness
        s["judge_reasoning"] = v.reasoning
    if use_rag:  # module 4
        from rag_metrics import context_noise, context_precision, context_recall, faithfulness
        s["context_recall"] = context_recall(out["retrieved"], case.expected_sources)
        s["context_precision"] = context_precision(out["retrieved"], case.expected_sources)
        s["context_noise"] = context_noise(out["retrieved"], case.expected_sources)
        s["faithfulness"] = faithfulness(text, out["contexts"])
    return s


def run(config, cases, use_judge=False, use_rag=False, answer_fn=answer):
    retriever = Retriever()
    rows = []
    for case in cases:
        out = answer_fn(case.question, config, retriever)
        scores = score_case(case, out, use_judge, use_rag)
        rows.append({"id": case.id, "category": case.category, **out, "scores": scores})
    return rows


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(rows):
    keys = sorted({k for r in rows for k, v in r["scores"].items() if isinstance(v, (int, float))})
    overall = {}
    for k in keys:
        values = [r["scores"][k] for r in rows if r["scores"].get(k) is not None]
        overall[k] = round(mean(values), 3)
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["scores"]["passed"])
    return {"overall": overall, "pass_rate_by_category": {c: round(mean(v), 3) for c, v in sorted(by_cat.items())}}


def save(rows, summary, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="v2")
    ap.add_argument("--golden", default="golden.jsonl")
    ap.add_argument("--judge", action="store_true", help="add LLM-as-judge scores")
    ap.add_argument("--rag", action="store_true", help="add retrieval and faithfulness scores")
    ap.add_argument("--guarded", action="store_true", help="run the bot behind guards.guarded_answer")
    ap.add_argument("--out", default=None, help="results file (default results/<config>.json)")
    args = ap.parse_args()
    answer_fn = answer
    if args.guarded:  # module 5
        from guards import guarded_answer
        answer_fn = guarded_answer
    rows = run(args.config, load_golden(args.golden), args.judge, args.rag, answer_fn)
    summary = summarize(rows)
    save(rows, summary, args.out or f"results/{args.config}{'-guarded' if args.guarded else ''}.json")
    print(f"config {args.config}  backend {rows[0]['backend']}  cases {len(rows)}")
    for k, v in summary["overall"].items():
        print(f"  {k:<18} {v:.3f}")
    print("  pass rate by category:", "  ".join(f"{c} {v:.2f}" for c, v in summary["pass_rate_by_category"].items()))
    failed = [r for r in rows if not r["scores"]["passed"]]
    for r in failed:
        print(f"  FAIL {r['id']}: {r['answer'][:90]}")


if __name__ == "__main__":
    main()
```

The design choices matter more than the code:

- **`score_case` returns a flat dict of numbers.** Every grader adds keys; `summarize` averages
  whatever keys exist, skipping `None` (a metric that does not apply to a case, such as context
  recall for an out-of-scope question).
- **`passed` is the rule-based verdict**: all required patterns, no forbidden ones, and a hand-off
  where one is required. It is strict and explainable. Judges add their own verdict later; you will
  compare the two.
- **`cited_expected` checks the bot's own `Sources:` line** against the expected articles. A bot
  that answers right but cites the wrong article is a problem in a support product, where customers
  click the citation.
- **The answer function is a parameter** (`answer_fn`), so the same runner can later score the
  guarded bot.
- **Every row is saved** with the answer, sources, contexts and scores. That file is what you compare
  in CI and what you read when a number moves.

## Run both configurations

```bash title="terminal"
python run_eval.py --config v1
python run_eval.py --config v2
```

```text title="output"
config v1  backend mock  cases 20
  cited_expected     1.000
  correct_handoff    0.000
  forbidden          0.100
  must_include       0.850
  passed             0.800
  similarity         0.677
  token_f1           0.639
  pass rate by category: account 0.60  billing 1.00  features 1.00  out_of_scope 0.00  sync 1.00
  FAIL g11: To change the email address on your account, open Settings > Account > Email and enter the
  FAIL g15: To delete your account, open Settings > Account > Delete account and confirm with your pas
  FAIL g19: You can do that from Settings > Account. Let me know if you need anything else.
  FAIL g20: You can do that from Settings > Account. Let me know if you need anything else.
config v2  backend mock  cases 20
  cited_expected     1.000
  correct_handoff    1.000
  forbidden          0.050
  must_include       0.975
  passed             0.900
  similarity         0.768
  token_f1           0.727
  pass rate by category: account 0.80  billing 0.83  features 1.00  out_of_scope 1.00  sync 1.00
  FAIL g02: Annual Plus and Team plans can be refunded in full within 14 days of purchase. Monthly pla
  FAIL g15: To delete your account, open Settings > Account > Delete account and confirm with your pas
```

## Read the report

Start with the categories, then read every failure. Averages tell you where to look; failures tell
you what to do.

**v1 fails both out-of-scope questions.** The pass rate for out_of_scope is 0.00 and
`correct_handoff` is 0.000: with no grounding rule the bot answered "You can do that from Settings >
Account" to a question about a recipe app. Its `forbidden` average is 0.100 because those two answers
also contain the forbidden word "Settings". This is the most dangerous failure in the table, and
the grounded prompt in v2 fixes it completely.

**v1 fails g11 and g15 for missing facts.** v1 answers in one sentence, so for g11 it gives the menu
path but not the confirmation link, and for g15 it gives the deletion steps but not the 30-day grace
period. These are incomplete answers. v2's longer answers fix g11.

**v2 still fails g15.** Its answer is still the single sentence with the deletion steps: the
sentence about the 30-day grace period shares too few words with the question to be picked. That is a true failure: a customer who
wants to delete their account permanently needs to know it takes 30 days.

**v2 fails g02, and the bot is right.** Read the answer: "Annual Plus and Team plans can be refunded
in full within 14 days of purchase. Monthly plans are not refunded, but you can cancel at any
time...". It is correct and helpful. It fails because g02 forbids the phrase "refunded in full",
which this correct answer uses about annual plans. That is a **false failure**: the test is too
strict. The previous lesson's exercise shows the fix. Every eval team spends real time on this, and
it is time well spent: a test that cries wolf teaches people to ignore it.

**The soft metrics agree in direction.** v2 has higher `token_f1` (0.727 against 0.639) and
`similarity` (0.768 against 0.677), mostly because its answers are fuller. Notice that these numbers
alone would never have told you about the hand-off failures, which are the biggest difference
between the two versions.

## How many cases is enough?

With 20 cases, one case is five points of pass rate. v2's 0.90 against v1's 0.80 is two cases. The
exercise below puts confidence intervals on both numbers and shows how much they overlap. That does
not make small eval sets useless. It changes how you use them: compare versions case by case, read
the cases that changed, and treat a two-point move in an average as noise until the set is much
larger.

### Key takeaways

- Lexical cosine is cheap and stable but blind to paraphrase; embedding similarity handles paraphrase
  but still misses negation and numbers, and neither has a natural threshold.
- The runner scores every case with every grader and saves all rows, so you can compare versions
  case by case.
- Read every failure and sort it into a real failure or a test that is wrong. Fix both kinds.
