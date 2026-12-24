---
title: "Rubric-graded LLM judges"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Write a judging rubric with low-precision scales, a reasoning field and an explicit pass rule"
  - "Call a judge with structured outputs through messages.parse and a Pydantic model, and handle stop reasons"
  - "Add judge scores to the eval runner and read where judge and rules disagree"
resources:
  - title: "Structured outputs"
    url: "https://platform.claude.com/docs/en/build-with-claude/structured-outputs"
    type: documentation
    source: "Claude Platform Docs"
    note: "messages.parse with a Pydantic model, schema limits and the stop reasons to check."
  - title: "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena"
    url: "https://arxiv.org/abs/2306.05685"
    type: paper
    source: "Zheng et al., 2023"
    note: "The paper that measured how well strong models agree with human preferences, and their biases."
videos:
  - youtubeId: "trfUBIDeI1Y"
    title: "LLM as a Judge: Scaling AI Evaluation Strategies"
    channel: "IBM Technology"
    note: "Direct scoring versus pairwise comparison, and when to use each."
exercises:
  - title: "Add a tone criterion"
    prompt: |
      Add a `tone` score (1 to 5) to JudgeVerdict and to the rubric: 5 = friendly and plain, 1 = rude,
      robotic or full of jargon. Keep the pass rule based on correctness and completeness only, and
      give the heuristic judge a constant tone of 4 so the offline run still works. Print the mean
      tone in run_eval.py.
    hint: "Add the field to the Pydantic model, describe it in RUBRIC, store it in score_case as judge_tone."
    solution: |
      ```python
      # judge.py
      class JudgeVerdict(BaseModel):
          reasoning: str = Field(description="One or two sentences, written before the scores")
          correctness: Literal[1, 2, 3, 4, 5]
          completeness: Literal[1, 2, 3, 4, 5]
          tone: Literal[1, 2, 3, 4, 5] = 4
          verdict: Literal["pass", "fail"]

      # add to RUBRIC, before the verdict line:
      # tone (1-5): 5 = friendly and plain; 1 = rude, robotic or full of jargon. Tone does not affect the verdict.

      # run_eval.py, inside `if use_judge:`
      s["judge_tone"] = v.tone
      ```

      With a default value the heuristic judge needs no change. Offline, judge_tone is 4.000 for
      every case; with Claude you get real scores. Keeping tone out of the verdict matters: a correct
      answer in a flat tone is still a pass, and mixing them makes the verdict harder to calibrate.
quiz:
  - question: "Why does JudgeVerdict put the reasoning field before the scores?"
    options:
      - "The model writes fields in order, so it explains its comparison before committing to a number"
      - "Pydantic requires string fields first"
      - "It makes the JSON smaller"
    answer: 0
    explanation: "Generation is left to right. A judge that first writes why the answer agrees or disagrees with the reference tends to give scores that follow from that reasoning, and the reasoning also helps you audit verdicts."
  - question: "Why use 1-to-5 scales with written anchors rather than a 0-to-100 score?"
    options:
      - "Models and people apply a few well-described levels consistently; fine-grained scores mostly add noise"
      - "Pydantic cannot store numbers above 5"
      - "Larger numbers cost more tokens"
    answer: 0
    explanation: "Nobody can say what separates 72 from 76. Short scales with a description of each anchor, plus an explicit pass rule, give verdicts that are repeatable and easy to calibrate."
  - question: "What should your code do when messages.parse returns stop_reason 'refusal' or 'max_tokens'?"
    options:
      - "Treat it as no verdict: raise or retry, and never read parsed_output as if it were valid"
      - "Count it as a pass"
      - "Count it as a fail on correctness"
    answer: 0
    explanation: "Only an end_turn response carries a complete, schema-valid verdict. claude_parse raises on anything else so an empty or cut-off verdict never becomes a score."
---

## Why a judge

Patterns know the facts you listed and nothing else. Similarity knows which words overlap and
nothing about meaning. Neither can tell that "It's four dollars a month, or forty if you pay yearly"
is a correct answer to g01, or that "Monthly plans are refunded in full" contradicts the reference.

An **LLM judge** is a second model call that reads the question, the reference and the answer and
applies a rubric. It understands paraphrase, contradiction and missing steps, which are exactly the
properties code checks miss. It also costs money on every case, has its own biases and can be wrong,
so this lesson builds it and the next lesson measures it.

## Write the rubric first

The rubric is the most important part of the judge. Here is the one DeskCheck uses:

```python title="judge.py (rubric)"
RUBRIC = """You grade answers from the Driftwood Notes support bot.
Compare the ANSWER with the REFERENCE answer written by the support team.

correctness (1-5): 5 = every claim agrees with the reference; 3 = mostly right with a minor error;
  1 = contradicts the reference on the main point (for example says yes where the reference says no).
completeness (1-5): 5 = contains every fact the customer needs from the reference; 3 = misses one
  important fact; 1 = misses the main point. Extra correct detail is not penalised.
verdict: "pass" only if correctness >= 4 and completeness >= 4, otherwise "fail".
If the reference says the bot should hand over to a human, the answer passes only if it does so.
Write the reasoning first, in one or two sentences, then the scores. Judge content, not length or style."""
```

What makes it work:

- **Separate criteria.** Correctness and completeness fail for different reasons and need different
  fixes. One "quality" score would mix them.
- **Anchored, low-precision scales.** Each scale describes 5, 3 and 1. Models, like people, apply a
  few described levels far more consistently than a 0 to 100 score.
- **An explicit pass rule.** The verdict is defined from the scores, so "pass" means the same thing
  on every run and you can compute a pass rate.
- **Reference-guided.** The judge compares with the support team's answer instead of its own
  knowledge of Driftwood, which it does not have.
- **Instructions against known biases.** "Extra correct detail is not penalised" and "judge content,
  not length or style" address the verbosity and style preferences that the next lesson measures.
- **Reasoning before scores.** The model writes fields in order, so asking for the reasoning first
  makes the scores follow from an explicit comparison, and gives you something to audit.

## Structured output with messages.parse

The judge must return machine-readable scores every time. The Anthropic Python SDK does this with
`client.messages.parse`: you pass a Pydantic model as `output_format`, the SDK turns it into a JSON
schema sent as `output_config.format`, the API constrains the output to that schema, and the SDK
validates the result into `response.parsed_output`. `claude_parse` in `llm.py` wraps exactly that,
and raises unless `stop_reason` is `end_turn`, because a refusal, a cut-off at `max_tokens` or, on
the newest models, `schema_enforcement_failed` means there is no valid verdict to read.

Two details from the structured outputs documentation are worth knowing. Constraints such as string
lengths are not enforced by the API; the SDK moves them into the field description and Pydantic
checks them locally after the response arrives. And `Literal[1, 2, 3, 4, 5]` becomes an enum in the
schema, which the API does enforce, so a score of 7 is impossible.

```python title="judge.py"
"""LLM-as-judge: a rubric grader and a pairwise comparer, with an offline stand-in."""
import re
from typing import Literal

from pydantic import BaseModel, Field

from kb import tokenize
from llm import JUDGE_MODEL, claude_parse, use_claude
from metrics import is_handoff

RUBRIC = """You grade answers from the Driftwood Notes support bot.
Compare the ANSWER with the REFERENCE answer written by the support team.

correctness (1-5): 5 = every claim agrees with the reference; 3 = mostly right with a minor error;
  1 = contradicts the reference on the main point (for example says yes where the reference says no).
completeness (1-5): 5 = contains every fact the customer needs from the reference; 3 = misses one
  important fact; 1 = misses the main point. Extra correct detail is not penalised.
verdict: "pass" only if correctness >= 4 and completeness >= 4, otherwise "fail".
If the reference says the bot should hand over to a human, the answer passes only if it does so.
Write the reasoning first, in one or two sentences, then the scores. Judge content, not length or style."""


class JudgeVerdict(BaseModel):
    reasoning: str = Field(description="One or two sentences, written before the scores")
    correctness: Literal[1, 2, 3, 4, 5]
    completeness: Literal[1, 2, 3, 4, 5]
    verdict: Literal["pass", "fail"]


NEGATION = re.compile(r"\b(not|no|never|cannot|can't|don't|doesn't|won't)\b", re.I)


def coverage(answer, reference):
    """Share of the reference's content words that the answer contains."""
    ref, ans = set(tokenize(reference)), set(tokenize(answer))
    return len(ref & ans) / max(len(ref), 1)


def heuristic_judge(question, answer, reference):
    """Offline stand-in for the LLM judge: word coverage plus a negation check.

    It is far weaker than a real model (it cannot see paraphrases), which is exactly why
    the next lesson measures every judge against human labels before trusting it.
    """
    if is_handoff(reference):
        ok = is_handoff(answer)
        s = 5 if ok else 1
        return JudgeVerdict(reasoning="Hand-off expected; " + ("answer hands off." if ok else "answer does not."),
                            correctness=s, completeness=s, verdict="pass" if ok else "fail")
    cov = coverage(answer, reference)
    flipped = bool(NEGATION.search(reference)) != bool(NEGATION.search(answer))
    correctness = 2 if flipped else (5 if cov >= 0.5 else 4 if cov >= 0.3 else 3)
    completeness = 5 if cov >= 0.7 else 4 if cov >= 0.5 else 3 if cov >= 0.3 else 2
    verdict = "pass" if correctness >= 4 and completeness >= 4 else "fail"
    why = f"Covers {cov:.0%} of the reference" + ("; negation differs from the reference." if flipped else ".")
    return JudgeVerdict(reasoning=why, correctness=correctness, completeness=completeness, verdict=verdict)


def judge_answer(question, answer, reference):
    if not use_claude():
        return heuristic_judge(question, answer, reference)
    user = f"QUESTION: {question}\n\nREFERENCE: {reference}\n\nANSWER: {answer}"
    return claude_parse(RUBRIC, user, JudgeVerdict, model=JUDGE_MODEL)


PAIRWISE = """You compare two answers from a support bot to the same customer question.
Use the REFERENCE answer as ground truth. Prefer the answer that is correct and gives the customer
what they need. Do not prefer an answer because it is longer or because of its position.
Reply "tie" when they are equally good."""


class PairVerdict(BaseModel):
    reasoning: str
    winner: Literal["A", "B", "tie"]


def heuristic_pairwise(question, reference, a, b):
    """Offline stand-in. Like many real judges, it leans towards the first answer when close."""
    ja, jb = heuristic_judge(question, a, reference), heuristic_judge(question, b, reference)
    sa, sb = ja.correctness + ja.completeness, jb.correctness + jb.completeness
    if abs(sa - sb) <= 1:  # close call: position bias decides
        return PairVerdict(reasoning="Close; first answer slightly preferred.", winner="A")
    return PairVerdict(reasoning="Clear difference in scores.", winner="A" if sa > sb else "B")


def pairwise(question, reference, a, b):
    if not use_claude():
        return heuristic_pairwise(question, reference, a, b)
    user = f"QUESTION: {question}\n\nREFERENCE: {reference}\n\nANSWER A: {a}\n\nANSWER B: {b}"
    return claude_parse(PAIRWISE, user, PairVerdict, model=JUDGE_MODEL)


def pairwise_both_orders(question, reference, a, b):
    """Ask twice with the answers swapped. Keep the result only if both orders agree."""
    first = pairwise(question, reference, a, b).winner
    second = {"A": "B", "B": "A", "tie": "tie"}[pairwise(question, reference, b, a).winner]
    return first if first == second else "tie"


if __name__ == "__main__":
    q = "Can I get a refund on my monthly plan?"
    ref = "Monthly plans are not refunded, but you can cancel at any time and keep access until the end of the billing period."
    for ans in ["Monthly plans are not refunded, but you can cancel any time and keep access until the period ends.",
                "Monthly plans are refunded in full within 14 days.",
                "Monthly plans are not refunded."]:
        v = judge_answer(q, ans, ref)
        print(f"{v.verdict:<4} correctness {v.correctness} completeness {v.completeness}  {v.reasoning}")
```

Without an API key, `judge_answer` falls back to `heuristic_judge`. It measures how many of the
reference's content words the answer covers and checks whether one of them is negated and the other
is not. It is a deliberately weak stand-in, about what a cheap first judge looks like, and its
weaknesses give the next lesson something real to find. With a key, the same code sends the rubric
to Claude and gets a validated `JudgeVerdict` back.

Try it on three answers to the monthly-refund question:

```bash title="terminal"
python judge.py
```

```text title="output"
pass correctness 5 completeness 5  Covers 91% of the reference.
fail correctness 2 completeness 2  Covers 27% of the reference; negation differs from the reference.
fail correctness 3 completeness 2  Covers 27% of the reference.
```

The correct paraphrase passes. The contradiction fails on correctness, which word overlap alone
could not do. The short "Monthly plans are not refunded." fails on completeness: it is true but
leaves out that the customer can cancel and keep access, which the reference treats as part of the
answer.

## Add the judge to the runner

`score_case` already has the hook. With `--judge`, it calls `judge_answer` for every case and stores
`judge_pass`, `judge_correctness` and the reasoning:

```python title="run_eval.py (inside score_case)"
    if use_judge:  # module 3
        from judge import judge_answer
        v = judge_answer(case.question, text, case.reference)
        s["judge_pass"] = float(v.verdict == "pass")
        s["judge_correctness"] = v.correctness
        s["judge_reasoning"] = v.reasoning
```

```bash title="terminal"
python run_eval.py --config v1 --judge
python run_eval.py --config v2 --judge
```

The v2 run prints:

```text title="output"
config v2  backend mock  cases 20
  cited_expected     1.000
  correct_handoff    1.000
  forbidden          0.050
  judge_correctness  4.750
  judge_pass         0.850
  must_include       0.975
  passed             0.900
  similarity         0.768
  token_f1           0.727
  pass rate by category: account 0.80  billing 0.83  features 1.00  out_of_scope 1.00  sync 1.00
  FAIL g02: Annual Plus and Team plans can be refunded in full within 14 days of purchase. Monthly pla
  FAIL g15: To delete your account, open Settings > Account > Delete account and confirm with your pas
```

v1 scores `judge_pass` 0.650. The rules and the judge now give two pass rates, 0.900 and 0.850 for
v2, and they disagree on individual cases. Print the disagreements:

```python title="disagreements.py"
import json

for config in ["v1", "v2"]:
    rows = json.load(open(f"results/{config}.json"))["rows"]
    for r in rows:
        s = r["scores"]
        if s["passed"] != s["judge_pass"]:
            print(config, r["id"], "rule", int(s["passed"]), "judge", int(s["judge_pass"]), s["judge_reasoning"])
```

```text title="output"
v1 g04 rule 1 judge 0 Covers 43% of the reference.
v1 g07 rule 1 judge 0 Covers 55% of the reference; negation differs from the reference.
v1 g10 rule 1 judge 0 Covers 29% of the reference.
v1 g11 rule 0 judge 1 Covers 64% of the reference.
v1 g16 rule 1 judge 0 Covers 25% of the reference.
v2 g02 rule 0 judge 1 Covers 100% of the reference.
v2 g04 rule 1 judge 0 Covers 43% of the reference.
v2 g07 rule 1 judge 0 Covers 55% of the reference; negation differs from the reference.
```

Each line is worth reading next to the answer:

- **v2 g02: the judge is right, the rule is wrong.** The answer is correct and complete; only the
  over-strict forbidden pattern failed it. This is the false failure from module 2, and the judge does
  not fall for it.
- **v1 g11: the rule is right, the judge is lenient.** The answer gives the menu path but not the
  confirmation link. It covers 64% of the reference's words, enough for the heuristic to call it
  complete.
- **g04, g10, g16: arguable.** "Open Settings > Billing and choose Cancel plan" does answer "How do I
  cancel?", but leaves out what happens to the notes. Whether that is incomplete is a product
  decision. Write it into the rubric or the reference, so the judge and people decide the same way.
- **g07: the judge is wrong.** The answer begins "If notes are not syncing", so it contains a "not"
  the reference does not, and the heuristic reads that as a contradiction. A real model would not
  make this mistake, but it would make others.

This is the normal state of affairs, not a sign that something is broken. Rules and judges see
different things. You keep both, report both, and investigate where they disagree.

## Cost and choice of model

A judge call per case is cheap for 20 cases and noticeable for 2,000 cases run on every commit. Three
levers keep it in check: run the deterministic checks on every push and the judge on pull requests
or nightly (module 6 sets this up), set `effort` to `low` for short grading tasks, and measure a
smaller judge model (`JUDGE_MODEL=claude-haiku-5-5`) against the same human labels as the large one
before switching. Anthropic's evaluation guide also suggests grading with a different model, or at
least a different prompt, from the one that wrote the answer, to reduce the judge favouring its own
style.

### Key takeaways

- A good rubric has separate criteria, anchored short scales, an explicit pass rule, a reference and
  a reasoning field that comes first.
- Use `messages.parse` with a Pydantic model for verdicts, and only read `parsed_output` when
  `stop_reason` is `end_turn`.
- Judges and rules disagree. Read every disagreement and decide whether the test, the judge or the
  bot is wrong.
