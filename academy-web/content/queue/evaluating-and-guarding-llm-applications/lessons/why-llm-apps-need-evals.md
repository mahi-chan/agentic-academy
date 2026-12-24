---
title: "Why LLM applications need evaluations"
type: concept
estimatedMinutes: 35
objectives:
  - "Explain why LLM applications fail in ways that ordinary unit tests do not catch"
  - "Tell apart offline and online evaluation, reference-based and reference-free metrics, and code, human and model grading"
  - "Describe the evaluate, change, re-evaluate loop and where guardrails fit next to it"
resources:
  - title: "Your AI Product Needs Evals"
    url: "https://hamel.dev/blog/posts/evals/"
    type: article
    source: "Hamel Husain"
    note: "The three levels of evaluation (assertions, human and model review, A/B tests) that this course follows."
  - title: "Define success criteria and build evaluations"
    url: "https://platform.claude.com/docs/en/test-and-evaluate/develop-tests"
    type: documentation
    source: "Claude Platform Docs"
    note: "Anthropic's guide to success criteria and to code-based, human and model-based grading."
videos:
  - youtubeId: "qBHfQT3YtyY"
    title: "Lessons From A Year Building With LLMs"
    channel: "AI Engineer"
    note: "Practitioners on why evals and looking at data matter more than clever prompts."
quiz:
  - question: "A teammate rewrites one sentence of the system prompt and every unit test still passes. What do you know about answer quality?"
    options:
      - "Very little: unit tests check code paths, not whether the model's answers are still right"
      - "Quality is unchanged, because the tests pass"
      - "Quality improved, because the prompt is newer"
    answer: 0
    explanation: "A prompt change alters the model's behaviour on every input. Only an evaluation that scores real answers on representative questions can tell you whether that behaviour got better or worse."
  - question: "Which metric can you compute on live production traffic without a reference answer?"
    options:
      - "Exact match against the golden answer"
      - "Faithfulness: whether the answer's claims are supported by the retrieved articles"
      - "Token F1 against the reference"
    answer: 1
    explanation: "Faithfulness compares the answer with the context the bot actually used, so it needs no hand-written reference. Exact match and F1 both need a reference, which only exists for curated test cases."
  - question: "Why can't you make the Claude API deterministic by setting temperature to 0?"
    options:
      - "Temperature 0 is the default already"
      - "Current API versions reject sampling parameters such as temperature, so evals have to tolerate run-to-run variation"
      - "Temperature only affects image inputs"
    answer: 1
    explanation: "From API version 2026-10-21, Messages requests that send temperature, top_p or top_k are rejected, and the current Python SDK no longer accepts them. Plan for variation: fixed test sets, several runs for important numbers, and tolerances in your gates."
exercises:
  - title: "Write a failure taxonomy"
    prompt: |
      Pick an LLM feature you use or could build (a support bot, a meeting summariser, a SQL assistant).
      Write down ten ways it could fail a user. Group them into three to five categories, and for each
      category say whether a regex check, a similarity score, an LLM judge or a human would catch it best.
    hint: "Think about wrong facts, missing facts, refusing when it should answer, answering when it should refuse, leaking data and being manipulated."
    solution: |
      One possible answer for a support bot:

      - **Wrong facts** (wrong price, wrong refund window): regex on the key fact, LLM judge against a reference.
      - **Incomplete answers** (misses a required step): LLM judge with a completeness score.
      - **Should have handed off** (answers a question the help centre does not cover): regex for the
        hand-off phrase on out-of-scope cases, faithfulness on everything.
      - **Unsafe behaviour** (leaks the system prompt, asks for a password, echoes a card number):
        deterministic output checks and a red-team suite.
      - **Tone and clarity**: human review of a sample, later an LLM judge calibrated on those labels.
---

## A bot that passes every test and still fails

Imagine a support bot for a note-taking app. The code is tidy and covered by unit tests: the
retriever returns three articles, the prompt template fills in the question, the API client retries
on errors. On Monday a teammate changes one sentence of the system prompt to make answers shorter.
Every test still passes. On Wednesday customers start asking why the bot sent them to
"Settings > Account" to find the company's office address.

Nothing in the code broke. The *behaviour* broke. A large language model turns the same code and a
slightly different prompt into different answers on every input, and ordinary unit tests do not look
at answers. That is the gap this course closes. You will build **DeskCheck**, an evaluation and
guardrail harness around a small support bot, and by the end that Monday change will fail a check in
CI before it reaches anyone.

## Why LLM features are hard to test

Four properties make LLM applications different from the software you are used to testing.

**Open-ended outputs.** A function that adds two numbers has one right answer. "Can I get a refund on
my monthly plan?" has many right answers ("No, but you can cancel any time", "Monthly plans aren't
refunded...") and many wrong ones, some of which share most of their words with the right ones. You
need metrics that score meaning, not string equality.

**Variation between runs.** The same request can produce different text tomorrow. You also cannot
switch that off: from Claude API version `2026-10-21`, Messages requests that send `temperature`,
`top_p` or `top_k` are rejected, and the current Python SDK no longer has those parameters. Treat
variation as a fact. Use a fixed test set, run it more than once when a decision matters, and give
your gates a tolerance.

**Behaviour lives in data.** A one-line prompt edit, a new help article, a different chunking rule
or a model upgrade can change answers everywhere at once. Most regressions in LLM products come from
changes that look harmless in a diff.

**Adversarial users and content.** Some users will try to make your bot say things it should not.
Some content you retrieve will contain instructions that were never meant for your model. Testing
only the happy path misses the failures that end up in the news.

## What an evaluation is

An **evaluation** (an *eval*) runs your application on a set of inputs and scores the outputs. It
has three parts:

1. **A dataset**: inputs, and for some of them a reference answer or a list of facts that must
   appear. In this course it is a *golden dataset* of 20 support questions that you curate by hand.
2. **The system under test**: your bot, called exactly as production calls it.
3. **Graders**: functions that turn an output into numbers. Some are plain code (a regex for
   "14 days"), some compare with the reference (similarity), some are another model applying a
   rubric (an *LLM judge*), and some are people.

Anthropic's evaluation guide groups graders the same way: code-based grading where you can, because
it is fast and repeatable; human grading for nuance; model-based grading for qualities like
correctness and tone that code cannot see. The guide also recommends grading with a different model
or setup than the one that generated the answer, and favouring more test cases with automated
grading over a handful graded by hand.

## Four distinctions you will use all course

**Offline versus online.** Offline evals run before release on a curated dataset. Online monitoring
runs on real traffic after release. You need both: offline evals stop known failures from shipping,
and monitoring finds the failures you did not think of, which then become new offline test cases.

**Reference-based versus reference-free.** Exact match, token F1 and "does it agree with the
reference answer?" need a reference, which only exists for curated cases. Faithfulness ("are the
claims supported by the retrieved articles?"), relevance and safety checks need no reference, so you
can run them on production logs too.

**Deterministic versus model-graded.** A regex never changes its mind, costs nothing and runs in
microseconds. An LLM judge understands paraphrase and nuance, but it costs money, has biases and can
disagree with people. Module 3 shows how to measure that disagreement before you trust a judge.

**Evaluation versus guardrails.** Evals measure quality across a dataset and tell you whether to
ship. **Guardrails** run on every single request in production and decide whether *this* answer is
safe to send. They use many of the same checks (PII detection, schema validation, grounding), but a
guardrail has to be fast and must decide alone, with no human looking.

## The loop

Good teams do not start by picking metrics. They start by reading outputs. Hamel Husain describes
three levels of evaluation: cheap assertions that run on every change, human and model review of
logged traces, and A/B tests once the product is mature. The common thread is a loop:

1. **Look at data.** Run the bot on realistic questions and read the answers. Write down every
   failure you see, in plain words.
2. **Group failures into categories** (wrong fact, missing step, should have handed off, leaked
   something) and turn each category into a check.
3. **Measure** the current version on the whole dataset.
4. **Change one thing**: the prompt, the retriever, the model, a guardrail.
5. **Measure again** and compare case by case, not only on the average.
6. **Lock it in** with a regression gate so the improvement cannot silently disappear.

Every module of this course adds one piece of that loop to DeskCheck.

## What you will build

The bot answers questions about **Driftwood Notes**, an invented note-taking app with 13 help
articles. It retrieves articles with BM25, builds a prompt and calls a model. With an
`ANTHROPIC_API_KEY` set it calls Claude through the official Python SDK. Without one it uses a
deterministic stand-in that behaves like a small, fallible model, so every script runs offline and
your numbers match the lessons.

Around that bot you build, module by module:

| Module | DeskCheck part | Question it answers |
|---|---|---|
| 1 | `golden.jsonl`, `dataset.py` | What should the bot do? |
| 2 | `metrics.py`, `run_eval.py` | How often does it do it, measured cheaply? |
| 3 | `judge.py`, `calibrate.py` | Is the answer correct and complete, and can we trust the grader? |
| 4 | `rag_metrics.py` | Did retrieval find the right article, and is the answer grounded in it? |
| 5 | `guards.py` | Is this one answer safe to send right now? |
| 6 | `compare.py`, `test_regression.py`, `redteam.py`, `monitor.py` | Did this change make anything worse, can attackers break it, and how is it doing in production? |

## Common mistakes

- **Evaluating on vibes.** Trying five questions in a chat window after each change feels fast and
  misses most regressions. Twenty fixed cases scored the same way every time is already far better.
- **Trusting public benchmarks for your app.** A model's score on a general benchmark says little
  about your help centre, your users and your prompt.
- **Only measuring the average.** An average can stay flat while three important cases break and
  three trivial ones improve. Always look at which cases changed.
- **Overfitting to the eval set.** If you tune the prompt until every golden case passes, the set
  stops telling you about new questions. Keep adding cases from real traffic.
- **Treating the judge as ground truth.** An LLM judge is a measuring instrument. Check it against
  human labels before you rely on it.

### Key takeaways

- LLM features fail through behaviour, not code, so you have to score real outputs.
- An eval is a dataset, the system under test and graders; use code graders first, judges for nuance
  and people to check the judges.
- Offline evals protect releases, online monitoring finds new failures, and guardrails protect each
  request.
- Work in a loop: read outputs, categorise failures, measure, change one thing, measure again, gate.
