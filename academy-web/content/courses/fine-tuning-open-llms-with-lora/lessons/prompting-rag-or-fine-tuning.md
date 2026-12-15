---
title: "Prompting, RAG or fine-tuning?"
type: concept
estimatedMinutes: 45
objectives:
  - "Classify a problem as a knowledge gap or a behaviour gap"
  - "List the costs that fine-tuning adds and when they pay off"
  - "Write a task brief and a baseline plan before training anything"
resources:
  - title: "LoRA: Low-Rank Adaptation of Large Language Models"
    url: "https://arxiv.org/abs/2106.09685"
    type: paper
    source: "Hu et al., 2021"
    note: "Section 1 explains why full fine-tuning of every weight became impractical."
exercises:
  - title: "Sort five problems"
    prompt: |
      For each problem, decide whether you would start with prompting, retrieval (RAG)
      or fine-tuning, and write one sentence of justification:
      1. Answer questions about this week's internal wiki pages.
      2. Always reply in a fixed JSON schema with five fields.
      3. Write product descriptions in the brand's distinctive tone.
      4. Summarise legal contracts in Bangla for clients.
      5. Classify 2 million log lines a day into 12 categories cheaply.
    hint: "Ask whether the model lacks facts (retrieval) or lacks a habit (fine-tuning), and whether volume makes a small model worth it."
    solution: |
      1. RAG: the facts change weekly, so they belong in retrieval, not weights.
      2. Prompting first (structured outputs or a schema in the prompt); fine-tune a
         small model if a cheap model must do it reliably.
      3. Fine-tuning: tone is a behaviour that examples teach better than instructions.
      4. Prompting with a strong model first; fine-tune only if quality or cost forces it,
         and pair with RAG if clients ask about specific clauses.
      5. Fine-tuning a small model: high volume makes per-call cost dominate.
quiz:
  - question: "A model gives wrong answers about your company's refund policy, which changes every quarter. What should you try first?"
    options:
      - "Fine-tune on the current policy"
      - "Retrieve the current policy and put it in the prompt"
      - "Increase the temperature"
    answer: 1
    explanation: "This is a knowledge gap with facts that change. Retrieval keeps answers current without retraining every quarter."
  - question: "Which signal most strongly suggests fine-tuning will help?"
    options:
      - "The model does not know a fact that appeared last week"
      - "A long, careful prompt works but the model still drifts from the required format on 5% of inputs"
      - "The model refuses some requests"
    answer: 1
    explanation: "Consistent behaviour and format are what fine-tuning teaches well, especially when prompting is close but not reliable enough."
videos:
  - youtubeId: "zjkBMFhNj_g"
    title: "[1hr Talk] Intro to Large Language Models"
    channel: "Andrej Karpathy"
---

Fine-tuning is the most expensive of the three ways to change what a language model
does. Before you spend GPU hours on it, you should be able to say why prompting and
retrieval are not enough. This lesson gives you a simple test and a short checklist,
and it sets up the project you will build for the rest of the course.

## Two kinds of gap

When a model fails at a task, the failure usually falls into one of two kinds.

A **knowledge gap** means the model does not have the facts. It has never seen your
product catalogue, your policy document or yesterday's incident report. Training the
facts into the weights is a poor fix: facts change, the model may blend them with
older knowledge, and you cannot easily cite where an answer came from. Retrieval
augmented generation (RAG) is the right tool here. You fetch the relevant text at
question time and put it in the prompt.

A **behaviour gap** means the model has the knowledge but does not act the way you
need. It ignores your output format one time in twenty, it writes in the wrong tone,
it explains when you wanted a label, or it needs a 2,000-token prompt full of examples
to behave, which makes every call slow and expensive. Behaviour is what fine-tuning
teaches well. A few hundred to a few thousand examples of the exact input and output
you want will shift the model's habits far more reliably than instructions.

Many real problems are a mix. A support assistant needs both the knowledge of your
help-centre articles (retrieval) and the habit of answering in your format and tone
(fine-tuning). Treat the two parts separately.

## Start with the cheapest thing that might work

Work through the options in order of cost:

1. **A better prompt with a strong model.** Clear instructions, a schema, two or three
   examples. Many tasks end here.
2. **Structured outputs or constrained decoding.** If the problem is only format, most
   serving stacks can force output to match a JSON schema.
3. **Retrieval.** If the problem is missing or changing facts.
4. **Fine-tuning a small model.** If the behaviour must be reliable, cheap, fast,
   private, or all four.

The fourth option shines in a specific situation: a narrow, repeated task at high
volume. A 0.6 billion or 4 billion parameter model fine-tuned for one job often matches
a much larger general model on that job, runs on a single GPU you control, and keeps
data in-house. That is exactly the situation of the project in this course.

## What fine-tuning costs you

Be honest about the costs before you commit:

- **Data work.** You need examples of correct behaviour. Collecting, cleaning and
  checking them is usually most of the effort.
- **Evaluation work.** You need a test set and scripts to prove the new model is
  better, and that it did not get worse at things you still need.
- **Maintenance.** When the base model gets a new version, you retrain. When the task
  changes, you update data and retrain.
- **Serving.** Someone has to run the model, monitor it and keep it updated.

Parameter-efficient methods such as LoRA, covered in the next lesson, make the
training step itself cheap. They do not remove the data, evaluation and maintenance
work.

## The project: support-ticket triage

Throughout the course you will build a triage assistant. Its input is a customer
email. Its output is JSON:

```json
{
  "category": "billing",
  "priority": "high",
  "summary": "Customer was charged twice for the December invoice.",
  "reply": "Thanks for flagging this. I've asked our billing team to check the duplicate charge..."
}
```

This is a good fine-tuning task. The facts needed are in the email itself, so there is
no knowledge gap. The behaviour (strict schema, consistent labels, a calm reply that
promises nothing it cannot keep) is exactly what examples teach. Volume is high, so a
small model saves real money, and keeping customer emails on your own hardware
matters.

## Write the brief before the code

Professional fine-tuning projects start with a short written brief. Yours should state:

- **Input and output.** What the model receives and the exact schema it must return,
  with every allowed value for `category` and `priority`.
- **Success metrics.** Here: JSON validity rate, category accuracy, priority accuracy,
  and a human or model-judged score for reply quality.
- **Baseline.** The score of the prompted base model on the same test set. Without a
  baseline you cannot say the fine-tune helped.
- **Constraints.** Hardware, latency target, data that must never leave your network.
- **Non-goals.** For example, the model does not look up order status; a human does.

The single most important rule is to build the test set first and never let it touch
training. Hold back around 60 emails covering every category and priority. Label them
carefully by hand. Every number you report for the rest of the course comes from this
set, so it must be trustworthy.

### Key takeaways

- Retrieval fixes missing or changing facts; fine-tuning fixes behaviour.
- Try prompting and structured outputs first; fine-tune when a narrow task must be
  reliable, cheap, fast or private.
- Fine-tuning's real cost is data, evaluation and maintenance, not GPU time.
- Write the brief and the test set before any training code.
