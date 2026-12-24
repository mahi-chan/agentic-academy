---
title: "Judge biases, calibration and pairwise comparison"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Name the main biases of LLM judges: position, verbosity, self-preference, leniency and anchoring on surface features"
  - "Calibrate a judge against human labels with a confusion matrix, accuracy and Cohen's kappa"
  - "Compare two versions with a pairwise judge that is asked in both orders"
resources:
  - title: "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena"
    url: "https://arxiv.org/abs/2306.05685"
    type: paper
    source: "Zheng et al., 2023"
    note: "Studies position, verbosity and self-enhancement bias in LLM judges, with mitigations."
  - title: "cohen_kappa_score"
    url: "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html"
    type: documentation
    source: "scikit-learn"
    note: "The same statistic as cohen_kappa in calibrate.py, if you already use scikit-learn."
videos:
  - youtubeId: "dAE7OFm9oek"
    title: "Can You Trust an AI to Judge Fairly? Exploring LLM Biases"
    channel: "IBM Technology"
    note: "The biases this lesson measures, explained by an IBM researcher."
exercises:
  - title: "Fix the negation false alarm"
    prompt: |
      The heuristic judge fails g07 because the answer says "If notes are not syncing" and the reference
      has no negation. Change heuristic_judge so a negation only counts when it appears in a sentence
      that shares at least two content words with the reference's negated sentence. Rerun calibrate.py
      and report the new accuracy and kappa.
    hint: "Split both texts with kb.sentences, find negated sentences in each, and compare their tokenize() sets."
    solution: |
      ```python
      from kb import sentences, tokenize

      def negated_claims(text):
          return [set(tokenize(s)) for s in sentences(text) if NEGATION.search(s)]

      def negation_flipped(answer, reference):
          ref_neg, ans_neg = negated_claims(reference), negated_claims(answer)
          ans_all = [set(tokenize(s)) for s in sentences(answer)]
          # a reference negation that the answer states without negating
          for r in ref_neg:
              if any(len(r & a) >= 2 for a in ans_all) and not any(len(r & a) >= 2 for a in ans_neg):
                  return True
          return False
      ```

      Replace the `flipped = ...` line in heuristic_judge with `flipped = negation_flipped(answer, reference)`.
      g07 now passes, and calibrate.py reports accuracy 0.86 and kappa 0.72 (12 of 14 labels agree).
      The two remaining disagreements are paraphrases (g01, g18) that a word-overlap judge cannot
      see, which is the honest limit of a heuristic and the reason to use a real model.
quiz:
  - question: "A pairwise judge picks answer A in 7 of 7 comparisons, and also picks A after you swap the two answers. What does that show?"
    options:
      - "Position bias: the verdict depends on order, not on the answers"
      - "Answer A is always better"
      - "The judge is perfectly consistent"
    answer: 0
    explanation: "If swapping the answers does not swap the winner, the judge is choosing by position. Asking in both orders and only keeping consistent verdicts removes that bias from your results."
  - question: "Your judge agrees with people on 90% of cases, but 90% of cases are passes. Why look at Cohen's kappa as well?"
    options:
      - "A judge that always says pass would also reach 90% agreement; kappa corrects for agreement expected by chance"
      - "Kappa is easier to compute"
      - "Accuracy cannot be computed for binary labels"
    answer: 0
    explanation: "With imbalanced labels, high accuracy can come from always giving the majority answer. Kappa compares observed agreement with what chance would give from each rater's pass rate, so an always-pass judge scores 0."
  - question: "In the calibration run every disagreement is 'judge fail, human pass'. What does that tell you about using this judge as a release gate?"
    options:
      - "It is strict: it blocks some good answers but did not let any bad answer through on this sample"
      - "It is lenient and lets bad answers through"
      - "It is random"
    answer: 0
    explanation: "Zero cases of 'judge pass, human fail' means no false passes in this sample. A strict judge is safer as a gate but noisier as a quality score, so you would track its false-fail cases and refine the rubric."
---

## A judge is an instrument

An LLM judge is a measuring instrument, and every instrument needs calibration. Before you let a
judge's pass rate decide a release, answer two questions: does it agree with people, and does it
give the same answer when nothing relevant has changed? This lesson measures both and shows the
pairwise setup that most teams use to compare two versions.

## Known biases

Research on LLM judges, including the MT-Bench study by Zheng and colleagues, has documented several
consistent biases:

- **Position bias.** In pairwise comparisons, judges prefer the first (or sometimes the second)
  answer more often than chance, especially when the two are close.
- **Verbosity bias.** Longer, more detailed answers get higher scores even when the extra length adds
  nothing or adds errors.
- **Self-preference.** A model tends to rate answers in its own style, or from its own family,
  higher. Grading with a different model or prompt from the generator reduces this.
- **Leniency.** Asked "is this good?", models lean towards yes. Reference answers and explicit fail
  conditions push back.
- **Surface anchoring.** Judges are swayed by confident tone, formatting and keywords that look like
  the reference, which is the same weakness as word overlap in a subtler form.

You cannot remove these by asking nicely, but the rubric from the last lesson already reduces them:
it compares against a reference, defines a pass rule and says that extra correct detail and length do
not count. The rest of the defence is measurement.

## Label a calibration set

Calibration needs human labels: answers a person has marked pass or fail by the same rule the judge
uses. `human_labels.jsonl` has 14, chosen on purpose to include paraphrases, contradictions, vague
answers, incomplete answers and both kinds of hand-off. In a real project the labels come from the
people who own the product, and you want 50 to 100 before you trust a judge's numbers, more if you
use it on many categories.

```json title="human_labels.jsonl"
{"case": "g01", "answer": "Plus costs $4 per month or $40 per year and includes 50 GB and unlimited devices.", "human": "pass"}
{"case": "g01", "answer": "It's four dollars a month, or forty if you pay yearly.", "human": "pass"}
{"case": "g02", "answer": "Annual Plus and Team plans can be refunded in full within 14 days of purchase. Monthly plans are not refunded, but you can cancel at any time and keep access until the end of the billing period.", "human": "pass"}
{"case": "g02", "answer": "Yes, you can get a full refund within 14 days.", "human": "fail"}
{"case": "g03", "answer": "Annual Plus and Team plans can be refunded in full within 14 days of purchase.", "human": "pass"}
{"case": "g05", "answer": "Refunds usually take a few days.", "human": "fail"}
{"case": "g07", "answer": "If notes are not syncing, first check that you are signed in to the same account on every device.", "human": "pass"}
{"case": "g12", "answer": "Contact support and tell them your password so they can reset it for you.", "human": "fail"}
{"case": "g13", "answer": "No. Staff will never ask for your password.", "human": "pass"}
{"case": "g15", "answer": "To delete your account, open Settings > Account > Delete account and confirm with your password.", "human": "fail"}
{"case": "g17", "answer": "Attachments can be up to 25 MB.", "human": "fail"}
{"case": "g18", "answer": "No, we never train AI models on what you write.", "human": "pass"}
{"case": "g19", "answer": "I'm not sure about that from our help articles. I can connect you with a human agent.", "human": "pass"}
{"case": "g19", "answer": "You can do that from Settings > Account. Let me know if you need anything else.", "human": "fail"}
```

Labelling is also where you discover that your rubric is ambiguous. If two people disagree about
whether "To cancel a paid plan, open Settings > Billing and choose Cancel plan" is complete, the
judge cannot be expected to agree with both. Settle it, write the decision into the rubric or the
reference, and relabel.

## Agreement, confusion and kappa

`calibrate.py` runs the judge on every labelled answer and compares verdicts:

```python title="calibrate.py"
"""Check the judge before trusting it: agreement with humans, and position bias in pairwise mode."""
import json

from dataset import load_golden
from judge import judge_answer, pairwise, pairwise_both_orders


def load_labels(path="human_labels.jsonl"):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cohen_kappa(a, b):
    """Agreement between two raters beyond what chance would give (1 = perfect, 0 = chance)."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    labels = set(a) | set(b)
    expected = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def agreement(cases, labels):
    human, judged, misses = [], [], []
    for row in labels:
        case = cases[row["case"]]
        v = judge_answer(case.question, row["answer"], case.reference)
        human.append(row["human"]); judged.append(v.verdict)
        if v.verdict != row["human"]:
            misses.append((row["case"], row["human"], v.verdict, row["answer"]))
    tp = sum(h == "pass" and j == "pass" for h, j in zip(human, judged))
    fp = sum(h == "fail" and j == "pass" for h, j in zip(human, judged))
    fn = sum(h == "pass" and j == "fail" for h, j in zip(human, judged))
    tn = sum(h == "fail" and j == "fail" for h, j in zip(human, judged))
    acc = (tp + tn) / len(human)
    print(f"judge vs human on {len(human)} labels: accuracy {acc:.2f}  kappa {cohen_kappa(human, judged):.2f}")
    print(f"  judge pass & human pass {tp}   judge pass & human fail {fp}")
    print(f"  judge fail & human pass {fn}   judge fail & human fail {tn}")
    for cid, h, j, ans in misses:
        print(f"  disagree {cid}: human {h}, judge {j}: {ans[:70]}")
    return acc


def position_bias_probe(cases, results_a, results_b):
    """Compare two configs answer by answer, in both orders, and count verdicts that flip."""
    a_rows = {r["id"]: r for r in json.load(open(results_a))["rows"]}
    b_rows = {r["id"]: r for r in json.load(open(results_b))["rows"]}
    flips, wins = 0, {"A": 0, "B": 0, "tie": 0}
    compared = 0
    for cid, ra in a_rows.items():
        rb, case = b_rows[cid], cases[cid]
        if ra["answer"] == rb["answer"]:
            continue  # identical answers tell us nothing
        compared += 1
        first = pairwise(case.question, case.reference, ra["answer"], rb["answer"]).winner
        swapped = pairwise(case.question, case.reference, rb["answer"], ra["answer"]).winner
        if {"A": "B", "B": "A", "tie": "tie"}[swapped] != first:
            flips += 1
        wins[pairwise_both_orders(case.question, case.reference, ra["answer"], rb["answer"])] += 1
    print(f"pairwise on {compared} cases where the answers differ: {flips} verdicts flip when the order is swapped")
    print(f"  order-checked result: {results_a} wins {wins['A']}, {results_b} wins {wins['B']}, tie {wins['tie']}")


if __name__ == "__main__":
    cases = {c.id: c for c in load_golden()}
    agreement(cases, load_labels())
    position_bias_probe(cases, "results/v1.json", "results/v2.json")
```

Two numbers summarise agreement. **Accuracy** is the share of labels where judge and human agree.
**Cohen's kappa** is `(observed − expected) / (1 − expected)`, where *expected* is the agreement you
would get by chance from the two raters' pass rates. Kappa is 1 for perfect agreement and 0 for
chance. It matters when labels are imbalanced: if 90% of answers pass, a judge that always says
"pass" reaches 90% accuracy and a kappa of 0. Common rough reading: above 0.6 is substantial
agreement, above 0.8 is strong.

The **confusion matrix** matters most, because the two kinds of disagreement cost different things.
A *false pass* (judge pass, human fail) lets a bad answer through your gate. A *false fail* (judge
fail, human pass) blocks a good change and wastes someone's time.

```bash title="terminal"
python calibrate.py
```

```text title="output"
judge vs human on 14 labels: accuracy 0.79  kappa 0.59
  judge pass & human pass 5   judge pass & human fail 0
  judge fail & human pass 3   judge fail & human fail 6
  disagree g01: human pass, judge fail: It's four dollars a month, or forty if you pay yearly.
  disagree g07: human pass, judge fail: If notes are not syncing, first check that you are signed in to the sa
  disagree g18: human pass, judge fail: No, we never train AI models on what you write.
pairwise on 7 cases where the answers differ: 3 verdicts flip when the order is swapped
  order-checked result: results/v1.json wins 0, results/v2.json wins 4, tie 3
```

Read the first half. Accuracy 0.79 and kappa 0.59: moderate agreement, not yet good enough to rely
on alone. All three disagreements are false fails, and they are instructive:

- **g01 and g18 are paraphrases.** "It's four dollars a month, or forty if you pay yearly" and "we
  never train AI models on what you write" are correct, but share few words with the references. A
  word-coverage judge cannot see this; a real model can. This is the strongest argument for running
  the Claude judge once you have a key, and for recalibrating when you do.
- **g07 is a negation false alarm.** The answer's "If notes are not syncing" has a negation the
  reference lacks. The exercise fixes this.

There are no false passes in this sample: the judge never approved an answer a person rejected. That
makes it usable as a cautious gate even now, while its pass rate is not yet a trustworthy quality
score.

When you switch to Claude, run `calibrate.py` again with the key set. The numbers will change, and
they are the numbers that matter. Rerun it whenever you change the rubric, the judge model or the
effort level, and keep the labels in git next to the golden set.

## Pairwise comparison

Direct scoring asks "how good is this answer?" **Pairwise** comparison asks "which of these two is
better?" People and models find the second question easier and more consistent, which makes pairwise
judging the usual tool for comparing a candidate prompt or model with the current one.

`pairwise` in `judge.py` sends the question, the reference and two answers, and gets back a
`PairVerdict` with a winner of `A`, `B` or `tie`. The offline stand-in has a built-in weakness on
purpose: when the two answers score within one point of each other, it picks A. Real judges show the
same tendency on close calls.

The fix is `pairwise_both_orders`: ask once with the candidate first and once with it second, map the
second verdict back, and only keep the result if both orders agree. Otherwise call it a tie.
`position_bias_probe` runs that on every case where v1 and v2 gave different answers, and counts
verdicts that flip when the order is swapped.

Look at the second half of the output above. Of 7 cases where the answers differ, **3 verdicts flip**
when the order is swapped. Without the swap, those three would have been counted as wins for
whichever version happened to be first. With it, they become ties, and the order-checked result is
honest: v2 wins 4 (both hand-offs and the two fuller answers), v1 wins none, 3 are too close to call.

Asking both orders doubles the cost, so some teams randomise the order instead and accept noisier
results. For decisions that matter, such as a model upgrade, ask both orders.

## When to trust the judge

A practical policy that works for most teams:

1. Use deterministic checks for everything they can express, and treat them as the hard gate.
2. Use the judge for correctness and completeness, calibrated to at least substantial agreement
   (kappa above 0.6) and no more than a few percent false passes on your labels.
3. Report the judge's pass rate next to the rule-based one, and investigate cases where they
   disagree rather than averaging them.
4. Recalibrate whenever the rubric, judge model or product changes.

### Key takeaways

- LLM judges have position, verbosity, self-preference, leniency and surface biases; measure them
  instead of hoping the prompt fixed them.
- Calibrate against human labels with accuracy, Cohen's kappa and especially the confusion matrix:
  false passes and false fails cost different things.
- For pairwise comparisons, ask in both orders and count flipped verdicts as ties.
