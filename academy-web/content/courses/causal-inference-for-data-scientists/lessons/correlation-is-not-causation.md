---
title: "Correlation is not causation: the question behind every causal study"
type: concept
estimatedMinutes: 40
objectives:
  - "Tell a predictive question from a causal question and say why they need different methods"
  - "Explain confounding, selection and reverse causation with a business example"
  - "Reproduce Simpson's paradox in pandas and explain what the overall comparison gets wrong"
resources:
  - title: "Causal Inference: What If"
    url: "https://miguelhernan.org/whatifbook"
    type: article
    source: "Miguel Hernán and James Robins"
    note: "Chapter 1 defines a causal effect with the same notation this course uses. The book is free to download."
  - title: "1 - Introduction To Causality"
    url: "https://matheusfacure.github.io/2020/06/17/into-to-causality"
    type: article
    source: "Matheus Facure"
    note: "A short, Python-first introduction to why association is not causation."
videos:
  - youtubeId: "Z2foqSMWnGU"
    title: "PMAP 8521 • (1) Evaluation and the causal revolution: (2.1) Evidence, evaluation, and causation"
    channel: "Andrew Heiss"
    note: "Why evaluation needs causal claims, from a public policy course that covers most of this course's methods."
  - youtubeId: "CfzO4IEMVUk"
    title: "1.1 - Intro and Outline of A Brief Introduction to Causal Inference"
    channel: "Brady Neal - Causal Inference"
    note: "The opening of Brady Neal's causal inference course, which is a good companion for the whole of this course."
exercises:
  - title: "Compare like with like"
    prompt: |
      In the Simpson's paradox example, compute the member gap inside each segment, then average
      those two gaps weighted by how many customers each segment has (1,000 each). This is called
      standardisation. How does it compare with the overall gap of +342?
    hint: "Pivot to one row per segment, subtract the two columns, then weight by segment size."
    solution: |
      ```python
      import pandas as pd

      shops = pd.DataFrame({
          "segment":   ["occasional", "occasional", "regular", "regular"],
          "member":    [0, 1, 0, 1],
          "customers": [800, 200, 200, 800],
          "avg_spend": [300, 290, 900, 880],
      })
      gaps = shops.pivot(index="segment", columns="member", values="avg_spend")
      gaps["gap"] = gaps[1] - gaps[0]
      size = shops.groupby("segment")["customers"].sum()
      print(gaps)
      print("standardised gap:", (gaps["gap"] * size / size.sum()).sum())
      ```

      The gaps are -10 for occasional shoppers and -20 for regulars, and the standardised gap is
      -15. The overall +342 came entirely from the fact that most members are regulars. Comparing
      within segments and then averaging is the simplest form of adjustment, and every method in
      modules 2 and 3 is a more general version of it.
quiz:
  - question: "A model predicts next month's spend very well, and loyalty membership is its most important feature. What can you conclude about the effect of membership?"
    options:
      - "Membership causes higher spend, because the feature is important"
      - "Nothing yet: membership may just mark customers who would spend more anyway"
      - "Membership has no effect, because importance is not causation"
    answer: 1
    explanation: "Feature importance measures how much a feature helps prediction. A feature that stands in for a hidden trait (heavy shoppers join more) is very predictive even if its effect is zero. It does not show the effect is zero either."
  - question: "In the Simpson's paradox example, why do members look better overall?"
    options:
      - "The programme raised spend in both segments"
      - "Members are mostly regular shoppers, and regulars spend more whether or not they join"
      - "The averages were computed incorrectly"
    answer: 1
    explanation: "Segment drives both membership and spend. Mixing the segments compares mostly regulars (members) with mostly occasional shoppers (non-members), so the gap is about who joined, not about the programme."
---

## A question your dashboards cannot answer

Imagine you work for Maple Market, a grocery chain. Six months ago it launched Maple Rewards, a
loyalty programme with points and member prices. The head of marketing opens the dashboard and sees
that members spent about $195 more than non-members over the six months since the launch. "The
programme works," she says, "let's roll it out everywhere."

Is she right? The $195 is a correlation: members and high spend go together. The decision she wants
to make needs a causal answer: **how much more would a customer spend because they joined, compared
with the same customer not joining?** Those two numbers can be very different, and in this course
you will see that the honest answer for Maple Market is closer to $60.

This course is about getting from the first kind of number to the second when you cannot run an
experiment. The A/B testing course on this site covers the case where you randomise. Here the
programme has already launched, customers chose for themselves whether to join, and all you have is
the data that choice left behind. That is *observational* data, and most of the data a company has
is like this.

## Prediction and causation are different questions

Machine learning trains you to ask "given what I see, what will happen?" That is a prediction
question. A model answers it by finding any pattern that helps, and it does not care why the pattern
exists. If members spend more, membership is a useful feature for predicting spend, full stop.

A causal question asks "what would happen if I *changed* something?" If Maple Market pushed one more
customer into the programme, how would that customer's spend change? To answer it, you have to know
which part of the pattern comes from the programme and which part comes from the kind of customer
who joins. A model that predicts well can still give a badly wrong answer to that question, because
prediction rewards any signal, including signals that are only there because of who joins.

There are three classic reasons a correlation is not an effect:

1. **Confounding.** Something drives both the treatment and the outcome. Heavy shoppers notice the
   programme at the till, so they join more, and they would spend more anyway. Shopping habit is a
   confounder of membership and spend.
2. **Selection.** The data only includes some units, chosen in a way that relates to the outcome.
   If you only look at customers who answered a satisfaction survey, and happy big spenders answer
   more, the comparison inside that group is distorted. Module 2 shows this precisely.
3. **Reverse causation.** The outcome drives the treatment. Customers who planned a big month of
   shopping (a new baby, a house move) may join *because* they are about to spend more.

All three produce a correlation with no causal effect behind it, or a correlation much larger or
smaller than the effect.

## Simpson's paradox in a few lines of pandas

The most striking version of confounding is Simpson's paradox: a comparison that points one way
overall and the other way inside every group. Here is a toy version of Maple Market with two
segments, occasional and regular shoppers.

```python title="simpson.py"
"""Simpson's paradox: members look better overall and worse inside every segment."""
import pandas as pd

shops = pd.DataFrame({
    "segment":   ["occasional", "occasional", "regular", "regular"],
    "member":    [0, 1, 0, 1],
    "customers": [800, 200, 200, 800],
    "avg_spend": [300, 290, 900, 880],      # within each segment, members spend a little less
})
shops["total"] = shops["customers"] * shops["avg_spend"]

print("average 6-month spend within each segment:")
print(shops.pivot(index="segment", columns="member", values="avg_spend").to_string())

overall = shops.groupby("member")[["total", "customers"]].sum()
overall["avg_spend"] = overall["total"] / overall["customers"]
print("\nall customers together:")
print(overall["avg_spend"].to_string())
print(f"\nmembers minus non-members overall: {overall['avg_spend'][1] - overall['avg_spend'][0]:+.0f}")
```

```bash title="terminal"
python simpson.py
```

```text title="output"
average 6-month spend within each segment:
member        0    1
segment             
occasional  300  290
regular     900  880

all customers together:
member
0    420.0
1    762.0

members minus non-members overall: +342
```

Inside each segment, members spend *less*. Overall, members spend $342 *more*. Nothing is wrong
with the arithmetic. The overall comparison mixes two things: the difference the programme makes
(slightly negative here) and the difference in who joined (80% of members are regulars, against 20%
of non-members). The second swamps the first.

Which number is right? It depends on the causal story, not on the data. If segment is a trait the
customer had *before* joining, then it is a confounder and you should compare within segments. If
instead joining *turned* occasional shoppers into regulars, segment would be a result of the
programme, and splitting by it would hide part of the effect. The same table, two different
answers. This is the central lesson of the course: **you cannot get a causal answer from data alone;
you need assumptions about how the data came about, and you should write them down.** Module 2
gives you a language for that, causal graphs.

## The ladder of evidence

It helps to know where each method in this course sits.

| Approach | What you need | Where in the course |
|---|---|---|
| Randomised experiment | Control over who gets the treatment | The A/B testing course |
| Adjustment (regression, matching, weighting) | All confounders measured | Modules 2 and 3 |
| Difference-in-differences | A comparison group with the same trend | Module 4 |
| Regression discontinuity | A cutoff rule that decides treatment | Module 5 |
| Instrumental variables | Something random that nudges treatment | Module 5 |

Adjustment methods are the most widely used and need the strongest assumption: that you have
measured everything that drives both joining and spending. Difference-in-differences, regression
discontinuity and instrumental variables are called *quasi-experimental* designs. They look for a
part of the data where treatment was decided almost as if by chance, and they need different,
often more believable, assumptions. A good analyst tries several and checks whether they agree.

## Why a simulation

Real data never tells you the true effect, so you can never check whether a method got it right.
In this course you build the Maple Market data yourself, in the next lesson, from a script with a
fixed seed. The script decides each customer's true effect, then hides it the way real life does:
you only see whether a customer joined and what they spent. That lets you do something you can
never do at work, which is to compare every estimate with the truth and see exactly how each
mistake (a missing confounder, a bad control, a wrong comparison group) moves the answer.

The simulation is built to look like a real programme. Joining depends on past spend, visits, email
opt-in, age and where the customer lives. The effect is larger for occasional shoppers. The pilot
regions were picked for being urban, not at random. Big spenders were enrolled automatically, and a
random half of pilot customers got an invitation letter. Each of those details feeds one method
later in the course.

## Pitfalls to carry with you

- **A significant coefficient is not an effect.** A tight confidence interval around a biased
  number is still biased. More data shrinks the noise, never the confounding.
- **"Controlling for everything" is not safe.** Some variables must not be adjusted for. You will
  see two in module 2 that make the estimate worse.
- **Always say whose effect you mean.** The effect for members, for everyone, or for customers near
  a cutoff can all differ, and each method in this course estimates a specific one.

### Key takeaways

- A causal question asks what would happen under a change; a predictive model does not answer it.
- Confounding, selection and reverse causation all create correlations that are not effects.
- Simpson's paradox shows that the right comparison depends on the causal story, which data alone
  cannot tell you.
- The course uses a simulated dataset with known true effects so you can check every method.
