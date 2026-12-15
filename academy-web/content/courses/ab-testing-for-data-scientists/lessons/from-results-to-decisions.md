---
title: "From results to decisions"
type: concept
estimatedMinutes: 60
objectives:
  - "Check for novelty and learning effects over time in the experiment"
  - "Combine primary, guardrail and Bayesian evidence into a ship, iterate or stop decision"
  - "Write a decision memo that states the recommendation, the evidence and the risks"
resources:
  - title: "Trustworthy Online Controlled Experiments (book site)"
    url: "https://experimentguide.com"
    type: article
    source: "Kohavi, Tang and Xu"
    note: "Chapters on long-term effects, interference and building an experimentation culture."
  - title: "statsmodels: Statistics stats"
    url: "https://www.statsmodels.org/stable/stats.html"
    type: documentation
    source: "statsmodels"
    note: "confint_proportions_2indep, used here for the lift-over-time check."
exercises:
  - title: "Write the decision memo"
    prompt: |
      Write a one-page memo for the checkout redesign using your results from this course.
      It must open with the recommendation in one sentence, then give: the primary result
      with interval; guardrail results; health checks (SRM, A/A or invariants); the
      Bayesian summary; the novelty check; risks and open questions; and what will be
      monitored after launch, with a threshold for rolling back.
    hint: "Write for a product manager who reads only the first paragraph, and an analyst who checks everything else."
    solution: |
      A strong memo opens: "Ship the new checkout: it raised purchase conversion by an
      estimated 4.2% (95% CI +0.9% to +7.6%) with no guardrail harm." It then shows the
      results table, notes that the SRM check passed (p = 0.27), that revenue per user
      rose too but the test was underpowered for revenue, that P(better) is 0.99 with a
      negligible expected loss of shipping, and that lift by entry period shows no clear
      decay. Risks: the true lift may be as small as 1%; effects in small segments are
      unknown. Monitoring: conversion and revenue per user weekly for a month against a
      small holdout, rolling back if conversion falls below the pre-launch baseline.
quiz:
  - question: "Lift is +18% for users who entered in the first four days and about +3% for later users. What is the most likely explanation?"
    options:
      - "The treatment improves over time"
      - "A novelty effect: users react to something new at first, and the long-run effect is smaller"
      - "A sample ratio mismatch"
    answer: 1
    explanation: "Early excitement or curiosity inflates initial effects. The long-run effect is closer to the later estimate, and the launch decision should rest on it."
  - question: "The primary metric improved significantly, but a guardrail (page load time) degraded beyond its agreed threshold. What is the usual decision?"
    options:
      - "Ship anyway, the primary metric won"
      - "Do not ship as is; fix the regression and re-test, or make an explicit trade-off decision with the owners of that guardrail"
      - "Ignore the guardrail because it was not the primary metric"
    answer: 1
    explanation: "Guardrails exist to block launches that cause harm elsewhere. Overriding one is a business decision that must be made explicitly, not by default."
  - question: "Why keep a small holdout group after launching a winning change?"
    options:
      - "To measure the long-term effect and catch decay that a two-week test could not see"
      - "To increase revenue"
      - "Because experiments cannot end"
    answer: 0
    explanation: "A long-running holdout shows whether the gain persists and helps calibrate how well short experiments predict lasting impact."
videos:
  - youtubeId: "bgOfi67iOJ4"
    title: "Unlocking Information from Inconclusive A B Test Results"
    channel: "Wingify"
---

An analysis is only useful if it leads to a good decision. This final lesson covers
the checks that come after the statistics, the decision framework that combines them,
and the memo that communicates the result. It ties together every module and sets up
the capstone.

## Effects that change over time

A two-week experiment measures a two-week effect. Users may react to novelty (clicking
something because it is new) or need time to learn a new design (a primacy effect, where
the effect starts low and grows). Split users by when they entered the experiment and
compare the lift across periods.

```python title="novelty.py"
from statsmodels.stats.proportion import confint_proportions_2indep
from abtest_sim import simulate_experiment

def lift_by_period(df, cuts=((0, 3), (4, 6), (7, 13))):
    """Relative conversion lift for users grouped by the day they entered the experiment."""
    for start, end in cuts:
        part = df[df["day"].between(start, end)]
        g = part.groupby("variant")["converted"].agg(["sum", "count"])
        x_t, n_t = g.loc["treatment"]
        x_c, n_c = g.loc["control"]
        lo, hi = confint_proportions_2indep(x_t, n_t, x_c, n_c, compare="ratio", method="log")
        print(f"  days {start:2d}-{end:2d}: lift {x_t / n_t / (x_c / n_c) - 1:+6.1%}  "
              f"95% CI [{lo - 1:+.1%}, {hi - 1:+.1%}]")

for label, data in [("stable effect", simulate_experiment()),
                    ("novelty effect", simulate_experiment(novelty=True))]:
    print(label)
    lift_by_period(data)
```

In the stable run, the three periods bounce around the true 5% (one period even shows
about +12%), which is what noise looks like with roughly 40,000 users per period. In the
novelty run, users who entered in the first four days show a lift of about +18% with an
interval well above the later periods' estimates, while later users show about 0 to 3%.
A pattern like that, early high and later low, with the early interval clearly separated,
suggests novelty. The decision should rest on the later, steadier estimate, or on a
longer test.

## Other threats to generalisation

- **Interference:** in marketplaces and social products, treated users affect control
  users, biasing the comparison. Cluster-randomised or switchback designs help.
- **Seasonality:** an experiment run during a holiday sale may not represent a normal
  month.
- **Population:** results from logged-in users may not apply to new visitors.
- **Implementation drift:** the launched version must match the tested one.

## A decision framework

Decide on four kinds of evidence, in order:

1. **Trust:** health checks passed (SRM, invariants, logging). If not, rerun.
2. **Guardrails:** no unacceptable harm. If a guardrail fails, fix and re-test, or make
   an explicit, documented trade-off.
3. **Primary metric:** the effect and its interval compared with the minimum effect
   that matters. Bayesian probability of improvement and expected loss make the risk
   concrete.
4. **Context:** cost to maintain, strategic value, novelty checks, segment questions
   that need follow-up.

The outcomes are **ship**, **iterate** (promising but not convincing: refine and
re-test), or **stop** (no effect worth the cost, or harm). A flat result is a result:
it tells the team that this idea, at this size, does not move the metric, which saves
future effort.

## Writing the memo

Most readers read the first two sentences. Put the recommendation and the headline
number with its interval there. Then give the evidence in a short table, the health
checks, the risks and open questions, and the monitoring plan. Write for two audiences:
a decision maker who needs the conclusion and an analyst who wants to check every
number. Link the notebook so every figure is reproducible from the seed.

Avoid the words "proved" and "no effect"; prefer "estimated" and "consistent with". Say
which results were pre-registered and which are exploratory.

## After launch

Keep monitoring. A small long-running holdout (for example 2 to 5% of users kept on the
old checkout for a few months) measures whether the gain persists and helps the team
learn how well short experiments predict long-term impact. Record the experiment, its
plan, results and decision in a searchable log; over time, that log of past effect sizes
becomes the prior knowledge for future designs.

### Key takeaways

- Check for novelty or learning effects by comparing lift across entry periods.
- Decide in order: trust, guardrails, primary metric, then context.
- Ship, iterate or stop, and treat flat results as useful information.
- Lead the memo with the recommendation and the interval, and monitor after launch.
