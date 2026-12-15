---
title: "Analysing conversion rates"
type: handsOn
estimatedMinutes: 70
objectives:
  - "Test a difference in conversion with a two-proportion z-test"
  - "Report absolute and relative effects with confidence intervals"
  - "Write a results line that a product manager can read correctly"
resources:
  - title: "statsmodels: Statistics stats"
    url: "https://www.statsmodels.org/stable/stats.html"
    type: documentation
    source: "statsmodels"
    note: "The proportion section documents proportions_ztest, confint_proportions_2indep and proportion_confint."
  - title: "Trustworthy Online Controlled Experiments (book site)"
    url: "https://experimentguide.com"
    type: article
    source: "Kohavi, Tang and Xu"
    note: "The chapter on statistics behind experiments covers the same tests with practitioner advice."
exercises:
  - title: "Chi-squared and logistic regression agree"
    prompt: |
      Analyse the same conversion data two more ways: a chi-squared test of independence
      on the 2 x 2 table (scipy.stats.chi2_contingency with correction=False), and a
      logistic regression of converted on a treatment indicator (statsmodels formula API).
      Compare the three p-values. Then add device as a covariate to the regression. Does
      the treatment coefficient's standard error change much, and why might adding
      covariates help in other experiments?
    hint: "With one degree of freedom, the chi-squared statistic equals the z statistic squared."
    solution: |
      ```python
      import numpy as np, pandas as pd, statsmodels.formula.api as smf
      from scipy.stats import chi2_contingency
      table = pd.crosstab(df["variant"], df["converted"])
      print(chi2_contingency(table, correction=False).pvalue)
      df["treated"] = (df["variant"] == "treatment").astype(int)
      print(smf.logit("converted ~ treated", df).fit(disp=0).pvalues["treated"])
      print(smf.logit("converted ~ treated + C(device)", df).fit(disp=0).bse["treated"])
      ```
      All three p-values agree closely (the chi-squared statistic is z squared). Device
      is unrelated to conversion in the simulator, so the standard error barely moves.
      In real experiments, covariates that predict the outcome (especially pre-experiment
      behaviour) shrink the standard error; module 4's CUPED is the same idea.
quiz:
  - question: "Control converts at 6.80% and treatment at 7.09%. How should the effect be reported?"
    options:
      - "A 0.29% increase, without saying whether it is absolute or relative"
      - "+0.29 percentage points (about +4.2% relative), with a confidence interval for each"
      - "A 4.2% increase in users"
    answer: 1
    explanation: "Percent and percentage points are different. State both absolute and relative effects, with intervals, so nobody misreads the size."
  - question: "The 95% CI for the difference is [+0.06, +0.51] percentage points. What does this tell you beyond the p-value?"
    options:
      - "Nothing; it is equivalent"
      - "The plausible size of the effect: positive, but possibly as small as 0.06 points or as large as 0.51"
      - "That 95% of users improved"
    answer: 1
    explanation: "The interval shows the range of effects consistent with the data, which is what a ship decision needs."
  - question: "Why use a dedicated method for the relative-lift interval instead of dividing the difference interval by the control rate?"
    options:
      - "Division is not allowed in statistics"
      - "The control rate is also uncertain; ignoring that makes the relative interval too narrow"
      - "Relative intervals are always symmetric"
    answer: 1
    explanation: "The relative lift is a ratio of two noisy estimates. A log-ratio or delta-method interval accounts for uncertainty in both."
videos:
  - youtubeId: "vemZtEM63GY"
    title: "p-values: What they are and how to interpret them"
    channel: "StatQuest with Josh Starmer"
---

With the plan written and the experiment finished, the first question is the primary
metric: did the new checkout change purchase conversion? In this lesson you run the
standard test, compute intervals for both the absolute and the relative effect, and
write the result in a way that cannot be misread.

## Before you look

Two habits protect you from yourself. First, check experiment health before reading
results (module 4 covers the sample ratio mismatch test in detail; with the clean
simulator data it passes). Second, compute exactly what the plan said: the primary
metric, all assigned users, the planned duration. Results you did not plan to look at
are exploratory, however interesting.

## The two-proportion z-test

Each user either converted or did not, so each arm is a set of Bernoulli trials. With
thousands of users the difference in sample proportions is very close to normally
distributed, and the z-test compares it with its standard error under the null
hypothesis that both rates are equal.

```python title="conversion.py"
import pandas as pd
from statsmodels.stats.proportion import (proportions_ztest, confint_proportions_2indep,
                                          proportion_confint)
from abtest_sim import simulate_experiment

df = simulate_experiment()
g = df.groupby("variant")["converted"].agg(["sum", "count"])
x_t, n_t = g.loc["treatment"]
x_c, n_c = g.loc["control"]
p_t, p_c = x_t / n_t, x_c / n_c

z, p_value = proportions_ztest([x_t, x_c], [n_t, n_c])
lo, hi = confint_proportions_2indep(x_t, n_t, x_c, n_c, compare="diff", method="newcomb")
rlo, rhi = confint_proportions_2indep(x_t, n_t, x_c, n_c, compare="ratio", method="log")

print(f"control   {p_c:.4%}  CI {proportion_confint(x_c, n_c, method='wilson')}")
print(f"treatment {p_t:.4%}")
print(f"difference {p_t - p_c:+.4%}  95% CI [{lo:+.4%}, {hi:+.4%}]  p = {p_value:.4f}")
print(f"relative lift {p_t / p_c - 1:+.2%}  95% CI [{rlo - 1:+.2%}, {rhi - 1:+.2%}]")
```

With the default seed you should see:

- control 6.80%, treatment 7.09%
- difference +0.29 percentage points, 95% CI about [+0.06, +0.51], p about 0.012
- relative lift +4.2%, 95% CI about [+0.9%, +7.6%]

The difference interval uses Newcombe's method, which behaves well even for small
counts. The relative interval uses a log-ratio method, which accounts for uncertainty in
the control rate as well as the treatment rate.

## Reading the result

The result is statistically significant at the 5% level, and the interval excludes
zero. It also shows the effect could be as small as about 1% relative or as large as
about 7.6%. The simulator's true lift is about 5%, comfortably inside. In a real test
you never learn the truth, which is exactly why the interval matters more than the
p-value: it tells the product manager the range of outcomes to plan for.

Statistical significance is not practical significance. With millions of users, a
0.01-point difference can be significant and worthless. With few users, a large,
valuable effect can be non-significant. Compare the interval with the minimum effect
that matters to the business, not just with zero.

## Writing the results line

Every result should be one sentence a non-statistician reads correctly:

> Purchase conversion rose from 6.80% to 7.09% (+0.29 percentage points, 95% CI +0.06
> to +0.51; +4.2% relative, 95% CI +0.9% to +7.6%; p = 0.012), based on about 100,000
> users per arm over two weeks.

Name the units ("percentage points" versus "%"), give the interval, give the sample, and
avoid words like "proved".

## Common mistakes

- **Analysing sessions instead of users** when users were randomised: sessions from
  the same user are not independent, so the standard error is too small.
- **Dropping users who never reached checkout** in only one arm, or filtering on an
  event the treatment could change.
- **Reporting only the relative lift** with a huge-sounding percentage on a tiny base
  rate.
- **Saying "no effect"** when the test is not significant. Say the data are consistent
  with effects from the lower to the upper bound of the interval, which often includes
  effects that would matter.
- **One-sided tests chosen after seeing the direction.** Decide sidedness in the plan;
  two-sided is the safe default.

## Equivalence of the standard methods

The z-test, the chi-squared test on the 2 x 2 table and a logistic regression with a
treatment indicator all give nearly the same answer for a simple two-arm comparison, as
the exercise shows. Regression becomes useful when you want to add covariates for
precision or to estimate several effects at once.

### Key takeaways

- Use a two-proportion z-test for conversion, at the unit of randomisation.
- Report absolute and relative effects, each with a 95% confidence interval.
- Compare the interval with the smallest effect that matters, not only with zero.
- Write one clear results sentence with units, interval, p-value and sample size.
