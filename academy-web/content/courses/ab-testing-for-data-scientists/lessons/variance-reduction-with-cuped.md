---
title: "Variance reduction with CUPED"
type: handsOn
estimatedMinutes: 75
objectives:
  - "Explain why pre-experiment data reduces variance without biasing the estimate"
  - "Implement CUPED and verify that variance falls by the squared correlation"
  - "Choose covariates and relate CUPED to regression adjustment"
resources:
  - title: "Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data (CUPED)"
    url: "https://exp-platform.com/cuped/"
    type: paper
    source: "Deng, Xu, Kohavi and Walker, WSDM 2013"
    note: "The original paper, which reports around 50% variance reduction on Bing metrics."
  - title: "statsmodels: Statistics stats"
    url: "https://www.statsmodels.org/stable/stats.html"
    type: documentation
    source: "statsmodels"
    note: "For the regression adjustment variant, see statsmodels.formula.api.ols with robust standard errors."
exercises:
  - title: "CUPED as regression"
    prompt: |
      Fit three ordinary least squares models of revenue with robust (HC1) standard
      errors: revenue ~ treated, revenue ~ treated + pre_revenue, and revenue ~ treated +
      pre_revenue + pre_sessions. Compare the treatment coefficient and its standard
      error across the three. Which covariates help, and why is the gain small for
      revenue in this dataset?
    hint: "Create treated as a 0/1 column, then use statsmodels.formula.api.ols(...).fit(cov_type='HC1')."
    solution: |
      ```python
      import statsmodels.formula.api as smf
      df["treated"] = (df["variant"] == "treatment").astype(int)
      for f in ["revenue ~ treated", "revenue ~ treated + pre_revenue",
                "revenue ~ treated + pre_revenue + pre_sessions"]:
          m = smf.ols(f, df).fit(cov_type="HC1")
          print(f, round(m.params["treated"], 4), round(m.bse["treated"], 4))
      ```
      The estimate stays close to 0.13 to 0.14 and the standard error falls only from
      about 0.059 to 0.058. Revenue in a two-week window is mostly zeros and depends on
      whether a user happens to buy, which the pre-period predicts weakly (correlation
      about 0.1). Pre-period sessions help a little more because they measure engagement
      with less noise. Longer pre-periods and features such as historical order counts
      usually predict revenue better.
quiz:
  - question: "Why does CUPED not bias the treatment effect estimate?"
    options:
      - "The covariate is measured before assignment, so it is independent of the treatment and has the same mean in both arms"
      - "Theta is always zero"
      - "It only changes the control group"
    answer: 0
    explanation: "Because randomisation makes the pre-period covariate equal in expectation across arms, subtracting theta times its centred value removes noise but not signal."
  - question: "A metric's correlation with its pre-period value is 0.7. Roughly how much variance does CUPED remove?"
    options:
      - "70%"
      - "49%"
      - "30%"
    answer: 1
    explanation: "The variance reduction equals the squared correlation: 0.7 squared is 0.49."
  - question: "Which covariate would be invalid for CUPED?"
    options:
      - "Sessions in the four weeks before the experiment"
      - "Country"
      - "Sessions during the experiment"
    answer: 2
    explanation: "A covariate measured during the experiment can be affected by the treatment, and adjusting for it can remove or distort the real effect."
videos:
  - youtubeId: "KlPYmPwVpyU"
    title: "What Exactly is CUPED?"
    channel: "Eppo by Datadog"
---

Traffic is expensive. If you can make each user's data less noisy, you can detect
smaller effects or finish sooner with the same users. CUPED (Controlled-experiment
Using Pre-Experiment Data) does exactly that by using what you already knew about each
user before the experiment began. It is standard at large experimentation platforms,
and it takes only a few lines to implement.

## The idea

Much of the variation in a user's outcome during the experiment has nothing to do with
the treatment: heavy users stay heavy, light users stay light. If you can predict part
of that variation from pre-experiment data, you can subtract it out. For a metric Y and
a pre-experiment covariate X:

Y_cuped = Y - theta x (X - mean of X), with theta = Cov(Y, X) / Var(X).

Because X was measured before assignment, it has the same expected value in both arms,
so the adjustment does not change the expected difference between arms. It only
removes noise. The variance of Y_cuped is Var(Y) x (1 - rho squared), where rho is the
correlation between Y and X. A correlation of 0.7 removes about half the variance,
which is equivalent to doubling your traffic.

## Implementation

```python title="cuped.py"
import numpy as np
from scipy import stats
from abtest_sim import simulate_experiment

df = simulate_experiment()

def cuped(y, x):
    """Return the CUPED-adjusted metric: y - theta * (x - mean(x)), theta from pooled data."""
    theta = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)
    return y - theta * (x - x.mean()), theta

def compare(col):
    t = df.loc[df.variant == "treatment", col]
    c = df.loc[df.variant == "control", col]
    res = stats.ttest_ind(t, c, equal_var=False)
    ci = res.confidence_interval()
    return t.mean() - c.mean(), ci.low, ci.high, res.pvalue

for metric, covariate in [("sessions", "pre_sessions"), ("revenue", "pre_revenue")]:
    df[metric + "_cuped"], theta = cuped(df[metric].to_numpy(float), df[covariate].to_numpy(float))
    rho = np.corrcoef(df[metric], df[covariate])[0, 1]
    reduction = 1 - df[metric + "_cuped"].var() / df[metric].var()
    print(f"\n{metric}: corr with {covariate} = {rho:.3f}, theta = {theta:.3f}, "
          f"variance reduction = {reduction:.1%} (rho^2 = {rho**2:.1%})")
    for col in [metric, metric + "_cuped"]:
        d, lo, hi, p = compare(col)
        print(f"  {col:15s} diff {d:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  width {hi - lo:.4f}  p = {p:.2e}")
```

Theta is estimated on the pooled data of both arms, which keeps the estimate unbiased.
The output shows two very different cases:

- **Sessions:** correlation with pre-period sessions about 0.58, variance reduction
  about 34%, exactly the squared correlation. The confidence interval narrows from a
  width of about 0.027 to about 0.022, and the estimate barely moves.
- **Revenue:** correlation with pre-period revenue only about 0.10, so the reduction
  is about 1%. Two weeks of revenue is mostly a question of whether a user happens to
  buy, which the pre-period predicts weakly.

Both outcomes are honest results. CUPED is never harmful when theta is estimated this
way, but it only helps as much as the covariate predicts the metric.

## Choosing covariates

- **The same metric in the pre-period** is the usual first choice: sessions predict
  sessions, revenue predicts revenue.
- **Longer pre-periods** often predict better, especially for sparse metrics.
- **Several covariates** can be combined with regression adjustment: regress the
  metric on a treatment indicator plus pre-period features. With one covariate and
  pooled theta, this is essentially CUPED.
- **New users have no history.** Set their covariate to zero and add an indicator for
  "no history", or analyse new and returning users separately.
- **Never use anything measured after assignment.** If the treatment can affect the
  covariate, the adjustment can hide or distort the effect.

## How much it matters in planning

Variance reduction feeds straight back into module 2. If CUPED removes 34% of the
variance of sessions, the sample size needed for the same MDE falls by 34%, or the MDE
at fixed traffic falls by about 19% (the square root of 0.66). Platforms that apply
CUPED by default effectively run every experiment with more traffic than they have.

## Reporting

Report the adjusted estimate and interval as the main result for metrics where CUPED was
pre-registered, and say so: "CUPED-adjusted using pre-period sessions (variance reduction
34%)". Keep the unadjusted result in an appendix. A large disagreement between the two
estimates is a warning sign worth investigating, usually of an imbalance in the
pre-period that hints at a randomisation problem.

### Key takeaways

- CUPED subtracts the part of a metric predictable from pre-experiment data.
- It is unbiased because the covariate predates assignment; theta comes from pooled data.
- Variance reduction equals the squared correlation, so choose covariates that predict well.
- Smaller variance means smaller sample sizes or smaller detectable effects.
