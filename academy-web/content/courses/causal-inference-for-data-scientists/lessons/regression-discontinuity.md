---
title: "Regression discontinuity at the auto-enrol cutoff"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Explain why a cutoff rule creates a local experiment and what effect it identifies"
  - "Estimate sharp and fuzzy jumps with local linear regression and a triangular kernel"
  - "Estimate a fuzzy RD by two-stage least squares inside a bandwidth with linearmodels"
  - "Check an RD design with bandwidth sensitivity, placebo outcomes and a density check"
resources:
  - title: "Causal Inference: The Remix, Regression Discontinuity"
    url: "https://mixtape.scunning.com/06-regression_discontinuity"
    type: article
    source: "Scott Cunningham"
    note: "Sharp and fuzzy designs, bandwidths and the McCrary density test."
  - title: "16 - Regression Discontinuity Design"
    url: "https://matheusfacure.github.io/python-causality-handbook/16-Regression-Discontinuity-Design.html"
    type: article
    source: "Causal Inference for the Brave and True"
    note: "Local linear RD and kernel weights in Python."
  - title: "linearmodels.iv.model.IV2SLS.from_formula"
    url: "https://bashtage.github.io/linearmodels/iv/iv/linearmodels.iv.model.IV2SLS.from_formula.html"
    type: documentation
    source: "linearmodels"
    note: "The bracket syntax for endogenous variables and instruments, and the weights argument."
videos:
  - youtubeId: "ZijPafzc-wY"
    title: "PMAP 8521 • (10) Regression discontinuity I: (2) Drawing lines and measuring gaps"
    channel: "Andrew Heiss"
    note: "Local lines on each side of a cutoff and how the gap between them becomes the effect."
  - youtubeId: "9xGeCGRvVgE"
    title: "PMAP 8521 • (12) IV II + RDD II: (3) Fuzzy regression discontinuity"
    channel: "Andrew Heiss"
    note: "Exactly the Maple Market situation: crossing the cutoff raises the chance of treatment without making it certain."
exercises:
  - title: "A donut RD"
    prompt: |
      If anyone could nudge their spend to just over $2,000, the customers right at the cutoff would
      be the suspicious ones. Drop everyone within $25 of the cutoff and re-estimate the fuzzy RD
      with bandwidths of 500 and 800. Does the estimate change much?
    hint: "Filter running_frame(...) on df['x'].abs() >= 25 before calling fuzzy_rd."
    solution: |
      ```python
      from data import load_customers, load_truth
      from rdd import fuzzy_rd, running_frame

      df = running_frame(load_customers()).merge(load_truth(), on="customer_id")
      donut = df[df["x"].abs() >= 25]
      for h in (500, 800):
          est, se, n = fuzzy_rd(donut, h)
          print(f"donut, bandwidth {h}: {est:.1f} (se {se:.1f}, n {n:,})")
      ```

      The estimates are 38.7 (se 15.1) and 45.9 (se 11.6), within a fraction of a standard error
      of the full-sample 37.1 and 44.0. Nobody here could manipulate last year's spend after
      hearing about the rule, so dropping the donut changes little. When the running variable can
      be manipulated (a test score that can be retaken, an income figure that can be reported),
      a donut RD that moves a lot is a warning.
quiz:
  - question: "Which effect does Maple Market's fuzzy RD estimate?"
    options:
      - "The ATE for all pilot customers"
      - "The effect for customers near $2,000 whose membership was decided by the rule: those who would not have joined on their own just below it"
      - "The effect for the auto-enrolled big spenders"
    answer: 1
    explanation: "RD is local to the cutoff, and a fuzzy RD is local to the compliers there. The truth near the cutoff is 47.8, lower than the study-population ATE because these are frequent, high-spending shoppers."
  - question: "The first stage is 0.51. What does that number mean?"
    options:
      - "51% of customers are above the cutoff"
      - "Crossing the cutoff raises the probability of being a member by 51 percentage points, from about 45% just below to 100% just above"
      - "The effect is 51 dollars"
    answer: 1
    explanation: "Just below $2,000, 45.5% joined voluntarily; just above, everyone was enrolled. The fuzzy RD divides the jump in spend by this jump in membership."
  - question: "Why does a narrower bandwidth give a larger standard error?"
    options:
      - "Fewer customers are used, so there is less information, in exchange for less reliance on the straight-line fit far from the cutoff"
      - "The triangular kernel adds noise"
      - "Narrow bandwidths are biased"
    answer: 0
    explanation: "Bandwidth is a bias-variance trade-off. Data-driven choices such as the Calonico, Cattaneo and Titiunik optimal bandwidth balance the two."
---

## A rule that creates an experiment

Maple Market enrolled every pilot customer whose spend over the 12 months before the launch was at
least $2,000. A customer who spent $1,995 and one who spent $2,005 are, for all practical purposes,
the same kind of customer. Whether they landed above or below the line was close to luck: one extra
basket in March. Yet one was enrolled automatically and the other had to choose.

That is the idea of **regression discontinuity** (RD). When treatment changes sharply at a cutoff in
a **running variable**, and nothing else changes at that cutoff, any jump in the outcome at the
cutoff is caused by the treatment. You do not need to measure confounders: everything that varies
smoothly with prior spend is the same on both sides of the line.

Two flavours:

- **Sharp RD:** treatment goes from 0 to 1 at the cutoff. The jump in the outcome is the effect.
- **Fuzzy RD:** the *probability* of treatment jumps but not from 0 to 1. Here 45.5% of customers just
  below the cutoff joined on their own, and 100% just above were enrolled. The effect is the jump in
  the outcome divided by the jump in treatment, exactly like the instrumental variables in the next
  lesson, with "being above the cutoff" as the instrument.

## Local linear regression

The estimate comes from fitting a line on each side of the cutoff, using only customers close to it,
and measuring the gap where the two lines meet the cutoff. Close to the cutoff matters: far away,
$1,200 spenders and $2,800 spenders really are different, and a straight line across them would
put shape into the "jump".

```python title="rdd.py"
"""Fuzzy regression discontinuity at the auto-enrol cutoff of $2,000 in 12-month spend."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS

from data import AUTO_ENROL, load_customers, load_truth


def running_frame(customers):
    """Pilot customers with the running variable centred on the cutoff."""
    df = customers[customers["pilot"] == 1].copy()
    df["x"] = df["prior_spend"] - AUTO_ENROL
    df["above"] = (df["x"] >= 0).astype(int)
    return df


def window(df, bandwidth):
    """Customers within `bandwidth` dollars of the cutoff, with triangular kernel weights."""
    w = df[df["x"].abs() < bandwidth].copy()
    w["kernel"] = 1 - w["x"].abs() / bandwidth
    return w


def jump(df, outcome, bandwidth):
    """Local linear fit on each side; the coefficient on `above` is the jump at the cutoff."""
    w = window(df, bandwidth)
    fit = smf.wls(f"{outcome} ~ above + x + above:x", data=w, weights=w["kernel"]).fit(cov_type="HC1")
    return fit.params["above"], fit.bse["above"]


def fuzzy_rd(df, bandwidth):
    """Two-stage least squares inside the window: `above` is the instrument for `joined`."""
    w = window(df, bandwidth)
    w["above_x"] = w["above"] * w["x"]
    fit = IV2SLS.from_formula("spend_after ~ 1 + x + above_x + [joined ~ above]", data=w,
                              weights=w["kernel"]).fit(cov_type="robust")
    return fit.params["joined"], fit.std_errors["joined"], len(w)


def density_check(df, width=100, bins=5):
    """Counts in equal bins either side of the cutoff: a pile-up just above would mean sorting."""
    edges = np.arange(-bins * width, bins * width + 1, width)
    return pd.cut(df["x"], edges, right=False).value_counts(sort=False)


def main():
    df = running_frame(load_customers()).merge(load_truth(), on="customer_id")
    print(f"share joined just below the cutoff {df.loc[df['x'].between(-100, -1), 'joined'].mean():.1%}, "
          f"just above {df.loc[df['x'].between(0, 99), 'joined'].mean():.1%}")
    for h in (300, 500, 800):
        fs, _ = jump(df, "joined", h)
        rf, rf_se = jump(df, "spend_after", h)
        est, se, n = fuzzy_rd(df, h)
        print(f"bandwidth {h:>3}: n {n:>5,}  first stage {fs:.3f}  reduced form {rf:5.1f}  "
              f"fuzzy RD {est:5.1f} (se {se:4.1f})")
    print(f"true effect within $200 of the cutoff {df.loc[df['x'].abs() < 200, 'tau'].mean():.1f}")

    print("\nplacebo outcomes (should not jump):")
    for col in ("age", "email_opt_in", "tenure_months"):
        est, se = jump(df, col, 500)
        print(f"  {col:<14} jump {est:6.2f} (se {se:.2f})")
    print("\ncustomers per $100 bin around the cutoff:")
    print(density_check(df).to_string())


if __name__ == "__main__":
    main()
```

- `running_frame` keeps pilot customers (the rule only applied there) and centres prior spend at the
  cutoff, so `x = 0` is the line.
- `window` keeps customers within the bandwidth and gives them **triangular kernel** weights: 1 at the
  cutoff falling to 0 at the edge, so the customers closest to the line count most.
- `jump` fits `outcome ~ above + x + above:x` by weighted least squares. The interaction lets the slope
  differ on each side, and `above` is the jump at x = 0. Used with `joined` as the outcome, it is the
  first stage; with `spend_after`, the reduced form.
- `fuzzy_rd` does both at once with two-stage least squares in linearmodels: `[joined ~ above]` says
  `joined` is endogenous and `above` is its instrument, with `x` and `above_x` as controls.
- `density_check` counts customers in $100 bins on each side of the cutoff.

```bash title="terminal"
python rdd.py
```

```text title="output"
share joined just below the cutoff 45.5%, just above 100.0%
bandwidth 300: n 3,009  first stage 0.518  reduced form  16.9  fuzzy RD  32.7 (se 18.3)
bandwidth 500: n 5,107  first stage 0.510  reduced form  18.9  fuzzy RD  37.1 (se 14.1)
bandwidth 800: n 8,546  first stage 0.507  reduced form  22.3  fuzzy RD  44.0 (se 11.1)
true effect within $200 of the cutoff 47.8

placebo outcomes (should not jump):
  age            jump  -0.91 (se 0.84)
  email_opt_in   jump   0.01 (se 0.03)
  tenure_months  jump   2.04 (se 1.75)

customers per $100 bin around the cutoff:
x
[-500, -400)    776
[-400, -300)    712
[-300, -200)    643
[-200, -100)    587
[-100, 0)       537
[0, 100)        443
[100, 200)      443
[200, 300)      356
[300, 400)      338
[400, 500)      272
```

## Reading the results

**The first stage** is about 0.51 for every bandwidth: crossing $2,000 raises the chance of being a
member by 51 points. **The reduced form** is a jump of $17 to $22 in 6-month spend. Their ratio, the
**fuzzy RD estimate**, is $33 to $44 depending on the bandwidth, with standard errors of $11 to $18.
The true effect for customers near the cutoff is $47.8. Every estimate is within one standard error of the
truth, and the widest window comes closest.

Two things stand out. First, RD is **noisy**: even with 8,500 customers in the window, the standard
error is $11, about six times that of the adjustment estimates. Only customers near the line carry
information, and the fuzzy design divides by 0.51, which roughly doubles the noise. Second, the effect
is **local**: $47.8 is the effect for $2,000 spenders who would not have joined by themselves. They
shop often, and the simulation gives frequent shoppers smaller effects, so this is below the
study-population ATE of $66.1. RD answers "what does the cutoff rule do at the margin?", which is
exactly the question if the business is deciding whether to move the cutoff to $1,800.

## Checking the design

An RD is only as good as the claim that nothing else jumps at the cutoff. Three checks are standard:

1. **Bandwidth sensitivity.** Report several bandwidths. A stable estimate is reassuring; one that
   swings sign is not. Data-driven optimal bandwidths (Calonico, Cattaneo and Titiunik, available in
   the `rdrobust` package) are the common default in published work.
2. **Placebo outcomes.** Variables fixed before the rule existed cannot be affected by it, so they
   should not jump. Age, email opt-in and tenure show jumps of -0.9 years, 0.01 and 2.0 months, each
   within about one standard error of zero.
3. **Density.** If customers could push themselves over the line, you would see too many just above
   it. Here the count falls smoothly with spend, 537 customers in the $100 below the cutoff and 443
   above, following the same downward slope as the bins further out. The formal version is the McCrary
   test or `rddensity`. No customer could have known about a rule announced after the year was over,
   so manipulation is implausible here, which is the best argument of all.

## Pitfalls

- **High-order polynomials over the whole range.** They let points far from the cutoff drive the
  estimate and can produce spurious jumps. Use local linear fits.
- **Forgetting that effects are local.** Do not report an RD estimate as "the effect of the programme".
- **Other things that change at the same cutoff.** If $2,000 spenders also got a different account
  manager, the jump mixes both.

### Key takeaways

- A cutoff rule makes units just above and below it comparable, so the jump at the cutoff is causal.
- Fuzzy RD divides the jump in the outcome by the jump in treatment and can be fitted by 2SLS in a
  window.
- Maple Market's fuzzy RD gives $33 to $44 against a true local effect of $47.8, with wide intervals.
- Always check bandwidths, placebo outcomes and the density of the running variable.
