---
title: "Instrumental variables: the random invitation letter"
type: handsOn
estimatedMinutes: 55
objectives:
  - "State the three conditions for a valid instrument: relevance, exclusion and independence (plus monotonicity for LATE)"
  - "Compute the Wald estimator and two-stage least squares with linearmodels, with and without covariates"
  - "Explain why IV estimates a local average treatment effect for compliers"
  - "Check instrument strength with the first-stage F statistic and show what an exclusion violation does"
resources:
  - title: "Causal Inference: The Remix, Instrumental Variables"
    url: "https://mixtape.scunning.com/07-instrumental_variables"
    type: article
    source: "Scott Cunningham"
    note: "LATE, compliers and weak instruments, with classic examples."
  - title: "Basic Examples (IV2SLS)"
    url: "https://bashtage.github.io/linearmodels/iv/examples/basic-examples.html"
    type: documentation
    source: "linearmodels"
    note: "2SLS with first-stage diagnostics such as partial F statistics."
videos:
  - youtubeId: "915d3OMaWNA"
    title: "PMAP 8521 • (11) Instrumental variables I: (2) Instruments"
    channel: "Andrew Heiss"
    note: "Relevance, exclusion and why good instruments are rare."
  - youtubeId: "M5cuBBuqZys"
    title: "PMAP 8521 • (12) IV II + RDD II: (2) Randomized promotion"
    channel: "Andrew Heiss"
    note: "The design this lesson uses: a randomly sent encouragement that some people act on."
exercises:
  - title: "When the letter is not just a letter"
    prompt: |
      Suppose the invitation letter also carried a $10 voucher that anyone could use, member or not.
      Simulate this by adding 10 to `spend_after` for invited customers, then re-run 2SLS with
      covariates. How far does the estimate move, and why is the bias so much larger than $10?
    hint: "Copy the study DataFrame, add 10 * invited to spend_after, and call two_sls."
    solution: |
      ```python
      from data import load_customers, load_truth, study_population
      from iv import two_sls

      study = study_population(load_customers()).merge(load_truth(), on="customer_id")
      coupon = study.copy()
      coupon["spend_after"] += 10 * coupon["invited"]      # the letter also carried a $10 coupon
      print(f"2SLS when the letter has its own effect: {two_sls(coupon)[0]:.1f}")
      ```

      The estimate jumps from 69.1 to 120.9. IV divides the letter's whole effect on spend by its
      effect on joining (0.193), so a $10 direct effect is blown up to about 10 / 0.193 = $52 of
      bias. The weaker the first stage, the more any exclusion violation is magnified. This is why
      the exclusion restriction deserves more scrutiny than any other part of an IV study.
quiz:
  - question: "Which customers does the IV estimate describe?"
    options:
      - "Everyone in the study population"
      - "Compliers: customers who join if they get the letter and do not join if they do not"
      - "Always-takers, who join anyway"
    answer: 1
    explanation: "The letter changes behaviour only for compliers, so only their effect shows up in the ratio. Here they are 19.3% of the study population, with a true average effect of 62.4."
  - question: "Adding covariates to 2SLS cuts the standard error from 20.1 to 7.1. Why?"
    options:
      - "Covariates remove confounding from the instrument"
      - "The letter was random, so covariates are not needed for unbiasedness, but they explain much of the variation in spend and so remove noise"
      - "linearmodels uses a different formula with covariates"
    answer: 1
    explanation: "Prior spend explains most of the spread in later spend. Taking it out leaves less noise for the small effect of the letter to be detected against."
  - question: "What is a weak instrument and why is it a problem?"
    options:
      - "An instrument that is only slightly correlated with the treatment; 2SLS then becomes biased towards OLS and its standard errors become unreliable"
      - "An instrument that is randomly assigned"
      - "An instrument with a large first stage"
    answer: 0
    explanation: "A first-stage F below about 10 is the old warning line; modern guidance asks for more. The letter's F of 694 is far above any threshold."
---

## A nudge you did not choose

Half of the pilot customers, chosen at random, got a letter inviting them to join Maple Rewards. The
letter is not the programme: it is a nudge. Some customers joined because of it, many did not care.
But because the letter was random, it gives you something rare in observational data: a source of
variation in membership that is unrelated to anything about the customer.

An **instrument** Z for a treatment T on outcome Y has to satisfy:

1. **Relevance:** Z changes T. The letter must make joining more likely. Testable.
2. **Independence:** Z is as good as random, unrelated to the potential outcomes. True by design for a
   random letter.
3. **Exclusion:** Z affects Y *only through* T. The letter must not change spend except by making
   people join. Not testable, and the usual point of attack.
4. **Monotonicity:** no one is put off joining by the letter. Needed to interpret the result as an
   effect for a particular group.

In a graph: letter → joined → spend_after, with no arrow from the letter to spend and no arrow from
any confounder into the letter. Unmeasured confounders of joining and spend are allowed: they are the
reason to use IV at all.

## The Wald estimator

The simplest IV estimate is a ratio of two randomised comparisons:

```text
effect = (spend with letter - spend without) / (share joined with letter - share joined without)
```

The numerator is the effect of the letter on spend (the **intention-to-treat** effect). The
denominator is the effect of the letter on membership (the **first stage**). If the letter only
affects spend by making people join, the ratio is the effect of joining for those whose joining it
changed.

## iv.py

```python title="iv.py"
"""Instrumental variables: the random invitation letter as an instrument for joining."""
import statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS

from data import COVARIATES, load_customers, load_truth, study_population

CONTROLS = " + ".join(COVARIATES)


def wald(df):
    """Effect of the letter on spend divided by its effect on joining (no covariates)."""
    itt = df.groupby("invited")["spend_after"].mean().diff().iloc[-1]
    first = df.groupby("invited")["joined"].mean().diff().iloc[-1]
    return itt, first, itt / first


def first_stage(df):
    """Regress joining on the letter and the covariates; report the letter's coefficient and F."""
    fit = smf.ols(f"joined ~ invited + {CONTROLS}", data=df).fit(cov_type="HC1")
    return fit.params["invited"], fit.tvalues["invited"] ** 2


def two_sls(df, controls=True):
    formula = f"spend_after ~ 1 + {CONTROLS if controls else '1'} + [joined ~ invited]"
    fit = IV2SLS.from_formula(formula, data=df).fit(cov_type="robust")
    return fit.params["joined"], fit.std_errors["joined"]


def main():
    study = study_population(load_customers()).merge(load_truth(), on="customer_id")
    print(f"letters sent {study['invited'].sum():,} of {len(study):,}; "
          f"joined with letter {study.loc[study['invited'] == 1, 'joined'].mean():.1%}, "
          f"without {study.loc[study['invited'] == 0, 'joined'].mean():.1%}")
    itt, first, ratio = wald(study)
    print(f"Wald: effect of the letter on spend {itt:.1f} / on joining {first:.3f} = {ratio:.1f}")
    coef, f_stat = first_stage(study)
    print(f"first stage with covariates: {coef:.3f}, F = {f_stat:,.0f}")
    for label, use in (("2SLS without covariates", False), ("2SLS with covariates", True)):
        est, se = two_sls(study, controls=use)
        print(f"{label:<25} {est:6.1f}  (se {se:4.1f})")
    print(f"true LATE for compliers {study.loc[study['complier'] == 1, 'tau'].mean():.1f}  "
          f"(compliers are {study['complier'].mean():.1%} of the study population)")
    ols = smf.ols(f"spend_after ~ joined + {CONTROLS}", data=study).fit(cov_type="HC1")
    print(f"OLS with the same covariates, for comparison {ols.params['joined']:.1f}")


if __name__ == "__main__":
    main()
```

- `wald` computes both differences and their ratio, with no covariates.
- `first_stage` regresses joining on the letter and covariates and returns the coefficient and its F
  statistic (the squared t statistic, with one instrument).
- `two_sls` runs two-stage least squares in linearmodels. In `[joined ~ invited]`, the left side is the
  endogenous treatment and the right side its instrument. Covariates go outside the brackets.
  linearmodels fits both stages at once and computes correct standard errors, which running two OLS
  regressions by hand does not.

```bash title="terminal"
python iv.py
```

```text title="output"
letters sent 5,406 of 11,105; joined with letter 32.9%, without 13.6%
Wald: effect of the letter on spend 12.2 / on joining 0.192 = 63.6
first stage with covariates: 0.193, F = 694
2SLS without covariates     63.6  (se 20.1)
2SLS with covariates        69.1  (se  7.1)
true LATE for compliers 62.4  (compliers are 19.3% of the study population)
OLS with the same covariates, for comparison 61.8
```

## Reading the results

The letter raised joining from 13.6% to 32.9%, a first stage of 0.19 with an F statistic of 694. That
is a strong instrument. The letter raised 6-month spend by $12.2 on average across everyone who got
it. Dividing, $12.2 / 0.192 = $63.6 per customer who joined because of the letter.

Without covariates, 2SLS reproduces the Wald ratio, $63.6, but with a standard error of $20.1. Spend
varies enormously between customers, and a $12 shift is hard to see against it. Adding the
pre-launch covariates leaves the estimate unbiased (the letter was random) but takes out most of the
noise: $69.1 with a standard error of $7.1. The true effect for compliers is $62.4, within one
standard error.

## LATE: the effect for compliers

Imagine sorting customers by how they react to the letter:

| Type | Without letter | With letter | Share here |
|---|---|---|---|
| Always-takers | join | join | about 14% |
| Never-takers | do not join | do not join | about two thirds |
| Compliers | do not join | join | 19.3% |
| Defiers | join | do not join | assumed none |

The letter changes nothing for always-takers and never-takers, so their effects cancel out of both
the numerator and the denominator. What remains is the **local average treatment effect** (LATE):
the effect for compliers. That is not a flaw; it is just a different population, and an interesting
one. Compliers are the customers a recruitment campaign can actually move, so the LATE is the right
number for deciding whether to send more letters.

The simulation can tell you who the compliers are because it drew each customer's decision with and
without the letter from the same random number. Real data never can, but you can still describe
compliers: comparing covariate averages across instrument and treatment groups recovers the
compliers' average age, spend and so on.

Note that the OLS estimate with covariates, $61.8, is close here because we measured every
confounder. In a real study IV earns its keep when you suspect you did not, and the price is a wider
interval and a local estimate.

## When IV goes wrong

- **Exclusion violations.** If the letter included a voucher, mentioned a sale, or simply reminded
  customers that Maple Market exists, it affects spend directly. The exercise shows a $10 direct
  effect turning into $52 of bias, because IV divides by a first stage of 0.19.
- **Weak instruments.** With a first stage near zero, 2SLS is biased towards OLS, its distribution is
  far from normal, and its intervals are wrong. Report the first-stage F. If it is low, use weak-
  instrument-robust inference such as Anderson-Rubin intervals.
- **Instruments that are not random.** Distance to a store, a customer's birth month, the weather:
  these are "natural" instruments, and each needs an argument that it is unrelated to spending habits
  and affects spend only through the treatment. Such arguments are often weaker than they look.

### Key takeaways

- An instrument shifts the treatment, is as good as random, and affects the outcome only through the
  treatment.
- IV estimates the effect for compliers (LATE): $69.1 (se 7.1) against a true $62.4.
- Covariates make IV far more precise when the instrument is random, without being needed for bias.
- A small direct effect of the instrument is magnified by 1 / first stage, so exclusion needs the
  closest scrutiny.
