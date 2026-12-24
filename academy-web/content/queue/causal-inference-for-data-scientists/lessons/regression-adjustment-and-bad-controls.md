---
title: "Regression adjustment and bad controls, with statsmodels and DoWhy"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Estimate an effect by regression adjustment with statsmodels and robust standard errors"
  - "Show how a mediator-like post-treatment variable, a collider and an omitted confounder each bias the estimate"
  - "Explain what the treatment coefficient averages over when effects vary, and get the ATE with an interacted regression"
  - "Run the same analysis through DoWhy's model, identify and estimate steps"
resources:
  - title: "DoWhy: An End-to-End Library for Causal Inference"
    url: "https://arxiv.org/pdf/2011.04216"
    type: paper
    source: "Amit Sharma and Emre Kiciman, Microsoft Research"
    note: "The paper behind DoWhy's four steps: model, identify, estimate, refute."
  - title: "OLSResults.get_robustcov_results"
    url: "https://www.statsmodels.org/dev/generated/statsmodels.regression.linear_model.OLSResults.get_robustcov_results.html"
    type: documentation
    source: "statsmodels"
    note: "The cov_type options (HC1, cluster and others) used for standard errors throughout the course."
videos:
  - youtubeId: "vARju899D3E"
    title: "PMAP 8521 • (5) DAGs and potential outcomes: (1) do()ing observational causal inference"
    channel: "Andrew Heiss"
    note: "From a graph to an adjusted estimate: what 'adjusting for' does to the backdoor paths."
  - youtubeId: "dB8r4Afmobo"
    title: "4.1 - The Identification Estimation Flowchart and Lecture Intro/Outline"
    channel: "Brady Neal - Causal Inference"
    note: "The split between identification (what to estimate) and estimation (how), which DoWhy follows."
exercises:
  - title: "Does the functional form matter here?"
    prompt: |
      Linear regression assumes spend rises in a straight line with prior spend. Add
      `log_prior_spend` and then also a squared term `prior_spend_sq` (prior spend squared, divided
      by 1,000) to the controls and compare the treatment coefficient. Why might this matter more
      in a dataset where members and non-members overlap less?
    hint: "Create the new columns on the study DataFrame and pass COVARIATES + [...] to ols_effect."
    solution: |
      ```python
      import numpy as np

      from adjust import ols_effect
      from data import COVARIATES, load_customers, study_population

      study = study_population(load_customers())
      study["log_prior_spend"] = np.log(study["prior_spend"])
      study["prior_spend_sq"] = study["prior_spend"] ** 2 / 1e3
      for name, extra in (("linear", []), ("+ log", ["log_prior_spend"]),
                          ("+ log + square", ["log_prior_spend", "prior_spend_sq"])):
          est, se = ols_effect(study, COVARIATES + extra)
          print(f"{name:<16} {est:6.1f} (se {se:.1f})")
      ```

      The estimate barely moves: 61.8, 62.0 and 62.0. Spend after launch really is close to linear
      in prior spend here, and members and non-members overlap well. When the groups overlap
      poorly, the regression has to extrapolate its straight line into regions with few
      comparisons, and the shape you choose then drives the answer. That is a strong reason to
      check overlap (next module) before trusting any regression.
quiz:
  - question: "Adding visits_after to the controls moves the estimate from 61.8 to 55.4. Why is the second number worse?"
    options:
      - "visits_after is measured after the launch and is partly caused by the programme's effect on spend, so controlling for it absorbs part of the effect"
      - "More controls always lower the estimate"
      - "visits_after is a confounder that was missing before"
    answer: 0
    explanation: "Post-treatment variables are bad controls. Comparing members and non-members with the same post-launch visits compares members who gained little with non-members who were heavy shoppers anyway."
  - question: "With every confounder included, the treatment coefficient is 61.8 but the true ATE is 66.1. What explains most of the gap?"
    options:
      - "A missing confounder"
      - "With varying effects, the OLS coefficient is a weighted average that leans towards customers whose membership is hardest to predict, not the ATE"
      - "Robust standard errors"
    answer: 1
    explanation: "A single treatment coefficient weights each kind of customer by the variance of treatment given covariates. Interacting treatment with centred covariates gives the ATE (65.0 here)."
---

## The simplest adjustment

If the backdoor set is Z, the most common way to adjust for it is to put Z in a regression next to
the treatment:

```text
spend_after = a + b * joined + c1 * prior_spend + c2 * prior_visits + ... + error
```

The coefficient *b* compares members and non-members who have the same values of the controls. If
the backdoor set is right, effects are the same for everyone, and spend is linear in the controls,
*b* is the causal effect. Each of those three conditions can fail, and this lesson looks at each.

## The full adjust.py

Complete `adjust.py` by adding three functions under the graph from the last lesson:

```python title="adjust.py"
"""Regression adjustment: what to control for, checked with a causal graph and DoWhy."""
import warnings

import networkx as nx
import statsmodels.formula.api as smf
from dowhy import CausalModel

from data import COVARIATES, load_customers, load_truth, study_population

warnings.filterwarnings("ignore", category=FutureWarning)

# Our assumptions about how the data came about. Every arrow is a claim you can argue with.
EDGES = [
    ("urban", "prior_spend"), ("age", "prior_spend"), ("tenure_months", "prior_spend"),
    ("age", "email_opt_in"), ("urban", "email_opt_in"),
    ("prior_spend", "prior_visits"),
    ("prior_spend", "joined"), ("prior_visits", "joined"), ("email_opt_in", "joined"),
    ("urban", "joined"), ("age", "joined"),
    ("prior_spend", "spend_after"), ("prior_visits", "spend_after"), ("email_opt_in", "spend_after"),
    ("urban", "spend_after"), ("age", "spend_after"), ("tenure_months", "spend_after"),
    ("joined", "spend_after"),
    ("spend_after", "visits_after"),                                  # a consequence of the outcome
    ("joined", "survey_response"), ("spend_after", "survey_response"),  # a collider
]
GRAPH = nx.DiGraph(EDGES)


def ols_effect(df, controls, outcome="spend_after", treatment="joined"):
    """Coefficient on the treatment after adjusting for `controls`, with a robust standard error."""
    formula = f"{outcome} ~ {treatment}" + "".join(f" + {c}" for c in controls)
    fit = smf.ols(formula, data=df).fit(cov_type="HC1")
    return fit.params[treatment], fit.bse[treatment]


def interacted_ate(df, controls, outcome="spend_after", treatment="joined"):
    """Let the effect vary with centred covariates; the treatment coefficient is then the ATE."""
    d = df.copy()
    centred = []
    for c in controls:
        d[f"{c}_c"] = d[c] - d[c].mean()
        centred.append(f"{c}_c")
    formula = f"{outcome} ~ {treatment} * ({' + '.join(centred)})"
    fit = smf.ols(formula, data=d).fit(cov_type="HC1")
    return fit.params[treatment], fit.bse[treatment]


def dowhy_estimate(df):
    """Let DoWhy find the adjustment set from the graph, then estimate with linear regression."""
    model = CausalModel(data=df, treatment="joined", outcome="spend_after", graph=GRAPH)
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(estimand, method_name="backdoor.linear_regression")
    return estimand, estimate


def main():
    study = study_population(load_customers()).merge(load_truth(), on="customer_id")
    print(f"true ATE {study['tau'].mean():.1f}   true ATT {study.loc[study['joined'] == 1, 'tau'].mean():.1f}\n")

    rows = [
        ("no controls (naive)", study, []),
        ("all pre-launch confounders", study, COVARIATES),
        ("confounders + visits_after", study, COVARIATES + ["visits_after"]),
        ("confounders, survey responders only", study[study["survey_response"] == 1], COVARIATES),
        ("confounders without prior_spend", study, [c for c in COVARIATES if c != "prior_spend"]),
    ]
    for name, df, controls in rows:
        est, se = ols_effect(df, controls)
        print(f"{name:<38} {est:7.1f}  (se {se:4.1f}, n {len(df):,})")

    est, se = interacted_ate(study, COVARIATES)
    print(f"{'interacted regression (ATE)':<38} {est:7.1f}  (se {se:4.1f})")

    estimand, estimate = dowhy_estimate(study[COVARIATES + ["joined", "spend_after", "visits_after", "survey_response"]])
    print("\nDoWhy backdoor set:", sorted(estimand.get_backdoor_variables()))
    print(f"DoWhy linear regression estimate {estimate.value:.1f}")


if __name__ == "__main__":
    main()
```

- `ols_effect` builds a formula and fits it with statsmodels, using HC1 standard errors. HC1 is
  robust to heteroscedasticity, which matters here because spend varies more for big spenders.
- `interacted_ate` lets the effect vary with every covariate. More on it below.
- `dowhy_estimate` hands the data and graph to DoWhy, which finds the backdoor set itself and then
  fits a linear regression with that set.

```bash title="terminal"
python adjust.py
```

```text title="output"
true ATE 66.1   true ATT 60.3

no controls (naive)                      195.1  (se  4.1, n 11,105)
all pre-launch confounders                61.8  (se  1.9, n 11,105)
confounders + visits_after                55.4  (se  1.8, n 11,105)
confounders, survey responders only       50.6  (se  3.8, n 2,257)
confounders without prior_spend          124.9  (se  3.9, n 11,105)
interacted regression (ATE)               65.0  (se  1.8)

DoWhy backdoor set: ['age', 'email_opt_in', 'prior_spend', 'prior_visits', 'urban']
DoWhy linear regression estimate 61.9
```

## Reading the table

**No controls** is the naive difference from module 1: $195.

**All pre-launch confounders** gives $61.8 with a standard error of $1.9. Two thirds of the naive gap
was selection bias, and adjustment removed it. This one line is the main result of the module.

**Confounders + visits_after** gives $55.4. `visits_after` is measured after the launch and is
driven by spend after the launch, which the programme raised. Conditioning on it compares members
and non-members who made the same number of visits *after* the launch, so a member who was nudged
into extra visits is compared with a non-member who was already a heavier shopper. Part of the
effect disappears. The general rule: **never adjust for anything the treatment could have
changed.** That includes mediators (things on the causal path) and anything downstream of the
outcome.

**Survey responders only** gives $50.6. This is the collider from the last lesson, now on real data.
Note that the standard error looks fine: nothing in the output warns you.

**Without prior_spend** gives $124.9. Leaving out the strongest confounder leaves most of the
selection bias in place. This is **omitted variable bias**, and in real data the omitted variable is
usually one you do not have.

## What the treatment coefficient averages over

Even the good regression gives 61.8 while the true ATE is 66.1 and the true ATT is 60.3. This is
not noise: the standard error is 1.9. When effects differ across customers, the single coefficient
*b* is a *weighted* average of the effects, and the weight on each kind of customer is the variance
of joining among customers like them, p(1 - p). Customers whose membership is hard to predict get
the most weight. Customers who almost surely do or do not join get little.

That weighted average is neither the ATE nor the ATT. It is a well-known property of regression and
an easy one to miss. Two fixes:

1. **Interact the treatment with centred covariates** (`interacted_ate`). The model fits a separate
   slope for members and non-members, and because the covariates are centred at the study mean, the
   coefficient on `joined` is the ATE. It gives 65.0, close to the true 66.1. This is sometimes
   called the Lin estimator, after the statistician who showed it is safe in experiments too.
2. **Use the weighting estimators from the next module**, which target the ATE or ATT by design.

## DoWhy's four steps

DoWhy organises a causal analysis into four steps that map onto what you have done by hand:

1. **Model:** a `CausalModel` with the data, the treatment, the outcome and the graph.
2. **Identify:** `identify_effect` reads the graph and returns an estimand. For a backdoor estimand
   it lists the adjustment set it chose.
3. **Estimate:** `estimate_effect` with a method name such as `backdoor.linear_regression`,
   `backdoor.propensity_score_weighting` or an EconML estimator.
4. **Refute:** `refute_estimate` runs checks that should not change the answer. You will use these in
   module 6.

DoWhy chose `age, email_opt_in, prior_spend, prior_visits, urban`, the same minimal set networkx found
in the last lesson's exercise. Its estimate, 61.9, matches the statsmodels number with all six
covariates (61.8) because tenure only adds precision. We pass `proceed_when_unidentifiable=True`
because DoWhy otherwise stops to ask whether there may be unobserved confounders. We have stated our
graph and accept that risk explicitly; module 6 measures how big it could be.

The value of DoWhy is not that it computes something statsmodels cannot. It is that the graph,
the estimand and the checks live in one object, so the assumptions travel with the number.

## Practical rules for choosing controls

- Include every pre-treatment common cause of treatment and outcome you can measure.
- Pre-treatment causes of the outcome alone are optional; they usually reduce noise.
- Pre-treatment causes of the treatment alone (instruments, in module 5) are best left out: they add
  noise and, if there is any hidden confounding, they amplify the bias.
- Never include post-treatment variables, colliders or their descendants.
- Write the graph down first, then pick the set, not the other way round.

### Key takeaways

- Regression adjustment with the backdoor set removes most of the bias: $195 becomes $62.
- Post-treatment controls and colliders bias the estimate, and their output looks just as precise.
- With varying effects, the plain treatment coefficient is a variance-weighted average; an interacted
  regression recovers the ATE.
- DoWhy keeps the graph, the estimand and the estimate together, and picks the adjustment set for you.
