---
title: "Propensity scores, overlap and balance"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Explain why the propensity score is enough to adjust for all measured confounders"
  - "Estimate propensity scores with a scikit-learn logistic regression pipeline"
  - "Check overlap from the score distributions and spot positivity problems"
  - "Measure balance with standardised mean differences before and after weighting"
resources:
  - title: "11 - Propensity Score"
    url: "https://matheusfacure.github.io/python-causality-handbook/11-Propensity-Score.html"
    type: article
    source: "Causal Inference for the Brave and True"
    note: "Propensity weighting in Python with a different example, including the common mistakes."
videos:
  - youtubeId: "jECz-SS-sqc"
    title: "PMAP 8521 • (7) Randomization and matching: (4) Adjustment with matching"
    channel: "Andrew Heiss"
    note: "Matching and propensity scores as a way to build a comparison group, before the formulas."
exercises:
  - title: "What the log terms buy you"
    prompt: |
      Fit the propensity model on the six raw covariates only (no `log_prior_spend` or
      `log_prior_visits`), build ATE weights from it, and print the SMD table. Which covariate is
      left least balanced, and why does that one suffer?
    hint: "Reuse smd() from propensity.py; only the features passed to the pipeline change."
    solution: |
      ```python
      import numpy as np
      from sklearn.linear_model import LogisticRegression
      from sklearn.pipeline import make_pipeline
      from sklearn.preprocessing import StandardScaler

      from data import COVARIATES, load_customers, study_population
      from propensity import smd

      study = study_population(load_customers())
      model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
      ps = model.fit(study[COVARIATES], study["joined"]).predict_proba(study[COVARIATES])[:, 1]
      t = study["joined"].to_numpy()
      w = np.where(t == 1, 1 / ps, 1 / (1 - ps))
      print(smd(study, weights=w).round(3).to_string())
      ```

      `prior_spend` stays at an SMD of 0.051, against 0.021 with the log terms, while the others
      are within 0.02. Joining depends on the *log* of spend in the simulation, so a model that is
      linear in raw spend gets the shape wrong exactly where it matters most. Still under 0.1, but
      the lesson is general: when balance is poor, change the propensity model, not the outcome.
quiz:
  - question: "Why can you adjust for a single number, the propensity score, instead of all six covariates?"
    options:
      - "Because the score is always more accurate than the covariates"
      - "Because members and non-members with the same score have the same distribution of the covariates that went into it"
      - "Because it removes unmeasured confounding too"
    answer: 1
    explanation: "Rosenbaum and Rubin's result: the propensity score is a balancing score. Conditioning on it balances the measured covariates, so if they were enough, the score is enough. It does nothing for unmeasured ones."
  - question: "Balance is checked with standardised mean differences. What should you not use instead?"
    options:
      - "Plots of the covariate distributions"
      - "p-values from t-tests, because they shrink with sample size and say nothing about how big the imbalance is"
      - "Variance ratios"
    answer: 1
    explanation: "A t-test on 11,000 customers flags tiny differences, and on 200 it misses large ones. SMD measures the imbalance in standard deviations, which is what matters for bias."
---

## One number instead of many

Regression adjustment modelled the *outcome*. Propensity score methods model the *treatment*
instead. The propensity score is the probability of joining given the covariates:

```text
e(x) = P(joined = 1 | X = x)
```

Rosenbaum and Rubin showed in 1983 that if adjusting for X removes confounding, then adjusting for
e(X) alone does too. Two customers with the same score had the same chance of joining, so among
customers with a given score, who joined is as good as a coin flip as far as X is concerned. The
score compresses six covariates, or sixty, into one number that matters.

This shifts the modelling problem. Instead of getting the shape of spend right, you need to get the
shape of *joining* right, and you can check whether you did, without ever looking at the outcome.
That is a real advantage: you can design the comparison first and only then open the outcome data,
which protects you from trying models until you like the answer.

## Estimating the score

A logistic regression is the standard first choice. Gradient boosting or other classifiers work too,
but very flexible models tend to push scores towards 0 and 1, which makes weights explode. Start
simple and let the balance check tell you whether you need more.

```python title="propensity.py"
"""Propensity scores: estimate them, check overlap, and measure covariate balance."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import COVARIATES, load_customers, study_population


def features(df):
    """Covariates plus log versions of the skewed ones, so the logistic model can bend."""
    X = df[COVARIATES].astype(float).copy()
    X["log_prior_spend"] = np.log(X["prior_spend"])
    X["log_prior_visits"] = np.log(X["prior_visits"])
    return X


def fit_propensity(df, treatment="joined"):
    """P(joined = 1 | covariates) for every row, from a logistic regression."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(features(df), df[treatment])
    return model.predict_proba(features(df))[:, 1]


def smd(df, treatment="joined", weights=None):
    """Standardised mean difference of each covariate between the groups (|SMD| < 0.1 is the usual bar)."""
    w = np.ones(len(df)) if weights is None else np.asarray(weights)
    t = df[treatment].to_numpy() == 1
    out = {}
    for c in COVARIATES:
        x = df[c].to_numpy(dtype=float)
        m1, m0 = np.average(x[t], weights=w[t]), np.average(x[~t], weights=w[~t])
        pooled_sd = np.sqrt((x[t].var() + x[~t].var()) / 2)   # unweighted SD keeps the scale fixed
        out[c] = (m1 - m0) / pooled_sd
    return pd.Series(out)


def overlap_report(ps, t):
    t = np.asarray(t)
    for label, group in (("members", ps[t == 1]), ("non-members", ps[t == 0])):
        q = np.quantile(group, [0.01, 0.25, 0.5, 0.75, 0.99])
        print(f"  {label:<12} " + "  ".join(f"{v:.3f}" for v in q))
    print(f"  scores below 0.02: {np.mean(ps < 0.02):.1%}   above 0.98: {np.mean(ps > 0.98):.1%}")


def main():
    study = study_population(load_customers())
    ps = fit_propensity(study)
    t = study["joined"].to_numpy()
    print("propensity score quantiles (1%, 25%, 50%, 75%, 99%):")
    overlap_report(ps, t)

    ate_w = np.where(t == 1, 1 / ps, 1 / (1 - ps))
    att_w = np.where(t == 1, 1.0, ps / (1 - ps))
    table = pd.DataFrame({"raw": smd(study), "ATE weights": smd(study, weights=ate_w),
                          "ATT weights": smd(study, weights=att_w)})
    print("\nstandardised mean differences:")
    print(table.round(3).to_string())
    print(f"\nlargest ATE weight {ate_w.max():.1f}; effective sample size "
          f"{ate_w.sum() ** 2 / (ate_w ** 2).sum():,.0f} of {len(study):,}")


if __name__ == "__main__":
    main()
```

- `features` adds the logs of prior spend and prior visits. Spend is skewed, and joining depends on
  it in a curved way.
- `fit_propensity` scales the features and fits the logistic regression in one scikit-learn
  pipeline, then returns a score per customer.
- `smd` computes the standardised mean difference of each covariate: the gap between the group
  means divided by the pooled standard deviation. Passing weights computes the gap after weighting.
- `overlap_report` prints score quantiles for each group.

```bash title="terminal"
python propensity.py
```

```text title="output"
propensity score quantiles (1%, 25%, 50%, 75%, 99%):
  members      0.048  0.206  0.315  0.442  0.704
  non-members  0.020  0.095  0.170  0.280  0.570
  scores below 0.02: 0.7%   above 0.98: 0.0%

standardised mean differences:
                 raw  ATE weights  ATT weights
prior_spend    0.741        0.021        0.004
prior_visits   0.594        0.010        0.016
email_opt_in   0.367        0.001       -0.001
urban          0.206       -0.010       -0.001
age           -0.108        0.003        0.002
tenure_months  0.124        0.002        0.000

largest ATE weight 49.4; effective sample size 5,012 of 11,105
```

## Checking overlap

Positivity says every kind of customer could have gone either way. The score quantiles are the
check. Members' scores run from about 0.05 to 0.70 for the middle 98%, non-members' from 0.02 to
0.57. The ranges overlap almost completely: for nearly every member there are non-members with a
similar score. Only 0.7% of customers have scores below 0.02 and none above 0.98.

Compare that with what would happen if we had kept the auto-enrolled customers: every one of them
would have a true score of exactly 1, and there would be no non-member like them at all. That is a
structural positivity violation, the kind no model can fix, and it is why the study population
stops at $2,000.

When overlap is poor in real data you have three options, all of which change the question:

1. **Trim** customers with extreme scores (for example outside 0.05 to 0.95) and report the effect
   for the trimmed population.
2. **Target the ATT**, which only needs a comparable non-member for each member, not the other way
   round.
3. **Use overlap weights**, which down-weight customers near 0 and 1 smoothly, and estimate the
   effect for the population where both choices were plausible.

## Checking balance

The SMD table is the second check. Before weighting, `prior_spend` differs by 0.74 standard
deviations and `prior_visits` by 0.59, both far above the usual 0.1 threshold. After weighting every
SMD is below 0.03. The weights have made members and non-members look alike on everything we
measured.

Two kinds of weights appear:

- **ATE weights**, 1/e for members and 1/(1 - e) for non-members, reweight *both* groups to look like
  the whole study population.
- **ATT weights**, 1 for members and e/(1 - e) for non-members, reweight non-members to look like
  members and leave members as they are.

Balance on the covariates is necessary but not sufficient. It shows the score model did its job.
It cannot show that the covariates were the right ones.

## The cost of weighting

The largest ATE weight is 49, and the **effective sample size** (ESS) is about 5,000 of 11,105. ESS is
(sum of weights)² / sum of squared weights: the number of equally weighted customers that would give
the same precision. A few non-members who looked very much like members, but did not join, carry a
lot of weight. Losing half the effective sample is common and acceptable. If ESS falls to a few
hundred, a handful of customers are deciding your answer, and trimming or the ATT is the better
choice.

## Pitfalls

- **Do not include post-treatment variables in the score.** The same rules as for regression apply:
  the score model uses the backdoor set and nothing else.
- **Do not judge the score model by accuracy or AUC.** A model that predicts joining perfectly is a
  positivity problem, not a success. Judge it by balance.
- **Do not peek at the outcome while tuning the score model.** Fix the design, then estimate once.

### Key takeaways

- The propensity score is the probability of treatment given the covariates, and balancing on it
  balances the covariates.
- Check overlap from the score distributions and balance with SMDs below 0.1.
- ATE and ATT weights answer different questions; both cost effective sample size.
- The study population has good overlap because the auto-enrolled customers, with a score of 1,
  were left out on purpose.
