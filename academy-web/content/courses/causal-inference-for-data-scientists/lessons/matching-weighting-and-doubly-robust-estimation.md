---
title: "Matching, inverse probability weighting and doubly robust estimation"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Estimate the ATT by nearest-neighbour matching on the logit of the propensity score with a caliper"
  - "Estimate the ATE and ATT by inverse probability weighting with normalised weights"
  - "Combine an outcome model and a propensity model in the doubly robust AIPW estimator"
  - "Put a confidence interval on each estimate with a bootstrap that refits the propensity model"
resources:
  - title: "12 - Doubly Robust Estimation"
    url: "https://matheusfacure.github.io/python-causality-handbook/12-Doubly-Robust-Estimation.html"
    type: article
    source: "Causal Inference for the Brave and True"
    note: "The AIPW formula built up step by step, with a demonstration that either model can be wrong."
  - title: "Why Propensity Scores Should Not Be Used for Matching"
    url: "https://gking.harvard.edu/publications/why-propensity-scores-should-not-be-used-formatching"
    type: paper
    source: "Gary King and Richard Nielsen"
    note: "The main critique of propensity score matching, and why weighting or other matching methods are often preferred."
videos:
  - youtubeId: "CKm1rZlAwuA"
    title: "PMAP 8521 • Example: Matching and IPW with R: 5: Inverse probability weighting"
    channel: "Andrew Heiss"
    note: "The code is R, but the steps (score, weights, weighted comparison) are exactly the ones in weighting.py."
exercises:
  - title: "Trim, and test the caliper"
    prompt: |
      (1) Keep only customers with propensity scores between 0.05 and 0.95 and recompute the IPW
      ATE. Compare it with the true ATE *for the trimmed customers*, not for everyone.
      (2) Run match_att with calipers of 0.01, 0.05, 0.2 and 1.0 standard deviations of the logit
      score. How do the estimate and the share of members matched change?
    hint: "Index both the DataFrame and the score array with the same boolean mask, and reset the index."
    solution: |
      ```python
      from data import load_customers, load_truth, study_population
      from propensity import fit_propensity
      from weighting import ipw_ate, match_att

      study = study_population(load_customers()).merge(load_truth(), on="customer_id")
      ps = fit_propensity(study)
      keep = (ps > 0.05) & (ps < 0.95)
      trimmed = study[keep].reset_index(drop=True)
      print(f"kept {keep.mean():.1%}  IPW ATE trimmed {ipw_ate(trimmed, ps[keep]):.1f}  "
            f"true ATE there {trimmed['tau'].mean():.1f}")
      for c in (0.01, 0.05, 0.2, 1.0):
          est, kept = match_att(study, ps, caliper=c)
          print(f"caliper {c:<5} ATT {est:.1f}  matched {kept:.1%}")
      ```

      Trimming keeps 92.9% of customers and gives 63.7 against a true 64.3 for that group: closer
      than the untrimmed 69.3, because the customers with tiny scores (and huge weights) were the
      noisiest part. The truth also changed, because the trimmed population has fewer occasional
      shoppers. The caliper barely matters here (62.0, 61.2, 60.9, 60.9) because overlap is good;
      with poor overlap, a tight caliper drops members and quietly changes the ATT's population.
quiz:
  - question: "What makes AIPW 'doubly robust'?"
    options:
      - "It uses two bootstrap samples"
      - "It is consistent if either the outcome model or the propensity model is correct"
      - "It estimates both the ATE and the ATT at once"
    answer: 1
    explanation: "The weighted residual term corrects the outcome model's mistakes when the propensity model is right, and has expectation zero when the outcome model is right."
  - question: "Why does the bootstrap refit the propensity model on each resample instead of reusing the original scores?"
    options:
      - "To make it run faster"
      - "Because the scores are estimated, and their uncertainty is part of the estimate's uncertainty"
      - "Because scikit-learn requires it"
    answer: 1
    explanation: "Reusing fixed scores treats them as known and usually gives intervals that are too narrow or too wide. Resampling the whole procedure captures every source of noise."
  - question: "Matching each member to the closest non-member estimates which effect?"
    options:
      - "The ATT, because the matched non-members stand in for the members' missing Y(0)"
      - "The ATE"
      - "The effect for non-members"
    answer: 0
    explanation: "Each member keeps their own outcome and gets a stand-in Y(0), so the average is over members. Matching the other way round would estimate the ATU."
---

## Three ways to use the score

With a propensity score that balances the covariates, you can build an estimate in three ways:

1. **Matching:** find, for each member, a non-member with nearly the same score and compare them.
2. **Weighting:** reweight customers so that members and non-members both look like the target
   population, then compare weighted means.
3. **Doubly robust:** combine weighting with an outcome model so that either one being right is
   enough.

All three live in `weighting.py`.

```python title="weighting.py"
"""Matching, inverse probability weighting and a doubly robust estimator, with bootstrap intervals."""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import NearestNeighbors

from data import load_customers, load_truth, study_population
from propensity import features, fit_propensity

CLIP = (0.01, 0.99)   # keep weights finite if a score lands at the edge


def ipw_ate(df, ps):
    t, y = df["joined"].to_numpy(), df["spend_after"].to_numpy()
    ps = np.clip(ps, *CLIP)
    w1, w0 = t / ps, (1 - t) / (1 - ps)
    return np.sum(w1 * y) / np.sum(w1) - np.sum(w0 * y) / np.sum(w0)   # normalised (Hajek) weights


def ipw_att(df, ps):
    t, y = df["joined"].to_numpy(), df["spend_after"].to_numpy()
    ps = np.clip(ps, *CLIP)
    w0 = (1 - t) * ps / (1 - ps)       # non-members reweighted to look like members
    return y[t == 1].mean() - np.sum(w0 * y) / np.sum(w0)


def aipw_ate(df, ps):
    """Outcome models plus a weighted correction: right if either model is right."""
    t, y, X = df["joined"].to_numpy(), df["spend_after"].to_numpy(), features(df).to_numpy()
    ps = np.clip(ps, *CLIP)
    mu1 = LinearRegression().fit(X[t == 1], y[t == 1]).predict(X)
    mu0 = LinearRegression().fit(X[t == 0], y[t == 0]).predict(X)
    scores = mu1 - mu0 + t * (y - mu1) / ps - (1 - t) * (y - mu0) / (1 - ps)
    return scores.mean()


def match_att(df, ps, caliper=0.05):
    """Match each member to the non-member with the closest logit propensity score (with replacement)."""
    t, y = df["joined"].to_numpy(), df["spend_after"].to_numpy()
    logit = np.log(ps / (1 - ps)).reshape(-1, 1)
    nn = NearestNeighbors(n_neighbors=1).fit(logit[t == 0])
    dist, idx = nn.kneighbors(logit[t == 1])
    ok = dist[:, 0] <= caliper * logit.std()
    return (y[t == 1][ok] - y[t == 0][idx[ok, 0]]).mean(), ok.mean()


def bootstrap(df, estimators, n_boot=200, seed=0):
    """Resample customers, refit the propensity model once per resample, and re-run every estimator."""
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in estimators}
    for _ in range(n_boot):
        b = df.iloc[rng.integers(0, len(df), len(df))].reset_index(drop=True)
        ps_b = fit_propensity(b)
        for name, fn in estimators.items():
            draws[name].append(fn(b, ps_b))
    return {name: np.percentile(d, [2.5, 97.5]) for name, d in draws.items()}


def main():
    study = study_population(load_customers()).merge(load_truth(), on="customer_id")
    ps = fit_propensity(study)
    att_true = study.loc[study["joined"] == 1, "tau"].mean()
    print(f"true ATE {study['tau'].mean():.1f}   true ATT {att_true:.1f}\n")

    est, kept = match_att(study, ps)
    print(f"matching (ATT)   {est:6.1f}   members matched within the caliper: {kept:.1%}")
    estimators = {"IPW (ATE)": ipw_ate, "IPW (ATT)": ipw_att, "AIPW (ATE)": aipw_ate}
    intervals = bootstrap(study, estimators)
    for name, fn in estimators.items():
        lo, hi = intervals[name]
        print(f"{name:<16} {fn(study, ps):6.1f}   95% bootstrap CI {lo:6.1f} to {hi:6.1f}")

if __name__ == "__main__":
    main()
```

```bash title="terminal"
python weighting.py
```

```text title="output"
true ATE 66.1   true ATT 60.3

matching (ATT)     61.2   members matched within the caliper: 99.7%
IPW (ATE)          69.3   95% bootstrap CI   63.6 to   74.2
IPW (ATT)          60.3   95% bootstrap CI   55.6 to   64.6
AIPW (ATE)         65.7   95% bootstrap CI   62.6 to   69.0
```

## Matching

`match_att` takes the logit of each score (matching on the logit spreads out scores near 0 and 1),
finds the nearest non-member for every member with scikit-learn's `NearestNeighbors`, and averages
the differences. It matches **with replacement**, so a non-member can be the match for several
members, which keeps matches close at the cost of some precision. The **caliper** throws away matches
further apart than 0.05 standard deviations of the logit score; here 99.7% of members find a close
match.

Matching gives $61.2 against a true ATT of $60.3. Matching is intuitive and easy to explain ("each
member is compared with a similar non-member"), but it uses each non-member's outcome once or not
at all, throws away information, and its standard errors are awkward. Gary King's well-known critique
in the resources argues that matching on the propensity score specifically can increase imbalance as
you prune. In practice, many analysts now use weighting or matching directly on covariates instead.

## Inverse probability weighting

IPW gives each customer a weight that undoes the selection. A member with a score of 0.2 was
unlikely to join, so they stand in for five customers like them: weight 1/0.2. A non-member with a
score of 0.8 stands in for 1/(1 - 0.8) = 5 customers. After weighting, both groups look like the full
study population, and the difference in weighted means is the ATE.

Two details in `ipw_ate` matter in practice:

- **Normalised weights.** Dividing each group's weighted sum by the sum of its weights (the Hajek
  estimator) is more stable than dividing by the number of customers, and it is what most libraries do.
- **Clipping** scores to [0.01, 0.99] stops a single score near 0 from producing a weight in the
  thousands. It introduces a little bias in exchange for a lot less variance.

`ipw_att` weights non-members by e/(1 - e) so they look like members, and leaves members alone.

IPW for the ATT is spot on, $60.3 against $60.3, with an interval of 55.6 to 64.6. IPW for the ATE
gives $69.3 against a true $66.1. The interval, 63.6 to 74.2, contains the truth but is wide. That is
the cost of weighting up the few occasional shoppers who joined: the ATE needs them to stand in for
all occasional shoppers, and there are not many of them.

## Doubly robust: AIPW

Augmented IPW starts from an outcome model, then corrects it with a weighted residual:

```text
score_i = m1(x_i) - m0(x_i) + t_i (y_i - m1(x_i)) / e(x_i) - (1 - t_i) (y_i - m0(x_i)) / (1 - e(x_i))
ATE     = mean of score_i
```

`m1` and `m0` are regressions of spend on the covariates fitted separately for members and
non-members. If they are right, the residual terms average to zero and you get regression
adjustment. If they are wrong but the propensity model is right, the residuals are reweighted to
correct the outcome model's bias. You only need one of the two to be right; that is what doubly
robust means.

AIPW gives $65.7 with an interval of 62.6 to 69.0, the narrowest of the three ATE estimates and very
close to the true $66.1. The outcome model does most of the work, and the weighting fixes what it
misses. AIPW is also the building block for modern machine learning methods: double machine learning
and the DR-learner in module 6 are AIPW with flexible models and cross-fitting.

## Bootstrapped intervals

The usual regression standard errors do not account for the fact that the scores were estimated.
The bootstrap handles that by resampling customers with replacement, **refitting the propensity
model**, and recomputing every estimator, 200 times. The 2.5th and 97.5th percentiles of the 200
estimates form a 95% interval. `bootstrap` fits the score once per resample and reuses it for all
three estimators, which keeps the run under a minute on a laptop.

If your machine is slow here, check that numerical libraries are not fighting over threads: setting
the environment variable `OMP_NUM_THREADS=1` before running often makes many small fits much faster.

## Which one to report

| Estimator | Target | Strength | Weakness |
|---|---|---|---|
| Matching | ATT | Easy to explain | Discards data, awkward inference |
| IPW | ATE or ATT | Simple, no outcome model | Extreme weights, wide intervals |
| AIPW | ATE | Doubly robust, efficient | Two models to build |

A good default is AIPW for the ATE and IPW or matching for the ATT, with balance checks reported
alongside. If the estimates disagree a lot, the disagreement is the finding: it usually points to
poor overlap or a misspecified model.

### Key takeaways

- Matching on the logit score with a caliper estimates the ATT: $61.2 against a true $60.3.
- IPW reweights both groups to the target population; it nailed the ATT and was noisy for the ATE.
- AIPW combines both models and is right if either is; it gave $65.7 against a true $66.1.
- Bootstrap the whole procedure, refitting the propensity model each time.
