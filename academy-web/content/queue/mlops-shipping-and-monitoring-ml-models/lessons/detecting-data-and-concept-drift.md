---
title: "Detecting data and concept drift"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Measure how far live inputs and scores have moved from training with the population stability index"
  - "Use a statistical test carefully, knowing why tiny p-values are common on large samples"
  - "Turn drift and quality measurements into a small set of alerts that people will act on"
resources:
  - title: "scipy.stats.ks_2samp"
    url: "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html"
    type: documentation
    source: "SciPy"
    note: "The two-sample Kolmogorov-Smirnov test used in the monitoring script."
  - title: "Evidently documentation"
    url: "https://docs.evidentlyai.com"
    type: documentation
    source: "Evidently"
    note: "An open-source library that packages drift tests and monitoring reports, once you know what they compute."
  - title: "Data distribution shifts and monitoring"
    url: "https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html"
    type: article
    source: "Chip Huyen"
    note: "Covariate shift, label shift and concept drift, and what each looks like in monitoring."
quiz:
  - question: "In week 3 the KS test on days_since_last_order gives p = 0.018, but nothing changed in the data. Why?"
    options:
      - "With hundreds of rows, a test flags small random differences; a p-value says a difference exists, not that it matters"
      - "The KS test is broken for integer data"
      - "Week 3 really did drift"
    answer: 0
    explanation: "Check the effect size too. Week 3's PSI was 0.03, far below any threshold, so the difference was tiny even though the test called it significant."
  - question: "From week 5, inputs and scores drift but the model's probabilities still match reality. From week 6 they don't. Which is concept drift?"
    options:
      - "Week 6: the same kind of customer now churns more often, so the relationship changed"
      - "Week 5: the discount share changed"
      - "Neither; both are data drift"
    answer: 0
    explanation: "Week 5 is data drift the model handles: new inputs, same relationship. Week 6 is concept drift: only labels can show it, as the under-prediction alert does."
exercises:
  - title: "Monitor the challenger"
    prompt: |
      After module 6's retraining, export the challenger to models_challenger and point monitor.py at
      it by changing the model path. Does the under-predicting alert go away for weeks 6 to 8? Does
      the input drift alert go away? Explain the difference.
    hint: "Input drift is measured against the training reference, not the model."
    solution: |
      The under-predicting alert goes away for weeks 6 to 8: the challenger predicts about 23 to 24%
      against real rates of 25 to 27%, because it was trained on weeks after the change. It now
      over-predicts week 5 (24.4% against 19.3%), which came before the price rise, and that is
      fine: week 5 is the past, and the model is meant for customers from now on. The input drift alert stays, because it
      compares live inputs with the old training month, which has not changed. After a retrain the
      reference data should move too: compare live traffic with the data the current model was
      trained on, or the alert will fire forever and people will learn to ignore it.
---

## Watching without labels

The last lesson showed that quality numbers arrive late. Drift monitoring watches what you can see at
once: are the inputs and the scores still like the data the model was validated on? If they are not,
the model is working outside the situation it was tested in, and its quality is in doubt even before
any label arrives.

## The population stability index

The population stability index, PSI, is the most common way to measure how far a distribution has
moved. Split the reference data into ten bins by quantile, so each bin holds a tenth of it. Count what
share of the new data falls in each bin. Then add up, over the bins:

(new share minus reference share) times the natural log of (new share divided by reference share)

PSI is 0 when the shares match and grows as they diverge. A widely used rule of thumb: under 0.1 is
stable, 0.1 to 0.2 is worth watching, and over 0.2 calls for action. For categorical features the bins
are simply the categories. Tiny shares are clipped to a small minimum so an empty bin does not divide by
zero.

## The monitoring script

```python title="monitor.py"
"""Weekly monitoring: input drift, score drift, and live quality once labels arrive."""
import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from features import CATEGORICAL, FEATURES, NUMERIC, TARGET
from train import CONFIG

PSI_ALERT = 0.2            # common rule of thumb: <0.1 stable, 0.1-0.2 watch, >0.2 act
AUC_DROP_ALERT = 0.05      # alert if ROC AUC falls this far below validation
CALIBRATION_ALERT = 0.05   # alert if mean predicted risk misses the real churn rate by this much


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Population stability index between a reference sample and a new one."""
    if expected.dtype == object or str(expected.dtype) in ("str", "string", "category"):
        e = expected.value_counts(normalize=True)
        a = actual.value_counts(normalize=True).reindex(e.index, fill_value=0)
    else:
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        e = pd.Series(np.histogram(expected, edges)[0] / len(expected))
        a = pd.Series(np.histogram(actual, edges)[0] / len(actual))
    e, a = e.clip(lower=1e-4), a.clip(lower=1e-4)
    return float(((a - e) * np.log(a / e)).sum())


def main() -> None:
    model = joblib.load("models/model.joblib")
    meta = json.loads(open("models/metadata.json").read())
    ref = pd.read_csv("data/history.csv")
    ref = ref[ref.snapshot == CONFIG["valid_snapshot"]]   # the data we validated on
    ref_scores = pd.Series(model.predict_proba(ref[FEATURES])[:, 1])
    baseline_auc = meta["metrics"]["roc_auc"]

    print(f"validation ROC AUC {baseline_auc}")
    print("week  churn  predicted  roc_auc  score_psi  worst_feature (psi)           ks_p  alerts")
    for week in range(1, 9):
        live = pd.read_csv(f"data/live/week_{week:02d}.csv")
        scores = pd.Series(model.predict_proba(live[FEATURES])[:, 1])
        feature_psi = {c: psi(ref[c], live[c]) for c in NUMERIC + CATEGORICAL}
        worst = max(feature_psi, key=feature_psi.get)
        ks_p = ks_2samp(ref[worst], live[worst]).pvalue if worst in NUMERIC else float("nan")
        # The two quality numbers below need labels, which arrive weeks later.
        auc = roc_auc_score(live[TARGET], scores)
        gap = live[TARGET].mean() - scores.mean()
        alerts = []
        if feature_psi[worst] > PSI_ALERT:
            alerts.append("input drift")
        if psi(ref_scores, scores) > PSI_ALERT:
            alerts.append("score drift")
        if auc < baseline_auc - AUC_DROP_ALERT:
            alerts.append("ranking worse")
        if abs(gap) > CALIBRATION_ALERT:
            alerts.append("under-predicting" if gap > 0 else "over-predicting")
        print(f"{week:>4}  {live[TARGET].mean():5.1%}  {scores.mean():9.1%}  {auc:7.3f}  "
              f"{psi(ref_scores, scores):9.3f}  {worst + f' ({feature_psi[worst]:.2f})':<29} "
              f"{ks_p:.3g}  {', '.join(alerts) or '-'}")


if __name__ == "__main__":
    main()
```

It uses the June validation month as the reference, scores each live week with the champion, and
computes for each week: PSI for every feature, PSI of the score distribution, a KS test on the
feature that moved most, and the two quality numbers from the last lesson, which in a real system
would only be filled in once labels arrive.

```bash title="terminal"
python monitor.py
```

```text title="output"
validation ROC AUC 0.7538
week  churn  predicted  roc_auc  score_psi  worst_feature (psi)           ks_p  alerts
   1  11.3%      11.2%    0.813      0.013  discount_share (0.04)         0.365  -
   2  13.0%      12.1%    0.818      0.030  tenure_months (0.02)          0.889  -
   3  11.5%      11.9%    0.786      0.015  days_since_last_order (0.03)  0.0178  -
   4  11.7%      10.9%    0.772      0.036  days_since_last_order (0.03)  0.0733  -
   5  19.3%      18.0%    0.758      0.314  discount_share (2.15)         2.31e-79  input drift, score drift
   6  27.2%      17.5%    0.778      0.239  discount_share (1.92)         1.06e-59  input drift, score drift, under-predicting
   7  25.2%      17.7%    0.765      0.272  discount_share (2.03)         9.96e-72  input drift, score drift, under-predicting
   8  25.3%      17.4%    0.750      0.290  discount_share (2.17)         3.51e-77  input drift, score drift, under-predicting
```

## Reading the table

**Weeks 1 to 4: quiet.** Every feature's PSI is under 0.05 and the score PSI under 0.04. No alerts.
This is what a healthy model looks like, and it is worth knowing your normal level before you set
thresholds.

**Week 5: data drift.** The discount share's PSI jumps to 2.15, far above 0.2, because a campaign
brought in new customers with much bigger discounts. The scores move too (PSI 0.31). The churn rate
rises to 19.3%, and the model's mean prediction rises with it, to 18.0%. The model is seeing unusual
inputs but handling them: the relationship it learned still holds. Input and score drift alerts fire,
and that is right, because someone should check what changed and whether it is expected.

**Weeks 6 to 8: concept drift.** The inputs look just like week 5. But the churn rate jumps to about
26% while the model still predicts about 17.5%. The under-predicting alert fires. This is the price
change: the same kind of customer now leaves more often. No input test can show this, because the
inputs did not change; only the outcomes can.

**ROC AUC never triggers.** It stays near its validation value throughout. If you monitored only AUC,
this model would look perfectly healthy while its probabilities were ten points too low.

## Statistical tests and large samples

The `ks_p` column holds the p-value of a two-sample Kolmogorov-Smirnov test, which asks whether two
samples could come from the same distribution. In week 5 the p-value is about 1e-79: certainly
different. But look at week 3. Nothing changed in how that week's data was generated, yet the test on
days since last order gives p = 0.018, which many people would call significant.

With hundreds or thousands of rows, statistical tests detect even tiny, harmless differences. A
p-value tells you a difference exists, not that it matters. That is why this script alerts on PSI, a
measure of how big the change is, and shows the test only as extra information. If you do use tests for
alerts, use a much stricter threshold than 0.05 and correct for testing many features every week.

## Alerts people will act on

Good alerts are few, rare and actionable:

- **Input drift:** some feature's PSI is over 0.2. Action: find out what changed upstream. A campaign?
  A broken pipeline sending zeros? A new country?
- **Score drift:** the score distribution's PSI is over 0.2. Action: check the business impact. The
  number of customers flagged as high risk may have changed a lot.
- **Under- or over-predicting:** once labels arrive, the mean prediction misses the real rate by more
  than five points. Action: retrain on recent data.
- **Ranking worse:** ROC AUC falls more than 0.05 below validation. Action: retrain, and look for
  features that stopped carrying signal.

Three habits keep them useful. Alert on a few features that matter most, not on every column. Require a
change to last, for example two weeks in a row, before paging anyone. And after you retrain, update the
reference data, or the old drift will alert forever.

## Tools that do this for you

Libraries such as Evidently compute these statistics, build reports and dashboards, and choose tests by
column type. They are worth using once you understand what they compute, because then you can choose
thresholds and read their reports critically. The fifty lines in `monitor.py` are the core of what such
tools do.

## What you have now

Weekly monitoring that caught the campaign in week 5 from the inputs alone, and the price change in
week 6 from the outcomes. The alerts point to the fix: a model trained on data from after the change.
That is the next module.
