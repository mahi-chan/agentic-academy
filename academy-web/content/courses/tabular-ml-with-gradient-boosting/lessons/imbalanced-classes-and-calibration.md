---
title: "Imbalanced classes and calibration"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Show what class weighting does to ranking and to probabilities, and why it misleads early stopping"
  - "Check calibration with a reliability table and repair it with Platt scaling on held-out data"
  - "Turn a loss given default and a margin into an approve-or-refer threshold"
resources:
  - title: "Probability calibration"
    url: "https://scikit-learn.org/stable/modules/calibration.html"
    type: documentation
    source: "scikit-learn 1.10"
    note: "Reliability curves, sigmoid versus isotonic, and calibrating a fitted model with FrozenEstimator."
videos:
  - youtubeId: "QUXfYgGlwtU"
    title: "Probability Calibration Workshop - Lesson 1"
    channel: "numeristical"
    note: "Reliability diagrams and why a good ranking can still give bad probabilities."
exercises:
  - title: "Isotonic instead of Platt"
    prompt: |
      Calibrate the weighted model with method="isotonic" as well as "sigmoid", fitted on January to
      March 2024 and scored on April to June, and compare the four metrics. Which would you ship,
      and why?
    hint: "Loop over the two methods with CalibratedClassifierCV(FrozenEstimator(weighted), method=...)."
    solution: |
      ```python title="isotonic.py"
      from sklearn.calibration import CalibratedClassifierCV
      from sklearn.frozen import FrozenEstimator

      from calibrate import CAL_END
      from data import load, split_by_time, xy
      from metrics import report
      from tune import train_tuned

      train, valid, _ = split_by_time(load())
      cal, check = valid[valid["application_date"] < CAL_END], valid[valid["application_date"] >= CAL_END]
      plain = train_tuned(train, valid)
      pos_weight = (train["default"] == 0).sum() / (train["default"] == 1).sum()
      weighted = train_tuned(train, n_estimators=plain.best_iteration_, scale_pos_weight=pos_weight)
      for method in ("sigmoid", "isotonic"):
          fixed = CalibratedClassifierCV(FrozenEstimator(weighted), method=method).fit(*xy(cal))
          report(f"weighted + {method}", check["default"], fixed.predict_proba(xy(check)[0])[:, 1])
      ```

      ```text title="output"
      weighted + sigmoid     AUC 0.8354  PR-AUC 0.3951  log loss 0.2041  Brier 0.0560
      weighted + isotonic    AUC 0.8336  PR-AUC 0.3628  log loss 0.2474  Brier 0.0567
      ```

      Isotonic regression is the more flexible method, but with about 3,400 calibration loans and
      roughly 230 defaults it overfits: its step function ties many scores (AUC and PR-AUC drop)
      and sets some steps badly, which log loss punishes hard. Ship Platt scaling here, or better,
      the unweighted model, which needed no repair.
quiz:
  - question: "You set scale_pos_weight to 12.6 so defaults count as much as good loans. What happens?"
    options:
      - "Ranking barely changes, but every predicted probability is pushed far too high"
      - "AUC rises sharply"
      - "Nothing, because LightGBM ignores weights for binary tasks"
    answer: 0
    explanation: "On the April to June window, AUC went from 0.836 to 0.835 while the mean prediction in the safest group rose from 1% to 9% against 0.9% observed. The model answers a different question: risk in a world where half the loans default."
  - question: "Why is a threshold like 0.167 only meaningful if the model is calibrated?"
    options:
      - "It is derived from costs as a real probability of default; an inflated score crosses it for the wrong loans"
      - "Thresholds must always be below 0.5"
      - "Calibration changes which loans are ranked highest"
    answer: 0
    explanation: "Approve when (1 - p) x margin > p x loss, so p must be the true probability. With the weighted scores, the same threshold approved only 28% of applicants."
  - question: "In current scikit-learn, how do you calibrate a model that is already trained?"
    options:
      - "Wrap it in FrozenEstimator and fit CalibratedClassifierCV on data the model was not trained on"
      - "Pass cv='prefit'"
      - "Call model.calibrate()"
    answer: 0
    explanation: "cv='prefit' is gone from current scikit-learn; FrozenEstimator marks the model as fitted so only the calibrator is trained."
---

Seven in a hundred loans default. Many tutorials treat that as a problem to fix with class
weights or resampling before anything else. For a probability model it usually is not a problem
at all, and the fixes can do real damage. This lesson measures what weighting does, how to check
and repair calibration, and how to turn calibrated probabilities into a lending decision.

## Imbalance is not the problem you think

Boosting minimises log loss, and log loss is a proper scoring rule: its best possible prediction for
a loan is the true probability of default, whatever the base rate. With 26,532 training loans and
about 1,950 defaults, the model has plenty of positives to learn from. What imbalance does change is
how you **evaluate**: accuracy is meaningless, and PR-AUC shows how well the rare class is found.

The real trouble starts when imbalance is "fixed":

- **Class weights** (`scale_pos_weight`, `class_weight`) multiply the gradient of every default.
  The model then estimates risk in a world where defaults are as common as repayments.
- **Oversampling and SMOTE** copy or invent defaulters. Same effect on probabilities, plus synthetic
  rows that may not resemble real borrowers. For boosted trees on tens of thousands of rows they
  rarely improve ranking either.
- **Undersampling** throws away good loans and the information in them.

There are legitimate uses for weights: very few positives, a loss you cannot change, or a ranking
task where probabilities do not matter. In credit risk the probabilities matter.

## Write calibrate.py

The script trains the tuned model twice, without and with the balancing weight, repairs the
weighted one with Platt scaling, and compares all three on April to June 2024. The calibrator is
fitted on January to March, so the comparison window is unseen by every step.

```python title="calibrate.py"
"""Class weights, calibration and the approve/decline threshold for the tuned loan model."""
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from data import load, split_by_time, xy
from metrics import report
from tune import train_tuned

LOSS_GIVEN_DEFAULT = 0.60   # share of the loan lost when a borrower defaults
MARGIN_IF_REPAID = 0.12     # share of the loan earned when it is repaid
CAL_END = "2024-04-01"      # calibrate on Jan-Mar 2024, check on Apr-Jun 2024


def decision_threshold(lgd=LOSS_GIVEN_DEFAULT, margin=MARGIN_IF_REPAID):
    """Approve when expected profit is positive: (1 - p) * margin > p * lgd."""
    return margin / (margin + lgd)


def reliability_table(y, p, bins=5):
    """Mean predicted and observed default rate in equal-size groups of predicted risk."""
    groups = pd.qcut(p, bins, labels=False, duplicates="drop")
    t = pd.DataFrame({"group": groups, "predicted": p, "observed": y}).groupby("group")
    return t.agg(loans=("observed", "size"), predicted=("predicted", "mean"), observed=("observed", "mean"))


def decisions(name, y, p, threshold):
    approve = p < threshold
    print(f"  {name:<20} approves {approve.mean():.1%}  default rate among approved {y[approve].mean():.2%}")


def main():
    df = load()
    train, valid, _ = split_by_time(df)
    cal, check = valid[valid["application_date"] < CAL_END], valid[valid["application_date"] >= CAL_END]
    X_cal, y_cal = xy(cal)
    X_check, y_check = xy(check)
    pos_weight = (train["default"] == 0).sum() / (train["default"] == 1).sum()
    print(f"defaults in train: {train['default'].mean():.1%}, so a balancing weight is {pos_weight:.1f}")

    plain = train_tuned(train, valid)
    # Same trees, same count: early stopping on log loss would halt a weighted model almost at once
    weighted = train_tuned(train, n_estimators=plain.best_iteration_, scale_pos_weight=pos_weight)
    # Platt scaling (a logistic fit on the scores) maps them back to probabilities, using Jan-Mar only
    fixed = CalibratedClassifierCV(FrozenEstimator(weighted), method="sigmoid").fit(X_cal, y_cal)

    scores = {"unweighted": plain.predict_proba(X_check)[:, 1],
              "weighted": weighted.predict_proba(X_check)[:, 1],
              "weighted + Platt": fixed.predict_proba(X_check)[:, 1]}
    print("Apr-Jun 2024:")
    for name, p in scores.items():
        report(name, y_check, p)

    for name in ("unweighted", "weighted"):
        print(f"reliability, {name}:")
        print(reliability_table(y_check, scores[name]).round(3).to_string())

    t = decision_threshold()
    print(f"approve when predicted default < {t:.3f}:")
    for name, p in scores.items():
        decisions(name, y_check, p, t)


if __name__ == "__main__":
    main()
```

One detail deserves attention. The weighted model is trained with a **fixed** number of trees,
the unweighted model's 636, not with early stopping. Try `train_tuned(train, valid,
scale_pos_weight=pos_weight)` and print `best_iteration_`: it stops after **one tree**. Early
stopping watches log loss on unweighted validation data, and every tree of a weighted model makes
the probabilities more inflated, so the loss only goes up. If you weight classes, early-stop on AUC
or fix the tree count, or your "weighted" model is barely trained.

## Run it

```bash title="terminal"
python calibrate.py
```

```text title="output"
defaults in train: 7.3%, so a balancing weight is 12.6
Apr-Jun 2024:
unweighted             AUC 0.8362  PR-AUC 0.4053  log loss 0.2028  Brier 0.0555
weighted               AUC 0.8354  PR-AUC 0.3951  log loss 0.4648  Brier 0.1489
weighted + Platt       AUC 0.8354  PR-AUC 0.3951  log loss 0.2041  Brier 0.0560
reliability, unweighted:
       loans  predicted  observed
group                            
0        660      0.010     0.009
1        660      0.019     0.020
2        659      0.033     0.029
3        660      0.060     0.065
4        660      0.231     0.252
reliability, weighted:
       loans  predicted  observed
group                            
0        660      0.087     0.009
1        660      0.177     0.020
2        659      0.282     0.023
3        660      0.436     0.076
4        660      0.725     0.247
approve when predicted default < 0.167:
  unweighted           approves 89.9%  default rate among approved 4.32%
  weighted             approves 27.9%  default rate among approved 0.98%
  weighted + Platt     approves 89.1%  default rate among approved 4.15%
```

## Read the reliability tables

A **reliability table** sorts loans by predicted risk, cuts them into equal groups, and compares the
mean prediction in each group with the observed default rate. For a calibrated model the two
columns match. The unweighted model is close everywhere: 1.0% predicted against 0.9% observed in
the safest fifth, 23.1% against 25.2% in the riskiest. It slightly underestimates the riskiest group,
which is worth watching.

The weighted model ranks almost as well (AUC 0.835 against 0.836) but its probabilities are
fiction: 8.7% predicted where 0.9% default, 72.5% where 24.7% default. Log loss more than doubles
and Brier nearly triples. Plotting the same table as a curve, with
`sklearn.calibration.CalibrationDisplay.from_predictions(y, p, n_bins=10)`, gives the familiar
reliability diagram.

## Repairing calibration

**Platt scaling** fits a logistic regression of the label on the model's score: two parameters, a
slope and an intercept, which is all it takes to undo a constant shift in log-odds like the one
weighting causes. It is strictly increasing, so ranking and AUC are unchanged. **Isotonic
regression** fits any increasing step function: more flexible, but it needs more data and it ties
scores, as the exercise shows.

Two rules for calibration:

- **Fit the calibrator on data the model never saw.** Here that is January to March 2024. In current
  scikit-learn you wrap the trained model in `FrozenEstimator` and fit `CalibratedClassifierCV` on
  the calibration rows; the older `cv="prefit"` option is gone.
- **Check on yet another slice**, here April to June, or the calibrator's own fit flatters it.

After Platt scaling, the weighted model is nearly as good as the unweighted one, but not better.
Weighting followed by calibration is a long way round to where you started.

## From probabilities to decisions

A lender makes money on a repaid loan and loses money on a default. Say a repaid loan earns 12% of
its amount over its life and a default loses 60% of it after recoveries. Approving a loan with
default probability p has an expected profit, as a share of the amount, of
`(1 - p) × 0.12 - p × 0.60`, which is positive when

`p < 0.12 / (0.12 + 0.60) = 0.167`

`decision_threshold` computes exactly this. Loans above it are not declined automatically in
CreditLens; they are **referred** to an underwriter. The decision rule only makes sense if p is a
real probability, and the last block of output shows why. With calibrated scores, the threshold
approves about 90% of applicants with a 4.3% default rate among them. With the weighted scores, the
same threshold approves 28%, turning away most good customers. Nothing about the ranking changed;
only the scale did.

A refinement you can add: use each loan's own amount, rate and term in the expected profit instead
of fixed percentages, and approve when the expected profit in money is positive.

### Key takeaways

- Log loss already handles imbalance; class weights and resampling distort probabilities.
- Weighted models fool early stopping on log loss; fix the tree count or stop on AUC.
- Check calibration with a reliability table on unseen data; repair with Platt scaling or isotonic.
- Calibrate a fitted model with `FrozenEstimator` and `CalibratedClassifierCV` in current scikit-learn.
- A cost-based threshold is a probability, so it needs calibrated scores.
