---
title: "Cross-validation without leaks"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Build expanding-window time folds for loan data and compare them with shuffled folds"
  - "Keep early stopping away from the scored fold with an inner stopping set"
  - "List the leaks that commonly enter cross-validation and how to block each one"
resources:
  - title: "Cross-validation: evaluating estimator performance"
    url: "https://scikit-learn.org/stable/modules/cross_validation.html"
    type: documentation
    source: "scikit-learn"
    note: "TimeSeriesSplit, group-aware splitters and why shuffling time-ordered data inflates scores."
exercises:
  - title: "Look inside the folds"
    prompt: |
      Print, for each of the four time folds, how many loans it fits on and up to which date, and
      the date range, size and default rate of the window it scores. Check that no fold scores a
      loan made before the last loan it was fitted on.
    hint: "time_folds yields positional indices; use train.iloc[...]."
    solution: |
      ```python title="show_folds.py"
      from cv import time_folds
      from data import load, split_by_time

      train, _, _ = split_by_time(load())
      for k, (fit_idx, score_idx) in enumerate(time_folds(train)):
          fit, score = train.iloc[fit_idx], train.iloc[score_idx]
          print(f"fold {k}: fit {len(fit):>6,} loans to {fit.application_date.max():%Y-%m-%d}  "
                f"score {len(score):>5,} loans {score.application_date.min():%Y-%m-%d} to "
                f"{score.application_date.max():%Y-%m-%d}  default rate {score['default'].mean():.1%}")
      ```

      ```text title="output"
      fold 0: fit 13,318 loans to 2022-12-31  score 3,404 loans 2023-01-01 to 2023-03-31  default rate 7.5%
      fold 1: fit 16,722 loans to 2023-03-31  score 3,164 loans 2023-04-01 to 2023-06-30  default rate 6.8%
      fold 2: fit 19,886 loans to 2023-06-30  score 3,288 loans 2023-07-01 to 2023-09-30  default rate 7.2%
      fold 3: fit 23,174 loans to 2023-09-30  score 3,358 loans 2023-10-01 to 2023-12-31  default rate 7.6%
      ```

      Each fold fits on everything before a cut-off and scores the next quarter. The training set
      grows from 13,318 to 23,174 loans, so the early folds are a little harder. Default rates vary
      from 6.8% to 7.6% between quarters, which is why one quarter alone is a noisy judge.
quiz:
  - question: "What is wrong with early stopping on the same fold you then score?"
    options:
      - "The number of trees was chosen to minimise that fold's loss, so its score is optimistic"
      - "Nothing; it is the standard method"
      - "It uses the test window"
    answer: 0
    explanation: "Here it made cross-validated log loss look about 0.002 better than it is. During tuning, hundreds of such choices add up."
  - question: "A target encoder is fitted on the whole training window before cross-validation starts. What is the problem?"
    options:
      - "Each scored fold's labels are inside the encoding the model was fitted with, so the fold is not truly unseen"
      - "The encoder becomes too slow"
      - "There is no problem as long as the encoder cross-fits"
    answer: 0
    explanation: "Any step that learns from labels must be refitted inside each fold on the fold's training rows only. A scikit-learn Pipeline passed to cross-validation does this for you."
  - question: "The same customer can have several loans. Which splitter keeps all of a customer's loans on one side?"
    options:
      - "GroupKFold with the customer id as groups"
      - "StratifiedKFold"
      - "ShuffleSplit"
    answer: 0
    explanation: "Otherwise the model learns that customer's behaviour from one loan and is scored on another, which inflates the score."
---

So far every decision used one validation window, January to June 2024. One window of 6,721 loans
and about 480 defaults is a noisy judge: a change of 0.002 in log loss can be luck. Before tuning
dozens of parameters, you need an estimate that averages over several windows and cannot be fooled
by the tuning itself. This lesson builds it, and the next one hands it to Optuna.

## Folds that respect time

Shuffled k-fold puts loans from every month in every fold. For time-ordered data that is too kind:
the model is scored on loans made at the same time as the loans it learned from, and any drift
within the period disappears. The alternative is an **expanding window**: fit on everything before
a cut-off, score the next block, move the cut-off forward and repeat. scikit-learn's
`TimeSeriesSplit` does this by row position; here we cut by calendar quarter, which keeps every
scored window the same length.

All folds live inside the training window, 2022 to 2023. The validation window stays untouched for
the final check of the tuned model, and the test window stays sealed until module 6.

## Early stopping inside the fold

Each fold must also choose its own number of trees. If it stops on the fold it is about to score,
that score is optimistic, as the previous module warned. The clean way is an **inner stopping
set**: hold back the latest 15% of the fold's training rows, stop on those, and score the fold
only once.

## Write cv.py

```python title="cv.py"
"""Cross-validation for the loan model: time-ordered folds, and early stopping that never sees the scored fold."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from data import load, split_by_time, xy
from metrics import evaluate
from models import train_lightgbm

BASE_PARAMS = dict(cat_smooth=50, min_data_per_group=200, cat_l2=10, max_cat_threshold=16)


def time_folds(df, first="2023-01-01", months=3, n_folds=4):
    """Expanding window: train on every loan before a cut-off, score the next `months` months."""
    date = df["application_date"]
    for k in range(n_folds):
        start = pd.Timestamp(first) + pd.DateOffset(months=k * months)
        end = start + pd.DateOffset(months=months)
        yield np.flatnonzero(date < start), np.flatnonzero((date >= start) & (date < end))


def random_folds(df, n_folds=4):
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=0)
    yield from folds.split(df, df["default"])


def cv_lightgbm(df, folds, params=None, stop_on="inner", report=None):
    """Mean valid log loss and AUC over the folds, and the number of trees each fold chose.

    stop_on="inner": early stopping uses the latest 15% of the fold's training rows.
    stop_on="scored": early stopping uses the scored fold itself (optimistic, for comparison).
    report: optional callback(fold_index, mean_log_loss_so_far) used by Optuna pruning.
    """
    params = BASE_PARAMS | (params or {})
    losses, aucs, rounds = [], [], []
    for k, (fit_idx, score_idx) in enumerate(folds):
        fit_part, score_part = df.iloc[fit_idx], df.iloc[score_idx]
        if stop_on == "inner":
            cut = fit_part["application_date"].quantile(0.85)
            stop_part, fit_part = fit_part[fit_part["application_date"] >= cut], fit_part[fit_part["application_date"] < cut]
        else:
            stop_part = score_part
        model = train_lightgbm(*xy(fit_part), *xy(stop_part), **params)
        X_score, y_score = xy(score_part)
        m = evaluate(y_score, model.predict_proba(X_score)[:, 1])
        losses.append(m["log_loss"]); aucs.append(m["auc"]); rounds.append(model.best_iteration_)
        if report:
            report(k, float(np.mean(losses)))
    return float(np.mean(losses)), float(np.mean(aucs)), rounds


def main():
    df = load()
    train, valid, _ = split_by_time(df)
    for name, folds, stop_on in [("random folds, stop on scored fold", random_folds(train), "scored"),
                                 ("random folds, inner stop", random_folds(train), "inner"),
                                 ("time folds, stop on scored fold", time_folds(train), "scored"),
                                 ("time folds, inner stop", time_folds(train), "inner")]:
        loss, auc, rounds = cv_lightgbm(train, folds, stop_on=stop_on)
        print(f"{name:<34} log loss {loss:.4f}  AUC {auc:.4f}  trees per fold {rounds}")

    model = train_lightgbm(*xy(train), *xy(valid), **BASE_PARAMS)
    m = evaluate(valid["default"], model.predict_proba(xy(valid)[0])[:, 1])
    print(f"{'hold-out: Jan-Jun 2024':<34} log loss {m['log_loss']:.4f}  AUC {m['auc']:.4f}")


if __name__ == "__main__":
    main()
```

`cv_lightgbm` takes any iterable of index pairs, so the same function serves shuffled folds, time
folds, or anything else. It returns the mean log loss and AUC and the number of trees each fold
chose, and it can call a `report` function after every fold. Optuna will use that to stop bad
trials early. `BASE_PARAMS` holds the regularised categorical settings chosen in module 3.

```bash title="terminal"
python cv.py
```

```text title="output"
random folds, stop on scored fold  log loss 0.2043  AUC 0.8210  trees per fold [121, 134, 162, 140]
random folds, inner stop           log loss 0.2060  AUC 0.8176  trees per fold [201, 119, 98, 101]
time folds, stop on scored fold    log loss 0.2026  AUC 0.8223  trees per fold [119, 128, 224, 138]
time folds, inner stop             log loss 0.2049  AUC 0.8179  trees per fold [96, 118, 128, 167]
hold-out: Jan-Jun 2024             log loss 0.1998  AUC 0.8211
```

## Read the results

**Stopping on the scored fold is optimistic**, by about 0.002 in log loss and 0.004 in AUC for both
fold types. That looks small, but it is as large as most of the gains tuning will find. A tuner
that sees optimistic scores rewards settings that happen to suit the scored folds.

**Shuffled and time folds agree here.** That is an honest result, not a failure of the method: the
generator kept credit conditions stable during 2022 and 2023, so there was no drift for the time
folds to reveal. On real data with seasonality, policy changes or a shifting customer mix, shuffled
folds would look better than time folds, and only the time folds would be telling the truth. The
time folds cost nothing extra, so use them whenever rows have a date.

**Neither can see what is coming.** No cross-validation inside 2022 to 2023 can predict that defaults
rise in late 2024. Cross-validation estimates how well the model generalises under the conditions
it has seen; monitoring after launch is what catches new conditions. The final module will show
the gap.

**The number of trees varies by fold**, from 96 to 167 with inner stopping. When you refit on all the
training data, you can either early-stop on the validation window, as this course does, or use
about the mean of the folds' choices scaled up a little for the larger training set.

## Leaks that enter through cross-validation

Cross-validation only protects you if every step that learns from data is repeated inside each
fold. These are the usual offenders.

- **Target-derived features fitted outside the folds.** A target encoder, a default rate per
  branch, or a "risk score" built from the labels must be fitted on the fold's training rows only.
  Fitting it once on the whole training window puts every scored fold's labels into its own
  features. Wrapping the encoder and the model in a scikit-learn `Pipeline` and passing the pipeline
  to `cross_validate` refits everything per fold automatically.
- **Feature selection on all rows.** Choosing the 20 best features using all the labels, then
  cross-validating, selects features that happen to fit the scored folds.
- **Repeated entities.** If one customer has several loans, or one shop several months, a shuffled
  split puts some in training and some in scoring, and the model recognises the customer. Use
  `GroupKFold` or `StratifiedGroupKFold` with the entity id.
- **Duplicated rows**, such as the same application submitted twice, leak in the same way. Remove
  duplicates before splitting.
- **Tuning and scoring on the same folds.** After a search over hundreds of settings, the best
  cross-validation score is itself optimistic. That is why the tuned model is checked once more on
  the untouched validation window, and the final model once on the test window. Nested
  cross-validation is the fully rigorous alternative when data is too scarce for a hold-out.

## Why not use the hold-out for everything?

You could tune on the January to June 2024 window alone. With four folds instead of one, every
setting is judged on about 13,200 scored loans instead of 6,700, across four different quarters,
so a setting has to work in all of them. That is the protection against tuning to one window's
noise.

### Key takeaways

- Use expanding-window folds for dated rows: fit on the past, score the next block.
- Early-stop on an inner slice of each fold's training data, never on the scored fold.
- Refit every label-dependent step inside each fold; group repeated entities.
- Cross-validation cannot foresee future drift; keep a hold-out and plan monitoring.
