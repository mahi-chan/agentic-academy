---
title: "Gradient boosting for forecasting"
type: handsOn
estimatedMinutes: 45
objectives:
  - "Train one HistGradientBoostingRegressor for all regions and retrain it at every origin"
  - "Predict demand as a ratio to its recent level so that the model works across regions and years"
  - "Find out which features matter by removing them, and spot when a removal changes the training data"
resources:
  - title: "HistGradientBoostingRegressor"
    url: "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html"
    type: documentation
    source: "scikit-learn"
    note: "The model in gbm.py, including categorical features and sample weights."
  - title: "Kaggle forecasting competitions: An overlooked learning opportunity"
    url: "https://arxiv.org/abs/2009.07701"
    type: paper
    source: "Bojer and Meldgaard, 2020"
    note: "A review of six forecasting competitions, where gradient-boosted trees on lag features often won."
videos:
  - youtubeId: "vV12dGe_Fho"
    title: "Time Series Forecasting with XGBoost - Use python and machine learning to predict energy consumption"
    channel: "Rob Mulla"
  - youtubeId: "z3ZnOW-S550"
    title: "Time Series Forecasting with XGBoost - Advanced Methods"
    channel: "Rob Mulla"
quiz:
  - question: "Why does the model predict demand divided by mean_28 rather than demand itself?"
    options:
      - "Trees cannot extrapolate, and a ratio stays in the same range as regions and years grow"
      - "Ratios train faster"
      - "It removes the weekly pattern"
    answer: 0
    explanation: "A tree's prediction is an average of training targets, so it can never predict more than the largest demand it has seen. A ratio near 1 can be multiplied back by any level, including one higher than in training."
  - question: "Removing lag_364 made the error slightly smaller. What else changed in that run?"
    options:
      - "Rows from 2022, which lack lag_364, were no longer dropped, so the model trained on an extra year"
      - "The model used more trees"
      - "The test days changed"
    answer: 0
    explanation: "gbm_backtest drops rows with any missing feature. Without lag_364, 2022 rows are complete, so training gains a year. A feature removal that changes the training rows is not a clean comparison."
  - question: "Without temperature, the GBM's MAPE is 3.31%, about the same as ETS at 3.44%. What does that suggest?"
    options:
      - "From calendar and past demand alone there is little left to learn; the big gain needs weather"
      - "Gradient boosting is not suitable for time series"
      - "The features are leaking"
    answer: 0
    explanation: "Both models capture the level, the weekly and yearly patterns and holidays. The remaining error is mostly weather, which is why the version with temperature halves it."
exercises:
  - title: "Which features earn their place?"
    prompt: |
      With the honest features (no temperature), backtest the model after removing lag_364; day of
      year and month; all three; the holiday flag; and day of week. Rank the removals by how much they
      hurt. Which result is not a fair comparison, and why?
    hint: "Build each feature list with a list comprehension and call gbm_backtest and summarise."
    solution: |
      ```python
      from data import load
      from features import FEATURES, make_features
      from gbm import gbm_backtest, summarise

      df = load()
      table = make_features(df)
      honest = [f for f in FEATURES if f not in ("temp_c", "cooling", "heating")]
      summarise("all honest features", gbm_backtest(table, honest), df)
      for drop in (["lag_364"], ["day_of_year", "month"], ["lag_364", "day_of_year", "month"], ["holiday"], ["day_of_week"]):
          feats = [f for f in honest if f not in drop]
          summarise("without " + ", ".join(drop), gbm_backtest(table, feats), df)
      ```

      ```text title="output"
      all honest features            MAE  156.4  MAPE  3.31%  MASE 0.979
      without lag_364                MAE  153.2  MAPE  3.24%  MASE 0.961
      without day_of_year, month     MAE  180.2  MAPE  3.86%  MASE 1.129
      without lag_364, day_of_year, month MAE  176.9  MAPE  3.77%  MASE 1.112
      without holiday                MAE  168.8  MAPE  3.61%  MASE 1.056
      without day_of_week            MAE  163.8  MAPE  3.49%  MASE 1.030
      ```

      Day of year and month matter most: without them MAPE rises from 3.31% to 3.86%, because the
      model loses the yearly pattern. The holiday flag is next (3.61%), then day of week (3.49%),
      which hurts less than you might expect because the weekday lags already carry the weekly
      pattern. Removing lag_364 looks like an improvement, but that run also trains on 2022, which
      the others drop for missing lag_364. Compare it with "without lag_364, day_of_year, month"
      instead: once the calendar is gone, lag_364 is worth only a little. Fair ablations hold the
      training rows fixed.
---

Gradient-boosted trees are the workhorse of modern applied forecasting. They take the feature table from the last lesson, learn interactions such as "hot days lift the south more than the north", handle holidays without special code and fit four regions at once. This lesson trains one in a backtest and compares it with everything so far.

## The model

```python title="gbm.py"
"""One gradient-boosted model for all four regions, retrained at every backtest origin."""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from data import ORIGINS, TRAIN_END, load, series
from features import FEATURES, make_features
from metrics import mae, mape, mase

PARAMS = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
              categorical_features=["region_code"], random_state=0)


def gbm_backtest(table, features, target="ratio", params=PARAMS, origins=ORIGINS,
                 adjust_test=None, half_life=None):
    """Train on every row up to the origin, forecast the next 14 days for every region."""
    table = table.dropna(subset=features)
    cats = [c for c in params.get("categorical_features", []) if c in features]
    params = {**params, "categorical_features": cats or "from_dtype"}
    out = []
    for origin in origins:
        train = table[table.date <= origin]
        test = table[(table.date > origin) & (table.date <= origin + pd.Timedelta(days=14))]
        if test.empty:
            continue
        if adjust_test is not None:        # e.g. swap real temperatures for forecasts
            test = adjust_test(test.copy(), origin)
        y = train.demand_mwh / train.mean_28 if target == "ratio" else train.demand_mwh
        # optional recency weights: a row half_life days old counts half as much as today's
        w = None if half_life is None else 0.5 ** ((origin - train.date).dt.days / half_life).to_numpy()
        model = HistGradientBoostingRegressor(**params).fit(train[features], y, sample_weight=w)
        pred = model.predict(test[features])
        f = pred * test.mean_28 if target == "ratio" else pred
        out.append(test[["region", "date", "demand_mwh"]].assign(forecast=np.asarray(f),
                                                                  origin=origin))
    return pd.concat(out, ignore_index=True)


def summarise(name, bt, df):
    rows = []
    for region, g in bt.groupby("region"):
        hist = series(df, region)[:TRAIN_END]
        rows.append((mae(g.demand_mwh, g.forecast), mape(g.demand_mwh, g.forecast),
                     mase(g.demand_mwh, g.forecast, hist)))
    m = np.mean(rows, axis=0)
    print(f"{name:<30} MAE {m[0]:6.1f}  MAPE {m[1]:5.2f}%  MASE {m[2]:.3f}")


def main():
    df = load()
    table = make_features(df)
    no_temp = [f for f in FEATURES if f not in ("temp_c", "cooling", "heating")]
    for name, feats, target in [("raw target, no temperature", no_temp, "raw"),
                                ("ratio target, no temperature", no_temp, "ratio"),
                                ("ratio target, with temperature", FEATURES, "ratio")]:
        start = time.time()
        bt = gbm_backtest(table, feats, target)
        summarise(name, bt, df)
        print(f"{'':<30} {time.time() - start:.0f}s, 13 models")
    bt.to_csv("data/gbm_backtest.csv", index=False)


if __name__ == "__main__":
    main()
```

`gbm_backtest` follows the same pattern as the statistical backtest. At each origin it trains on every row up to and including the origin, for all regions together, and predicts the next 14 days. It refits 13 times, which takes about 10 seconds in total.

A few choices deserve explanation.

- **HistGradientBoostingRegressor** bins each feature into at most 255 values, which makes training fast and handles missing values natively. 400 trees with a learning rate of 0.05 and up to 31 leaves are reasonable defaults for a few thousand rows.
- **region_code is categorical.** The model can split on "south" against "not south" directly instead of treating the codes as ordered numbers.
- **The target is a ratio.** The model predicts demand divided by mean_28, the recent level, and the forecast multiplies it back. This matters because trees cannot extrapolate. A tree's prediction is an average of training targets, so a model trained on raw demand can never predict more than the highest demand in its training data. Demand grows every year, so the highest values are always in the future. A ratio is around 1 in every region and every year, and multiplying it by the latest level carries growth into the forecast.
- **Optional extras.** `adjust_test` lets module 5 swap in forecast temperatures, and `half_life` adds recency weights, which you can explore in the capstone.

```bash title="terminal"
python gbm.py
```

```text title="output"
raw target, no temperature     MAE  158.2  MAPE  3.35%  MASE 0.989
                               10s, 13 models
ratio target, no temperature   MAE  156.4  MAPE  3.31%  MASE 0.979
                               10s, 13 models
ratio target, with temperature MAE   86.1  MAPE  1.90%  MASE 0.546
                               11s, 13 models
```

## Reading the results

Without temperature, the ratio target beats the raw target a little (3.31% against 3.35%). The gain is small because 2025 is only one year beyond the training data, so the raw model rarely needs to go above the values it has seen. Over a longer horizon of years, the ratio would matter more.

The no-temperature model scores MAPE 3.31%, MASE 0.979. That is the best honest model so far, a little better than ETS at 3.44%, and 13% better than the weekday-mean bar of 3.82%.

With real temperatures, MAPE drops to 1.90%, slightly better than SARIMAX's 1.97% with the same advantage. The gradient-boosted model learns the bend in the cooling curve and the region differences itself, where SARIMAX was handed the exact shape of the cooling term.

Two lessons come out of this table. First, from past demand and the calendar alone there is not much left to learn: ETS, which knows nothing about holidays or regions, is within 0.13 points of the GBM. Second, the large remaining gain is in weather, and how much of it you keep depends on the quality of your weather forecasts. Module 5 measures that.

## What the model learned

The exercise removes features and measures what happens, which is the most direct way to see what a model depends on. Calendar features carry the yearly pattern and matter most. Holidays matter next; without the flag, a public holiday on a Thursday looks like a normal Thursday and misses by 10% or more. The day of the week matters less than you might expect because the weekday lags already encode it.

The exercise also shows a trap. Removing lag_364 appears to help, but only because `dropna` then keeps 2022 and the model gets an extra year of training data. When a feature has missing values, removing it changes the training rows, and the comparison is no longer like for like. Feature importance tools have the same problem in subtler forms, which is why removing a feature and rerunning the backtest is the check to trust.

## The videos

The first video builds the same kind of model with XGBoost on real hourly energy data: calendar features, a time-based split and feature importance. The second adds lag features, time series cross-validation and retraining on all data before forecasting the future. The ideas carry over directly; XGBoost and scikit-learn's HistGradientBoostingRegressor are close relatives.
