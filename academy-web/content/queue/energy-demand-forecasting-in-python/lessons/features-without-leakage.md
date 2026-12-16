---
title: "Features without leakage"
type: handsOn
estimatedMinutes: 40
objectives:
  - "Turn a daily series into a table of lag, rolling, calendar and weather features"
  - "Apply one rule to every feature: it must be known at the forecast origin for the whole horizon"
  - "Show how a leaky feature inflates a backtest score"
resources:
  - title: "Time-related feature engineering"
    url: "https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html"
    type: documentation
    source: "scikit-learn"
    note: "Calendar features, one-hot and cyclical encodings for a demand problem, with gradient boosting."
  - title: "pandas.DataFrame.groupby"
    url: "https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.groupby.html"
    type: documentation
    source: "pandas"
    note: "Grouping by region keeps every shift and rolling mean inside one region."
quiz:
  - question: "The model forecasts up to 14 days ahead. Why is the shortest demand lag 14 days?"
    options:
      - "For the 14th forecast day, anything more recent than 14 days ago is after the origin and unknown"
      - "Lags shorter than 14 are not correlated with demand"
      - "pandas cannot shift by less than 14"
    answer: 0
    explanation: "One model serves all 14 lead times. A lag of 1 is known for the first forecast day but not for the others, so the only lags that are safe everywhere are 14 days or more."
  - question: "Why is the rolling mean computed on `s.shift(HORIZON)` rather than on `s`?"
    options:
      - "Without the shift, the window would include days after the origin"
      - "Shifting makes it smoother"
      - "To turn it into a percentage"
    answer: 0
    explanation: "A 28-day rolling mean on a test day includes the 27 days before it, most of them in the future at forecast time. Shifting by 14 first makes every value in the window at least 14 days old."
  - question: "temp_c is a feature, and the backtest uses the real temperature on the forecast day. Is that leakage?"
    options:
      - "Yes in a strict sense: in production it would be a weather forecast, so the score is an upper bound"
      - "No, temperature is always known"
      - "No, because temperature is not demand"
    answer: 0
    explanation: "Weather on a future day is not known at the origin. Using it measures what perfect weather forecasts would be worth. Module 5 replaces it with forecast temperatures to get the honest number."
exercises:
  - title: "Watch a leak happen"
    prompt: |
      Add a lag_1 feature, yesterday's demand, to the table and backtest the gradient-boosted model
      from the next lesson with and without it, using no temperature features. How much better does
      the leaky version look, and why is it not real?
    hint: "Use gbm_backtest from gbm.py with the honest feature list, then with lag_1 appended."
    solution: |
      ```python
      from data import load
      from features import FEATURES, make_features
      from gbm import gbm_backtest, summarise

      df = load()
      table = make_features(df)
      table["lag_1"] = table.groupby("region")["demand_mwh"].shift(1)   # yesterday's demand
      honest = [f for f in FEATURES if f not in ("temp_c", "cooling", "heating")]
      summarise("honest features", gbm_backtest(table, honest), df)
      summarise("plus lag_1 (leaks)", gbm_backtest(table, honest + ["lag_1"]), df)
      ```

      ```text title="output"
      honest features                MAE  156.4  MAPE  3.31%  MASE 0.979
      plus lag_1 (leaks)             MAE  127.3  MAPE  2.71%  MASE 0.796
      ```

      With lag_1 the score improves by about 18%: MAPE 2.71% instead of 3.31%. But in the backtest,
      lag_1 for the fifth forecast day is the actual demand on the fourth, a day after the origin.
      The model is reading answers the forecaster would not have. Nothing in the code fails; the only
      symptom is a score that is too good. That is why the rule is written down in features.py and
      checked against every new feature.
---

Statistical models take the series as it is. Machine learning models such as gradient boosting need a table: one row per region and day, with columns that describe that day, and the demand to predict. Building that table is where most of the work in ML forecasting goes, and it is where most of the mistakes are made.

## One rule

Every feature must be known at the forecast origin for every day in the horizon. GridCast forecasts up to 14 days ahead with one model, so for a forecast of day 14, nothing that happened in the 13 days before it can be used. That one rule decides almost everything in features.py.

```python title="features.py"
"""Turn the daily series into a table a machine learning model can learn from, without leaking the future."""
import numpy as np
import pandas as pd

from data import HORIZON

LAGS = [14, 21, 28, 35, 364]   # all at least HORIZON days back, so they are known when we forecast


def make_features(df):
    """One row per region and day. Every demand feature uses only days at least HORIZON days earlier."""
    df = df.sort_values(["region", "date"]).copy()
    g = df.groupby("region")["demand_mwh"]
    for lag in LAGS:
        df[f"lag_{lag}"] = g.shift(lag)
    df["mean_28"] = g.transform(lambda s: s.shift(HORIZON).rolling(28).mean())
    df["mean_7"] = g.transform(lambda s: s.shift(HORIZON).rolling(7).mean())
    # the same weekday, averaged over the four most recent known weeks
    df["same_weekday"] = df[[f"lag_{k}" for k in (14, 21, 28, 35)]].mean(axis=1)
    df["day_of_week"] = df["date"].dt.day_of_week
    df["day_of_year"] = df["date"].dt.day_of_year
    df["month"] = df["date"].dt.month
    df["holiday"] = df["holiday"].astype(int)
    df["cooling"] = np.maximum(df["temp_c"] - 24, 0)
    df["heating"] = np.maximum(14 - df["temp_c"], 0)
    df["region_code"] = df["region"].astype("category").cat.codes
    return df


FEATURES = [f"lag_{k}" for k in LAGS] + ["mean_28", "mean_7", "same_weekday", "day_of_week",
            "day_of_year", "month", "holiday", "temp_c", "cooling", "heating", "region_code"]


def main():
    from data import load
    df = make_features(load())
    row = df[(df.region == "north") & (df.date == pd.Timestamp("2025-01-15"))]
    print(f"{len(df):,} rows, {len(FEATURES)} features; rows with a missing feature: "
          f"{df[FEATURES].isna().any(axis=1).sum():,} (the first year, which lacks lag_364)")
    print("north on 2025-01-15:")
    for col in ["demand_mwh"] + FEATURES:
        v = row[col].iloc[0]
        print(f"  {col:<14} {v:,.1f}" if isinstance(v, float) else f"  {col:<14} {v}")


if __name__ == "__main__":
    main()
```

## The features

- **Lags of 14, 21, 28 and 35 days.** The same weekday two to five weeks earlier. The autocorrelation in module 3 showed these are the most useful past days, and 14 is the most recent that is always known.
- **Lag of 364 days.** The same weekday last year, for the yearly pattern.
- **mean_28 and mean_7.** Rolling means of the 28 and 7 days ending 14 days before the target. They give the recent level. The shift by `HORIZON` comes before the rolling mean, so the window never reaches past the origin.
- **same_weekday.** The average of the four weekday lags. It is what the weekday-mean baseline uses, offered to the model as one strong feature.
- **Calendar.** Day of the week, day of the year, month and the holiday flag. All are known years ahead.
- **Temperature.** temp_c, plus cooling and heating terms with the same thresholds as SARIMAX. In this lesson and the next they hold the real temperature, which makes them an upper bound, as in module 3.
- **region_code.** The region as a number, so one model can learn from all four regions and still treat them differently.

Every demand feature is built inside `groupby("region")`, so a shift never pulls the last day of the east into the first day of the north.

```bash title="terminal"
python features.py
```

```text title="output"
5,844 rows, 16 features; rows with a missing feature: 1,456 (the first year, which lacks lag_364)
north on 2025-01-15:
  demand_mwh     6,054.9
  lag_14         5,177.2
  lag_21         5,274.1
  lag_28         6,237.2
  lag_35         5,894.8
  lag_364        5,713.0
  mean_28        5,670.3
  mean_7         5,659.8
  same_weekday   5,645.8
  day_of_week    2
  day_of_year    15
  month          1
  holiday        0
  temp_c         10.2
  cooling        0.0
  heating        3.8
  region_code    1
```

The first 364 days of each region have no lag_364, and 364 days times four regions is the 1,456 rows with a missing feature. They are dropped for training.

The example row is the north on Wednesday 15 January 2025. Its demand was 6,054.9 MWh. The weekday lags range from 5,177 to 6,237, so the model sees that the same weekday has varied by 1,000 MWh in recent weeks, mostly with the weather. heating is 3.8 because it was 10.2 °C, below the 14 °C threshold.

## How leaks get in

The rule sounds easy, and leaks still happen all the time. Some common ways:

- **A short lag.** lag_1 is a fine feature for a one-day-ahead model. In a 14-day model it is known only for the first day. The exercise adds it and shows the backtest improve by 18% for no real reason.
- **A rolling mean without a shift.** `s.rolling(28).mean()` on a test day includes most of the forecast period.
- **Statistics from all the data.** Scaling by the mean of the whole series, or encoding a category by its average target over all rows, puts information from the test period into the training features.
- **Joined data with a later timestamp.** A weather table that has been revised after the fact, or a sales table updated with returns weeks later, can contain what was not known at the time.
- **Future drivers.** Real temperature on the forecast day. This one is deliberate in the course, and labelled.

The symptom of a leak is never an error message. It is a score that looks better than you expected. When a change improves a forecast more than seems plausible, the first question should be "what does this feature know that it shouldn't?"

## Direct, recursive and per-lead models

GridCast uses one model for every lead time, with features that are safe for the longest lead. This is the simplest choice and the one used in the rest of the course. It has a cost: for day 1 the model ignores yesterday, which is the most informative day.

Two alternatives recover that. A recursive model forecasts one day ahead, feeds the forecast back in as yesterday, and repeats 14 times; errors compound along the way. A direct strategy trains a separate model for each lead, with lags of at least that lead: the day-1 model can use lag_1, the day-7 model lag_7. That is 14 models instead of one, but each uses everything it is allowed to. The videos in the next lesson show lag features in the same style, and the capstone invites you to try the direct strategy.
