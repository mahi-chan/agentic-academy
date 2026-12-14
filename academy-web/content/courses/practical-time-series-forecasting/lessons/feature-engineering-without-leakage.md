---
title: "Feature engineering without leakage"
type: handsOn
estimatedMinutes: 110
objectives:
  - "Turn a forecasting problem into a supervised learning table"
  - "Build lag, rolling and calendar features that respect a 28-day horizon"
  - "Test a feature pipeline for leakage by tampering with future data"
resources:
  - title: "Time-related feature engineering"
    url: "https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html"
    type: documentation
    source: "scikit-learn"
    note: "Calendar features, periodic splines and a time-aware cross-validation split."
  - title: "pandas time series user guide"
    url: "https://pandas.pydata.org/docs/user_guide/timeseries.html"
    type: documentation
    source: "pandas"
    note: "shift, rolling and the dt accessor used to build the features."
exercises:
  - title: "Prove the features do not leak"
    prompt: |
      Write a test that multiplies every sales value after a forecast origin by 10, rebuilds
      the features and checks that the features of the 28 days after the origin are
      unchanged. Then add a feature `roll7_lag1` (a 7-day mean of yesterday's sales) and
      show that your test catches it.
    hint: "Compare the FEATURES columns for dates in (origin, origin + 28 days] between the original and tampered tables with np.allclose, filling NaN first."
    solution: |
      ```python
      raw = make_sales()
      origin = pd.Timestamp("2025-11-02")
      tampered = raw.copy()
      tampered.loc[tampered.date > origin, "sales"] *= 10
      a, b = make_features(raw), make_features(tampered)
      window = (a.date > origin) & (a.date <= origin + pd.Timedelta(days=H))
      assert np.allclose(a.loc[window, FEATURES].fillna(-1), b.loc[window, FEATURES].fillna(-1))
      ```
      With the course's features the assertion passes. Days more than 28 days after the
      origin do change, which is correct: by then lag 28 points after the origin. Adding a
      feature built from yesterday's sales breaks the assertion immediately, because for
      the second forecast day "yesterday" is already in the future.
quiz:
  - question: "You forecast 28 days ahead in one go. Which lag feature is leak-free for every day of the horizon?"
    options:
      - "lag_1"
      - "lag_7"
      - "lag_28"
    answer: 2
    explanation: "For the last forecast day, only values at least 28 days earlier are known at the origin. Shorter lags need a recursive strategy, where predictions are fed back as inputs."
  - question: "Why include promo and holiday as features but not tomorrow's actual weather?"
    options:
      - "Weather never affects sales"
      - "Promotions and holidays are planned and known in advance; observed weather is not known at forecast time"
      - "Trees cannot use numeric features"
    answer: 1
    explanation: "Only use inputs that will be available when the forecast is made. A weather forecast could be used, but not the weather that actually happened."
---

Machine learning models do not know about time. They see a table of rows and columns and
learn to map features to a target. To use them for forecasting you must build that table
yourself, and the most common mistake is a feature that quietly contains information from
the future. A leaking model looks brilliant in testing and fails in production.

## Forecasting as supervised learning

Each row is one shop on one day. The target is that day's sales (log-transformed with
`log1p` so that errors are relative). The features describe what was known when the
forecast was made: recent sales, the day of the week, the time of year, and planned
events such as promotions and holidays.

The **forecast horizon** decides what "recent" can mean. Our shops order stock every four
weeks, so the forecast is made once and covers the next 28 days. For the 28th day, the
most recent sales you can know are 28 days old. This is called the **direct** strategy:
every feature uses lags of at least the horizon, and one model predicts the whole window.
The alternative, the **recursive** strategy, predicts one day ahead and feeds each
prediction back in as a lag for the next day. It can use shorter lags but compounds its
own errors.

```python title="features.py"
"""Leak-free features for a 28-day-ahead global forecasting model."""
import numpy as np
import pandas as pd


def fourier(index, period=365.25, k=3):
    """Sine and cosine terms for a long seasonal cycle (yearly by default)."""
    t = (index - pd.Timestamp("2022-01-01")).days.to_numpy()
    cols = {}
    for i in range(1, k + 1):
        cols[f"sin{i}"] = np.sin(2 * np.pi * i * t / period)
        cols[f"cos{i}"] = np.cos(2 * np.pi * i * t / period)
    return pd.DataFrame(cols, index=index)


H = 28   # every lag is at least the horizon, so no feature needs a future value


def make_features(df):
    df = df.sort_values(["shop", "date"]).copy()
    full = []
    for shop, g in df.groupby("shop"):
        g = g.set_index("date").asfreq("D")
        g["shop"] = shop
        g[["promo", "holiday"]] = g[["promo", "holiday"]].fillna(0)
        full.append(g)
    df = pd.concat(full).reset_index()
    df["y"] = np.log1p(df["sales"])
    by = df.groupby("shop")["y"]
    for lag in [H, H + 7, 364]:
        df[f"lag_{lag}"] = by.shift(lag)
    past = df.groupby("shop")["y"].shift(H)
    df["roll7_lag28"] = past.groupby(df["shop"]).transform(lambda s: s.rolling(7, min_periods=5).mean())
    df["roll28_lag28"] = past.groupby(df["shop"]).transform(lambda s: s.rolling(28, min_periods=20).mean())
    df["dow"] = df["date"].dt.day_of_week
    df["doy"] = df["date"].dt.day_of_year
    df["month"] = df["date"].dt.month
    df["shop_code"] = df["shop"].map({"A": 0, "B": 1, "C": 2})
    return df


FEATURES = ["shop_code", "dow", "doy", "month", "promo", "holiday",
            "lag_28", "lag_35", "lag_364", "roll7_lag28", "roll28_lag28"]

if __name__ == "__main__":
    from make_sales import make_sales
    f = make_features(make_sales())
    print(f.loc[f.shop == "A", ["date", "sales"] + FEATURES[1:]].dropna().head(3).T)
    print("rows:", len(f), "rows with every feature:", len(f.dropna(subset=FEATURES)))
```

## The features

- **lag_28, lag_35:** log sales 28 and 35 days earlier, the same weekday four and five
  weeks ago.
- **lag_364:** the same weekday 52 weeks earlier, which carries last year's seasonal
  level.
- **roll7_lag28, roll28_lag28:** 7- and 28-day means of log sales ending 28 days ago, a
  less noisy view of the recent level. They are computed by shifting first and rolling
  second, the habit from module 1.
- **dow, doy, month:** calendar features. Trees split on them directly, so cyclical
  encodings (sine and cosine) are optional here; they matter more for linear models.
- **promo, holiday:** planned events, known for every forecast day.
- **shop_code:** which shop the row belongs to, so one model can serve all shops.

The function also enforces a complete daily calendar per shop with `asfreq("D")`, because
a missing day would shift every lag by one. After dropping rows without a full year of
history, 3,270 of 4,383 rows have every feature.

The file also holds the `fourier` helper used by SARIMAX in module 3, so both model
families share the same definition of the yearly cycle.

## Testing for leakage

Code review alone does not catch leaks reliably. A mechanical test does: take an origin
date, change every sales value after it (multiply by 10), rebuild the features and check
that nothing in the 28-day forecast window changed. The exercise asks you to write it.
With these features the test passes for the 28 days after the origin and fails for the
days after that, exactly as it should.

Other leaks to watch for:

- **Target encoding** or scaling fitted on the whole dataset, including the test period.
- **Rolling statistics without a shift.**
- **Features joined from tables that are updated after the fact**, such as a returns
  table that only becomes complete weeks later.
- **Inputs you will not have in time**, like observed weather or a competitor's price
  published later.

## Feature design is domain knowledge

The best features often come from talking to the people who run the business: pay days,
school holidays, local events, store refits, price changes. Each one is a column you can
add as long as you will know it in advance. Keep a list of candidate features with their
source and the time they become available, and the leakage test will keep you honest.

### Key takeaways

- Build one row per series per day, with features known at the forecast origin.
- With the direct strategy, every lag must be at least the horizon.
- Shift before rolling, and enforce a complete calendar before computing lags.
- Test for leakage by changing future data and checking that features stay the same.
