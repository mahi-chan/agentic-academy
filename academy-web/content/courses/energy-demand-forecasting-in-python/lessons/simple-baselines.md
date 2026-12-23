---
title: "Simple baselines"
type: handsOn
estimatedMinutes: 35
objectives:
  - "Build naive, seasonal naive, weekday mean and last-year forecasts"
  - "Score them with the shared backtest and set the bar every model must beat"
  - "Tune a baseline honestly on a validation period before the test year"
resources:
  - title: "Forecasting: Principles and Practice, the Pythonic Way, chapter 5"
    url: "https://otexts.com/fpppy/05-toolbox.html"
    type: course
    source: "Hyndman, Athanasopoulos, Garza, Challu, Mergenthaler and Olivares"
    note: "Section 5.2 introduces the mean, naive, seasonal naive and drift methods."
  - title: "pandas.Series.groupby"
    url: "https://pandas.pydata.org/docs/reference/api/pandas.Series.groupby.html"
    type: documentation
    source: "pandas"
    note: "weekday_mean groups the last weeks by day of the week."
quiz:
  - question: "Why does the weekday mean of the last 4 weeks beat copying last week?"
    options:
      - "Averaging four values of each weekday cancels much of the day-to-day noise"
      - "It uses more recent data"
      - "It knows about holidays"
    answer: 0
    explanation: "Copying last week also copies last week's random deviation. An average of four weeks keeps the weekday pattern and shrinks the noise, at the cost of reacting a little more slowly to a change in level."
  - question: "The 'last year x growth' forecast is the worst of the weekday-aware baselines. Why?"
    options:
      - "Last year's weather on the same day has little to do with this year's"
      - "Growth is negative"
      - "It ignores the weekly pattern"
    answer: 0
    explanation: "It keeps the weekday, because 364 is a multiple of 7, and it scales for growth, but it copies last year's temperature effects and noise. A heat wave on that day last year becomes a forecast of one this year."
  - question: "Six weeks won on the 2024 validation origins, but four weeks scored better on 2025. What should you report?"
    options:
      - "The six-week result, because the choice was made before looking at 2025"
      - "The four-week result, because it is better"
      - "Whichever looks better in the final table"
    answer: 0
    explanation: "Choosing the setting by its test score turns the test year into a tuning set and makes the score optimistic. The honest number is the one from the setting you would have picked without seeing 2025."
exercises:
  - title: "Tune the window honestly"
    prompt: |
      Try weekday_mean with 1, 2, 4, 6, 8 and 12 weeks on 12 validation origins in 2024
      (every 28 days from 2 January). Which window wins? Then score the winner and the
      4-week default on the 2025 origins.
    hint: "backtest accepts origins=... and passes it to folds."
    solution: |
      ```python
      import numpy as np
      import pandas as pd
      from baselines import weekday_mean
      from data import TRAIN_END, load, series
      from metrics import backtest, mape

      df = load()
      valid = pd.date_range("2024-01-02", periods=12, freq="28D")   # origins in 2024, all before the test year
      regions = sorted(df.region.unique())

      def run(weeks, origins):
          fn = lambda h, t: weekday_mean(h, t, weeks=weeks)
          return np.mean([mape(*backtest(fn, series(df, r), origins=origins)[["actual", "forecast"]].T.to_numpy())
                          for r in regions])

      for weeks in (1, 2, 4, 6, 8, 12):
          print(f"weeks {weeks:>2}: validation MAPE {run(weeks, valid):.2f}%")

      from data import ORIGINS
      for weeks in (4, 6):
          print(f"weeks {weeks}: test MAPE {run(weeks, ORIGINS):.2f}%")
      ```

      ```text title="output"
      weeks  1: validation MAPE 4.32%
      weeks  2: validation MAPE 3.84%
      weeks  4: validation MAPE 3.60%
      weeks  6: validation MAPE 3.53%
      weeks  8: validation MAPE 3.54%
      weeks 12: validation MAPE 3.76%
      weeks 4: test MAPE 3.82%
      weeks 6: test MAPE 3.96%
      ```

      Six weeks wins on validation by a hair (3.53% against 3.60% for four). On 2025 it scores 3.96%,
      worse than four weeks' 3.82%. Longer windows react more slowly when demand moves with the
      season, and 2025 had a sharp change in the south. The difference on validation was too small to
      trust. The honest result to report is 3.96%, and the lesson is that a baseline is worth only a
      little tuning.
---

A model is only worth building if it beats something simple. Baselines tell you how much of the problem is easy. In GridCast the answer is "most of it": copying last week already gets within about 4%. Every model in the rest of the course will be judged by how far it moves beyond that.

## Four baselines

baselines.py defines four forecasts, each a function with the backtest's signature.

```python title="baselines.py"
"""Simple forecasts every model must beat, scored with the same backtest."""
import numpy as np
import pandas as pd

from data import TRAIN_END, load, series
from metrics import backtest, score, show


def naive(history, test):
    """Tomorrow, and every day after, looks like today."""
    return np.full(len(test), history.iloc[-1])


def seasonal_naive(history, test):
    """Each day looks like the same weekday in the last week of history."""
    last_week = history.iloc[-7:]
    return [last_week[last_week.index.day_of_week == d.day_of_week].iloc[0] for d in test]


def weekday_mean(history, test, weeks=4):
    """Each day is the mean of the same weekday over the last `weeks` weeks."""
    recent = history.iloc[-7 * weeks:]
    means = recent.groupby(recent.index.day_of_week).mean()
    return [means[d.day_of_week] for d in test]


def last_year(history, test):
    """Each day looks like the day 364 days earlier (same weekday), scaled by the year's growth."""
    growth = history.iloc[-28:].mean() / history.iloc[-28 - 364:-364].mean()
    return [history[d - pd.Timedelta(days=364)] * growth for d in test]


def main():
    df = load()
    methods = {"naive": naive, "seasonal naive": seasonal_naive,
               "weekday mean (4 weeks)": weekday_mean, "last year x growth": last_year}
    for name, fn in methods.items():
        results = []
        for region in sorted(df.region.unique()):
            s = series(df, region)
            results.append(score(backtest(fn, s), s[:TRAIN_END]))
        show(name, {k: np.mean([r[k] for r in results]) for k in results[0]})


if __name__ == "__main__":
    main()
```

- **naive** repeats the last known day. It ignores the weekly pattern, so it is a deliberately bad floor.
- **seasonal naive** repeats the same weekday from the last week of history. This is the benchmark inside MASE.
- **weekday mean** averages the same weekday over the last four weeks. It keeps the pattern and averages away some noise.
- **last year x growth** copies the same weekday 364 days earlier and scales it by how much the last 28 days grew compared with the same 28 days a year before. It is how many planners forecast by hand.

Each function only uses `history`, so the backtest's guarantee holds: none of them can see the future.

```bash title="terminal"
python baselines.py
```

```text title="output"
naive                  MAE   369.0  RMSE   512.5  MAPE  8.64%  MASE 2.353
seasonal naive         MAE   188.2  RMSE   282.3  MAPE  4.10%  MASE 1.194
weekday mean (4 weeks) MAE   177.1  RMSE   263.7  MAPE  3.82%  MASE 1.115
last year x growth     MAE   223.7  RMSE   334.6  MAPE  4.79%  MASE 1.403
```

## Reading the table

The naive forecast is more than twice as bad as the others, almost entirely because of weekends: copying a Tuesday onto a Sunday misses by 20%. Respecting the weekday halves the error.

The weekday mean beats seasonal naive on every metric. Averaging four Mondays cancels much of the random part, which is persistent from day to day but not from week to week. Its MASE of 1.115 is above 1 because MASE is measured against a seasonal naive forecast made only one week ahead on the training years, an easier task, while here we forecast up to 14 days ahead in a year with a structural change.

Last year x growth is the weakest of the weekday-aware methods. It looks sensible, and it is what spreadsheets often do, but it copies last year's weather into this year. A cold snap on 15 January 2024 becomes a forecast of a cold snap on 13 January 2025. Unless the driver repeats, copying the past year adds the past year's noise.

So the bar is set: **MAPE 3.82%, MASE 1.115**, from the weekday mean of the last four weeks. A model that cannot beat that is not worth running.

## Tuning a baseline honestly

Four weeks was a guess. You could try other windows, but only on data before the test year. The exercise uses 12 origins in 2024 as a validation period, picks the best window there, and only then looks at 2025. This is the same discipline you would apply to a gradient-boosted model: develop on the past, test once on the future.

The result in the exercise is a useful lesson in itself. The six-week window wins validation by 0.07 percentage points and then loses on the test year. A gap that small is noise, and choosing between near-equal settings by their validation score buys nothing. Report the honest number, keep the simpler setting in mind, and put your effort into ideas that move the error by more than the noise.

## Why baselines stay in the project

Baselines are not only a first step. They stay in the backtest, run every time, for three reasons. They catch broken pipelines: if a new model suddenly scores worse than seasonal naive, something upstream broke. They make results meaningful to people outside the team: "20% better than copying last week" is clearer than "MAPE 3.1%". And they are the fallback in production. If the model service fails on a Monday morning, the weekday mean can still be computed from a spreadsheet, and the company knows exactly how good it is.
