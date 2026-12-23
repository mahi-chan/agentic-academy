---
title: "Backtesting and forecast metrics"
type: handsOn
estimatedMinutes: 40
objectives:
  - "Compute MAE, RMSE, MAPE and MASE and say what each one rewards"
  - "Write a rolling-origin backtest that any forecasting function can plug into"
  - "Read errors by lead time and explain why they grow"
resources:
  - title: "Forecasting: Principles and Practice, the Pythonic Way, chapter 5"
    url: "https://otexts.com/fpppy/05-toolbox.html"
    type: course
    source: "Hyndman, Athanasopoulos, Garza, Challu, Mergenthaler and Olivares"
    note: "Section 5.8 defines the accuracy measures, including scaled errors, and section 5.10 covers time series cross-validation."
  - title: "Another look at measures of forecast accuracy"
    url: "https://robjhyndman.com/papers/mase.pdf"
    type: paper
    source: "Hyndman and Koehler"
    note: "The paper that proposed MASE and explains the problems with percentage errors."
  - title: "TimeSeriesSplit"
    url: "https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html"
    type: documentation
    source: "scikit-learn"
    note: "scikit-learn's version of a time-ordered split, with a gap option. GridCast writes its own so that origins are dates."
videos:
  - youtubeId: "V2qAHYmDqpY"
    title: "Backtesting : Time Series Talk"
    channel: "ritvikmath"
  - youtubeId: "1rZpbvSI26c"
    title: "Cross-Validation for Time Series Forecasting | Python Tutorial"
    channel: "Egor Howell"
quiz:
  - question: "A model has MASE 0.98. What does that tell you?"
    options:
      - "Its average error is 2% smaller than a same-day-last-week forecast's error on the training years"
      - "It is 98% accurate"
      - "Its error is 0.98 MWh"
    answer: 0
    explanation: "MASE divides the model's MAE by the in-sample MAE of a seasonal naive forecast. Below 1 beats that benchmark; 0.98 beats it only a little."
  - question: "Why does the course report MAPE as well as MAE?"
    options:
      - "The regions differ in size, and MAPE puts their errors on the same scale"
      - "MAPE is always lower"
      - "MAE cannot be averaged across regions"
    answer: 0
    explanation: "An error of 150 MWh is large for the west, which uses about 2,900 MWh a day, and small for the north, which uses about 5,400. Percentages make the regions comparable. MAPE is safe here because demand is never near zero."
  - question: "Why does `backtest` slice history as `s[:origin]` and never pass the whole series to the forecasting function?"
    options:
      - "So the function physically cannot see any day after the origin"
      - "To save memory"
      - "Because statsmodels needs a short series"
    answer: 0
    explanation: "If the function only receives the past, no bug inside it can leak the future. Making leakage impossible is better than trying to avoid it."
exercises:
  - title: "Errors by lead time"
    prompt: |
      Backtest the naive and seasonal naive baselines from the next lesson on all four regions and
      print MAPE for each lead time from 1 to 14 days. Also print which weekday the origins fall on.
      Explain the shape of each row.
    hint: "Group the backtest frame by its lead column and apply mape to each group."
    solution: |
      ```python
      import pandas as pd
      from baselines import naive, seasonal_naive
      from data import load, series
      from metrics import backtest, mape

      df = load()
      for name, fn in [("naive", naive), ("seasonal naive", seasonal_naive)]:
          bt = pd.concat([backtest(fn, series(df, r)) for r in sorted(df.region.unique())])
          by = bt.groupby("lead").apply(lambda g: mape(g.actual, g.forecast), include_groups=False)
          print(f"{name:<15}", " ".join(f"{v:4.1f}" for v in by))
      print("origin weekdays:", sorted({d.day_name() for d in bt.origin}))
      ```

      ```text title="output"
      naive            4.6  3.2  6.8 19.1 22.9  3.6  3.3  3.1  3.7  4.6 16.8 21.3  3.7  4.3
      seasonal naive   4.7  4.1  6.0  3.8  3.7  3.3  3.3  3.9  3.9  4.7  3.6  4.1  3.9  4.3
      origin weekdays: ['Tuesday']
      ```

      The naive forecast copies the origin, a Tuesday, onto every day. It does well on weekdays and
      very badly on leads 4, 5, 11 and 12, which are Saturdays and Sundays. Its overall MAPE hides
      that pattern. The seasonal naive forecast copies the right weekday, so its errors are flat at
      about 4%, with one bump at lead 3: that Friday is 15 August, a holiday, in one fold, and in another it copies the holiday of 21 February onto an ordinary Friday. Neither
      grows much with lead, because neither uses recent information that goes stale. Better models
      will show the usual shape: smallest errors on the first days, then rising.
---

Before building any model you need a fair way to score one. A forecasting score has two parts: a backtest, which decides which forecasts are made and compared with what happened, and metrics, which turn the errors into numbers. Getting either one wrong gives you a confident answer to the wrong question.

## Four metrics

All four compare the actual demand `y` with the forecast `f` over every forecast day.

- **MAE**, mean absolute error, is the average size of the error in MWh. It is easy to explain to the people who use the forecast: "on average we are 160 MWh off".
- **RMSE**, root mean squared error, squares errors before averaging, so large misses count more. If one 600 MWh miss on a heat-wave day hurts more than three 200 MWh misses, RMSE reflects that.
- **MAPE**, mean absolute percentage error, divides each error by the actual value. It puts the four regions on the same scale. It is dangerous when actual values can be near zero, such as sales of a slow product, but electricity demand never is.
- **MASE**, mean absolute scaled error, divides MAE by the in-sample MAE of a seasonal naive forecast, one that copies the same weekday from the previous week. A MASE of 1 means "as good as copying last week"; 0.5 means half the error. It is scale-free like MAPE and always has a clear benchmark built in.

```python title="metrics.py"
"""Forecast error metrics and a rolling-origin backtest."""
import numpy as np
import pandas as pd

from data import folds


def mae(y, f):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(f))))


def rmse(y, f):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(f)) ** 2)))


def mape(y, f):
    y, f = np.asarray(y), np.asarray(f)
    return float(np.mean(np.abs((y - f) / y)) * 100)


def mase(y, f, history, m=7):
    """MAE divided by the in-sample MAE of a seasonal naive forecast (same day last week)."""
    h = np.asarray(history)
    scale = np.mean(np.abs(h[m:] - h[:-m]))
    return mae(y, f) / scale


def backtest(forecast, s, **fold_args):
    """Run `forecast(history, test_dates)` at every origin; return all forecasts in one frame."""
    out = []
    for origin, test in folds(s.index, **fold_args):
        history = s[:origin]
        f = np.asarray(forecast(history, test))
        out.append(pd.DataFrame({"origin": origin, "date": test, "actual": s[test].to_numpy(),
                                 "forecast": f, "lead": np.arange(1, len(test) + 1)}))
    return pd.concat(out, ignore_index=True)


def score(bt, history):
    return {"MAE": mae(bt.actual, bt.forecast), "RMSE": rmse(bt.actual, bt.forecast),
            "MAPE": mape(bt.actual, bt.forecast), "MASE": mase(bt.actual, bt.forecast, history)}


def show(name, scores):
    print(f"{name:<22} MAE {scores['MAE']:7.1f}  RMSE {scores['RMSE']:7.1f}  "
          f"MAPE {scores['MAPE']:5.2f}%  MASE {scores['MASE']:.3f}")
```

`mase` uses `m=7` because the strongest pattern is weekly. It takes the history up to `TRAIN_END`, so the scale is fixed for each region and does not change from one experiment to the next.

## The backtest

`backtest` takes any function with the signature `forecast(history, test_dates)` and runs it at every origin from data.py. It gives the function only `s[:origin]`, the series up to and including the origin. That one slice is the most important safety feature in the course: whatever happens inside the function, it cannot see the future, because it never receives it.

The result is a long frame with one row per forecast day: origin, date, actual, forecast and lead, where lead is how many days ahead the forecast was made. Keeping every row, rather than only the final score, lets you slice errors by region, month, weekday or lead later.

Each origin refits the method on all data up to that date. This is called an expanding window. It is slower than fitting once, but it is what you would do in production, where the model is refreshed as new days arrive, and it means a method is never scored on a period that is more than 14 days beyond its training data.

## Why not a single split?

You could fit once on 2022 to 2024 and forecast all of 2025. That answers a different question: how good is a forecast made 6 or 11 months ahead? Nobody in the company uses that. The rolling origin also gives 13 separate results. If a method wins at 12 of 13 origins you can trust it; if it wins on average because of one lucky fold, the per-origin numbers show it.

The video on backtesting shows the same idea with a growing training window, and the second video builds it with scikit-learn's TimeSeriesSplit. GridCast writes its own small loop because its origins are dates rather than row numbers, and because four regions share the same origins.

## Reading lead times

The exercise prints errors by lead time. Two things about GridCast's backtest show up there. Origins are 28 days apart, so they all fall on the same weekday: Tuesday. The first day of every forecast is a Wednesday, the fourth a Saturday and so on. A method that ignores the weekly pattern shows a sawtooth, very bad on weekends and fine on weekdays. With real daily forecasts you would have origins on every weekday, and the sawtooth would average out into one bad number. Here you can see it.

The other thing is how errors grow with lead. A method that uses recent information, such as the last few days of demand or a temperature forecast, is more accurate one day ahead than 14 days ahead. A method that only copies a weekly pattern is roughly equally good at every lead. Whenever a model's average looks fine, check its error by lead. The planners who book capacity for day 10 need to know how much to trust day 10, not the average of days 1 to 14.

## Comparing across regions

`score` returns one dictionary per region. Every script in the course averages those four dictionaries, so each region counts equally. An alternative would be to pool all rows and compute one MAE, which would weight the north more because its errors are bigger in MWh. Pick one convention and keep it; changing it halfway through a project makes old and new results impossible to compare.
