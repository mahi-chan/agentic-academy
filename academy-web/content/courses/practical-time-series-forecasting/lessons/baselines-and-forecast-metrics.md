---
title: "Baselines and forecast metrics"
type: handsOn
estimatedMinutes: 110
objectives:
  - "Produce mean, naive, seasonal naive, weekday-mean and drift forecasts"
  - "Compute MAE, RMSE, MAPE and MASE and explain when each misleads"
  - "Explain why a single holdout window is weak evidence"
resources:
  - title: "Forecasting: Principles and Practice, chapter 5: The forecaster's toolbox"
    url: "https://otexts.com/fpp3/toolbox.html"
    type: course
    source: "Hyndman and Athanasopoulos"
    note: "Simple methods (5.2) and evaluating point forecast accuracy (5.8), including MASE."
  - title: "Another look at measures of forecast accuracy"
    url: "https://robjhyndman.com/papers/mase.pdf"
    type: paper
    source: "Hyndman and Koehler"
    note: "The paper that introduced MASE and explains the problems with percentage errors."
exercises:
  - title: "Move the holdout window"
    prompt: |
      Re-run the baseline comparison with the 28-day holdout ending on 31 July 2025 instead
      of 30 November 2025. Which baseline wins now? What does this tell you about choosing a
      model from one holdout window?
    hint: "Change the slice that defines y, for example wide['A'][:'2025-07-31']."
    solution: |
      With the holdout in July, the weekday mean wins clearly (MASE about 0.74) and the
      overall mean comes last (about 1.80), because the four-year average is far below
      summer sales. In November the mean happened to sit close to the actual level and
      won. The ranking of baselines changes with the window, so one window cannot
      choose a model. Module 5 fixes this with a rolling-origin backtest over many windows.
quiz:
  - question: "Why is MASE often preferred to MAPE for daily sales?"
    options:
      - "MAPE cannot be computed in Python"
      - "MAPE explodes when actual values are near zero and treats over- and under-forecasts unequally; MASE is scale-free and stable"
      - "MASE is always smaller"
    answer: 1
    explanation: "Dividing by the actual value makes MAPE unstable for small values. MASE divides by the in-sample error of a simple benchmark instead."
  - question: "A model has MASE 0.8 on a holdout. What does that mean?"
    options:
      - "It is 80% accurate"
      - "Its mean absolute error is 80% of the in-sample error of the seasonal naive benchmark"
      - "It beat the baseline on 80% of days"
    answer: 1
    explanation: "Below 1 means it beat the benchmark's typical one-step error on the training data."
videos:
  - youtubeId: "uMeaVdqKn-I"
    title: "Intro To Times Series by Jorn Mossel - PyData NYC"
    channel: "PyData"
---

A forecast is only impressive if it beats something simple. Before any model, you need a
scoreboard: a few baseline methods anyone could compute in a spreadsheet, and metrics
that let you compare them fairly. Many published "AI forecasts" do not beat a seasonal
naive forecast, and you only find that out if you check.

## The baselines

- **Mean:** forecast the average of the whole training history.
- **Naive:** repeat the last observed value.
- **Seasonal naive:** repeat the last full season, here the last seven days.
- **Weekday mean:** for each weekday, average the last eight weeks. It is a seasonal naive
  method with less noise.
- **Drift:** draw a straight line from the first to the last observation and extend it.

Each baseline captures one idea. The mean assumes nothing changes. Naive assumes the
latest value is the best guide. Seasonal naive adds the weekly pattern. Drift adds trend.
If a sophisticated model cannot beat all of them, it is not adding value.

## The metrics

- **MAE** (mean absolute error) is in sales units and easy to explain: "on average we are
  off by 50 units a day".
- **RMSE** (root mean squared error) punishes large misses more, which suits settings
  where a big miss is much worse than several small ones.
- **MAPE** (mean absolute percentage error) is popular with managers but misleading. It
  explodes when actual values are near zero, it is undefined at zero, and it penalises
  over-forecasts more than under-forecasts of the same size.
- **MASE** (mean absolute scaled error) divides the MAE by the average absolute error of
  the seasonal naive method on the training data. It is scale-free, so you can average
  it across shops of different sizes, and its meaning is fixed: below 1 beats the
  benchmark, above 1 does not.

```python title="baselines.py"
import numpy as np
import pandas as pd
from make_sales import make_sales

wide = make_sales().pivot(index="date", columns="shop", values="sales").asfreq("D")
y = wide["A"][:"2025-11-30"]   # December holidays get their own treatment later
h = 28
train, test = y.iloc[:-h], y.iloc[-h:]


def mae(a, f):
    return np.mean(np.abs(a - f))


def rmse(a, f):
    return np.sqrt(np.mean((a - f) ** 2))


def mape(a, f):
    return 100 * np.mean(np.abs((a - f) / a))


def mase(a, f, train, m=7):
    scale = np.mean(np.abs(train.values[m:] - train.values[:-m]))
    return mae(a, f) / scale


forecasts = {
    "mean": np.repeat(train.mean(), h),
    "naive": np.repeat(train.iloc[-1], h),
    "seasonal naive": np.tile(train.iloc[-7:].values, h // 7),
    "weekday mean (8 weeks)": np.tile(train.iloc[-56:].values.reshape(8, 7).mean(axis=0), h // 7),
    "drift": train.iloc[-1] + (train.iloc[-1] - train.iloc[0]) / (len(train) - 1) * np.arange(1, h + 1),
}
rows = []
for name, f in forecasts.items():
    rows.append({"method": name, "MAE": mae(test.values, f), "RMSE": rmse(test.values, f),
                 "MAPE %": mape(test.values, f), "MASE": mase(test.values, f, train)})
print(pd.DataFrame(rows).round(2).to_string(index=False))
```

The script holds out the last 28 days up to 30 November 2025 (December, with its holiday
rush, gets special treatment later). On this window the output is:

| method | MAE | MASE |
|---|---|---|
| mean | 50.4 | 0.91 |
| seasonal naive | 58.3 | 1.05 |
| weekday mean (8 weeks) | 64.9 | 1.17 |
| naive | 68.9 | 1.24 |
| drift | 69.4 | 1.25 |

## A suspicious winner

The overall mean wins. That should make you suspicious, not happy. The mean ignores the
weekly pattern entirely, so how can it beat methods that capture it? The answer is
timing. November is a low month in the yearly cycle, and the last weeks of the training
data (October) were higher. Every method that copies recent weeks overshoots, while the
four-year mean happens to sit close to November's level because growth and the seasonal
dip roughly cancel out.

This is the most important lesson of module 1: **one holdout window is a single,
noisy sample.** The ranking depends on which 28 days you pick. In module 5 you will
re-run this comparison over eight windows; the mean then comes last with an average MASE
of about 1.46, and every serious model beats seasonal naive. Keep this table, but do not
choose a model from it.

## Choosing a metric for the business

Ask what a mistake costs. A bakery throws away unsold bread, so over-forecasting costs
the ingredients; a pharmacy that runs out of insulin fails a patient, so
under-forecasting is far worse. The metric should mirror those costs. Common choices are
MAE for a median forecast, RMSE for a mean forecast, and quantile (pinball) loss when the
decision depends on a high or low percentile, which you will meet in module 5. Report a
scale-free metric like MASE when comparing across series, and a unit-based metric like MAE
when talking to the people who order stock.

### Key takeaways

- Always compute simple baselines first; they set the bar.
- Prefer MASE for comparison and MAE for communication; be wary of MAPE.
- A single holdout window can crown the wrong model, so plan a backtest.
- Pick the metric from the cost of being wrong, not from habit.
