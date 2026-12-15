---
title: "Forecasting in production"
type: handsOn
estimatedMinutes: 100
objectives:
  - "Design a forecasting pipeline with data checks, retraining and versioned outputs"
  - "Monitor live accuracy and bias and set alert rules"
  - "Write a handover that lets others run, trust and question the forecast"
resources:
  - title: "Forecasting: Principles and Practice, chapter 13: Some practical forecasting issues"
    url: "https://otexts.com/fpp3/practical.html"
    type: course
    source: "Hyndman and Athanasopoulos"
    note: "Missing values, outliers, very long and very short series, and forecasting combinations."
  - title: "The M5 accuracy competition: Results, findings, and conclusions"
    url: "https://doi.org/10.1016/j.ijforecast.2021.11.013"
    type: paper
    source: "Makridakis, Spiliotis and Assimakopoulos"
    note: "What worked on 42,840 Walmart series: global boosted models, ensembles and good features."
exercises:
  - title: "Write the handover"
    prompt: |
      Write a one-page handover for the shop forecast you built in this course. Include:
      what it forecasts and for whom; the model and its backtest results; the data it
      needs and the checks run before each forecast; the retraining schedule; the
      monitoring rule from monitor.py with its thresholds; and who acts on an alert.
    hint: "Write for two readers: an operations lead who wants to know how much to trust the numbers, and an engineer who has to run it next month."
    solution: |
      A strong handover opens with one sentence: "Every four weeks on Sunday night, the
      pipeline forecasts daily sales for each shop and the chain for the next 28 days,
      with 80% ranges." It then gives the backtest summary (for example SARIMAX with
      Fourier terms, MASE about 0.76 on shop A over eight folds, intervals covering about
      78%), the input checks (complete calendar, no negative sales, promotions planned
      for the next 28 days loaded), the retraining rule (refit every run on all data to
      date), the alert rule (28-day MASE above 1.25 times the backtest level or bias
      beyond 10%) and the owner of each step.
quiz:
  - question: "Live MASE is normal but the forecast has been 21% above actual sales for four weeks. What should the monitor do?"
    options:
      - "Nothing, MASE is fine"
      - "Raise an alert: a large consistent bias can hide inside an average error measure and leads to overstock"
      - "Retrain only if MASE also rises"
    answer: 1
    explanation: "Bias and accuracy are different. Monitor both, because a forecast that is consistently high costs money even when its error looks average."
  - question: "Which is the best practice for storing production forecasts?"
    options:
      - "Overwrite last month's forecast with the new one"
      - "Keep every forecast with its origin date, model version and inputs so you can measure accuracy and reproduce it later"
      - "Store only the total"
    answer: 1
    explanation: "Without the forecasts as they were made, you cannot measure real accuracy, explain past decisions or roll back a bad model."
videos:
  - youtubeId: "ukWc6mv8ojw"
    title: "Is My Data Drifting? Early Monitoring for Machine Learning Models in Production | PyData Global 2021"
    channel: "PyData"
---

A forecast that lives in a notebook helps nobody. In production, a forecast runs on a
schedule, reads fresh data, writes numbers that people use, and keeps working when the
data changes. This lesson covers the pieces that keep a forecast trustworthy after
launch, and ends with the handover that completes the capstone.

## The pipeline

A forecasting run has five steps:

1. **Load and check data.** Confirm the calendar is complete, values are in a sensible
   range, the latest day has arrived, and future inputs (promotions, holidays, prices) are
   loaded for the whole horizon. Fail loudly if a check fails; a forecast built on half
   the data is worse than no forecast.
2. **Build features** with the same code used in the backtest. Sharing code between
   training and production is the simplest protection against subtle differences.
3. **Fit or update the model.** Statistical models such as SARIMAX are cheap to refit at
   every run. Large global models may be retrained weekly or monthly and only scored in
   between.
4. **Forecast, reconcile and add intervals.**
5. **Store the output** with the origin date, model version and a hash of the inputs.
   Never overwrite old forecasts: they are your record of real accuracy.

## Monitoring

Backtests estimate how good a forecast should be. Monitoring checks how good it is.
Each day, when actual sales arrive, compare them with the forecast made at the origin
and track two things:

- **Accuracy:** a rolling 28-day MASE, compared with the backtest level.
- **Bias:** the average of forecast minus actual, divided by the average actual. A
  forecast that is 20% too high every day costs money even if its MASE looks ordinary.

```python title="monitor.py"
"""Track live forecast accuracy and decide when to alert or retrain."""
import numpy as np
import pandas as pd


def rolling_mase(log, scale, window=28):
    """log: DataFrame with date, actual, forecast for one series, one row per day."""
    err = (log["actual"] - log["forecast"]).abs()
    return err.rolling(window, min_periods=window).mean() / scale


def check(log, scale, baseline_mase, tolerance=1.25):
    live = rolling_mase(log, scale).iloc[-1]
    bias = (log["forecast"] - log["actual"]).tail(28).mean() / log["actual"].tail(28).mean()
    status = "ok"
    if live > tolerance * baseline_mase or abs(bias) > 0.10:
        status = "alert: investigate and retrain"
    return {"live_mase": round(float(live), 2), "bias": round(float(bias), 3), "status": status}


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    dates = pd.date_range("2026-01-01", periods=90, freq="D")
    actual = 300 * (1 + 0.15 * np.sin(np.arange(90) / 7)) * rng.gamma(40, 1 / 40, 90)
    forecast = 300 * (1 + 0.15 * np.sin(np.arange(90) / 7))
    forecast[60:] *= 1.2       # day 60: the forecast starts running 20% high
    log = pd.DataFrame({"date": dates, "actual": actual, "forecast": forecast})
    print("day 59:", check(log.iloc[:60], scale=60, baseline_mase=0.8))
    print("day 89:", check(log, scale=60, baseline_mase=0.8))
```

The demo simulates 90 days of a healthy forecast that starts running 20% high on day 60.
At day 59 the monitor reports a live MASE of about 0.47 and a bias of 0.8%: all fine.
By day 89 the MASE has risen to about 1.02 and the bias is 21%, so the monitor raises an
alert. Bias crossed the 10% threshold well before the 28-day MASE did, which is why you
watch both.

## When things change

Forecasts break when the world changes: a new competitor, a price change, a pandemic or
a change in how data is recorded. Good practice:

- **Expect breaks.** Keep the retraining schedule frequent enough that the model sees
  new behaviour quickly.
- **Use judgement deliberately.** When the business knows something the data does not,
  such as a planned store closure, adjust the forecast explicitly and record the
  adjustment, so its effect can be measured later.
- **Keep the baselines running.** If the seasonal naive forecast starts beating your
  model in production, something is wrong with the model or its inputs.
- **Recalibrate intervals** on recent errors after a break (module 5).

## Measuring value, not only accuracy

Accuracy is a means to an end. The real question is whether the forecast improves
decisions: fewer stockouts, less waste, better staffing. Where you can, track those
business outcomes alongside MASE, and compare them with the period before the forecast
was introduced or with shops still using the old method.

## The handover

The capstone ends with a handover document. It should let an operations lead decide how
much to trust the numbers and let an engineer run the pipeline without you. State what is
forecast and for whom, the model and its backtest evidence, the inputs and checks, the
retraining schedule, the monitoring rule and who acts on an alert. Link the code and the
backtest notebook so every number can be reproduced.

### Key takeaways

- Production forecasting is a pipeline: check, featurise, fit, forecast, store.
- Store every forecast with its origin and model version.
- Monitor accuracy and bias, with alert thresholds tied to the backtest.
- Plan for change, and write a handover others can run.
