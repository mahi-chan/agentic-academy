---
title: "Exponential smoothing"
type: handsOn
estimatedMinutes: 110
objectives:
  - "Explain level, trend and seasonal smoothing and the role of damping"
  - "Fit Holt-Winters and state-space ETS models with statsmodels"
  - "Compare ETS variants by AIC and get prediction intervals from the state-space model"
resources:
  - title: "Forecasting: Principles and Practice, chapter 8: Exponential smoothing"
    url: "https://otexts.com/fpp3/exponential-smoothing.html"
    type: course
    source: "Hyndman and Athanasopoulos"
    note: "The ETS taxonomy (error, trend, season) and how the smoothing parameters work."
  - title: "ETS models"
    url: "https://www.statsmodels.org/stable/examples/notebooks/generated/ets.html"
    type: documentation
    source: "statsmodels"
    note: "Fitting ETSModel, forecasting and prediction intervals in statsmodels."
exercises:
  - title: "Weekly data, yearly season"
    prompt: |
      Aggregate shop A to weekly totals and fit an ETS model with a 52-week seasonal
      period. Forecast the last 8 weeks up to the end of November 2025 and compare the
      error with a daily ETS model whose 28-day forecast you sum into weeks. Which is
      better, and why?
    hint: "Use wide['A'].resample('W-SUN').sum() and ETSModel(..., seasonal='mul', seasonal_periods=52). Four years give only four yearly cycles, so expect the seasonal estimates to be noisy."
    solution: |
      The weekly model can capture the yearly cycle because 52 is now a sensible seasonal
      period, while the daily model with a 7-day season cannot. On this window the weekly
      model wins clearly: its mean absolute error is about 198 units a week against about
      269 for the summed daily forecasts. With only four years of data the 52 seasonal
      factors are noisy, so check the gain over several windows before relying on it. The general lesson: ETS handles one seasonal period, so either aggregate to
      a level where the important season fits, or use a model that takes extra seasonal
      terms as inputs, like SARIMAX with Fourier terms in the next lesson.
quiz:
  - question: "In Holt-Winters, what does a smoothing parameter close to 0 mean?"
    options:
      - "That component reacts quickly to every new observation"
      - "That component changes very slowly and is nearly fixed"
      - "That component is removed"
    answer: 1
    explanation: "Each update moves the component by a fraction equal to the smoothing parameter of the latest error. Near 0, new data barely moves it."
  - question: "Why use a damped trend for a 28-day forecast?"
    options:
      - "It makes the model faster"
      - "Straight-line trends tend to over-forecast at longer horizons; damping flattens the trend gradually"
      - "Damping is required for seasonal models"
    answer: 1
    explanation: "Damped trends were one of the most reliable improvements in forecasting competitions because real trends rarely continue at full speed."
videos:
  - youtubeId: "hAD5vVz07ZA"
    title: "What are Exponential Smoothing Models"
    channel: "Aric LaBarr"
---

Exponential smoothing methods forecast with weighted averages of past observations, with
weights that shrink the further back you go. They are fast, robust and hard to beat on
many business series, which is why they are a fixture in demand planning software. This
lesson fits them with statsmodels and explains what their parameters say about the data.

## Level, trend and season

Holt-Winters keeps three running estimates and updates each one after every observation:

- the **level** (where the series is now), with smoothing parameter α;
- the **trend** (how fast it is changing), with parameter β, optionally **damped** by φ
  so it flattens over the forecast horizon;
- the **seasonal** factors (one per day of the week here), with parameter γ.

A parameter near 1 makes that component chase each new observation. A parameter near 0
makes it nearly fixed. The ETS framework names each model by its **E**rror, **T**rend and
**S**easonal types: additive (A), multiplicative (M), additive damped (Ad) or none (N).
ETS(M,Ad,M) means multiplicative errors, a damped additive trend and multiplicative
seasonality. Writing the model in state-space form gives it a likelihood, so you get AIC
values for comparison and proper prediction intervals.

```python title="ets.py"
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from make_sales import make_sales

wide = make_sales().pivot(index="date", columns="shop", values="sales").asfreq("D")
y = wide["A"][:"2025-11-30"].astype(float)
h = 28
train, test = y.iloc[:-h], y.iloc[-h:]
scale = np.mean(np.abs(train.values[7:] - train.values[:-7]))   # MASE denominator

# Holt-Winters: additive damped trend, multiplicative weekly seasonality
hw = ExponentialSmoothing(train, trend="add", damped_trend=True,
                          seasonal="mul", seasonal_periods=7).fit()
print("Holt-Winters alpha=%.3f beta=%.3f gamma=%.3f phi=%.3f" % (
    hw.params["smoothing_level"], hw.params["smoothing_trend"],
    hw.params["smoothing_seasonal"], hw.params["damping_trend"]))
f_hw = hw.forecast(h)
print("Holt-Winters MASE:", round(np.mean(np.abs(test - f_hw)) / scale, 2))

# The state-space ETS model gives likelihood-based intervals
ets = ETSModel(train, error="mul", trend="add", damped_trend=True,
               seasonal="mul", seasonal_periods=7).fit(disp=False)
pred = ets.get_prediction(start=test.index[0], end=test.index[-1])
frame = pred.summary_frame(alpha=0.2)       # 80% interval
f_ets = frame["mean"]
inside = ((test >= frame["pi_lower"]) & (test <= frame["pi_upper"])).mean()
print("ETS(M,Ad,M) AIC=%.0f MASE=%.2f 80%% interval coverage=%.2f" % (
    ets.aic, np.mean(np.abs(test - f_ets)) / scale, inside))

# Choosing between candidate ETS models by AIC on the training data
for err, trend, seas in [("add", None, "add"), ("mul", None, "mul"),
                         ("mul", "add", "mul"), ("add", "add", "add")]:
    m = ETSModel(train, error=err, trend=trend, seasonal=seas, seasonal_periods=7,
                 damped_trend=trend is not None).fit(disp=False)
    f = m.forecast(h)
    print(f"ETS({err[0].upper()},{'Ad' if trend else 'N'},{seas[0].upper()})"
          f"  AIC={m.aic:9.0f}  MASE={np.mean(np.abs(test - f)) / scale:.2f}")
```

## What the fitted parameters say

The Holt-Winters fit gives α ≈ 0.08, β ≈ 0, γ ≈ 0 and φ ≈ 0.99. Read in words: the
level moves slowly (each day shifts it by 8% of the error), the trend and the weekly
pattern are essentially fixed, and the trend is damped only slightly. That matches what
we know about the data: a steady weekly pattern and slow growth, with lots of daily noise
that the level should not chase.

## Comparing variants

The state-space `ETSModel` gives AIC values. On the training data:

| model | AIC | MASE (holdout) |
|---|---|---|
| ETS(A,N,A) | 15,131 | 1.07 |
| ETS(M,N,M) | 14,982 | 1.08 |
| ETS(M,Ad,M) | 14,986 | 1.08 |
| ETS(A,Ad,A) | 15,133 | 1.08 |

The multiplicative models fit much better by AIC (lower is better), which agrees with
the decomposition lesson: the weekly swing grows with the level. Among them, adding a
damped trend barely changes AIC. Note that AIC compares fit to the training data, not
forecast accuracy, and all four models have almost the same holdout error here.

## Why ETS struggles on this window

The holdout MASE of about 1.08 is no better than the seasonal naive benchmark. ETS has
one seasonal period, the week, so it cannot know that November is a low month in the
yearly cycle. The level it carries into November reflects October's higher sales, so the
forecast runs high. This is not a failure of exponential smoothing in general; it is a
reminder that the model must match the structure you found in module 2. In the backtest
across eight windows (module 5), ETS(M,Ad,M) averages a MASE of about 0.84, clearly better
than the baselines but behind models that know about the yearly cycle and promotions.

## Prediction intervals

`get_prediction(...).summary_frame(alpha=0.2)` returns a mean forecast with 80% interval
bounds derived from the model's error distribution. On this window only 71% of actual
values fall inside the 80% interval. Model-based intervals assume the model is correct,
so when the model misses a pattern (here, the yearly dip) the intervals are too narrow
or in the wrong place. Module 5 measures interval coverage properly across many windows.

### Key takeaways

- ETS models are weighted averages with interpretable smoothing parameters.
- Use multiplicative seasonality when swings grow with the level, and damp trends for
  longer horizons.
- Compare variants with AIC on training data, but choose with backtested accuracy.
- ETS handles one seasonal period; extra cycles need aggregation or another model.
