---
title: "ARIMA and SARIMAX"
type: handsOn
estimatedMinutes: 130
objectives:
  - "Fit seasonal ARIMA models and compare candidates with AIC"
  - "Add promotions, holidays and Fourier terms as external regressors in SARIMAX"
  - "Check residuals for leftover autocorrelation with the Ljung-Box test"
resources:
  - title: "statsmodels SARIMAX"
    url: "https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html"
    type: documentation
    source: "statsmodels"
    note: "Parameters for orders, seasonal orders, trend and exogenous regressors."
  - title: "Forecasting: Principles and Practice, chapter 10: Dynamic regression models"
    url: "https://otexts.com/fpp3/dynamic.html"
    type: course
    source: "Hyndman and Athanasopoulos"
    note: "Regression with ARIMA errors, Fourier terms for long seasonal periods and holiday effects."
exercises:
  - title: "How many Fourier terms?"
    prompt: |
      Refit the best SARIMAX model with K = 1, 2, 3, 5 and 8 pairs of yearly Fourier
      terms. Record AIC and holdout MASE for each. Which K would you choose, and why might
      AIC and holdout MASE disagree?
    hint: "fourier(index, k=K) builds the terms; keep the same order and seasonal order so only K changes."
    solution: |
      The simulator's yearly cycle is a single smooth wave, so AIC is best at K = 1 or 2
      (about -896) and gets steadily worse from K = 3 (-892.6) to K = 8 (-875.4), because
      extra terms add parameters without explaining more. Holdout MASE barely moves (0.76
      to 0.77), since one 28-day window cannot tell such close models apart. Prefer the
      smaller K when results are close; the lesson keeps K = 3 as a safe default for real
      data, where yearly shapes are rarely a pure sine wave.
quiz:
  - question: "Why use Fourier terms rather than a seasonal ARIMA with period 365?"
    options:
      - "Seasonal ARIMA with a period of 365 is slow, needs many years of data and estimates a lag-365 structure poorly; a few sine and cosine pairs describe a smooth yearly cycle with few parameters"
      - "Fourier terms make the forecast exact"
      - "SARIMAX cannot have a seasonal order"
    answer: 0
    explanation: "Long seasonal periods are expensive for seasonal ARIMA. Fourier terms as regressors handle them cheaply."
  - question: "The promotion coefficient on log sales is 0.239. What is the estimated promotion effect?"
    options:
      - "+2.39%"
      - "About +27%, because exp(0.239) is about 1.27"
      - "+23.9 units"
    answer: 1
    explanation: "On a log scale, a coefficient b means sales are multiplied by exp(b)."
  - question: "The Ljung-Box test on residuals gives p = 0.56. What does it suggest?"
    options:
      - "Strong leftover autocorrelation; add terms"
      - "No evidence of leftover autocorrelation; the model has captured the time structure"
      - "The model is overfitted"
    answer: 1
    explanation: "Ljung-Box tests whether residual autocorrelations are jointly zero. A large p-value means no evidence against that."
videos:
  - youtubeId: "3UmyHed0iYE"
    title: "Time Series Talk : ARIMA Model"
    channel: "ritvikmath"
---

ARIMA models describe a series through its own past values (autoregressive terms), past
errors (moving average terms) and differencing. SARIMAX adds seasonal terms and, crucially
for business data, e**X**ogenous regressors: inputs such as promotions and holidays that
you know in advance. This combination, often called regression with ARIMA errors, is one
of the most useful tools a forecaster has.

## The model

SARIMAX(p, d, q)(P, D, Q, s) has:

- non-seasonal AR order *p*, differencing *d* and MA order *q*;
- seasonal AR order *P*, differencing *D* and MA order *Q* at period *s* (7 for daily
  data with a weekly cycle);
- a regression on the exogenous columns you pass as `exog`.

The model is fitted to log sales, so the regression coefficients are multiplicative
effects and the forecasts are converted back with `np.exp`. Taking the exponential of a
log forecast gives a median, not a mean, which is a good target when you evaluate with
absolute errors.

## The yearly cycle as Fourier terms

A seasonal ARIMA with period 365 would be slow and poorly estimated with four years of
data. Instead, describe the yearly cycle with *K* pairs of sine and cosine waves, called
Fourier terms. Three pairs describe any smooth yearly shape with six numbers. Because
they depend only on the date, they are known for every future day, which makes them
ideal regressors.

```python title="sarimax.py"
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from make_sales import make_sales
from features import fourier

warnings.filterwarnings("ignore")              # convergence chatter during the search
df = make_sales()
a = df[df.shop == "A"].set_index("date").asfreq("D")[:"2025-11-30"]
h = 28


X = pd.concat([a[["promo", "holiday"]], fourier(a.index)], axis=1)
y = np.log(a["sales"])
y_tr, y_te, X_tr, X_te = y.iloc[:-h], y.iloc[-h:], X.iloc[:-h], X.iloc[-h:]
scale = np.mean(np.abs(np.exp(y_tr).values[7:] - np.exp(y_tr).values[:-7]))

results = []
for order in [(1, 1, 1), (2, 1, 1), (1, 1, 2)]:
    for sorder in [(1, 0, 1, 7), (0, 1, 1, 7)]:
        m = SARIMAX(y_tr, exog=X_tr, order=order, seasonal_order=sorder,
                    trend="n").fit(disp=False)
        results.append((m.aic, order, sorder, m))
results.sort(key=lambda r: r[0])
for aic, order, sorder, _ in results[:3]:
    print(f"SARIMAX{order}x{sorder}  AIC={aic:.1f}")

best = results[0][3]
print("promo coefficient: %.3f (about %+.0f%% sales)" % (
    best.params["promo"], 100 * (np.exp(best.params["promo"]) - 1)))
fc = best.get_forecast(h, exog=X_te)
mean = np.exp(fc.predicted_mean)              # median on the original scale
ci = np.exp(fc.conf_int(alpha=0.2))
actual = np.exp(y_te)
print("MASE: %.2f" % (np.mean(np.abs(actual - mean)) / scale))
print("80%% interval coverage: %.2f" % ((actual >= ci.iloc[:, 0]) & (actual <= ci.iloc[:, 1])).mean())
lb = best.test_serial_correlation("ljungbox", lags=[14])[0, 1, 0]
print("Ljung-Box p (lag 14) on residuals: %.3f" % lb)
```

The script imports `fourier` from the course's `features.py` (shown in module 4); it
builds `sin_i` and `cos_i` columns from the number of days since 1 January 2022.

## Choosing orders

The script fits six candidates built from the hints in module 2 and ranks them by AIC.
The best three are close: (1, 1, 1)(1, 0, 1, 7) with AIC ≈ −892.6, then
(1, 1, 1)(0, 1, 1, 7) with ≈ −891.9. Be careful: AIC values are only strictly comparable
between models with the same differencing, because differencing changes the data the
likelihood is computed on. When candidates are this close, let the backtest decide.

## Reading the results

- **Promotion effect:** the coefficient is 0.239, so a promotion multiplies sales by
  exp(0.239) ≈ 1.27, an estimated +27%. The simulator's true effect is +25%, so the
  model recovers it well. Effects like this are valuable on their own: the marketing team
  will ask how much promotions add.
- **Accuracy:** holdout MASE is about 0.76, the best result so far. The yearly Fourier
  terms let the model expect November's dip, and the promotion and holiday flags explain
  spikes that other models treat as noise.
- **Residual check:** the Ljung-Box test at lag 14 gives p ≈ 0.56, so there is no
  evidence of autocorrelation left in the residuals. If it were small, you would add AR or
  MA terms.
- **Intervals:** 71% of actual values fall in the 80% interval on this window. One
  window of 28 days is too small to judge coverage; module 5 checks it over many windows,
  where SARIMAX intervals turn out to be close to their nominal level.

## Practical tips

- Fit on log or Box-Cox transformed data when variance grows with the level.
- Keep regressors to things you will genuinely know in advance. A weather forecast can
  be a regressor only if you have its forecast at the time you forecast sales, not the
  observed weather.
- Automatic order selection (for example `pmdarima.auto_arima` or Nixtla's
  `statsforecast` AutoARIMA) speeds up the search when you have many series, but check
  the result with residual diagnostics and a backtest just as you would by hand.

### Key takeaways

- SARIMAX combines seasonal ARIMA with regressors for known future events.
- Fourier terms model long seasonal cycles cheaply.
- Log-scale coefficients become percentage effects through the exponential.
- Check residuals with Ljung-Box, and decide between close candidates with a backtest.
