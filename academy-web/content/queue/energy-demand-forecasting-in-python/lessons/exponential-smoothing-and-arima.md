---
title: "Exponential smoothing and ARIMA"
type: handsOn
estimatedMinutes: 45
objectives:
  - "Fit Holt-Winters exponential smoothing with a damped trend and a multiplicative weekly pattern"
  - "Fit seasonal ARIMA and add temperature as an outside variable with SARIMAX"
  - "Compare statistical models with the baselines on the same backtest, including fit time"
resources:
  - title: "Forecasting: Principles and Practice, the Pythonic Way, chapter 8"
    url: "https://otexts.com/fpppy/08-exponential-smoothing.html"
    type: course
    source: "Hyndman, Athanasopoulos, Garza, Challu, Mergenthaler and Olivares"
    note: "Simple, trend and seasonal exponential smoothing, and damped trends."
  - title: "Forecasting: Principles and Practice, the Pythonic Way, chapter 9"
    url: "https://otexts.com/fpppy/09-arima.html"
    type: course
    source: "Hyndman, Athanasopoulos, Garza, Challu, Mergenthaler and Olivares"
    note: "ARIMA from stationarity and differencing to seasonal models, and ARIMA compared with ETS."
  - title: "Forecasting: Principles and Practice, the Pythonic Way, chapter 10"
    url: "https://otexts.com/fpppy/10-dynamic-regression.html"
    type: course
    source: "Hyndman, Athanasopoulos, Garza, Challu, Mergenthaler and Olivares"
    note: "Regression with ARIMA errors, including an electricity demand example with temperature."
  - title: "statsmodels ExponentialSmoothing"
    url: "https://www.statsmodels.org/stable/generated/statsmodels.tsa.holtwinters.ExponentialSmoothing.html"
    type: documentation
    source: "statsmodels"
    note: "The Holt-Winters class used for ETS."
  - title: "statsmodels SARIMAX"
    url: "https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html"
    type: documentation
    source: "statsmodels"
    note: "Seasonal ARIMA with outside variables."
videos:
  - youtubeId: "xg2-9DhE5vc"
    title: "Coding ARMA Model : Time Series Talk"
    channel: "ritvikmath"
quiz:
  - question: "In SARIMA(1,0,1)(1,1,1)7, what does the second 1 in the seasonal part do?"
    options:
      - "It takes one weekly difference before fitting"
      - "It adds one day of lag"
      - "It sets the forecast horizon to one week"
    answer: 0
    explanation: "The seasonal order is (P, D, Q, s). D = 1 with s = 7 means the model works on demand minus demand a week earlier, which removes the weekly pattern and most of the trend."
  - question: "Why is the trend damped in the ETS model?"
    options:
      - "A full trend extrapolates the latest slope for 14 days, which overshoots when the slope is noise"
      - "Damping makes fitting faster"
      - "Demand is falling"
    answer: 0
    explanation: "A damped trend flattens out, so a short-term rise does not turn into a two-week climb. The exercise shows the undamped trend doing worse."
  - question: "SARIMAX with temperature scores MAPE 1.97%, about half the error of SARIMA. Why should you not report that as the model's real accuracy?"
    options:
      - "The backtest gave it the real future temperatures, which nobody knows 14 days ahead"
      - "SARIMAX overfits"
      - "It used more data"
    answer: 0
    explanation: "It is an upper bound: what the model could do with perfect weather forecasts. Module 5 replaces real temperatures with forecasts and measures the honest number."
exercises:
  - title: "Which parts of ETS matter?"
    prompt: |
      Backtest four ETS variants on all regions: no trend with an additive weekly pattern, no trend
      with a multiplicative one, a full trend with a multiplicative one, and the damped trend from the
      lesson. What does each part add?
    hint: "Write a function that returns a forecast function for a given trend, damped_trend and seasonal setting."
    solution: |
      ```python
      import numpy as np
      from statsmodels.tsa.holtwinters import ExponentialSmoothing
      from classical import FIT_DAYS
      from data import TRAIN_END, load, series
      from metrics import backtest, score, show

      def make(trend, damped, seasonal):
          def f(history, test):
              m = ExponentialSmoothing(history.iloc[-FIT_DAYS:], trend=trend, damped_trend=damped,
                                       seasonal=seasonal, seasonal_periods=7)
              return m.fit().forecast(len(test)).to_numpy()
          return f

      df = load()
      for name, args in [("no trend, additive", (None, False, "add")),
                         ("no trend, multiplicative", (None, False, "mul")),
                         ("trend, multiplicative", ("add", False, "mul")),
                         ("damped trend, multiplicative", ("add", True, "mul"))]:
          res = [score(backtest(make(*args), series(df, r)), series(df, r)[:TRAIN_END]) for r in sorted(df.region.unique())]
          show(name, {k: np.mean([x[k] for x in res]) for k in res[0]})
      ```

      ```text title="output"
      no trend, additive     MAE   160.5  RMSE   241.6  MAPE  3.48%  MASE 1.006
      no trend, multiplicative MAE   159.2  RMSE   240.1  MAPE  3.44%  MASE 0.998
      trend, multiplicative  MAE   162.1  RMSE   244.9  MAPE  3.49%  MASE 1.016
      damped trend, multiplicative MAE   159.2  RMSE   240.0  MAPE  3.44%  MASE 0.998
      ```

      A multiplicative weekly pattern is slightly better than an additive one, because the weekend
      drop is a share of the level rather than a fixed number of MWh. Adding a full trend makes it
      worse: it extends noise in the last few weeks for 14 days. Damping the trend brings it back to
      the no-trend score. Over a 14-day horizon, growth of 2.5% a year is about 0.1%, so the trend
      barely matters; getting it wrong matters more.
---

Baselines copy the past. Statistical models describe how the series moves and project that forward. The two families you meet here, exponential smoothing and ARIMA, have been the standard tools of forecasting for decades, and on many business series they are still hard to beat.

## Exponential smoothing

Exponential smoothing keeps running estimates of the level, the trend and the seasonal pattern, and updates each one a little after every new day. "Exponential" refers to the weights: yesterday counts most, the day before slightly less, and so on, falling off geometrically. Fitting chooses how fast each estimate updates.

The version here is Holt-Winters with three choices.

- **A trend**, so the level can drift.
- **Damped**, so that over the forecast the trend flattens rather than continuing in a straight line.
- **A multiplicative weekly pattern**, so the weekend drop is a percentage of the level. When demand grows, the weekend gap grows with it.

This family is often called ETS, for error, trend and seasonal.

## ARIMA

ARIMA describes today's value as a combination of recent values (the AR part, autoregressive), recent forecast errors (the MA part, moving average), after differencing (the I part, integrated) to make the series stationary. The seasonal version adds the same three parts at a seasonal lag.

SARIMA(1,0,1)(1,1,1)7 reads like this. The seasonal part (1,1,1) with period 7 takes one weekly difference, then uses last week's value and last week's error. The non-seasonal part (1,0,1) uses yesterday's value and yesterday's error, with no extra differencing. The last lesson's ADF test showed that one weekly difference was enough, which is why the middle number is 0.

The video codes an ARMA model from scratch, which makes the AR and MA parts concrete before you hand them to statsmodels.

## SARIMAX: adding temperature

The X in SARIMAX stands for exogenous variables: inputs that come from outside the series. Here they are two temperature terms built the same way as the demand in make_data.py: cooling above 24 °C raised to the power 1.4, and heating below 14 °C. In the backtest the model is given the real temperature for the 14 forecast days. That is cheating, deliberately: it shows how much accuracy temperature could add with a perfect weather forecast.

```python title="classical.py"
"""Classical statistical forecasts: exponential smoothing and seasonal ARIMA, with the same backtest."""
import time
import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from baselines import weekday_mean
from data import TRAIN_END, load, series
from metrics import backtest, score, show

warnings.simplefilter("ignore", ConvergenceWarning)
FIT_DAYS = 730  # fit on the last two years at each origin, so fits stay quick


def ets(history, test):
    """Holt-Winters: a damped trend and a multiplicative weekly pattern."""
    model = ExponentialSmoothing(history.iloc[-FIT_DAYS:], trend="add", damped_trend=True,
                                 seasonal="mul", seasonal_periods=7)
    return model.fit().forecast(len(test)).to_numpy()


def sarima(history, test):
    """SARIMA(1,0,1)(1,1,1)7: a weekly difference, then short-term and weekly structure."""
    model = SARIMAX(history.iloc[-FIT_DAYS:], order=(1, 0, 1), seasonal_order=(1, 1, 1, 7))
    return model.fit(disp=False).forecast(len(test)).to_numpy()


def sarimax_temp(df, region):
    """SARIMA plus temperature terms; in the backtest it is given the real temperature (an upper bound)."""
    temp = series(df, region, "temp_c")
    exog = pd.DataFrame({"cooling": np.maximum(temp - 24, 0) ** 1.4, "heating": np.maximum(14 - temp, 0)})

    def forecast(history, test):
        h = history.iloc[-FIT_DAYS:]
        model = SARIMAX(h, exog=exog.loc[h.index], order=(1, 0, 1), seasonal_order=(1, 1, 1, 7))
        return model.fit(disp=False).forecast(len(test), exog=exog.loc[test]).to_numpy()
    return forecast


def main():
    df = load()
    regions = sorted(df.region.unique())
    for name, make in [("weekday mean (4 weeks)", lambda r: weekday_mean), ("ETS", lambda r: ets),
                       ("SARIMA", lambda r: sarima), ("SARIMAX + temperature", lambda r: sarimax_temp(df, r))]:
        start, results = time.time(), []
        for region in regions:
            s = series(df, region)
            results.append(score(backtest(make(region), s), s[:TRAIN_END]))
        show(name, {k: np.mean([r[k] for r in results]) for k in results[0]})
        print(f"{'':<22} {time.time() - start:.0f}s for {len(regions)} regions x 13 origins")


if __name__ == "__main__":
    main()
```

Each model is fitted on the last two years of history at each origin. Older data adds little for a 14-day forecast and makes fitting slower. ARIMA fitting can raise convergence warnings on some folds; the script silences them, and the scores show the fits are fine.

```bash title="terminal"
python classical.py
```

```text title="output"
weekday mean (4 weeks) MAE   177.1  RMSE   263.7  MAPE  3.82%  MASE 1.115
                       0s for 4 regions x 13 origins
ETS                    MAE   159.2  RMSE   240.0  MAPE  3.44%  MASE 0.998
                       7s for 4 regions x 13 origins
SARIMA                 MAE   167.9  RMSE   261.6  MAPE  3.55%  MASE 1.049
                       33s for 4 regions x 13 origins
SARIMAX + temperature  MAE    88.8  RMSE   142.1  MAPE  1.97%  MASE 0.560
                       45s for 4 regions x 13 origins
```

## Reading the table

ETS beats the weekday mean by about 10%: MAPE 3.44% against 3.82%, and MASE drops just below 1. It reacts to the level faster than an average of four weeks, and it uses all two years to estimate the weekly pattern rather than four weeks. It fits 52 models in 7 seconds.

SARIMA is slightly worse than ETS and almost five times slower. That is common: the two families often score close to each other, and the simpler one wins in practice when it is as good.

SARIMAX with real temperatures halves the error: MAPE 1.97%. Remember what the decomposition said: about 11% of the variance is left after trend and seasonality, and most of it is weather. A model that knows the weather explains most of that. But it is an upper bound. You do not know the temperature 14 days ahead, and module 5 measures how much of this gain survives a real weather forecast.

## Where statistical models stop

Both families work on one series at a time. With four regions you fit four models, and with 4,000 products you would fit 4,000, each learning only from its own history. They also have limited room for outside information: SARIMAX takes a few regressors linearly, but holidays, interactions between region and temperature, or a temperature effect that changes shape would all need to be designed by hand. The next module uses gradient boosting, which learns from all regions at once and finds those interactions itself. The statistical models stay in the comparison table, because a fast, well-understood model that is nearly as good is often the right choice.
