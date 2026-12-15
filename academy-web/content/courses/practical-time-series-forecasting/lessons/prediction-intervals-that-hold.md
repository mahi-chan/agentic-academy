---
title: "Prediction intervals that hold"
type: handsOn
estimatedMinutes: 120
objectives:
  - "Explain what an 80% prediction interval promises and how to check it"
  - "Compare model-based, quantile regression and conformal intervals on coverage and width"
  - "Calibrate intervals from out-of-sample errors"
resources:
  - title: "A Gentle Introduction to Conformal Prediction"
    url: "https://arxiv.org/abs/2107.07511"
    type: paper
    source: "Angelopoulos and Bates"
    note: "Why calibrating on held-out errors gives intervals with reliable coverage."
  - title: "Forecasting: Principles and Practice, chapter 5: The forecaster's toolbox"
    url: "https://otexts.com/fpp3/toolbox.html"
    type: course
    source: "Hyndman and Athanasopoulos"
    note: "Section 5.5 on distributional forecasts and prediction intervals, 5.9 on evaluating them."
exercises:
  - title: "Intervals per horizon"
    prompt: |
      Errors grow with the forecast horizon. Change the conformal method so it uses a
      separate pair of error quantiles for each week of the horizon (days 1 to 7, 8 to 14,
      15 to 21 and 22 to 28). Compare coverage and width with the single-pair version.
    hint: "Store the calibration errors with their horizon week (0 to 3) and compute np.quantile per week."
    solution: |
      Because every feature in the direct model is at least 28 days old, its errors
      should grow only slowly across the horizon, so expect per-week quantiles to differ
      less than you might guess; check whether coverage stays near 80% in each week and
      how much the widths move. For a recursive model, or a statistical model whose state
      is updated daily, errors grow clearly with the horizon, and per-horizon calibration
      makes early days narrower and later days wider while keeping coverage.
quiz:
  - question: "Across six folds, quantile GBM 80% intervals contain only 58% of actual values. What does this mean?"
    options:
      - "The intervals are too wide"
      - "They are too narrow: the model is overconfident and the stated 80% is not trustworthy"
      - "The point forecast is biased"
    answer: 1
    explanation: "Coverage below the nominal level means the intervals understate uncertainty."
  - question: "What makes split conformal intervals reliable?"
    options:
      - "They come from a Bayesian model"
      - "They are built from the model's actual out-of-sample errors on earlier data, so their width reflects how wrong the model really is"
      - "They are always narrower"
    answer: 1
    explanation: "Conformal methods calibrate on held-out errors. If the future behaves like the calibration period, coverage holds."
videos:
  - youtubeId: "Bj1U-Rrxk48"
    title: "Max Mergenthaler and Fede Garza - Quantifying Uncertainty in Time Series Forecasting"
    channel: "PyData"
  - youtubeId: "nql000Lu_iE"
    title: "A Tutorial on Conformal Prediction"
    channel: "Anastasios Nikolas Angelopoulos"
---

A point forecast says "we expect 300 units". The person ordering stock also needs to
know whether that means 280 to 320 or 150 to 450. A **prediction interval** gives that
range: an 80% interval should contain the actual value about 80% of the time. The word
"should" matters, because many intervals in practice are too narrow. This lesson builds
three kinds and checks each one.

## Three ways to get an interval

1. **Model-based:** statistical models such as SARIMAX and ETS derive intervals from
   their assumed error distribution. They are only as good as the model's assumptions.
2. **Quantile regression:** train a model to predict the 10th and 90th percentiles
   directly with the quantile (pinball) loss. `HistGradientBoostingRegressor` supports
   `loss="quantile"`.
3. **Split conformal:** take a point forecaster, collect its errors on earlier
   out-of-sample periods, and add the 10th and 90th percentiles of those errors to new
   forecasts. It makes almost no assumptions about the model.

```python title="intervals.py"
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
from make_sales import make_sales
from features import make_features, FEATURES, fourier

warnings.filterwarnings("ignore")
H, LO, HI = 28, 0.1, 0.9                       # 80% intervals
data = make_features(make_sales())
data = data[data.date <= "2025-11-30"]
a = data[data.shop == "A"].set_index("date")
X = pd.concat([a[["promo", "holiday"]], fourier(a.index)], axis=1)


def gbm(loss, quantile=None):
    kw = dict(learning_rate=0.05, max_iter=500, categorical_features=[0], random_state=0)
    return HistGradientBoostingRegressor(loss=loss, quantile=quantile, **kw)


cover = {"SARIMAX": [], "quantile GBM": [], "conformal GBM": []}
width = {k: [] for k in cover}
calib = []                                     # past out-of-sample log errors
for fold, (tr, te) in enumerate(TimeSeriesSplit(n_splits=8, test_size=H).split(a)):
    train, test = a.iloc[tr], a.iloc[te]
    actual = test.sales.to_numpy()
    gtrain = data[(data.date <= train.index[-1]) & data.lag_364.notna() & data.y.notna()]

    point = gbm("squared_error").fit(gtrain[FEATURES], gtrain.y).predict(test[FEATURES])
    if fold >= 2:                              # need earlier folds to calibrate
        sm = SARIMAX(np.log(train.sales), exog=X.iloc[tr], order=(1, 1, 1),
                     seasonal_order=(1, 0, 1, 7)).fit(disp=False)
        ci = np.exp(sm.get_forecast(H, exog=X.iloc[te]).conf_int(alpha=0.2)).to_numpy()
        lo_q = np.expm1(gbm("quantile", LO).fit(gtrain[FEATURES], gtrain.y).predict(test[FEATURES]))
        hi_q = np.expm1(gbm("quantile", HI).fit(gtrain[FEATURES], gtrain.y).predict(test[FEATURES]))
        e = np.concatenate(calib)
        lo_c, hi_c = np.expm1(point + np.quantile(e, LO)), np.expm1(point + np.quantile(e, HI))
        for name, (lo, hi) in {"SARIMAX": (ci[:, 0], ci[:, 1]),
                               "quantile GBM": (lo_q, hi_q),
                               "conformal GBM": (lo_c, hi_c)}.items():
            cover[name].append(np.mean((actual >= lo) & (actual <= hi)))
            width[name].append(np.mean(hi - lo))
    calib.append(np.log1p(actual) - point)     # store this fold's errors for later folds

print(pd.DataFrame({"coverage": {k: np.mean(v) for k, v in cover.items()},
                    "mean width": {k: np.mean(v) for k, v in width.items()}}).round(2))
```

The script reuses the eight backtest folds. The conformal method needs earlier errors to
calibrate on, so coverage is measured on folds 3 to 8 only, and each fold's errors are
added to the calibration set after it has been scored. No interval is ever judged on
the data it was calibrated on.

## Results for shop A (80% intervals)

| method | coverage | mean width (units) |
|---|---|---|
| SARIMAX | 0.78 | 136 |
| quantile GBM | 0.58 | 95 |
| conformal GBM | 0.79 | 145 |

- **SARIMAX intervals are close to nominal.** The model matches the data's structure
  well, so its assumptions hold reasonably.
- **Quantile GBM is badly overconfident.** Its intervals are the narrowest, but only 58%
  of actual values fall inside. Quantile trees fitted on the training data learn how
  noisy the past was, not how wrong a 28-day-ahead forecast will be.
- **Conformal intervals are calibrated** at 79%, with widths a little above SARIMAX. They
  turned the gradient boosting model, whose own quantiles cannot be trusted, into one with
  honest intervals.

## Why the quantile model fails here

The quantile trees see the same features as the point model, and on the training rows
those features explain a lot of the variation, so the fitted 10th and 90th percentiles
sit close together. But the training rows are in-sample: the trees have partly memorised
them. A forecast 28 days ahead faces more uncertainty than an in-sample fit suggests,
including errors in the level that the model cannot see coming. Conformal calibration
sidesteps this by measuring the spread of errors the model actually made on data it had
not seen. You could also calibrate the quantile model itself the same way, which is known
as conformalised quantile regression, and it usually keeps the quantile model's ability
to make intervals wider on busy days and narrower on quiet ones.

## Narrow is not good unless it covers

It is tempting to prefer narrow intervals. Narrow intervals that miss are worse than
wide ones that hold, because people plan safety stock on them. Always judge intervals
on coverage first, then width. A useful single score that combines both is the interval
score (or the pinball loss for each quantile); both appear in the further reading.

## Practical advice

- Measure coverage on folds the intervals were not built from, as here.
- Use enough calibration errors. With fewer than a few hundred, the outer percentiles are
  noisy; pooling errors across similar series helps.
- Calibrate by horizon if errors grow with it (the exercise).
- Conformal coverage assumes the future resembles the calibration period. After a
  structural break, such as a new competitor, recalibrate on recent errors only.

### Key takeaways

- An interval's promise is its coverage, which you must check out of sample.
- Model-based intervals are good when the model fits; quantile models can be overconfident.
- Split conformal intervals wrap any forecaster and calibrate it on real errors.
- Prefer intervals that cover over intervals that look precise.
