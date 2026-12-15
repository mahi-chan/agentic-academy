---
title: "Backtesting with rolling origins"
type: handsOn
estimatedMinutes: 120
objectives:
  - "Run a rolling-origin backtest with scikit-learn's TimeSeriesSplit"
  - "Refit every model at every origin using only past data"
  - "Choose a model from the mean, spread and wins across folds"
resources:
  - title: "TimeSeriesSplit"
    url: "https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html"
    type: documentation
    source: "scikit-learn"
    note: "test_size, gap and max_train_size control the folds."
  - title: "Forecasting: Principles and Practice, chapter 5: The forecaster's toolbox"
    url: "https://otexts.com/fpp3/toolbox.html"
    type: course
    source: "Hyndman and Athanasopoulos"
    note: "Section 5.10 explains time series cross-validation with rolling origins."
exercises:
  - title: "Backtest every shop"
    prompt: |
      Extend the backtest to shops B and C and report the average MASE per method and
      shop. Is the ranking the same in every shop? Then add a `gap=7` to TimeSeriesSplit
      to simulate data that arrives a week late, and describe what changes.
    hint: "Loop over shops outside the fold loop. With gap=7, the last 7 days before each test window are left out of training, so lags and models see older data."
    solution: |
      Expect the broad ranking to hold, with SARIMAX, gradient boosting and ETS ahead of
      the naive baselines, but check it shop by shop rather than assuming it: the gaps
      between the top models are small, and the smaller shop C is noisier, so its
      fold-to-fold spread is larger. If one shop flips the order, that is a reason to keep
      more than one model in production. With gap=7, compare each model's mean MASE with
      the gap=0 run. Models that forecast from their last observed state lose accuracy
      because they now start a week further back; the direct gradient boosting model,
      whose features are already at least 28 days old, should change least. The size of
      that loss is what a faster data feed is worth.
quiz:
  - question: "Why not use ordinary KFold cross-validation for forecasting?"
    options:
      - "It is too slow"
      - "It shuffles time, so models train on the future and test on the past, which overstates accuracy"
      - "It only works with linear models"
    answer: 1
    explanation: "Forecasts are always made from the past into the future. Validation must respect that order."
  - question: "In the backtest, the overall mean forecast averages MASE 1.46 but won the single November window. What is the lesson?"
    options:
      - "The mean is the best method"
      - "A single window is a noisy sample; rankings must come from many origins"
      - "MASE is broken"
    answer: 1
    explanation: "Over eight folds the mean is worst. Its November win was luck in timing."
videos:
  - youtubeId: "1rZpbvSI26c"
    title: "Cross-Validation for Time Series Forecasting | Python Tutorial"
    channel: "Egor Howell"
---

In module 1 the overall mean won the holdout, which made no sense. This lesson fixes the
evaluation. A **rolling-origin backtest** repeats the forecasting exercise many times:
pick an origin, train on everything before it, forecast the next 28 days, score, move the
origin forward and repeat. It is the forecasting version of cross-validation, and it is
how you should choose a model, tune it and estimate how accurate it will be in use.

## TimeSeriesSplit

scikit-learn's `TimeSeriesSplit` produces train and test indices that respect time order.
With `n_splits=8` and `test_size=28` it creates eight consecutive 28-day test windows at
the end of the data, each with all earlier data as training. Its `gap` parameter leaves
out days between training and test, which simulates data that arrives late, and
`max_train_size` gives a sliding instead of an expanding window.

```python title="backtest.py"
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from make_sales import make_sales
from features import make_features, FEATURES, fourier

warnings.filterwarnings("ignore")
H = 28
raw = make_sales()
data = make_features(raw)
data = data[data.date <= "2025-11-30"]
a = data[data.shop == "A"].set_index("date")
X = pd.concat([a[["promo", "holiday"]], fourier(a.index)], axis=1)

splitter = TimeSeriesSplit(n_splits=8, test_size=H)
rows = []
for fold, (tr, te) in enumerate(splitter.split(a)):
    train, test = a.iloc[tr], a.iloc[te]
    actual = test["sales"].to_numpy()
    scale = np.mean(np.abs(train.sales.values[7:] - train.sales.values[:-7]))
    f = {}
    f["mean"] = np.repeat(train.sales.mean(), H)
    f["seasonal naive"] = np.tile(train.sales.values[-7:], H // 7)
    f["ETS(M,Ad,M)"] = ETSModel(train.sales, error="mul", trend="add", damped_trend=True,
                                seasonal="mul", seasonal_periods=7).fit(disp=False).forecast(H).to_numpy()
    sm = SARIMAX(np.log(train.sales), exog=X.iloc[tr], order=(1, 1, 1),
                 seasonal_order=(1, 0, 1, 7)).fit(disp=False)
    f["SARIMAX + Fourier"] = np.exp(sm.forecast(H, exog=X.iloc[te])).to_numpy()
    cutoff = train.index[-1]
    gtrain = data[(data.date <= cutoff) & data.lag_364.notna() & data.y.notna()]
    gbm = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=500,
                                        categorical_features=[0], random_state=0)
    gbm.fit(gtrain[FEATURES], gtrain.y)
    f["gradient boosting"] = np.expm1(gbm.predict(test[FEATURES]))
    for name, fc in f.items():
        rows.append({"fold": fold, "start": test.index[0].date(), "method": name,
                     "MASE": np.mean(np.abs(actual - fc)) / scale})

res = pd.DataFrame(rows)
table = res.pivot(index="start", columns="method", values="MASE").round(2)
print(table.to_string())
summary = res.groupby("method").MASE.agg(["mean", "std"]).sort_values("mean").round(2)
summary["wins"] = res.loc[res.groupby("fold").MASE.idxmin(), "method"].value_counts()
print(summary.fillna(0).to_string())
```

Every model is refitted at every origin, and the gradient boosting model is trained only
on rows up to that origin. That is slow (about 45 seconds for five methods and eight
folds on a laptop), but it is the only honest way. Reusing a model trained on all data
would leak the test windows into training.

## Results for shop A

MASE per fold (rounded):

| test window starts | mean | seasonal naive | ETS(M,Ad,M) | gradient boosting | SARIMAX + Fourier |
|---|---|---|---|---|---|
| 21 Apr 2025 | 1.61 | 0.93 | 0.87 | 0.94 | 0.76 |
| 19 May 2025 | 1.95 | 1.31 | 0.92 | 0.83 | 0.82 |
| 16 Jun 2025 | 1.71 | 1.05 | 0.75 | 0.90 | 0.84 |
| 14 Jul 2025 | 1.69 | 1.14 | 0.64 | 0.68 | 0.67 |
| 11 Aug 2025 | 1.65 | 0.95 | 0.94 | 0.88 | 0.87 |
| 8 Sep 2025 | 1.09 | 1.57 | 0.83 | 0.81 | 0.70 |
| 6 Oct 2025 | 1.05 | 0.87 | 0.69 | 0.66 | 0.64 |
| 3 Nov 2025 | 0.91 | 1.05 | 1.08 | 0.92 | 0.76 |

Summary:

| method | mean MASE | std | folds won |
|---|---|---|---|
| SARIMAX + Fourier | 0.76 | 0.08 | 6 |
| gradient boosting | 0.83 | 0.11 | 0 |
| ETS(M,Ad,M) | 0.84 | 0.14 | 2 |
| seasonal naive | 1.11 | 0.23 | 0 |
| mean | 1.46 | 0.38 | 0 |

## Reading a backtest

- **The mean's November win was luck.** Over eight windows it is the worst method by far.
  In summer it is badly wrong because the four-year average sits far below the summer
  level.
- **SARIMAX with Fourier terms is the best and most consistent** for this shop: lowest
  average error, smallest spread and six of eight wins. It encodes the structure we found
  in module 2 and knows about promotions and holidays.
- **Gradient boosting and ETS are close behind** on average, with ETS more variable
  (it wins twice but also has the worst November).
- **Everything serious beats seasonal naive.** That is the bar for adding complexity.

When two methods are close, look at more than the average: the spread (a consistent model
is easier to plan around), the worst fold (how bad can it get?), the cost of running it,
and how easy it is to explain. Averaging the forecasts of the top two or three models, a
simple **ensemble**, is often better than any single one, and is worth testing in the
same backtest.

## Designing a good backtest

- Match the production setup: same horizon, same data delay, same retraining frequency.
- Use enough folds to cover the seasons that matter; eight 28-day folds cover most of a
  year here.
- Keep every decision (features, hyperparameters, model choice) inside the backtest.
  Tuning on the final holdout and then reporting it as unbiased is a common mistake.
- Report results per series and in aggregate. A model that is great on average can still
  be poor for your most important product.

### Key takeaways

- Choose and tune models with rolling-origin backtests, never with a single window.
- Refit at every origin using only data before it.
- Compare mean error, spread, wins and worst case, and consider simple ensembles.
- Make the backtest mirror how the forecast will be produced and used.
