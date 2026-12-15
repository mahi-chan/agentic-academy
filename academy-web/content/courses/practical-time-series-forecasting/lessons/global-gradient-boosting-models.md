---
title: "Global gradient boosting models"
type: handsOn
estimatedMinutes: 130
objectives:
  - "Train one HistGradientBoostingRegressor across several series"
  - "Evaluate it per series with MASE on a holdout"
  - "Explain its forecasts with permutation importance"
resources:
  - title: "HistGradientBoostingRegressor"
    url: "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html"
    type: documentation
    source: "scikit-learn"
    note: "Parameters, native categorical support, quantile loss and missing values."
  - title: "Permutation feature importance"
    url: "https://scikit-learn.org/stable/modules/permutation_importance.html"
    type: documentation
    source: "scikit-learn"
    note: "How permutation importance works and its pitfalls with correlated features."
exercises:
  - title: "Local or global?"
    prompt: |
      Train three separate models, one per shop, with the same features (minus shop_code)
      and compare their holdout MASE with the global model's. Then train the global model
      without shop_code. What happens, and why?
    hint: "Loop over shops, filter the training and test rows, and drop shop_code from the feature list. Keep the same hyperparameters."
    solution: |
      On this window the local models are worse for every shop (MASE about 0.96, 1.03
      and 0.84 for A, B and C, against 0.90, 0.91 and 0.81 for the global model): each
      sees only a third of the data, so it learns the weekly and promotion patterns less
      reliably. The global model without shop_code scores about 0.86, 0.95 and 0.81, so
      removing it barely matters, because the lag and rolling features already tell the
      model each shop's level. One window is noisy, so confirm with the backtest before
      drawing firm conclusions.
quiz:
  - question: "What is a global forecasting model?"
    options:
      - "A model that forecasts world events"
      - "One model trained on many series at once, sharing patterns across them"
      - "A model with no features"
    answer: 1
    explanation: "Global models pool data across series. They won the M5 competition and scale to thousands of products."
  - question: "Why train on log1p(sales) and convert predictions back with expm1?"
    options:
      - "To make errors relative, so big and small shops count fairly, and to stabilise variance"
      - "Trees cannot predict large numbers"
      - "It removes the need for features"
    answer: 0
    explanation: "On the log scale a 10% miss counts the same for a big and a small shop. The back-transform gives roughly a median forecast."
  - question: "Permutation importance shows shop_code as the most important feature. What is a careful reading?"
    options:
      - "The model only uses shop_code"
      - "Shuffling shop_code hurts most, but correlated features such as the rolling means carry overlapping information, so importances should not be read as independent contributions"
      - "shop_code should be removed"
    answer: 1
    explanation: "Permutation importance measures the drop in score when one feature is shuffled, and correlated features share credit in ways that can mislead."
videos:
  - youtubeId: "OtD8wVaFm6E"
    title: "XGBoost Part 1 (of 4): Regression"
    channel: "StatQuest with Josh Starmer"
  - youtubeId: "3CC4N4z3GJc"
    title: "Gradient Boost Part 1 (of 4): Regression Main Ideas"
    channel: "StatQuest with Josh Starmer"
---

Gradient boosted trees are the workhorse of tabular machine learning, and since the M5
forecasting competition in 2020 they have been a standard tool for retail forecasting.
Their strength is flexibility: they combine lags, calendar effects, promotions and many
series in one model without you specifying the shape of each effect. This lesson trains
one model for all three shops and evaluates it honestly.

## Local versus global

A **local** model is fitted to one series, as with ETS and SARIMAX. A **global** model is
fitted to many series at once. Global models learn shared patterns (Saturdays are busy
everywhere, promotions lift sales everywhere) and use them for every series, which helps
short and noisy series a lot. With thousands of products, one global model is also far
easier to run than thousands of local ones.

## Training

scikit-learn's `HistGradientBoostingRegressor` bins features into histograms, which makes
it fast on large tables. It handles missing values natively (useful during shop B's gap)
and supports categorical features directly through `categorical_features`, so the shop
code does not need one-hot encoding.

```python title="gbm.py"
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from features import make_features, FEATURES
from make_sales import make_sales

data = make_features(make_sales())
data = data[data.date <= "2025-11-30"].dropna(subset=["lag_364"])
cutoff = pd.Timestamp("2025-11-02")            # last training day
train = data[(data.date <= cutoff) & data.y.notna()]
test = data[data.date > cutoff]

model = HistGradientBoostingRegressor(
    loss="squared_error", learning_rate=0.05, max_iter=500, max_leaf_nodes=31,
    categorical_features=[0], random_state=0)   # column 0 = shop_code
model.fit(train[FEATURES], train["y"])
test = test.assign(pred=np.expm1(model.predict(test[FEATURES])))

rows = []
for shop, g in test.groupby("shop"):
    hist = data[(data.shop == shop) & (data.date <= cutoff)]["sales"].dropna().to_numpy()
    scale = np.mean(np.abs(hist[7:] - hist[:-7]))
    rows.append({"shop": shop, "MASE": np.mean(np.abs(g.sales - g.pred)) / scale})
print(pd.DataFrame(rows).round(2).to_string(index=False))

from sklearn.inspection import permutation_importance
r = permutation_importance(model, test[FEATURES], test["y"], n_repeats=5, random_state=0)
imp = pd.Series(r.importances_mean, index=FEATURES).sort_values(ascending=False)
print("top features:", imp.head(4).round(3).to_dict())
```

The training rows end on 2 November 2025 and the test rows cover the 28 days to 30
November. Every feature of the test rows was available on 2 November, as the leakage test
in the previous lesson showed. The target is `log1p(sales)`, and predictions go back
through `expm1`.

## Results

| shop | MASE |
|---|---|
| A | 0.90 |
| B | 0.91 |
| C | 0.81 |

For shop A that is better than ETS (1.08) and the baselines on this window, but behind
SARIMAX (0.76). Do not read too much into one window; the backtest in module 5 compares
them properly over eight windows. There, gradient boosting averages about 0.83 for shop A
and has the second-lowest average error, while SARIMAX wins most windows.

Why does a flexible model not dominate here? The simulator's structure is exactly the kind
SARIMAX is built for: a smooth trend, fixed weekly and yearly patterns and multiplicative
promotion effects. The trees must learn those shapes from data and can only use
information that is at least 28 days old. On real retail data with thousands of products,
irregular promotions, price changes and short histories, the balance usually tips towards
global boosted models.

## What drives the forecast

Permutation importance shuffles one feature at a time in the test set and measures how
much the score drops. The top four are shop_code (0.141), roll7_lag28 (0.097), the day of
the week (0.075) and roll28_lag28 (0.068). Shop identity and recent level set the scale,
the weekday sets the weekly pattern. Treat these numbers with care: the rolling means and
lags overlap, so shuffling one leaves the others to carry the same information.

Gradient boosting also cannot extrapolate a trend: trees predict values within the range
they have seen. Here the lag and rolling features carry the recent level, so the model
follows growth through them. Without such level features, a tree model would forecast a
growing series as flat.

## Tuning

The settings here (learning rate 0.05, up to 500 trees, 31 leaves) are sensible
defaults. Tune with the rolling-origin backtest from module 5, never with a random
`KFold`, which would train on the future and test on the past. When early stopping is on
(by default only for more than 10,000 rows), `HistGradientBoostingRegressor` holds out a
random validation split, which mixes future rows into validation. For time series, either
set `early_stopping=False` and choose the number of trees with the backtest, or (since
scikit-learn 1.7) pass the most recent weeks as an explicit validation set with
`fit(X_train, y_train, X_val=X_val, y_val=y_val)`.

### Key takeaways

- Global models pool many series and handle categorical shop identifiers natively.
- Train on a log scale so errors are relative and shops of different sizes count fairly.
- Evaluate per series with MASE, and confirm any ranking with a backtest.
- Read permutation importance as a rough guide when features are correlated.
