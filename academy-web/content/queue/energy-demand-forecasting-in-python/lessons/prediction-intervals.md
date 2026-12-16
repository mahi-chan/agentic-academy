---
title: "Prediction intervals"
type: handsOn
estimatedMinutes: 45
objectives:
  - "Train quantile gradient-boosted models for a 10th and 90th percentile"
  - "Build split conformal intervals from recent backtest errors"
  - "Check intervals by their coverage and width, overall and by region"
resources:
  - title: "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification"
    url: "https://arxiv.org/abs/2107.07511"
    type: paper
    source: "Angelopoulos and Bates, 2021"
    note: "A readable introduction to conformal prediction, with code, including what changes for data that drifts over time."
  - title: "Prediction Intervals for Gradient Boosting Regression"
    url: "https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_quantile.html"
    type: documentation
    source: "scikit-learn"
    note: "Quantile loss for gradient boosting, and how to check the coverage of the intervals it gives."
  - title: "Forecasting: Principles and Practice, the Pythonic Way, chapter 5"
    url: "https://otexts.com/fpppy/05-toolbox.html"
    type: course
    source: "Hyndman, Athanasopoulos, Garza, Challu, Mergenthaler and Olivares"
    note: "Section 5.5 on distributional forecasts and prediction intervals, and 5.9 on scoring them."
videos:
  - youtubeId: "ZUK4zR0IeLU"
    title: "Prediction Intervals with Conformal Inference: An Intuitive Explanation"
    channel: "Rajistics - data science, AI, and machine learning"
quiz:
  - question: "The quantile models aim for an 80% interval but cover 59.1% of days. What is the most likely reason?"
    options:
      - "The models fit their training data closely, so their quantiles reflect training errors, which are smaller than errors on new days"
      - "Quantile loss is broken in scikit-learn"
      - "The interval is too wide"
    answer: 0
    explanation: "Quantile models learn the spread of training targets around their own fit. Out of sample, errors are larger, so the interval is too narrow. Conformal calibration fixes this by using real out-of-sample errors."
  - question: "What does split conformal need that quantile regression does not?"
    options:
      - "A set of real forecast errors on data the model was not trained on"
      - "A second model"
      - "Normally distributed errors"
    answer: 0
    explanation: "It takes the size of past out-of-sample errors and widens each new forecast by their 80th percentile. The backtest already produces those errors, so it costs almost nothing extra."
  - question: "Conformal coverage is 81.5% overall but 63% in the south. What does that tell you?"
    options:
      - "Errors in the south were larger in 2025 than in the recent past, so intervals built from the past were too narrow there"
      - "The south has fewer days"
      - "81.5% is wrong"
    answer: 0
    explanation: "Overall coverage can hide a region where intervals fail. In the south, the air-conditioner change made errors bigger than any earlier fold, which is exactly when intervals from past errors under-cover."
exercises:
  - title: "Calibrate each region separately"
    prompt: |
      Change the conformal step so that each region uses its own recent errors: the 80th percentile
      of relative errors from the same region in the 8 folds before each origin. Compare coverage
      and width with the shared version, overall and by region.
    hint: "Group the point forecasts by origin and region, and filter the error table by both."
    solution: |
      ```python
      import numpy as np
      import pandas as pd
      from data import load
      from features import FEATURES, make_features
      from gbm import gbm_backtest

      table = make_features(load())
      point = gbm_backtest(table, FEATURES)
      warmup = pd.date_range("2024-01-02", periods=12, freq="28D")
      errors = pd.concat([gbm_backtest(table, FEATURES, origins=warmup), point], ignore_index=True)
      errors["rel_error"] = (errors.demand_mwh - errors.forecast).abs() / errors.forecast
      folds = sorted(errors.origin.unique())

      parts = []
      for (origin, region), g in point.groupby(["origin", "region"]):
          k = folds.index(origin)
          recent = errors[errors.origin.isin(folds[max(0, k - 8):k]) & (errors.region == region)]
          q = np.quantile(recent.rel_error, 0.80)
          parts.append(g.assign(low=g.forecast * (1 - q), high=g.forecast * (1 + q)))
      r = pd.concat(parts)
      r["inside"] = (r.demand_mwh >= r.low) & (r.demand_mwh <= r.high)
      print(f"per-region conformal: coverage {r.inside.mean():.1%}  mean width {(r.high - r.low).mean():,.0f} MWh")
      print("by region:", ", ".join(f"{k} {v:.0%}" for k, v in r.groupby("region").inside.mean().items()))
      ```

      ```text title="output"
      per-region conformal: coverage 79.3%  mean width 271 MWh
      by region: east 85%, north 81%, south 69%, west 82%
      ```

      Overall coverage is now 79.3%, nearer the 80% target, and every region except the south is
      within about 5 points of it. The east, north and west get narrower intervals of their own,
      and the south a wider one, so the total width barely changes. The south improves from
      63% to 69% but is still short: per-region calibration fixes differences between regions, not a
      change over time. For that, the intervals need errors from after the change, which takes a few
      folds to collect. Module 6 shows how to notice the change sooner.
---

A forecast of 5,400 MWh is useful. A forecast of 5,400 MWh, probably between 5,250 and 5,550, is far more useful. The second tells the planners how much spare capacity to hold. This lesson builds 80% prediction intervals, a low and a high value that should contain the real demand on 8 days out of 10, in two ways.

## Two ways to build an interval

**Quantile regression** trains a model to predict a quantile directly. With `loss="quantile"` and `quantile=0.9`, gradient boosting minimises a loss that penalises under-forecasts nine times more than over-forecasts, so its predictions settle where 90% of training targets fall below them. Train one model for 0.1 and one for 0.9 and you have an interval.

**Split conformal prediction** starts from the point forecast and asks how big its errors have been on data it never saw. Take the 80th percentile of past absolute errors, here relative errors so they scale with the region, and widen each new forecast by that amount in both directions. If the future errors behave like the past ones, about 80% of them will fall inside. It needs no extra model, and it works with any forecasting method.

The video explains the conformal idea with pictures and is worth watching before the code.

```python title="intervals.py"
"""Forecast ranges, not just single numbers: quantile models and split conformal intervals."""
import numpy as np
import pandas as pd

from data import load
from features import FEATURES, make_features
from gbm import PARAMS, gbm_backtest

TARGET_COVERAGE = 0.80


def quantile_backtest(table, alpha):
    params = {**PARAMS, "loss": "quantile", "quantile": alpha}
    return gbm_backtest(table, FEATURES, "ratio", params)


def coverage_and_width(actual, low, high):
    inside = (actual >= low) & (actual <= high)
    return inside.mean(), np.mean(high - low)


def main():
    table = make_features(load())

    # 1. Quantile regression: one model for the 10th percentile and one for the 90th.
    point = gbm_backtest(table, FEATURES)
    low = quantile_backtest(table, 0.10).forecast.to_numpy()
    high = quantile_backtest(table, 0.90).forecast.to_numpy()
    cov, width = coverage_and_width(point.demand_mwh.to_numpy(), low, high)
    print(f"quantile models (10th to 90th):   coverage {cov:.1%}  mean width {width:,.0f} MWh")

    # 2. Split conformal: widen the point forecast by the size of recent real forecast errors.
    #    Errors from 2024 backtests seed it; each 2025 origin uses the errors of the 8 folds before it.
    warmup = pd.date_range("2024-01-02", periods=12, freq="28D")
    history = gbm_backtest(table, FEATURES, origins=warmup)
    errors = pd.concat([history, point], ignore_index=True)
    errors["rel_error"] = (errors.demand_mwh - errors.forecast).abs() / errors.forecast
    folds = sorted(errors.origin.unique())

    lows, highs = [], []
    for origin, g in point.groupby("origin"):
        k = folds.index(origin)
        recent = errors[errors.origin.isin(folds[max(0, k - 8):k])]
        q = np.quantile(recent.rel_error, TARGET_COVERAGE)
        lows.append(g.forecast * (1 - q)); highs.append(g.forecast * (1 + q))
    low_c, high_c = pd.concat(lows).to_numpy(), pd.concat(highs).to_numpy()
    cov, width = coverage_and_width(point.demand_mwh.to_numpy(), low_c, high_c)
    print(f"split conformal (80%, 8 folds):   coverage {cov:.1%}  mean width {width:,.0f} MWh")

    by_region = point.assign(inside=(point.demand_mwh >= low_c) & (point.demand_mwh <= high_c))
    print("conformal coverage by region:",
          ", ".join(f"{r} {v:.0%}" for r, v in by_region.groupby("region").inside.mean().items()))


if __name__ == "__main__":
    main()
```

The conformal part needs a supply of out-of-sample errors before the first 2025 origin. It gets them from 12 extra backtest origins in 2024. Each 2025 origin then uses the errors of the 8 folds before it, so the error pool moves forward with time and never includes the fold being forecast.

```bash title="terminal"
python intervals.py
```

```text title="output"
quantile models (10th to 90th):   coverage 59.1%  mean width 184 MWh
split conformal (80%, 8 folds):   coverage 81.5%  mean width 267 MWh
conformal coverage by region: east 91%, north 88%, south 63%, west 84%
```

## Reading the results

The quantile models cover only 59.1% of days, far short of 80%, with intervals 184 MWh wide on average. They are too narrow. A gradient-boosted model fits its training data closely, so the spread it learns is the spread of training errors, which is smaller than the spread of errors on new days. This is the most common failure of quantile models, and it is why coverage must always be checked on a backtest rather than trusted from the loss.

Split conformal covers 81.5% of days with intervals 267 MWh wide, about 5% of a typical day's demand. It is calibrated by construction: it uses real out-of-sample errors, so it inherits their size.

By region, though, the picture changes. The east and north are covered 91% and 88% of the time, more than needed, and the south only 63%. One error pool for all regions gives every region the same relative width. The south's errors are larger, especially after its air-conditioner change in May, so its intervals are too narrow, and the calmer regions' intervals are too wide. The overall 81.5% hides both problems. The exercise calibrates each region separately.

## Coverage and width together

An interval can always reach 100% coverage by being enormous, which is useless. So judge intervals on two numbers: coverage close to the target, and width as small as possible given that. Check both by region, by lead time and by season, because an average can be right while every group is wrong.

When coverage falls short in one group, look at why. In GridCast's south, it is because the world changed: errors after May 2025 are bigger than any errors in the folds the intervals were built from. Conformal prediction assumes the future errors resemble the recent past, and no calibration can fix a break in that assumption until enough new errors arrive. That is a monitoring problem, and module 6 returns to it.

## What the intervals are for

The interval width is a direct input to a business decision: how much reserve capacity to book for each day. If the company plans to the 90th percentile, too-narrow intervals mean it will be short on more than one day in ten. If they are too wide, it pays for reserve it rarely needs. Getting coverage right per region is worth more than shaving a few MWh off the point forecast's error.
