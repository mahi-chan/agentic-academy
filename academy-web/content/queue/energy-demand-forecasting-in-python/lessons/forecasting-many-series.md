---
title: "Forecasting many series"
type: handsOn
estimatedMinutes: 40
objectives:
  - "Compare one global model for all regions with one model per region"
  - "Forecast the company total bottom-up and directly, and explain the difference"
  - "Know when hierarchical reconciliation is needed"
resources:
  - title: "Forecasting: Principles and Practice, the Pythonic Way, chapter 11"
    url: "https://otexts.com/fpppy/11-hierarchical-forecasting.html"
    type: course
    source: "Hyndman, Athanasopoulos, Garza, Challu, Mergenthaler and Olivares"
    note: "Bottom-up, top-down and reconciled forecasts for series that add up."
  - title: "Kaggle forecasting competitions: An overlooked learning opportunity"
    url: "https://arxiv.org/abs/2009.07701"
    type: paper
    source: "Bojer and Meldgaard, 2020"
    note: "Global models trained across many series were a common thread among the winners."
videos:
  - youtubeId: "lotzOJuwxYs"
    title: "Hierarchical Forecasting in Python | Nixtla"
    channel: "AI Council"
quiz:
  - question: "Why does one global model beat four separate models in every region?"
    options:
      - "It learns patterns shared by all regions from four times as much data"
      - "It uses temperature"
      - "It has more trees"
    answer: 0
    explanation: "The weekly pattern, holiday effect and yearly shape are similar across regions. A global model learns them once from all rows, and region_code lets it keep the differences."
  - question: "The total's error (2.21%) is smaller than the regions' error (3.31%). Why?"
    options:
      - "Errors in different regions partly cancel when they are added up"
      - "The total is easier to measure"
      - "The total uses a better model"
    answer: 0
    explanation: "When one region is over-forecast and another under-forecast, the total is closer than either. Aggregates are almost always easier to forecast in percentage terms."
  - question: "When do you need reconciliation rather than plain bottom-up?"
    options:
      - "When forecasts are made separately at several levels and must add up, and each level has information the others lack"
      - "Always"
      - "Only for monthly data"
    answer: 0
    explanation: "Bottom-up adds up by construction. If you also forecast the total directly, the two will disagree, and reconciliation combines them into one consistent set."
exercises:
  - title: "Where does the global model help most?"
    prompt: |
      Print the MAPE of the global model and of the per-region models for each region separately.
      Which region gains most from the global model, and why might that be?
    hint: "Run both backtests from many_series.py and compute mape on each region's rows."
    solution: |
      ```python
      import pandas as pd
      from data import load
      from gbm import gbm_backtest
      from features import make_features
      from many_series import HONEST
      from metrics import mape

      df = load()
      table = make_features(df)
      g = gbm_backtest(table, HONEST)
      l = pd.concat([gbm_backtest(table[table.region == r], [f for f in HONEST if f != "region_code"])
                     for r in sorted(df.region.unique())])
      for r in sorted(df.region.unique()):
          a, b = g[g.region == r], l[l.region == r]
          print(f"{r:<6} global {mape(a.demand_mwh, a.forecast):.2f}%  per region {mape(b.demand_mwh, b.forecast):.2f}%")
      ```

      ```text title="output"
      east   global 2.72%  per region 3.51%
      north  global 2.61%  per region 2.77%
      south  global 5.30%  per region 5.92%
      west   global 2.62%  per region 2.90%
      ```

      Every region does better with the global model. The east gains most, from 3.51% to 2.72%. A
      single region has only about 730 complete training rows at the first origin, which is little
      for 400 trees with 31 leaves; the pooled model has about 2,900. The south is the hardest
      region either way, because of its 2025 change, and pooling cannot fix a change that only
      happened in one region.
---

GridCast forecasts four regions. A retailer might forecast 50,000 products in 1,000 stores, and a cloud provider every server in every data centre. As the number of series grows, two questions come up: should each series have its own model, and how do forecasts at different levels, such as regions and the company total, fit together?

## One model or many

Statistical models such as ETS are local: one model per series, each learning only from its own history. Gradient boosting can be global: one model trained on rows from every series, with a feature that says which series a row belongs to.

```python title="many_series.py"
"""Forecasting many related series: one model per region or one for all, and adding up to a total."""
import pandas as pd

from data import load
from features import FEATURES, make_features
from gbm import gbm_backtest, summarise
from metrics import mape

HONEST = [f for f in FEATURES if f not in ("temp_c", "cooling", "heating")]  # nothing we would not know


def main():
    df = load()
    table = make_features(df)

    global_bt = gbm_backtest(table, HONEST)
    summarise("one global model", global_bt, df)
    local = [gbm_backtest(table[table.region == r], [f for f in HONEST if f != "region_code"])
             for r in sorted(df.region.unique())]
    local_bt = pd.concat(local, ignore_index=True)
    summarise("one model per region", local_bt, df)

    # The grid operator also needs the total. Add the regions up, or forecast the total directly?
    total = df.groupby("date", as_index=False).agg(demand_mwh=("demand_mwh", "sum"),
                                                  temp_c=("temp_c", "mean"), holiday=("holiday", "first"))
    total_table = make_features(total.assign(region="total"))
    direct = gbm_backtest(total_table, [f for f in HONEST if f != "region_code"])
    bottom_up = global_bt.groupby(["origin", "date"], as_index=False)[["demand_mwh", "forecast"]].sum()
    print(f"\ntotal demand, MAPE: bottom-up from the global model {mape(bottom_up.demand_mwh, bottom_up.forecast):.2f}%"
          f"  direct model on the total {mape(direct.demand_mwh, direct.forecast):.2f}%")
    region_mape = mape(global_bt.demand_mwh, global_bt.forecast)
    print(f"for comparison, MAPE across the four regions: {region_mape:.2f}%")


if __name__ == "__main__":
    main()
```

The script uses only honest features: no temperature, since module 5 showed real temperatures are not available at forecast time. It trains the global model from module 4 and, for comparison, four separate models without region_code.

```bash title="terminal"
python many_series.py
```

```text title="output"
one global model               MAE  156.4  MAPE  3.31%  MASE 0.979
one model per region           MAE  176.6  MAPE  3.77%  MASE 1.105

total demand, MAPE: bottom-up from the global model 2.21%  direct model on the total 2.39%
for comparison, MAPE across the four regions: 3.31%
```

The global model wins clearly: MAPE 3.31% against 3.77%. The regions share most of their structure. The weekly shape, the holiday dip and the relation between recent level and next week's demand are much the same everywhere, and a global model learns them from four times as many rows. Where regions differ, as with the south's strong summer, region_code lets the trees split them apart. The exercise shows that every region gains.

Global models are the usual choice for large collections of related series, and in forecasting competitions over the past decade they have often beaten collections of local models. They have costs: one bad region in the training data can affect the others, and the model must be retrained as a whole. When series are unrelated, such as a power company's demand and its share price, there is nothing to share and local models are better.

## Adding up to the total

The grid operator also needs the company total, which is the sum of the four regions. There are two simple ways to get it.

- **Bottom-up:** forecast each region and add the forecasts. The total always matches the regions.
- **Direct:** build the same features for the total series and train a model on it.

Bottom-up wins here, 2.21% against 2.39%. The regional models see more detail, such as the south's summer peak arriving at a different time from the north's winter peak, and the sum keeps that detail. The direct model sees only the blurred total.

Notice also that both totals are much more accurate than the regions, 2.21% against 3.31%. Errors in different regions partly cancel: on a day when the east is over-forecast and the west under-forecast, the total is close. This is true of almost any aggregate. A forecast for the whole company is easier than one for a region, which is easier than one for a substation.

## Reconciliation

Bottom-up is one answer to a general problem. Organisations forecast at several levels: substation, region and company; product, category and store. Forecasts made separately at each level will not add up, which causes confusion when the regional plans and the national plan disagree.

Reconciliation methods take forecasts at every level and adjust them so they add up while losing as little accuracy as possible. Bottom-up is the simplest, using only the bottom level. Top-down splits a total forecast by historical shares. Optimal reconciliation methods, such as MinT, combine all levels using the error correlations between them. Chapter 11 of the Pythonic forecasting book explains them, and the video shows them in Python with a library built for it.

For GridCast, with four regions and one total, bottom-up from a good global model is enough, and it is the default worth trying first. Reconciliation earns its complexity when there are many levels and the upper levels have information the bottom lacks, for example a national event that is visible in the total but too small to see in any single region.
