---
title: "Hierarchical forecasting"
type: handsOn
estimatedMinutes: 100
objectives:
  - "Explain why separately forecast series in a hierarchy do not add up"
  - "Produce coherent forecasts with bottom-up and top-down reconciliation"
  - "Compare reconciliation methods at every level of the hierarchy"
resources:
  - title: "Forecasting: Principles and Practice, chapter 11: Forecasting hierarchical and grouped time series"
    url: "https://otexts.com/fpp3/hierarchical-forecasting.html"
    type: course
    source: "Hyndman and Athanasopoulos"
    note: "Bottom-up, top-down, middle-out and optimal (MinT) reconciliation."
  - title: "Nixtla hierarchicalforecast"
    url: "https://github.com/Nixtla/hierarchicalforecast"
    type: repository
    source: "Nixtla"
    note: "A Python library with BottomUp, TopDown and MinTrace reconciliation for many series."
exercises:
  - title: "Optimal reconciliation by hand"
    prompt: |
      Implement OLS reconciliation for the three shops and the total. Build the summing
      matrix S (4 rows: total, A, B, C; 3 columns: A, B, C), stack the base forecasts into
      a 4 × 28 matrix Y, and compute the reconciled forecasts S (SᵀS)⁻¹ Sᵀ Y. Check that
      they add up and compare MASE at each level with bottom-up and top-down.
    hint: "S = np.array([[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]). Order the rows of Y the same way as S."
    solution: |
      ```python
      S = np.array([[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
      Y = base[["Total", "A", "B", "C"]].to_numpy().T          # 4 x 28
      P = np.linalg.inv(S.T @ S) @ S.T
      rec = S @ P @ Y
      assert np.allclose(rec[0], rec[1:].sum(axis=0))
      ```
      OLS reconciliation adjusts every series a little so that they add up, spreading the
      disagreement between the total and the sum of the shops across all four. On this
      window it scores MASE of about 1.05 for the total, 1.01 for A, 1.00 for B and 0.85
      for C: better than bottom-up for the total, best of all methods for B, but worse
      than the others for the small shop C, because OLS moves every series by a similar
      number of units, which is a large relative change for a small shop. MinT, which
      weights the adjustment by each series' error variance, is the usual best choice in
      practice and is what libraries such as hierarchicalforecast implement.
quiz:
  - question: "The shop forecasts add up to 20 units less than the separately forecast total. What is this called and why is it a problem?"
    options:
      - "Overfitting; the model is too complex"
      - "Incoherence; different teams would plan with numbers that contradict each other"
      - "Seasonality; it will cancel out"
    answer: 1
    explanation: "Coherent forecasts add up across the hierarchy, so the warehouse plan matches the shop plans."
  - question: "When is top-down reconciliation a good choice?"
    options:
      - "When the bottom-level series are very noisy and their shares of the total are stable"
      - "Always"
      - "When there is only one series"
    answer: 0
    explanation: "Aggregates are smoother and easier to forecast. Splitting a good total by stable shares can beat noisy bottom-level forecasts."
videos:
  - youtubeId: "lotzOJuwxYs"
    title: "Hierarchical Forecasting in Python | Nixtla"
    channel: "AI Council"
---

Businesses rarely need one forecast. They need sales per product, per shop, per region
and for the whole company, and those numbers must agree. If each series is forecast
separately, the shop forecasts will not add up to the company forecast, and the
warehouse, the shops and finance end up planning with contradicting numbers. Making
forecasts add up is called **reconciliation**.

## The hierarchy

Our hierarchy is small: three shops at the bottom and the chain total at the top. Real
hierarchies have more levels (product, category, shop, region) and often several
crossing ones (product by shop and product by channel), giving thousands of series. The
ideas are the same.

```python title="hierarchy.py"
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from make_sales import make_sales

warnings.filterwarnings("ignore")
H = 28
wide = make_sales().pivot(index="date", columns="shop", values="sales").asfreq("D")
wide = wide.interpolate(limit=10)[:"2025-11-30"]
wide["Total"] = wide[["A", "B", "C"]].sum(axis=1)
train, test = wide.iloc[:-H], wide.iloc[-H:]


def ets_forecast(s):
    return ETSModel(s, error="mul", trend="add", damped_trend=True, seasonal="mul",
                    seasonal_periods=7).fit(disp=False).forecast(H)


base = pd.DataFrame({c: ets_forecast(train[c]) for c in wide.columns})
shops = ["A", "B", "C"]
share = train[shops].iloc[-56:].sum() / train["Total"].iloc[-56:].sum()

methods = {
    "base (incoherent)": base,
    "bottom-up": base[shops].assign(Total=base[shops].sum(axis=1)),
    "top-down": pd.DataFrame({s: base["Total"] * share[s] for s in shops}).assign(Total=base["Total"]),
}
print("base forecasts add up?", np.allclose(base[shops].sum(axis=1), base["Total"]),
      "| gap on day 1: %.1f" % (base["Total"].iloc[0] - base[shops].iloc[0].sum()))
rows = {}
for name, f in methods.items():
    rows[name] = {c: np.mean(np.abs(test[c] - f[c])) /
                  np.mean(np.abs(train[c].values[7:] - train[c].values[:-7])) for c in wide.columns}
print(pd.DataFrame(rows).T.round(2))
```

The script forecasts each shop and the total separately with ETS(M,Ad,M), the **base
forecasts**. On the first forecast day the base total is about 20 units below the sum of
the shop forecasts, so they are incoherent.

## Two simple reconciliations

- **Bottom-up:** forecast each shop and add them up for the total. Nothing is lost at the
  bottom, but noise at the bottom adds up.
- **Top-down:** forecast the total and split it using each shop's share of sales over
  the last eight weeks. The total is smooth and easier to forecast, but the split
  assumes stable shares.

MASE on the 28-day holdout:

| method | A | B | C | Total |
|---|---|---|---|---|
| base (incoherent) | 1.08 | 1.03 | 0.70 | 1.01 |
| bottom-up | 1.08 | 1.03 | 0.70 | 1.16 |
| top-down | 0.90 | 1.02 | 0.70 | 1.01 |

On this window top-down is better: shop A improves from 1.08 to 0.90 and the total keeps
its base accuracy, while bottom-up makes the total worse (1.16) because the overshoot of
each shop's ETS forecast adds up. Remember the warning from module 5: one window is a
single sample, and top-down's advantage depends on shares staying stable. Shop B grows
faster than the others, so its share drifts upward, and a top-down split based on old
shares will slowly under-forecast it.

## Optimal reconciliation

Bottom-up and top-down each use one level and ignore the rest. **Optimal reconciliation**
uses all base forecasts and adjusts them as little as possible to make them add up. The
OLS version (the exercise) treats every series equally. **MinT** (minimum trace) weights
each series by how reliable its forecasts have been, so a noisy shop is adjusted more
than a smooth total. In comparisons across many datasets, MinT is usually as good as or
better than the best of bottom-up and top-down, and it is what Nixtla's
`hierarchicalforecast` and the fable package in R provide.

## Coherence in the numbers people see

Reconciliation is not only about accuracy. When a shop manager sees a forecast of 300
units and the regional manager sees a total that implies 280 for that shop, trust in the
whole forecast suffers, and people start overriding it by hand. Coherent forecasts let
every team read the same story at their own level of detail. That is why many companies
accept a small loss of accuracy at one level in exchange for numbers that add up
everywhere.

## Practical choices

- With a few series and good data at the bottom, bottom-up is simple and transparent.
- With noisy bottom-level series and stable mixes, top-down or middle-out work well.
- With many series and the need to be accurate at every level, use MinT through a
  library, and backtest it like any other method.
- Global models (module 4) and reconciliation combine well: forecast every bottom series
  with one global model, then reconcile.

### Key takeaways

- Separately forecast series in a hierarchy do not add up.
- Bottom-up sums the bottom; top-down splits the top by historical shares.
- Optimal reconciliation (OLS, MinT) uses every level and is usually the most accurate.
- Choose the method with a backtest at every level you report.
