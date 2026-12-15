---
title: "Decomposition with STL and MSTL"
type: handsOn
estimatedMinutes: 100
objectives:
  - "Decompose a series into trend, seasonal and remainder components with STL"
  - "Handle several seasonal periods at once with MSTL"
  - "Quantify the strength of trend and seasonality and spot unusual days in the remainder"
resources:
  - title: "Forecasting: Principles and Practice, chapter 3: Time series decomposition"
    url: "https://otexts.com/fpp3/decomposition.html"
    type: course
    source: "Hyndman and Athanasopoulos"
    note: "STL explained, plus the strength of trend and seasonality measures used here."
  - title: "Multiple Seasonal-Trend decomposition using LOESS (MSTL)"
    url: "https://www.statsmodels.org/stable/examples/notebooks/generated/mstl_decomposition.html"
    type: documentation
    source: "statsmodels"
    note: "Worked example of MSTL on electricity demand with daily and weekly cycles."
exercises:
  - title: "Decompose every shop"
    prompt: |
      Run MSTL on the log sales of shops B and C (fill shop B's gap first). Compare the
      strength of weekly and yearly seasonality across the three shops and the trend growth
      per year. Which shop grows fastest? Does the weekly pattern differ between shops?
    hint: "Wrap the decomposition and strength calculation in a function that takes a series and returns a dictionary, then build a DataFrame of results."
    solution: |
      ```python
      def summarise(s):
          y = np.log(s.interpolate(limit=10))
          m = MSTL(y, periods=(7, 365)).fit()
          trend = np.exp(m.trend)
          return {"weekly": strength(m.resid, m.seasonal["seasonal_7"]),
                  "yearly": strength(m.resid, m.seasonal["seasonal_365"]),
                  "growth %": 100 * (trend.iloc[-1] / trend.iloc[-366] - 1)}
      print(pd.DataFrame({s: summarise(wide[s]) for s in "ABC"}).round(2))
      ```
      Shop B grows fastest (its simulated growth rate is the highest, about 18% a year)
      and shop C barely grows. The weekly multipliers are almost identical across shops
      because the simulator uses one weekly profile, while the strength measures differ
      a little because the noise is relatively larger in the smaller shop C.
quiz:
  - question: "Why decompose log sales instead of raw sales here?"
    options:
      - "Logs make the series shorter"
      - "The seasonal swing grows with the level, so the pattern is multiplicative; logs turn it into an additive one that STL handles"
      - "STL only accepts positive numbers"
    answer: 1
    explanation: "STL assumes additive components. If seasonal peaks grow with the trend, a log transform makes them constant in size."
  - question: "What does MSTL add over STL?"
    options:
      - "It removes the trend"
      - "It estimates several seasonal components with different periods, such as weekly and yearly"
      - "It forecasts automatically"
    answer: 1
    explanation: "Daily data often has weekly and yearly cycles. MSTL extracts each one in turn instead of forcing one period."
videos:
  - youtubeId: "1NXryMoU7Ho"
    title: "Robust Anomaly Detection + Seasonal-Trend Decomposition : Time Series Talk"
    channel: "ritvikmath"
---

Before choosing a model, it helps to know what the series is made of. Decomposition
splits a series into a slowly changing **trend**, repeating **seasonal** patterns and a
**remainder** of everything else. The size of each part tells you what a model must
capture, and the remainder is where outliers and surprises show up.

## Additive or multiplicative

An additive decomposition says sales = trend + seasonal + remainder. A multiplicative one
says sales = trend × seasonal × remainder. In shop A, Saturday is about 30% above an
average day whether sales are 150 or 400 a day, so the pattern is multiplicative. Taking
logs turns multiplication into addition, which is why the code decomposes `np.log(sales)`
and converts the seasonal component back with `np.exp` to read it as multipliers.

## STL and MSTL

STL (Seasonal and Trend decomposition using LOESS) fits the seasonal and trend parts with
local regressions. It is robust to outliers when you pass `robust=True`, and it lets the
seasonal pattern change slowly over time. Its limitation is one seasonal period. Daily
retail data has at least two: a weekly cycle and a yearly cycle. MSTL extends STL by
extracting several seasonal components one after another.

```python title="decompose.py"
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL, MSTL
from make_sales import make_sales

wide = make_sales().pivot(index="date", columns="shop", values="sales").asfreq("D")
y = np.log(wide["A"])            # multiplicative seasonality becomes additive

stl = STL(y, period=7, robust=True).fit()
mstl = MSTL(y, periods=(7, 365)).fit()


def strength(remainder, component):
    """Hyndman's strength measure: 0 = none, 1 = very strong."""
    return max(0.0, 1 - np.var(remainder) / np.var(remainder + component))


print("STL weekly strength:", round(strength(stl.resid, stl.seasonal), 2))
print("STL trend strength: ", round(strength(stl.resid, stl.trend), 2))
print("MSTL components:", list(mstl.seasonal.columns))
print("MSTL weekly strength:", round(strength(mstl.resid, mstl.seasonal["seasonal_7"]), 2))
print("MSTL yearly strength:", round(strength(mstl.resid, mstl.seasonal["seasonal_365"]), 2))

weekly_pattern = np.exp(mstl.seasonal["seasonal_7"].groupby(y.index.day_of_week).mean())
print("weekly multipliers Mon..Sun:", weekly_pattern.round(2).tolist())

trend = np.exp(mstl.trend)
print("trend growth per year: %.1f%%" % (100 * (trend.iloc[-1] / trend.iloc[-366] - 1)))
big = mstl.resid[np.abs(mstl.resid) > 3 * mstl.resid.std()]
print("large residuals:", len(big), "first few:", [d.date().isoformat() for d in big.index[:4]])
```

## Measuring strength

The strength of a component compares the variance of the remainder with the variance of
the remainder plus that component: strength = max(0, 1 − Var(R) / Var(S + R)). A value
near 0 means the component is weak relative to the noise; a value near 1 means it
dominates. The output shows:

- With STL and only a weekly period, weekly strength is about 0.52 and trend strength
  about 0.57. The yearly cycle has nowhere to go, so it is smeared into the trend.
- With MSTL and periods of 7 and 365, weekly strength rises to about 0.66 and yearly
  strength is about 0.71. Separating the yearly cycle gives a much cleaner picture.

The weekly multipliers from Monday to Sunday come out as roughly 0.90, 0.84, 0.89, 0.96,
1.11, 1.32 and 1.06, very close to the values the simulator uses. That is a useful sanity
check: decomposition recovered the pattern we built in. With real data you do not know
the truth, so compare the multipliers with what the business tells you ("Saturdays are
our biggest day") before trusting them.

## Trend and outliers

The trend component, converted back from logs, grows by about 11.5% over the last year.
The remainder contains eight days more than three standard deviations from zero. Some of
these are promotion days, which the decomposition knows nothing about; a model with a
promotion flag will explain them. Others are pure noise. In real projects, list the large
residuals and ask what happened: a storm, a system outage or a competitor's opening are
all things a forecaster wants to know.

## What decomposition tells the modeller

From this lesson you know that the series needs a multiplicative weekly pattern, a
yearly cycle and a growing trend, and that promotions explain some of the spikes. That
shopping list rules out some models. Plain Holt-Winters with a seven-day season will miss
the yearly cycle, and a model without a promotion input will treat every promotion as a
surprise. Module 3 shows how SARIMAX can take Fourier terms for the yearly cycle and
promotion flags as inputs, which is why it will win the backtest in module 5.

Decomposition can also be a forecasting method in its own right: forecast the seasonally
adjusted series with a simple model and add the seasonal components back. It is a strong
baseline when the seasonal pattern is stable.

### Key takeaways

- Decompose log sales when seasonal swings grow with the level.
- Use MSTL for daily data with weekly and yearly cycles.
- Strength measures turn plots into numbers you can compare across series.
- Inspect large remainders: they are either missing inputs or genuine surprises.
