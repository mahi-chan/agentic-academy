---
title: "Trend, seasonality and stationarity"
type: handsOn
estimatedMinutes: 40
objectives:
  - "Split a daily series into trend, weekly and yearly parts with STL"
  - "Test for stationarity with the augmented Dickey-Fuller test and remove seasonality by differencing"
  - "Read an autocorrelation function and connect each peak to a pattern in the data"
resources:
  - title: "Forecasting: Principles and Practice, the Pythonic Way, chapter 3"
    url: "https://otexts.com/fpppy/03-decomposition.html"
    type: course
    source: "Hyndman, Athanasopoulos, Garza, Challu, Mergenthaler and Olivares"
    note: "Section 3.6 explains STL decomposition."
  - title: "statsmodels.tsa.seasonal.STL"
    url: "https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.STL.html"
    type: documentation
    source: "statsmodels"
    note: "The decomposition used in decompose.py, including the robust option."
  - title: "statsmodels.tsa.stattools.adfuller"
    url: "https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html"
    type: documentation
    source: "statsmodels"
    note: "The augmented Dickey-Fuller test and its result object."
  - title: "statsmodels.tsa.stattools.acf"
    url: "https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.acf.html"
    type: documentation
    source: "statsmodels"
    note: "The autocorrelation function printed at the end of the script."
videos:
  - youtubeId: "tjfqfDAqtR4"
    title: "Full Time Series Example : Time Series Talk"
    channel: "ritvikmath"
quiz:
  - question: "The autocorrelation at lag 7 is 0.86 but at lag 2 it is -0.09. What does that say?"
    options:
      - "Demand is much more like the same weekday last week than like two days ago"
      - "Demand has no pattern"
      - "The series is stationary"
    answer: 0
    explanation: "Two days ago is often a different kind of day, for example a Saturday before a Monday. Seven days ago is always the same kind of day, which is why seasonal naive works."
  - question: "Why does decompose.py run STL twice, first with period 7 and then with period 365 on the trend?"
    options:
      - "STL handles one seasonal period at a time, and daily demand has two"
      - "To make it faster"
      - "Because the first result is always wrong"
    answer: 0
    explanation: "The weekly fit separates the weekly pattern. What it calls trend still contains the yearly swing, so a second fit with period 365 splits that into a smooth trend and a yearly pattern."
  - question: "Why do ARIMA models usually need a stationary series?"
    options:
      - "They assume the mean and the correlation between days stay the same over time"
      - "Stationary series are shorter"
      - "Non-stationary series cannot be plotted"
    answer: 0
    explanation: "An ARMA model describes how today relates to recent days with fixed coefficients. That only makes sense if the relationship does not drift. Differencing removes trend and seasonality so that it holds."
exercises:
  - title: "North and south have different years"
    prompt: |
      Run the two-step STL for the north and the south and print the yearly pattern by month as a
      percentage of each region's mean demand. How do the two years differ, and why?
    hint: "Divide the monthly mean of the yearly component by s.mean() and multiply by 100."
    solution: |
      ```python
      from statsmodels.tsa.seasonal import STL
      from data import TRAIN_END, load, series

      df = load()
      for region in ("north", "south"):
          s = series(df, region)[:TRAIN_END]
          weekly = STL(s, period=7, robust=True).fit()
          yearly = STL(weekly.trend, period=365, robust=True).fit()
          month = yearly.seasonal.groupby(s.index.month).mean() / s.mean() * 100
          print(f"{region:<6}", " ".join(f"{m}:{v:+.1f}" for m, v in month.items()))
      ```

      ```text title="output"
      north  1:+2.6 2:-0.6 3:-1.8 4:-2.3 5:+0.3 6:+1.2 7:-0.7 8:-3.0 9:-1.8 10:+1.0 11:+3.0 12:+3.2
      south  1:-4.2 2:-3.1 3:-1.6 4:-0.1 5:+5.2 6:+10.6 7:+5.7 8:+1.1 9:-2.8 10:-2.8 11:-3.7 12:-4.1
      ```

      The north has two peaks, winter (heating) and June (some cooling), and dips in the mild months
      of April and August. The south barely heats; its year is one big summer peak, over 10% above its
      mean in June. That is why a single "yearly pattern" fixed for all regions would be wrong, and why
      the gradient-boosted model in module 4 gets the region as a feature.
---

Before fitting statistical models, look inside the series. This lesson breaks north's demand into its parts, tests whether it is stationary and reads its autocorrelation. The point is not the numbers themselves but what they tell you to model.

## Decomposition with STL

STL, seasonal and trend decomposition using LOESS, splits a series into a trend, a seasonal part and a remainder. LOESS is a local smoother: it fits a small weighted regression around each point, which makes STL flexible enough to follow a trend that bends and a seasonal pattern that changes slowly. `robust=True` stops a few extreme days, such as holidays, from distorting the fit.

STL handles one seasonal period at a time. Daily demand has two, weekly and yearly, so decompose.py runs it twice. The first fit, with period 7, separates the weekly pattern. Its trend still swings over the year, so the second fit runs STL with period 365 on that trend to split it into a smooth trend and a yearly pattern.

```python title="decompose.py"
"""Look inside one series: trend, weekly and yearly patterns, stationarity and autocorrelation."""
import numpy as np
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller

from data import TRAIN_END, load, series


def main():
    df = load()
    s = series(df, "north")[:TRAIN_END]

    weekly = STL(s, period=7, robust=True).fit()
    yearly = STL(weekly.trend, period=365, robust=True).fit()
    by_day = weekly.seasonal.groupby(s.index.day_of_week).mean()
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    print("weekly pattern (MWh above or below the trend):")
    print("  " + "  ".join(f"{n} {v:+.0f}" for n, v in zip(names, by_day)))
    month = yearly.seasonal.groupby(s.index.month).mean()
    print("yearly pattern by month (MWh):")
    print("  " + "  ".join(f"{m} {v:+.0f}" for m, v in month.items()))
    tr = yearly.trend
    print(f"trend: {tr.iloc[0]:,.0f} on {tr.index[0].date()} to {tr.iloc[-1]:,.0f} on {tr.index[-1].date()}")
    resid = s - weekly.seasonal - yearly.seasonal - yearly.trend
    share = 1 - resid.var() / s.var()
    print(f"trend + weekly + yearly explain {share:.1%} of the variance")

    print("\nstationarity (augmented Dickey-Fuller, p < 0.05 suggests stationary):")
    for name, x in [("demand", s), ("after a weekly difference", s.diff(7)),
                    ("weekly then daily difference", s.diff(7).diff())]:
        p = adfuller(x.dropna(), autolag="AIC", result_object=True).pvalue
        print(f"  {name:<30} p = {p:.3f}")

    r = acf(s, nlags=371)
    print("\nautocorrelation of demand at lag:")
    print("  " + "  ".join(f"{k}: {r[k]:.2f}" for k in (1, 2, 7, 14, 30, 182, 364)))


if __name__ == "__main__":
    main()
```

```bash title="terminal"
python decompose.py
```

```text title="output"
weekly pattern (MWh above or below the trend):
  Mon +277  Tue +337  Wed +314  Thu +253  Fri +86  Sat -550  Sun -716
yearly pattern by month (MWh):
  1 +142  2 -32  3 -96  4 -123  5 +17  6 +67  7 -38  8 -163  9 -95  10 +51  11 +160  12 +172
trend: 5,190 on 2022-01-01 to 5,587 on 2024-12-31
trend + weekly + yearly explain 89.2% of the variance

stationarity (augmented Dickey-Fuller, p < 0.05 suggests stationary):
  demand                         p = 0.095
  after a weekly difference      p = 0.000
  weekly then daily difference   p = 0.000

autocorrelation of demand at lag:
  1: 0.46  2: -0.09  7: 0.86  14: 0.83  30: -0.16  182: 0.67  364: 0.53
```

## What the parts say

The weekly pattern is large. Weekdays sit about 250 to 340 MWh above the trend and Sunday sits 716 below it, a swing of about 1,050 MWh, or 20% of the north's demand. Friday is a little lower than other weekdays. This is the pattern every baseline in the last lesson copied.

The yearly pattern is smaller and has two peaks: winter, when homes heat, and June, when the hottest days need cooling. April and August are the mild lows. The trend rises from 5,190 to 5,587 MWh over three years, about 2.5% a year, a little above the 2% growth in the data script. The ends of an STL trend are the least certain part of it, so read the slope roughly.

Together the three parts explain 89.2% of the variance. The remaining 10.8% is weather that differs from the average for the time of year, holidays and noise. A model that only knows the calendar can never explain that part. Temperature can explain much of it, which is a strong hint for module 4.

## Stationarity

A series is stationary when its mean, variance and correlation between days do not change over time. Demand with a trend and seasonal patterns is not stationary: its mean depends on the day of the week and the month. Many classical models, ARIMA above all, assume stationarity, because they describe today as a fixed combination of recent days and recent errors.

The augmented Dickey-Fuller test checks for a unit root, a kind of non-stationarity where shocks never fade. A small p-value, below 0.05, suggests the series is stationary. Raw demand gives 0.095, so the test cannot rule out a unit root. After a weekly difference, demand today minus demand a week ago, the p-value drops to 0.000. A second, daily difference also gives 0.000 and is not needed.

Differencing is how ARIMA removes patterns: the weekly difference removes the weekly pattern and most of the trend in one step. That is the "1" in the seasonal part of the SARIMA(1,0,1)(1,1,1)7 model you fit in the next lesson.

Read the test with care. The ADF test answers one narrow question and is sensitive to its settings. Use it together with a plot and the autocorrelation, not as a final verdict.

## Autocorrelation

The autocorrelation at lag k is the correlation between the series and itself k days earlier. Its peaks show which past days are most like today.

- **Lag 1: 0.46.** Yesterday tells you something, mostly because the noise and the weather persist.
- **Lag 2: -0.09.** Two days ago is often a different kind of day. Monday's two-days-ago is a Saturday.
- **Lags 7 and 14: 0.86 and 0.83.** The same weekday one and two weeks ago is very similar.
- **Lag 30: -0.16.** A month ago is a different weekday.
- **Lag 182: 0.67.** Half a year ago is the other peak season, and the same weekday, since 182 days is exactly 26 weeks.
- **Lag 364: 0.53.** The same weekday last year, weaker because the weather was different.

That list is almost a feature list. In module 4, you give the gradient-boosted model lags of 14, 21, 28, 35 and 364 days. Lag 1 would be useful too, but you will see why a 14-day forecast cannot use it.

## The video

The video walks through a complete example: plotting, removing trend and seasonality, checking stationarity and the autocorrelation, and picking a model from them. It is the same sequence as this lesson, on a different series, and it is a good way to check that the reasoning carries over.
