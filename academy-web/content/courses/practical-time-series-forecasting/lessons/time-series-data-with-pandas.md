---
title: "Time series data with pandas"
type: handsOn
estimatedMinutes: 100
objectives:
  - "Generate the course dataset and describe its columns and quirks"
  - "Build a complete daily index with asfreq and repair short gaps"
  - "Resample to weekly and monthly totals and create rolling features that use only past values"
resources:
  - title: "pandas time series user guide"
    url: "https://pandas.pydata.org/docs/user_guide/timeseries.html"
    type: documentation
    source: "pandas"
    note: "date_range, asfreq, resample, shift and rolling in one place."
  - title: "Forecasting: Principles and Practice, chapter 2: Time series graphics"
    url: "https://otexts.com/fpp3/graphics.html"
    type: course
    source: "Hyndman and Athanasopoulos"
    note: "What to look for in time plots, seasonal plots and lag plots."
exercises:
  - title: "Find the problems before the model does"
    prompt: |
      Using the generated data, answer three questions with code: (1) Which shop has
      missing days and how many? (2) Which day of the week sells the most in each shop,
      and by how much more than Monday? (3) What happens to December 20 to 24 each year?
      Then plot weekly totals for each shop on one chart.
    hint: "Pivot to one column per shop, call asfreq('D') and count NaN values. Group by index.day_of_week for the weekly pattern and by month and day for the holiday window."
    solution: |
      ```python
      wide = make_sales().pivot(index="date", columns="shop", values="sales").asfreq("D")
      print(wide.isna().sum())                       # shop B: 7 missing days in March 2024
      dow = wide.groupby(wide.index.day_of_week).mean()
      print((dow.loc[5] / dow.loc[0]).round(2))      # Saturday is about 50% above Monday
      xmas = wide[(wide.index.month == 12) & wide.index.day.isin(range(20, 25))]
      print(xmas.groupby(xmas.index.year).mean().round(0))
      wide.resample("W-SUN").sum().plot()
      ```
      Shop B has seven missing days (4 to 10 March 2024). Saturday is the busiest day in
      every shop. Sales in the five days before Christmas run roughly 65 to 70% above the
      surrounding December days, which a model needs to know about through a holiday flag.
quiz:
  - question: "Why call asfreq('D') on a daily series before building lag features?"
    options:
      - "It makes missing dates appear as rows, so shift(7) really means seven days earlier"
      - "It converts the sales column to floats"
      - "It sorts the index alphabetically"
    answer: 0
    explanation: "Without a complete calendar, shift counts rows, not days. A missing week would make 'lag 7' point to the wrong date."
  - question: "Which rolling feature is safe to use when predicting today's sales?"
    options:
      - "sales.rolling(28).mean()"
      - "sales.shift(1).rolling(28).mean()"
      - "sales.rolling(28, center=True).mean()"
    answer: 1
    explanation: "A plain rolling mean includes today's value, and a centred one includes future values. Shifting first keeps only the past."
videos:
  - youtubeId: "jyNjMLnT2t4"
    title: "Tutorial: Python Pandas For Time Series Analysis"
    channel: "Quantitative Sciences"
---

Every forecasting project starts with the same unglamorous work: getting the dates right.
A model can only learn from the calendar you give it, and many forecasting bugs come from
a missing day, a duplicated timestamp or a feature that quietly peeks into the future.
In this lesson you generate the dataset used throughout the course and learn the pandas
tools that make time series work safe.

## The course dataset

Real retail data is rarely shareable, so the course uses a simulator that behaves like
a small chain of three shops over four years (2022 to 2025). It is deliberately
realistic: sales grow over time, there is a strong weekly pattern (Saturdays are busiest),
a yearly cycle (summer is high and late autumn is low), random promotions that lift sales
by about 25%, a pre-Christmas rush and noise that is larger on busy days. Shop B is also
missing a week of records, the kind of problem a till outage leaves behind.

```python title="make_sales.py"
"""Simulate four years of daily sales for three shops."""
import numpy as np
import pandas as pd


def make_sales(start="2022-01-01", end="2025-12-31", seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    t = np.arange(len(dates))
    doy = dates.day_of_year.to_numpy()
    dow = dates.day_of_week.to_numpy()          # Monday = 0
    weekly = np.array([0.90, 0.85, 0.88, 0.95, 1.10, 1.30, 1.02])[dow]
    yearly = 1 + 0.15 * np.sin(2 * np.pi * (doy - 80) / 365.25)
    holiday = ((dates.month == 12) & (dates.day >= 20) & (dates.day <= 24)).astype(int)
    frames = []
    for shop, base, growth in [("A", 200, 0.00030), ("B", 120, 0.00045), ("C", 60, 0.00010)]:
        promo = (rng.random(len(dates)) < 0.08).astype(int)
        level = base * np.exp(growth * t)
        mean = level * weekly * yearly * (1 + 0.25 * promo) * (1 + 0.6 * holiday)
        sales = rng.poisson(mean * rng.gamma(40, 1 / 40, len(dates)))
        frames.append(pd.DataFrame({"date": dates, "shop": shop, "sales": sales,
                                    "promo": promo, "holiday": holiday}))
    df = pd.concat(frames, ignore_index=True)
    # a realistic data problem: a week of missing records for shop B
    gap = (df.shop == "B") & df.date.between("2024-03-04", "2024-03-10")
    return df[~gap].reset_index(drop=True)


if __name__ == "__main__":
    df = make_sales()
    print(df.head())
    print(df.groupby("shop").sales.describe().round(1))
```

The data comes back in long format, one row per shop per day, which is how most databases
store it. Long format is convenient for global models (module 4), while wide format, one
column per shop, is convenient for plotting and for classical models that handle one
series at a time. `pivot` and `melt` switch between the two.

## A complete calendar

The first thing to check is whether every day is present. `asfreq("D")` reindexes the
series to a complete daily calendar and inserts `NaN` wherever a date is missing. This
matters because `shift(7)` counts rows, not days: on an incomplete index, "the value seven
days ago" silently becomes "the value seven rows ago".

```python title="explore.py"
import pandas as pd
from make_sales import make_sales

df = make_sales()
wide = df.pivot(index="date", columns="shop", values="sales")
print("rows per shop:", df.groupby("shop").size().to_dict())

wide = wide.asfreq("D")                      # make the calendar explicit
print("missing days:", wide.isna().sum().to_dict())
wide["B"] = wide["B"].interpolate(limit=10)  # fill the short gap

weekly = wide.resample("W-SUN").sum()
monthly = wide.resample("MS").sum()
print(monthly.head(3))
print("Saturday share of week, shop A:",
      round(wide["A"].groupby(wide.index.day_of_week).mean().iloc[5] /
            wide["A"].groupby(wide.index.day_of_week).mean().sum(), 3))

a = wide["A"]
features = pd.DataFrame({
    "sales": a,
    "lag_7": a.shift(7),
    "roll_28": a.shift(1).rolling(28).mean(),   # only past values
})
print(features.dropna().head(3))
print("year-on-year growth, shop A:",
      (a.resample("YE").sum().pct_change() * 100).round(1).dropna().to_dict())
```

The output shows 1,461 days for shops A and C and 1,454 for shop B, so seven days are
missing. After `asfreq` they appear as `NaN`, and a linear interpolation with a limit of
ten days fills them. The limit is a safety net: if a future data load is missing a month,
you want the pipeline to fail loudly rather than invent a month of sales.

Interpolation is one choice among several. For a short gap in a smooth series it is fine.
For a gap during a promotion, or for a closure where sales really were zero, it would be
wrong. Always ask the business what happened before you repair data.

## Resampling and seasonality at a glance

`resample("W-SUN").sum()` gives weekly totals ending on Sunday, and `resample("MS")` gives
monthly totals labelled by the first of the month. Aggregated views hide the daily noise
and make trend and yearly seasonality visible. Shop A's yearly totals grew by about 12% in
2023 and 2024 and by about 9% in 2025 (the last year ends with lower-season months in the
simulator's cycle, so compare like with like).

Grouping by `index.day_of_week` exposes the weekly pattern: Saturday carries about 19% of
a typical week's sales in shop A, compared with the 14% you would expect if every day sold
the same. Note the spelling: pandas 3 deprecates `dayofweek` and `dayofyear` in favour of
`day_of_week` and `day_of_year`, so use the new names in new code.

## Features from the past only

A forecasting feature must be computable at the moment you make the forecast. Two pandas
habits make this safe:

- `shift(k)` moves values down by `k` rows, so row *t* sees the value from *t - k*.
- Shift before rolling: `sales.shift(1).rolling(28).mean()` is the average of the 28 days
  before today. Without the shift the window includes today's sales, the very value you
  are trying to predict.

In the output, the first rows with a complete 28-day rolling mean start on 29 January
2022, because the window needs 28 earlier days. Dropping those warm-up rows is normal.
Later in the course, when you forecast 28 days ahead, the same rule becomes stricter:
every feature must be at least 28 days old at the forecast origin.

## Plot before you model

Look at the data in several ways before fitting anything: a line chart of daily sales, a
weekly total chart, the average by weekday and a seasonal plot by month. Each one answers
a modelling question. Is there a trend? Is the seasonal swing constant in size or does it
grow with the level (a sign that a log transform or multiplicative model will help)? Are
there outliers or level shifts? The answers decide which models you try in modules 3
and 4.

### Key takeaways

- Store data long, pivot to wide when convenient, and always enforce a complete calendar.
- Repair short gaps deliberately and cap how much you are willing to fill.
- Resample to see trend and seasonality, and group by weekday to see the weekly cycle.
- Shift before you roll, so features only use the past.
