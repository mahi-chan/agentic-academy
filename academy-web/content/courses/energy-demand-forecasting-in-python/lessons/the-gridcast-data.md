---
title: "The GridCast data and the backtest setup"
type: handsOn
estimatedMinutes: 40
objectives:
  - "Generate four years of daily demand and temperature for four regions"
  - "Load the data with a holiday flag and pull out one region as a daily series"
  - "Define forecast origins and a 14-day horizon that every later lesson uses"
resources:
  - title: "pandas.date_range"
    url: "https://pandas.pydata.org/docs/reference/api/pandas.date_range.html"
    type: documentation
    source: "pandas"
    note: "Builds the daily calendar in make_data.py and the forecast origins in data.py."
  - title: "Forecasting: Principles and Practice, the Pythonic Way, chapter 13"
    url: "https://otexts.com/fpppy/13-practical.html"
    type: course
    source: "Hyndman, Athanasopoulos, Garza, Challu, Mergenthaler and Olivares"
    note: "Section 13.1 covers daily data with more than one seasonal pattern, like GridCast."
quiz:
  - question: "Why does data.py set TRAIN_END to the last day of 2024 when the data runs to the end of 2025?"
    options:
      - "Methods and settings are developed on 2022 to 2024, and 2025 is kept as the year we forecast"
      - "The 2025 data is incomplete"
      - "statsmodels cannot fit more than three years"
    answer: 0
    explanation: "Choices like features, model settings and baselines are made by looking at 2022 to 2024. The 2025 backtest then measures how those choices would have done on a year nobody looked at."
  - question: "Each origin's forecast covers the 14 days after it, and origins are 28 days apart. What does that mean for the test days?"
    options:
      - "Half the days of 2025 are forecast, and no day is forecast twice"
      - "Every day of 2025 is forecast twice"
      - "Only weekends are forecast"
    answer: 0
    explanation: "Thirteen origins times 14 days is 182 days of 2025, spread through the year, with no overlap. That covers winter, the summer heat and the change in the south."
  - question: "Why is the holiday flag added when the data is loaded rather than stored in demand.csv?"
    options:
      - "Holidays are a calendar published in advance, kept in one place and joined to any table that needs it"
      - "CSV files cannot hold booleans"
      - "It makes the file smaller"
    answer: 0
    explanation: "The holiday calendar is known years ahead, unlike demand. Keeping it in its own file makes that clear and lets the same calendar serve every region and the total."
exercises:
  - title: "How hot weather moves demand"
    prompt: |
      Using only 2022 to 2024, put each day in a temperature band (below 14, 14 to 24, 24 to 28,
      28 and above). For each region, divide demand by that region's mean on mild days (14 to 24)
      and average it by band. Which band lifts demand most, and which region has the most hot days?
    hint: "pd.cut makes the bands; pivot_table with observed=True gives one row per region."
    solution: |
      ```python
      import numpy as np
      import pandas as pd
      from data import TRAIN_END, load

      df = load()
      hist = df[df.date <= TRAIN_END].copy()
      hist["band"] = pd.cut(hist.temp_c, [-50, 14, 24, 28, 50], labels=["below 14", "14-24", "24-28", "28+"])
      # demand relative to each region's mean on mild days, to remove region size
      mild = hist[hist.band == "14-24"].groupby("region").demand_mwh.mean()
      hist["rel"] = hist.demand_mwh / hist.region.map(mild)
      print(hist.pivot_table(index="region", columns="band", values="rel", aggfunc="mean", observed=True).round(3))
      print(hist.groupby(["region", "band"], observed=True).size().unstack())
      ```

      ```text title="output"
      band    below 14  14-24  24-28    28+
      region                               
      east       1.020    1.0  1.025  1.133
      north      1.051    1.0  1.022  1.150
      south      1.015    1.0  1.025  1.138
      west       1.028    1.0  1.024  1.155
      band    below 14  14-24  24-28  28+
      region                             
      east         151    565    282   98
      north        429    492    151   24
      south          3    537    340  216
      west         289    498    227   82
      ```

      Days of 28 °C and above lift demand by 13 to 16% in every region; cold days add 2 to 5%. The
      south has 216 hot days in three years and almost no cold ones, so it is the region where
      cooling, and any change in cooling, matters most. Hold on to that for module 6.
---

The whole course works on one dataset, so it is worth getting to know it before any model. This lesson sets up the project folder, generates the data and writes the small module that every later script imports.

## Set up the folder

Make one folder for the course and keep every file in it. The versions are pinned so that your numbers match the lessons.

```text title="requirements.txt"
numpy==2.5.5
pandas==3.1.2
scipy==1.18.1
scikit-learn==1.10.0
statsmodels==0.15.0
```

```bash title="terminal"
mkdir gridcast && cd gridcast
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Generate the data

make_data.py writes four years of daily demand, from January 2022 to December 2025, for four regions. It builds each region from the parts described in the first lesson, so you can read exactly what a model has to learn.

```python title="make_data.py"
"""Generate the GridCast data: four years of daily electricity demand and temperature for four regions.

Fixed seed, so every run writes the same files into data/.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 7
START, END = "2022-01-01", "2025-12-31"
REGIONS = {  # base demand (MWh/day), yearly growth, mean temperature, temperature swing
    "north": (5200, 0.020, 17.0, 9.0),
    "south": (3900, 0.035, 24.0, 5.0),
    "east": (4600, 0.025, 21.0, 7.0),
    "west": (2800, 0.015, 19.0, 8.0),
}
WEEKDAY = np.array([1.03, 1.04, 1.04, 1.03, 1.00, 0.88, 0.85])  # Monday .. Sunday
HOLIDAYS = ["01-01", "02-21", "03-26", "04-14", "05-01", "08-15", "12-16", "12-25"]
AC_BOOM = "2025-05-01"   # south: an air-conditioner rebate; homes cool more on hot days from here on


def main():
    rng = np.random.default_rng(SEED)
    dates = pd.date_range(START, END, freq="D")
    n = len(dates)
    t = np.arange(n) / 365.25
    doy = dates.day_of_year.to_numpy()
    holidays = pd.to_datetime([f"{y}-{md}" for y in range(2022, 2026) for md in HOLIDAYS])
    is_holiday = dates.isin(holidays)

    rows = []
    for region, (base, growth, t_mean, t_swing) in REGIONS.items():
        # temperature: a yearly cycle peaking in early June, plus weather that persists for days
        weather = np.zeros(n)
        for i in range(1, n):
            weather[i] = 0.75 * weather[i - 1] + rng.normal(0, 1.6)
        temp = t_mean + t_swing * np.sin(2 * np.pi * (doy - 65) / 365.25) + weather

        cooling = np.maximum(temp - 24, 0) ** 1.4 * 0.012
        if region == "south":
            cooling = cooling * np.where(dates >= AC_BOOM, 1.8, 1.0)
        heating = np.maximum(14 - temp, 0) * 0.010
        level = base * (1 + growth) ** t
        calendar = WEEKDAY[dates.day_of_week] * np.where(is_holiday, 0.86, 1.0)
        noise = np.zeros(n)
        for i in range(1, n):
            noise[i] = 0.5 * noise[i - 1] + rng.normal(0, 0.012)
        demand = level * calendar * (1 + cooling + heating) * (1 + noise)
        rows.append(pd.DataFrame({"date": dates, "region": region,
                                  "demand_mwh": demand.round(1), "temp_c": temp.round(1)}))

    df = pd.concat(rows, ignore_index=True)
    Path("data").mkdir(exist_ok=True)
    df.to_csv("data/demand.csv", index=False)
    pd.DataFrame({"date": holidays.strftime("%Y-%m-%d")}).to_csv("data/holidays.csv", index=False)

    total = df.groupby("date")["demand_mwh"].sum()
    print(f"days {n:,}  regions {len(REGIONS)}  rows {len(df):,}  from {START} to {END}")
    print("mean daily demand by region (MWh):",
          ", ".join(f"{r} {v:,.0f}" for r, v in df.groupby('region')['demand_mwh'].mean().items()))
    by_year = total.groupby(total.index.year).mean()
    print("mean total demand by year (MWh):", ", ".join(f"{y} {v:,.0f}" for y, v in by_year.items()))
    print(f"holidays: {len(holidays)}; temperature range {df.temp_c.min():.1f} to {df.temp_c.max():.1f} C")


if __name__ == "__main__":
    main()
```

A few details are worth noticing. Temperature follows a yearly sine wave that peaks in early June, plus weather that persists: each day keeps 75% of yesterday's deviation and adds a random shock, so warm spells last several days. Cooling demand grows faster than linearly above 24 °C (the power of 1.4), because the hottest days push every air conditioner on at once. Heating is linear below 14 °C. The noise is persistent too, with half of each day's deviation carried into the next, which is why the most recent days carry information that a calendar alone does not.

Then there is `AC_BOOM`. From 1 May 2025 the south's cooling effect is 1.8 times stronger. Nothing in the data announces it. You will not use this knowledge to build any model; it is there so that module 6 has a real change to detect.

```bash title="terminal"
python make_data.py
```

```text title="output"
days 1,461  regions 4  rows 5,844  from 2022-01-01 to 2025-12-31
mean daily demand by region (MWh): east 4,843, north 5,426, south 4,281, west 2,892
mean total demand by year (MWh): 2022 16,805, 2023 17,152, 2024 17,652, 2025 18,157
holidays: 32; temperature range 1.6 to 36.4 C
```

The first rows of `data/demand.csv` look like this. The first two days are a Saturday and a Sunday, which is why they are lower than the Monday after them.

```text title="data/demand.csv"
date,region,demand_mwh,temp_c
2022-01-01,north,4133.1,9.0
2022-01-02,north,4627.2,9.0
2022-01-03,north,5592.0,9.6
2022-01-04,north,5571.8,9.1
```

Total demand grows about 2.5% a year, and the four regions differ in size by almost a factor of two. That difference in size is why the course reports percentage errors and scaled errors alongside errors in MWh.

## Load the data and define the backtest

data.py is the one module every later script imports. It loads the table, adds the holiday flag and defines how forecasts are tested.

```python title="data.py"
"""Load GridCast data and define the backtest: which days we forecast from, and how far ahead."""
from pathlib import Path

import pandas as pd

DATA = Path("data")
TRAIN_END = pd.Timestamp("2024-12-31")   # models are developed on 2022-2024
HORIZON = 14                             # we forecast the next 14 days
# forecast origins: every 28 days through 2025; each forecast covers the 14 days after its origin
ORIGINS = pd.date_range("2024-12-31", "2025-12-17", freq="28D")


def load():
    df = pd.read_csv(DATA / "demand.csv", parse_dates=["date"])
    holidays = set(pd.read_csv(DATA / "holidays.csv", parse_dates=["date"])["date"])
    df["holiday"] = df["date"].isin(holidays)
    return df


def series(df, region, column="demand_mwh"):
    """One region as a daily series indexed by date."""
    s = df[df["region"] == region].set_index("date")[column]
    return s.asfreq("D")


def folds(index, origins=ORIGINS, horizon=HORIZON):
    """For each origin: the training dates (up to and including the origin) and the next `horizon` days."""
    for origin in origins:
        test = pd.date_range(origin + pd.Timedelta(days=1), periods=horizon, freq="D")
        test = test[test.isin(index)]
        if len(test):
            yield origin, test
```

`series` turns one region into a pandas Series indexed by date with a daily frequency. The statistical models in module 3 want exactly this shape. `asfreq("D")` would insert a missing value if a day were absent, which is a cheap check that the calendar is complete.

The three constants are the most important lines in the course.

- `TRAIN_END` is the last day of 2024. Everything you decide, from features to model settings, is decided by looking at 2022 to 2024.
- `HORIZON` is 14 days. Every forecast must cover the next two weeks, and a feature is only allowed if it is known 14 days ahead.
- `ORIGINS` are 13 dates, 28 days apart, from the last day of 2024 to mid-December 2025. At each origin a method sees all data up to and including that date and forecasts the 14 days after it.

`folds` turns the origins into pairs of origin and test dates. Thirteen origins of 14 days give 182 forecast days, about half of 2025, spread across every season. Because origins are 28 days apart and forecasts are 14 days long, no day is forecast twice, so each error counts once.

This is called a rolling-origin backtest, and it imitates exactly what happens in production: on each origin you know the past, you forecast the future, and later you find out how you did. The next module builds it into a scoring function.

## Check what you have

Before modelling, confirm a few facts with pandas. There should be 1,461 days per region (2024 is a leap year), no missing values, 32 holidays, and the origins should all fall on the same weekday because 28 is a multiple of 7. That last fact matters later: every origin is a Tuesday, so the first day of every forecast is a Wednesday. Keep it in mind when you read errors by lead time.
