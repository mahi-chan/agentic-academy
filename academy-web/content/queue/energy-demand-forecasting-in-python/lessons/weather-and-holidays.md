---
title: "Weather and holidays"
type: handsOn
estimatedMinutes: 45
objectives:
  - "Measure what temperature is worth when the model only gets a weather forecast"
  - "Compare real, forecast and climate-normal temperatures, and errors by lead time"
  - "Train on inputs that look like the ones the model will get in production"
resources:
  - title: "Forecasting: Principles and Practice, the Pythonic Way, chapter 10"
    url: "https://otexts.com/fpppy/10-dynamic-regression.html"
    type: course
    source: "Hyndman, Athanasopoulos, Garza, Challu, Mergenthaler and Olivares"
    note: "Its electricity demand example forecasts with temperature scenarios, because future temperature is unknown."
  - title: "numpy.random.Generator.normal"
    url: "https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html"
    type: documentation
    source: "NumPy"
    note: "Draws the simulated weather forecast errors in weather.py."
quiz:
  - question: "With real temperatures MAPE is 1.90%; with forecast temperatures it is 3.24%. What caused most of the gap?"
    options:
      - "Forecast errors in temperature, which grow with lead time and which the model was never trained to expect"
      - "The model was retrained on different data"
      - "Holidays"
    answer: 0
    explanation: "The model learned from exact temperatures and trusts them fully. Feed it a noisy forecast, especially 10 to 14 days out, and it turns temperature errors into demand errors."
  - question: "Climate normals score worse than using no temperature at all. Why?"
    options:
      - "Normals tell the model it is an average day, but the model's other features already describe the season better"
      - "Normals are wrong"
      - "The normals were computed on 2025"
    answer: 0
    explanation: "A model trained on real temperatures reads a normal temperature as 'no heat wave', every day. The no-temperature model instead leans on recent demand, which carries some of the current weather."
  - question: "Training on noisy temperatures beat training on real ones, when both were tested with forecasts. What is the general rule?"
    options:
      - "Train on inputs with the same quality as the ones you will have at prediction time"
      - "Always add noise to every feature"
      - "Never use weather forecasts"
    answer: 0
    explanation: "A model trained on perfect inputs learns to trust them. Training on inputs with realistic errors teaches it how much to trust them, which is what it needs in production."
exercises:
  - title: "Train like you forecast"
    prompt: |
      Give every training row a temperature with the error of a 7-day-ahead forecast (standard
      deviation 0.8 + 0.25 x 7 degrees), train the model on that, and test it with the forecast
      temperatures from weather.py. Compare it with the model trained on real temperatures.
    hint: "with_temperature in weather.py sets temp_c, cooling and heating together. Put the real temperature back on the test rows before forecasting it."
    solution: |
      ```python
      import numpy as np
      from data import load
      from features import FEATURES, make_features
      from gbm import gbm_backtest, summarise
      from weather import forecast_temperature, with_temperature

      df = load()
      table = make_features(df)
      # training rows get a temperature with the error of a 7-day-ahead forecast
      rng = np.random.default_rng(11)
      noisy = with_temperature(table.copy(), table.temp_c.to_numpy() + rng.normal(0, 0.8 + 0.25 * 7, len(table)))

      def real_then_forecast(test, origin):
          # test rows come from the noisy table: put the real temperature back, then forecast it
          return forecast_temperature(with_temperature(test, table.loc[test.index, "temp_c"].to_numpy()), origin)

      summarise("trained on real temperature", gbm_backtest(table, FEATURES, adjust_test=forecast_temperature), df)
      summarise("trained on noisy temperature", gbm_backtest(noisy, FEATURES, adjust_test=real_then_forecast), df)
      ```

      ```text title="output"
      trained on real temperature    MAE  151.6  MAPE  3.24%  MASE 0.953
      trained on noisy temperature   MAE  131.0  MAPE  2.78%  MASE 0.819
      ```

      Training on noisy temperatures cuts MAPE from 3.24% to 2.78%, better even than the blend in the
      lesson (2.88%). The model learns how far a forecast temperature can be trusted and leans on it
      less, so it uses temperature where it helps and the calendar and lags where it does not. In a
      real system you would train on archived weather forecasts, as issued at each origin, rather
      than simulated ones.
---

The last two modules showed that real temperatures halve the error. But a forecaster on 31 December does not know what the temperature will be on 14 January. They have a weather forecast, which is good for a few days and much worse after a week. This lesson measures what temperature is worth in practice, and what holidays are worth.

## A stand-in for a weather service

Real systems use forecasts issued by a weather service. To keep the course self-contained, weather.py simulates one: the real temperature plus an error whose standard deviation is 0.8 °C on day zero and grows by 0.25 °C per day of lead time, so a 14-day forecast has an error with a standard deviation of about 4 °C. That is close to how real temperature forecasts degrade. The random seed depends on the origin, so each origin has its own forecast and reruns give the same one.

A second alternative is **climate normals**: the average temperature for each region and day of the year over 2022 to 2024. Normals are what you know when you know nothing about the coming weather.

```python title="weather.py"
"""What temperature and holidays are worth when you only know what you would know at forecast time."""
import numpy as np
import pandas as pd

from data import TRAIN_END, load
from features import FEATURES, make_features
from gbm import gbm_backtest, summarise
from metrics import mape

WEATHER_SEED = 3


def with_temperature(test, temp):
    test["temp_c"] = temp
    test["cooling"] = np.maximum(test["temp_c"] - 24, 0)
    test["heating"] = np.maximum(14 - test["temp_c"], 0)
    return test


def forecast_temperature(test, origin):
    """A stand-in for a weather service: the real temperature plus an error that grows with lead time."""
    lead = (test["date"] - origin).dt.days.to_numpy()
    rng = np.random.default_rng([WEATHER_SEED, origin.day_of_year])
    error = rng.normal(0, 1, len(test)) * (0.8 + 0.25 * lead)
    return with_temperature(test, test["temp_c"].to_numpy() + error)


def normal_temperature(table):
    """Climate normals: the average temperature for each region and day of year over 2022-2024."""
    hist = table[table.date <= TRAIN_END]
    normals = hist.groupby(["region", "day_of_year"])["temp_c"].mean()

    def adjust(test, origin):
        keys = list(zip(test["region"], test["day_of_year"]))
        return with_temperature(test, normals.reindex(keys).to_numpy())
    return adjust


def main():
    df = load()
    table = make_features(df)
    no_temp = [f for f in FEATURES if f not in ("temp_c", "cooling", "heating")]

    print("temperature (all models trained on real temperatures):")
    runs = [("no temperature", no_temp, None),
            ("real temperature (cheating)", FEATURES, None),
            ("forecast temperature", FEATURES, forecast_temperature),
            ("climate normals", FEATURES, normal_temperature(table))]
    results = {}
    for name, feats, adjust in runs:
        results[name] = bt = gbm_backtest(table, feats, adjust_test=adjust)
        summarise("  " + name, bt, df)

    bt = results["forecast temperature"].assign(lead=lambda d: (d.date - d.origin).dt.days)
    print("\nforecast temperature, MAPE by lead time:")
    print("  " + "  ".join(f"day {k}: {mape(g.demand_mwh, g.forecast):.2f}%"
                           for k, g in bt.groupby("lead") if k in (1, 3, 7, 10, 14)))

    print()
    blend = bt.copy()
    nt = results["no temperature"].assign(lead=lambda d: (d.date - d.origin).dt.days)
    late = blend["lead"] > 7
    blend.loc[late, "forecast"] = nt.loc[late, "forecast"].to_numpy()
    summarise("  forecast temp to day 7, then none", blend, df)

    print("\nholidays:")
    no_hol = [f for f in FEATURES if f != "holiday"]
    for name, feats in [("with the holiday flag", FEATURES), ("without it", no_hol)]:
        b = gbm_backtest(table, feats)
        hol = b.merge(table[["region", "date", "holiday"]], on=["region", "date"])
        h, n = hol[hol.holiday == 1], hol[hol.holiday == 0]
        print(f"  {name:<22} MAPE on holidays {mape(h.demand_mwh, h.forecast):5.2f}%  "
              f"on other days {mape(n.demand_mwh, n.forecast):.2f}%  ({len(h) // 4} holidays in the test folds)")


if __name__ == "__main__":
    main()
```

All models are trained on real temperatures, as they would be if you only had historical observations. Only the test rows change.

```bash title="terminal"
python weather.py
```

```text title="output"
temperature (all models trained on real temperatures):
  no temperature               MAE  156.4  MAPE  3.31%  MASE 0.979
  real temperature (cheating)  MAE   86.1  MAPE  1.90%  MASE 0.546
  forecast temperature         MAE  151.6  MAPE  3.24%  MASE 0.953
  climate normals              MAE  170.2  MAPE  3.58%  MASE 1.060

forecast temperature, MAPE by lead time:
  day 1: 2.08%  day 3: 2.40%  day 7: 2.85%  day 10: 4.31%  day 14: 5.06%

  forecast temp to day 7, then none MAE  135.3  MAPE  2.88%  MASE 0.847

holidays:
  with the holiday flag  MAPE on holidays  2.84%  on other days 1.87%  (5 holidays in the test folds)
  without it             MAPE on holidays 12.22%  on other days 2.05%  (5 holidays in the test folds)
```

## What temperature is worth

With real temperatures the model reaches MAPE 1.90%. With forecast temperatures it reaches 3.24%, a small gain over no temperature at all (3.31%). Almost all of the benefit disappears.

The table by lead time shows where it goes. On day 1, with a nearly exact temperature, the error is 2.08%, close to the cheating result. By day 7 it is 2.85%, and by days 10 to 14 it is 4.3 to 5.1%, worse than not using temperature at all. A model that learned to trust exact temperatures turns a 4 °C forecast error into a big demand error.

Climate normals are worse still: 3.58%, worse than no temperature. The model reads a normal temperature as "an average day", every day, and the normal for mid-January says nothing about this January's cold spell. Without temperature, the model at least leans on recent demand.

## Two fixes

The first fix is to use temperature only where it helps. The blend takes the temperature model for days 1 to 7 and the no-temperature model for days 8 to 14. It scores 2.88%, a 13% improvement over the no-temperature model, and it keeps most of what short-range weather forecasts can offer.

The second fix, in the exercise, is better and more general: train on inputs like those the model will get. Give every training row a temperature with realistic forecast error, and the model learns how much a forecast can be trusted. Tested on forecasts, it scores 2.78%. In a real system you would store every weather forecast as it was issued and train on those archived forecasts, so that the training inputs match production exactly. Many forecasting teams find this is one of the largest gains available, and one of the most often missed.

The cheating result still has a use. It tells you the ceiling: if weather forecasts were perfect, the error would be 1.90%. That gap is the value of better weather data, which helps when someone asks whether a more expensive weather feed would pay for itself.

## Holidays

Holidays are a driver you do know in advance. The last part of the script trains the model with and without the holiday flag, both with real temperatures, and scores holidays and other days separately. Five public holidays fall inside the 2025 test folds.

With the flag, holidays are forecast with 2.84% error, close to ordinary days. Without it, the error on holidays is 12.22%: a holiday Thursday looks like a working Thursday to the model, and demand on a holiday is about 14% lower. Ordinary days also get slightly worse without the flag, 2.05% against 1.87%, because a lag that falls on a past holiday misleads the model when it cannot tell that day was special.

Five days a year is a small share of the error, but holidays are the days when planners most need a reliable number, because unusual days are when plants are switched on and off. The flag costs nothing and is always known ahead.
