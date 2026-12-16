---
title: "Monitoring and retraining"
type: handsOn
estimatedMinutes: 45
objectives:
  - "Monitor demand with a weather-normalised model that separates weather from real change"
  - "Compare fitting once, refitting monthly and refitting with recency weights"
  - "Design an alert that catches a real change early without false alarms"
resources:
  - title: "LinearRegression"
    url: "https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html"
    type: documentation
    source: "scikit-learn"
    note: "The weather-normalised model in monitor.py, fitted with sample weights for the recency policy."
  - title: "Rules of Machine Learning"
    url: "https://developers.google.com/machine-learning/guides/rules-of-ml"
    type: article
    source: "Google for Developers"
    note: "Rules on monitoring, freshness and silent failures apply to forecasting systems as much as any model."
quiz:
  - question: "Why does the monitor compare demand with what the weather explains, rather than with the forecast?"
    options:
      - "Forecast errors mix weather forecast errors with real change; a model given the actual temperature isolates the change"
      - "Forecasts are not stored"
      - "Linear models are more accurate"
    answer: 0
    explanation: "After the day has happened, you know its real temperature. If demand is still far above what that temperature explains, the cause is not the weather forecast; something about demand itself has changed."
  - question: "Refitting monthly with recency weights shrinks the south's July and August gap to +1.2%. Is the change gone?"
    options:
      - "No, the model has adapted to it: it now expects more cooling, which is right for forecasting but hides the change from the monitor"
      - "Yes, demand went back to normal"
      - "Yes, the alert was a false alarm"
    answer: 0
    explanation: "Retraining makes the model absorb the change. That is good for forecasts and bad for monitoring, which is why the monitor and the alert should be kept separate from routine retraining, or compared with a fixed reference model."
  - question: "A one-day rule with a 1% threshold alerts in every region. What is the problem?"
    options:
      - "Normal noise crosses a 1% gap on single days, so the alert fires without any real change"
      - "The threshold is too high"
      - "The model is wrong in every region"
    answer: 0
    explanation: "Day-to-day noise is around 1 to 2%. Requiring several hot days in a row, each above a larger gap, makes chance crossings rare while a real change still fires within days."
exercises:
  - title: "Tune the alert"
    prompt: |
      Using the monthly-refit monitor, try alerts of 1 and 3 days in a row with gaps of 1%, 2% and
      4%, and print the first alert date in each region. Which rules raise false alarms, and which
      catch the south's change soonest after 1 May?
    hint: "Set monitor.ALERT_DAYS and monitor.ALERT_GAP, then call monitor.first_alert on each region's run."
    solution: |
      ```python
      import monitor
      from data import load

      df = load()
      runs = {r: monitor.run(df, r, "monthly") for r in sorted(df.region.unique())}
      for days in (1, 3):
          for gap in (0.01, 0.02, 0.04):
              monitor.ALERT_DAYS, monitor.ALERT_GAP = days, gap
              print(f"{days} day(s), gap {gap:.0%}: " +
                    "  ".join(f"{r} {monitor.first_alert(x) or 'none'}" for r, x in runs.items()))
      ```

      ```text title="output"
      1 day(s), gap 1%: east 2025-05-12  north 2025-05-21  south 2025-03-30  west 2025-05-24
      1 day(s), gap 2%: east 2025-07-04  north none  south 2025-04-02  west 2025-05-24
      1 day(s), gap 4%: east none  north none  south 2025-05-01  west none
      3 day(s), gap 1%: east none  north none  south 2025-05-02  west 2025-05-30
      3 day(s), gap 2%: east none  north none  south 2025-05-03  west none
      3 day(s), gap 4%: east none  north none  south 2025-05-03  west none
      ```

      One-day rules are noisy. At 1% and 2% they fire in regions with no change, and in the south they
      fire in March and early April, weeks before the change, so the south's alert is a false alarm
      too. A one-day 4% rule fires on 1 May itself, the right day, but with no margin for a single odd
      day. Three days in a row is much safer: at 2% and 4% only the south fires, on 3 May, two days
      after the change. At 1% the west fires on 30 May. The lesson's rule, three days above 4%, is
      quiet everywhere else and still catches the change within days.
---

A forecasting model is trained on the past and used on the future, and the future does not promise to behave. In GridCast, the south starts an air-conditioner rebate on 1 May 2025. From then on, every hot day pulls in more power than before. Nobody told the forecasting team. This lesson builds the monitor that notices.

## Separate weather from change

The obvious monitor is the forecast error. But forecast errors mix two things: errors in the weather forecast, which come and go, and a real change in how demand responds, which stays. A big error during a heat wave could be either.

The trick is to monitor after the fact. Once a day has passed, you know its real temperature. A weather-normalised model takes the known drivers of a day, its weekday, the trend, holidays and the real temperature, and says how much demand they explain. If actual demand is persistently above that on hot days, the weather is not the reason. Something has changed.

monitor.py fits a linear model on log demand, with weekday dummies, a trend in years, the holiday flag and the same cooling and heating terms as before. Working in logs makes every coefficient a percentage effect, and makes the gap between actual and expected a percentage too.

```python title="monitor.py"
"""Watch demand in production with a weather-normalised model, and catch the change in the south region."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from data import TRAIN_END, load

HOT = 28.0           # a hot day, in degrees C
ALERT_DAYS = 3       # alert after this many hot days in a row ...
ALERT_GAP = 0.04     # ... each with demand more than 4% above what the weather explains


def design(d):
    """Columns a utility would use to explain demand: trend, weekday, holiday and temperature."""
    years = (d.date - pd.Timestamp("2022-01-01")).dt.days / 365.25
    X = pd.get_dummies(d.date.dt.day_of_week, prefix="dow", drop_first=True).astype(float)
    X["years"] = years.to_numpy()
    X["holiday"] = d.holiday.astype(float).to_numpy()
    X["cooling"] = (np.maximum(d.temp_c - 24, 0) ** 1.4).to_numpy()
    X["heating"] = np.maximum(14 - d.temp_c, 0).to_numpy()
    return X.to_numpy()


def fit(history, half_life=None, as_of=None):
    w = None if half_life is None else 0.5 ** ((as_of - history.date).dt.days / half_life).to_numpy()
    return LinearRegression().fit(design(history), np.log(history.demand_mwh), sample_weight=w)


def expected(model, d):
    return np.exp(model.predict(design(d)))


def run(df, region, policy):
    """Expected demand for every 2025 day. 'once': fit on 2022-2024; otherwise refit on the 1st of each month."""
    d = df[df.region == region].reset_index(drop=True)
    out = []
    for month in range(1, 13):
        as_of = pd.Timestamp(2025, month, 1)
        history = d[d.date < (TRAIN_END + pd.Timedelta(days=1) if policy == "once" else as_of)]
        model = fit(history, half_life=60 if policy == "weighted" else None, as_of=as_of)
        days = d[(d.date >= as_of) & (d.date.dt.month == month) & (d.date.dt.year == 2025)]
        out.append(days.assign(expected=expected(model, days)))
    out = pd.concat(out)
    out["gap"] = out.demand_mwh / out.expected - 1     # above zero: more demand than the weather explains
    return out


def first_alert(r):
    run_ = 0
    for date, temp, gap in zip(r.date, r.temp_c, r.gap):
        if temp >= HOT:
            run_ = run_ + 1 if gap > ALERT_GAP else 0
            if run_ >= ALERT_DAYS:
                return date.date()
    return None


def main():
    df = load()
    regions = sorted(df.region.unique())
    policies = {"fit once on 2022-2024": "once", "refit monthly": "monthly",
                "refit monthly, recency weighted": "weighted"}
    print("demand above what the weather explains, on hot days (%), 2025:")
    print(f"  {'':<34}{'region':<8}{'Jan-Apr':>9}{'May-Jun':>9}{'Jul-Aug':>9}")
    alerts = {}
    for name, policy in policies.items():
        for region in regions:
            r = run(df, region, policy)
            alerts[(name, region)] = first_alert(r)
            if region not in ("south", "east"):
                continue
            hot = r[r.temp_c >= HOT]
            cells = [hot.gap[hot.date.dt.month.between(a, b)].mean() * 100 for a, b in [(1, 4), (5, 6), (7, 8)]]
            print(f"  {name:<34}{region:<8}" + "".join(f"{c:+9.1f}" for c in cells))
    hot_days = df[(df.region == "south") & (df.date.dt.year == 2025) & (df.temp_c >= HOT)]
    print(f"  hot days in 2025: south {len(hot_days)}")

    print(f"\nalert: {ALERT_DAYS} hot days in a row, each more than {ALERT_GAP:.0%} above what the weather explains")
    for name in policies:
        print(f"  {name:<34}" + "  ".join(f"{r} {alerts[(name, r)] or 'none'}" for r in regions))

    once = fit(df[(df.region == "south") & (df.date <= TRAIN_END)])
    late = fit(df[(df.region == "south") & (df.date >= "2025-05-01")])
    names = ["dow_1", "dow_2", "dow_3", "dow_4", "dow_5", "dow_6", "years", "holiday", "cooling", "heating"]
    i = names.index("cooling")
    print(f"\nsouth cooling coefficient: 2022-2024 fit {once.coef_[i]:.4f}, May-Dec 2025 fit {late.coef_[i]:.4f} "
          f"({late.coef_[i] / once.coef_[i]:.2f} times)")


if __name__ == "__main__":
    main()
```

The script runs the monitor through 2025 under three policies: fit once on 2022 to 2024; refit on the first of every month with all history so far; and refit monthly with recency weights, where a day 60 days old counts half as much as today. It reports the average gap on hot days, 28 °C and above, in three periods of the year, for the south and, as a control, the east.

```bash title="terminal"
python monitor.py
```

```text title="output"
demand above what the weather explains, on hot days (%), 2025:
                                    region    Jan-Apr  May-Jun  Jul-Aug
  fit once on 2022-2024             east         -0.8     -0.7     +0.5
  fit once on 2022-2024             south        +0.1    +10.2     +7.9
  refit monthly                     east         -0.7     -0.4     +1.0
  refit monthly                     south        +0.0     +9.5     +5.7
  refit monthly, recency weighted   east         -1.3     +0.0     +1.5
  refit monthly, recency weighted   south        -0.5     +7.6     +1.2
  hot days in 2025: south 88

alert: 3 hot days in a row, each more than 4% above what the weather explains
  fit once on 2022-2024             east none  north none  south 2025-05-03  west none
  refit monthly                     east none  north none  south 2025-05-03  west none
  refit monthly, recency weighted   east none  north none  south 2025-05-03  west none

south cooling coefficient: 2022-2024 fit 0.0110, May-Dec 2025 fit 0.0180 (1.63 times)
```

## Reading the table

In the east, nothing changes, and the gap stays within about 1.5% of zero under every policy. That is what normal noise looks like, and it sets the scale for what counts as unusual.

In the south, the gap is near zero until April, then jumps to about +10% in May and June. The model fitted once still expects 2024's cooling, and the south now cools 1.8 times as much on hot days. In July and August the fixed model's gap is still +7.9%.

Refitting changes what you see. The monthly refit slowly absorbs the new behaviour, and the gap falls to +5.7% by summer. With recency weights it adapts faster and the gap falls to +1.2%. The last line shows what the refits are learning: a model fitted on May to December 2025 has a cooling coefficient 1.63 times the one from 2022 to 2024.

This shows a real tension. For forecasting, adapting fast is good: the recency-weighted model makes better summer forecasts. For monitoring, adapting fast is bad: the change disappears from view. That is why a monitor should not be the same model that is retrained for forecasting, or should at least compare it with a fixed reference. Otherwise the system fixes itself silently, and nobody learns that the south has changed, which a capacity planner would very much want to know.

## The alert

The alert fires after three hot days in a row, each more than 4% above what the weather explains. All three policies raise it on 3 May 2025, two days after the change, and none raises it anywhere else. It catches the change early because the first hot days after a change are seen by every policy before any refit has had time to absorb them.

The exercise shows why the rule has two parts. A one-day rule with a small threshold fires on noise in every region and in the south weeks before anything happened. Requiring consecutive days makes random crossings rare. Requiring a gap larger than the normal noise, 4% against noise of 1 to 2%, makes it rarer still. Tune an alert the same way you tuned the baseline in module 2: on history where you know what happened, with false alarms counted as seriously as late detections.

## What to do when it fires

An alert is a question for a person, not an instruction to a pipeline. The useful response here is to find out what happened in the south (a rebate programme, a new data centre, a meter fault), then decide: retrain with recency weights if the change is real and lasting, add a feature if it can be measured, such as the number of rebated air conditioners, or fix the data if it is a fault. Keep the weather-normalised monitor running afterwards, with a fresh reference fitted on data after the change, so that the next change is caught as quickly as this one.
