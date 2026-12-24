---
title: "Event studies, placebo tests and parallel trends"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Estimate an event study with one coefficient per month around the launch"
  - "Read pre-launch coefficients as a check on parallel trends and post-launch ones as the effect's path"
  - "Run a placebo DiD with a fake launch date in the pre-period"
  - "Explain why two-way fixed effects can mislead with staggered roll-outs and name the modern fixes"
resources:
  - title: "Difference-in-Differences with Multiple Time Periods"
    url: "https://arxiv.org/abs/1803.09015v4"
    type: paper
    source: "Brantly Callaway and Pedro H. C. Sant'Anna"
    note: "The group-time average treatment effects estimator for staggered roll-outs."
videos:
  - youtubeId: "tDWoNTk8CS4"
    title: "PMAP 8521 • (8/9) Difference-in-differences I & II: (4) Diff-in-diff assumptions"
    channel: "Andrew Heiss"
    note: "Parallel trends, what an event-study plot can and cannot show, and common failures."
exercises:
  - title: "Break parallel trends on purpose"
    prompt: |
      Make a copy of the region-month table and add a slow upward drift to pilot regions only:
      0.3 dollars per month, starting at month -12 (`0.3 * (month + 12)`). Run the event study and
      the TWFE regression on the drifted data. What do the pre-launch coefficients look like, and how
      wrong is the DiD estimate?
    hint: "Use .loc on rows where pilot == 1 to add the drift to spend, then call event_study and did_regression."
    solution: |
      ```python
      from data import load_customers, load_monthly
      from did import did_regression, event_study, region_months

      rm = region_months(load_monthly(), load_customers())
      drift = rm.copy()
      drift.loc[drift["pilot"] == 1, "spend"] += 0.3 * (drift["month"] + 12)   # pilot regions grow faster
      print(event_study(drift).round(2).to_string(index=False))
      print("TWFE with the drift:", round(did_regression(drift)[0], 2))
      ```

      The pre-launch coefficients now climb steadily from about -2.9 at month -12 to 0.2 at month
      -2, each several standard errors from zero: a textbook failed pre-trend. The TWFE estimate
      jumps from 3.52 to 6.22 because it attributes the continuing drift after month 0 to the
      programme. The event study warned you; the single DiD number did not.
quiz:
  - question: "The event-study coefficients for months -12 to -2 are all close to zero. What does that show?"
    options:
      - "That parallel trends holds after the launch"
      - "That the groups moved together before the launch, which makes parallel trends after it more believable but does not prove it"
      - "That the programme had no effect"
    answer: 1
    explanation: "Pre-trends are the visible half of the assumption. Something could still have happened only in pilot regions at month 0, such as a new competitor, that no pre-period test can detect."
  - question: "Why is month -1 left out of the event-study regression?"
    options:
      - "It has missing data"
      - "One month must be the reference; every coefficient is the pilot-minus-others gap relative to that month"
      - "To make the effect look larger"
    answer: 1
    explanation: "With region and month dummies, the pilot-by-month terms are only identified relative to a base month. The month just before treatment is the standard choice."
---

## One number hides the story

The DiD regression gives one number for six months. An **event study** asks a richer question: what
was the gap between pilot and other regions in *each* month, relative to the month before the
launch? You get two things from it:

- **Before the launch,** the gaps should be flat around zero. If pilot regions were already pulling
  ahead, parallel trends is in doubt.
- **After the launch,** the gaps trace the effect over time: does it start at once, build up, or
  fade?

Add two functions to `did.py`, above `main`:

```python title="did.py"
def event_study(rm, reference=-1):
    """One coefficient per month for pilot regions, relative to the month before launch."""
    df = rm.copy()
    months = sorted(m for m in df["month"].unique() if m != reference)
    terms = []
    for m in months:
        name = f"pilot_m{m + 12}"          # names cannot hold a minus sign, so shift by 12
        df[name] = ((df["month"] == m) & (df["pilot"] == 1)).astype(int)
        terms.append(name)
    fit = smf.ols("spend ~ " + " + ".join(terms) + " + C(region) + C(month)", data=df).fit(
        cov_type="cluster", cov_kwds={"groups": df["region"]})
    return pd.DataFrame({"month": months, "coef": [fit.params[t] for t in terms],
                         "se": [fit.bse[t] for t in terms]})


def placebo(rm, fake_launch=-6):
    """Pretend the launch happened at `fake_launch` and use only real pre-launch months."""
    pre = rm[rm["month"] < 0].copy()
    pre["post"] = (pre["month"] >= fake_launch).astype(int)
    pre["treated_post"] = pre["pilot"] * pre["post"]
    return did_regression(pre)
```

and these lines to the end of `main`:

```python title="did.py"
    print("\nevent study (pilot minus other regions, relative to month -1):")
    for r in event_study(rm).itertuples():
        bar = "#" * max(0, round(r.coef))
        print(f"  month {r.month:>3}  {r.coef:6.2f}  (se {r.se:.2f})  {bar}")
    p_est, p_se = placebo(rm)
    print(f"\nplacebo launch at month -6: {p_est:.2f} (se {p_se:.2f})")
```

`event_study` creates one indicator per month for pilot regions, except the reference month -1,
and puts them all in the two-way fixed effects regression. Each coefficient is the pilot-minus-others
gap in that month, minus the same gap in month -1. Formula terms cannot contain a minus sign, so the
names are shifted by 12 (`pilot_m0` is month -12).

```bash title="terminal"
python did.py
```

```text title="output"
mean monthly spend per customer:
post           before   after
pilot                        
other regions  125.87  130.42
pilot regions  136.40  144.47

2x2 difference-in-differences          3.52 per customer per month
two-way fixed effects                   3.52  (se 0.23, 12 region clusters)
6-month effect per pilot customer       21.1  (true 21.1)
divided by take-up 42.6% = per member   49.6  (true 49.5)

event study (pilot minus other regions, relative to month -1):
  month -12    0.38  (se 0.53)  
  month -11   -0.85  (se 0.51)  
  month -10    0.07  (se 0.61)  
  month  -9   -0.09  (se 0.50)  
  month  -8    0.21  (se 0.65)  
  month  -7    0.50  (se 0.56)  #
  month  -6   -0.14  (se 0.56)  
  month  -5    0.35  (se 0.56)  
  month  -4    0.40  (se 0.63)  
  month  -3   -0.04  (se 0.64)  
  month  -2    0.54  (se 0.61)  #
  month   0    3.38  (se 0.87)  ###
  month   1    3.25  (se 0.53)  ###
  month   2    3.62  (se 0.74)  ####
  month   3    3.83  (se 0.55)  ####
  month   4    3.84  (se 0.77)  ####
  month   5    3.89  (se 0.80)  ####

placebo launch at month -6: 0.15 (se 0.18)
```

## Reading the event study

The eleven pre-launch coefficients bounce between -0.85 and 0.54, all within about 1.7 standard
errors of zero, with no trend. That is what parallel trends looks like when it holds. From month 0
the gap jumps to about $3.4 and stays between $3.25 and $3.89. The programme worked from the first
month, with no build-up and no fade, which matches how the data was simulated (each member gets a
sixth of their effect every month).

In real data, three patterns are worth knowing:

- **A trend before the launch** that continues after it. DiD will mistake the trend for an effect.
  The exercise creates one so you can see it.
- **A dip just before the launch** (an "Ashenfelter dip"). Units often enter a programme after a bad
  spell, and the rebound looks like an effect. Choosing a reference period further back helps you see it.
- **Coefficients that move before month 0.** This is anticipation: customers who heard of the
  programme held back spending until they could earn points. Move the start date back to the
  announcement.

In practice you would plot these coefficients with error bars; the bars in the text output are a
stand-in. The plot is the single most persuasive figure in most DiD reports.

## The placebo test

A **placebo DiD** pretends the launch happened earlier, at month -6, and uses only the real
pre-launch months. Nothing happened at month -6, so the estimate should be zero. It is 0.15 with a
standard error of 0.18. A clear non-zero placebo is strong evidence that the groups were diverging
for reasons unrelated to the programme.

You can run other placebos with the same function: a fake treated group (assign the pilot flag to
six of the *other* regions and expect zero), or an outcome the programme cannot affect (for example
spend in a category that earns no points).

## Pre-trend tests are not proof

A flat pre-period makes the story believable. It does not guarantee the counterfactual. A shock that
hits only pilot regions exactly at month 0, such as a rival chain closing stores there, passes every
pre-trend test and still biases DiD. Pre-trend tests also have limited power: a small, real
divergence can hide inside the error bars. Recent work (for example Rambachan and Roth's "honest DiD")
reports how much the estimate would change if trends could differ by up to the size of the largest
pre-period gap. Even without that machinery, saying in your report how big a pre-trend you could
have missed is good practice.

## Staggered roll-outs: when TWFE goes wrong

Maple Market switched on all six pilot regions in the same month. Many real programmes roll out in
waves: two regions in January, three in April, the rest in September. The natural extension is the
same TWFE regression with `treated_post` switching on at different times. That regression is now
known to be unreliable when effects change over time. It uses already-treated regions as controls for
later-treated ones, and when the effect grows after treatment, those "controls" are still trending
upward from their own treatment, which pulls the estimate down and can even flip its sign.

Since 2018, several estimators fix this by only comparing each wave with units that are not yet
treated (or never treated), then averaging the clean comparisons:

- **Callaway and Sant'Anna:** group-time average effects, aggregated however you like (paper in the
  resources).
- **Sun and Abraham:** an event-study regression with interactions by cohort.
- **Borusyak, Jaravel and Spiess,** and **de Chaisemartin and D'Haultfœuille**: imputation and
  related estimators.

The rule of thumb is simple: one treatment date, use TWFE as in this lesson; several dates, use one of
these. Python implementations exist in community packages, and the R `did` package by Callaway and
Sant'Anna is the reference.

### Key takeaways

- An event study estimates the treated-minus-control gap in each period relative to a reference
  period.
- Flat pre-launch coefficients support parallel trends; here they are all near zero, and the effect
  is a steady $3.3 to $3.9 per customer per month.
- A placebo launch date in the pre-period should give zero, and does.
- With staggered treatment dates, plain TWFE can be badly biased; use estimators that compare with
  not-yet-treated units.
