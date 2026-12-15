---
title: "Stationarity and autocorrelation"
type: handsOn
estimatedMinutes: 100
objectives:
  - "Explain stationarity and why ARIMA-type models need it"
  - "Run ADF and KPSS tests and interpret them together"
  - "Read ACF and PACF values to suggest seasonal and non-seasonal model orders"
resources:
  - title: "Stationarity and detrending (ADF/KPSS)"
    url: "https://www.statsmodels.org/stable/examples/notebooks/generated/stationarity_detrending_adf_kpss.html"
    type: documentation
    source: "statsmodels"
    note: "How the two tests complement each other, with a worked example."
  - title: "Forecasting: Principles and Practice, chapter 9: ARIMA models"
    url: "https://otexts.com/fpp3/arima.html"
    type: course
    source: "Hyndman and Athanasopoulos"
    note: "Section 9.1 covers stationarity and differencing; 9.5 covers reading ACF and PACF."
exercises:
  - title: "Differencing decisions for shop C"
    prompt: |
      Run the stationarity script on shop C. Does it need the same differencing as shop A?
      Then compute the ACF of the weekly difference of shop C at lags 1 to 14 and say
      which seasonal moving average term it suggests.
    hint: "Replace wide['A'] with wide['C']. A large negative spike at lag 7 in the ACF of a seasonally differenced series points to a seasonal MA(1) term."
    solution: |
      Shop C needs the same treatment as shop A. On log sales the tests disagree again
      (ADF rejects a unit root with p about 0.002, but KPSS rejects stationarity with
      p = 0.01), while the weekly difference passes both tests. The ACF of its weekly difference
      has a large negative value at lag 7 (about -0.49) and values within plus or minus 0.06 elsewhere, which
      suggests a seasonal MA(1) term, the (0, 1, 1, 7) seasonal part you will try in the
      next module.
quiz:
  - question: "ADF gives p = 0.047 and KPSS gives p = 0.01 for log sales. What do you conclude?"
    options:
      - "The series is clearly stationary"
      - "The evidence conflicts: ADF weakly rejects a unit root but KPSS rejects stationarity, so differencing is the safer choice"
      - "Both tests say the series is stationary"
    answer: 1
    explanation: "ADF's null is non-stationarity and KPSS's null is stationarity. When they point in different directions, trend and seasonality are usually the cause, and differencing resolves it."
  - question: "After weekly differencing, the ACF and PACF both show a spike of about -0.47 at lag 7 only. What does that suggest?"
    options:
      - "A non-seasonal AR(7)"
      - "Over-differencing at the seasonal lag, typically handled with a seasonal MA(1) term"
      - "No model is needed"
    answer: 1
    explanation: "A negative spike at the seasonal lag after seasonal differencing is the classic signature of a seasonal MA(1) component."
videos:
  - youtubeId: "oY-j2Wof51c"
    title: "Time Series Talk : Stationarity"
    channel: "ritvikmath"
  - youtubeId: "DeORzP0go5I"
    title: "Time Series Talk : Autocorrelation and Partial Autocorrelation"
    channel: "ritvikmath"
---

Classical models such as ARIMA assume the series is **stationary**: its mean, variance
and autocorrelation do not change over time. Sales with a trend and a weekly cycle are
not stationary, so the standard recipe is to transform and difference until they are,
then model what is left. This lesson shows how to test for stationarity and how to read
autocorrelation to choose model orders.

## Two tests that ask opposite questions

- The **augmented Dickey-Fuller (ADF)** test's null hypothesis is that the series has a
  unit root (it is non-stationary). A small p-value is evidence for stationarity.
- The **KPSS** test's null hypothesis is that the series is stationary. A small p-value
  is evidence against stationarity.

Running both protects you from either test's blind spots. If ADF rejects and KPSS does
not, the series looks stationary. If KPSS rejects and ADF does not, it does not. If both
reject, there is usually a trend or seasonal structure that differencing will clean up.

```python title="stationarity.py"
import warnings
import numpy as np
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from make_sales import make_sales

warnings.filterwarnings("ignore", message="The test statistic is outside")
# statsmodels 0.15 warns that these tests will return result objects in a later release
warnings.filterwarnings("ignore", category=FutureWarning)
wide = make_sales().pivot(index="date", columns="shop", values="sales").asfreq("D")
y = np.log(wide["A"])

for name, series in {"log sales": y,
                     "weekly difference": y.diff(7),
                     "weekly + first difference": y.diff(7).diff()}.items():
    s = series.dropna()
    adf_p = adfuller(s, autolag="AIC")[1]
    kpss_p = kpss(s, regression="c", nlags="auto")[1]
    print(f"{name:26s} ADF p={adf_p:.3f}  KPSS p={kpss_p:.3f}")

d7 = y.diff(7).dropna()
print("ACF of weekly difference, lags 1-8: ", acf(d7, nlags=8)[1:].round(2).tolist())
print("PACF of weekly difference, lags 1-8:", pacf(d7, nlags=8)[1:].round(2).tolist())
print("ACF of log sales at lags 7, 14, 364:",
      [round(float(v), 2) for v in acf(y, nlags=364)[[7, 14, 364]]])
```

## Reading the output

- **Log sales:** ADF p ≈ 0.047 (barely rejects a unit root) but KPSS p ≈ 0.01 (rejects
  stationarity). The tests disagree, which in practice means "not safely stationary".
- **Weekly difference** (each day minus the same weekday a week earlier): ADF p ≈ 0.000
  and KPSS p ≥ 0.10. Both tests now agree the series is stationary. KPSS reports p-values
  from a lookup table, so 0.10 is its upper limit and it warns that the true value is
  larger; the script silences that warning.
- **Weekly plus first difference:** also stationary, but the extra difference is not
  needed. Over-differencing adds noise and makes forecasts worse, so stop at the simplest
  transformation that passes.

statsmodels 0.15 also warns that `adfuller` and `kpss` will return result objects instead
of tuples in a future release. The script filters that `FutureWarning`; in new code you
can pass `result_object=True` and read named fields such as the p-value instead of
indexing a tuple.

## Autocorrelation

The autocorrelation function (ACF) measures the correlation between the series and its
own past at each lag. The partial autocorrelation function (PACF) measures the
correlation at a lag after removing the effect of shorter lags.

On raw log sales, the ACF at lag 7 is about 0.55 and at lag 14 about 0.53: the weekly
pattern makes each day resemble the same weekday in earlier weeks. At lag 364 (exactly 52
weeks) it is about 0.38, the trace of the yearly cycle.

On the weekly difference, the ACF and PACF are small at lags 1 to 6 (under 0.1) and
show a single large negative value of about −0.47 at lag 7. Two rules of thumb apply:

- A sharp cut-off in the ACF after lag *q* suggests an MA(*q*) term; a sharp cut-off in
  the PACF after lag *p* suggests an AR(*p*) term.
- A negative spike at the seasonal lag after seasonal differencing suggests a seasonal
  MA(1) term.

So a seasonal ARIMA with weekly differencing and a seasonal MA(1), written
(p, d, q)(0, 1, 1)₇, is a sensible starting point, with small non-seasonal terms to soak
up the remaining short-range correlation.

## Do not over-trust the rules of thumb

ACF and PACF reading is a guide, not a proof. Real series rarely show clean cut-offs, and
several models usually fit about equally well. In the next lesson you will try a few
candidates and compare them with an information criterion (AIC) and, more importantly,
with forecast accuracy. Treat the analysis here as a way to narrow the search, not to
finish it.

### Key takeaways

- Use ADF and KPSS together, because their null hypotheses are opposite.
- Difference just enough: here, one weekly difference makes log sales stationary.
- Weekly patterns show up as ACF peaks at multiples of 7.
- A negative spike at lag 7 after weekly differencing suggests a seasonal MA(1) term.
