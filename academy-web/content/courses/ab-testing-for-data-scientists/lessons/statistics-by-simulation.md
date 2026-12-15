---
title: "Statistics by simulation"
type: handsOn
estimatedMinutes: 75
objectives:
  - "Generate the course's simulated checkout experiment from a fixed seed"
  - "Compute a p-value with a permutation test and explain what it means"
  - "Verify confidence interval coverage and power by repeated simulation"
resources:
  - title: "numpy.random.Generator"
    url: "https://numpy.org/doc/stable/reference/random/generator.html"
    type: documentation
    source: "NumPy"
    note: "The random number API used by the simulator and every simulation in the course."
  - title: "scipy.stats.permutation_test"
    url: "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html"
    type: documentation
    source: "SciPy"
    note: "A general-purpose implementation of the permutation test you write by hand here."
exercises:
  - title: "P-values under the null"
    prompt: |
      Generate 1,000 A/A experiments with the simulator (lift=0, a different seed each
      time, 20,000 users each to keep it fast). For each, compute the two-sided p-value
      of the conversion difference with a z-test. Plot a histogram of the p-values. What
      shape do you expect, and what share fall below 0.05?
    hint: "statsmodels.stats.proportion.proportions_ztest takes arrays of successes and of totals and returns the statistic and the p-value."
    solution: |
      ```python
      import numpy as np
      from statsmodels.stats.proportion import proportions_ztest
      from abtest_sim import simulate_experiment

      pvals = []
      for seed in range(1000):
          d = simulate_experiment(n_users=20_000, lift=0.0, seed=seed)
          g = d.groupby("variant")["converted"].agg(["sum", "count"])
          pvals.append(proportions_ztest(g["sum"].to_numpy(), g["count"].to_numpy())[1])
      print(np.mean(np.array(pvals) < 0.05))
      ```
      Under the null hypothesis, p-values are uniformly distributed between 0 and 1, so
      the histogram is flat and about 5% fall below 0.05. That 5% is the false positive
      rate you accept by using 0.05 as the threshold. A spike near zero in an A/A test
      means the analysis or the pipeline is broken.
quiz:
  - question: "A test reports p = 0.03. Which statement is correct?"
    options:
      - "There is a 3% probability that the treatment has no effect"
      - "If there were truly no effect, a difference at least this large would appear about 3% of the time"
      - "The treatment improves the metric by 3%"
    answer: 1
    explanation: "A p-value is computed assuming the null hypothesis is true. It is not the probability that the null is true."
  - question: "What does '95% confidence interval' promise?"
    options:
      - "The true effect lies in this specific interval with 95% probability"
      - "If the experiment were repeated many times, about 95% of the intervals built this way would contain the true effect"
      - "95% of users experienced an effect in this range"
    answer: 1
    explanation: "The 95% is a property of the procedure, which is exactly what the coverage simulation in this lesson checks."
  - question: "In the power simulation, 84% of experiments with a true 5% lift were significant. What happened in the other 16%?"
    options:
      - "False positives"
      - "False negatives: a real effect existed but the test did not detect it"
      - "Sample ratio mismatch"
    answer: 1
    explanation: "Power is the probability of detecting an effect that exists. Missing a real effect is a type II error."
videos:
  - youtubeId: "zeJD6dqJ5lo"
    title: "But what is the Central Limit Theorem?"
    channel: "3Blue1Brown"
  - youtubeId: "0oc49DyA3hU"
    title: "Hypothesis Testing and The Null Hypothesis, Clearly Explained!!!"
    channel: "StatQuest with Josh Starmer"
---

Most confusion about A/B testing comes from statistics learned as formulas. In this
lesson you rebuild the key ideas, p-values, confidence intervals, false positives and
power, by simulation. You also write the simulator that generates the data for the
rest of the course. Because you control the truth inside the simulator, every method
you learn can be checked against it.

## The simulator

```python title="abtest_sim.py"
import numpy as np
import pandas as pd

def simulate_experiment(n_users=200_000, lift=0.05, days=14, seed=42, srm=False, novelty=False):
    """Simulate a checkout experiment: one row per user."""
    rng = np.random.default_rng(seed)
    n = n_users
    variant = rng.choice(["control", "treatment"], size=n)
    device = rng.choice(["desktop", "mobile", "tablet"], size=n, p=[0.45, 0.50, 0.05])
    country = rng.choice(["BD", "IN", "US", "GB", "DE"], size=n, p=[0.30, 0.25, 0.25, 0.10, 0.10])
    day = rng.integers(0, days, size=n)                       # first day in the experiment
    engagement = rng.gamma(1.2, 1.0, size=n)                  # hidden user propensity to buy
    basket = rng.gamma(4.0, 10.0, size=n)                     # hidden typical basket size

    # pre-period behaviour (the weeks before assignment) shares the same propensities
    pre_orders = rng.poisson(0.12 * engagement)
    pre_revenue = pre_orders * basket * rng.lognormal(0, 0.2, size=n)
    pre_sessions = 1 + rng.poisson(2.0 * engagement)

    effect = np.where(variant == "treatment", lift, 0.0)
    if novelty:                                               # lift is larger in the first days
        effect = effect * (1 + 2.0 * np.exp(-day / 2.0))
    orders = rng.poisson(0.06 * engagement * (1 + effect))
    converted = orders > 0
    revenue = orders * basket * rng.lognormal(0, 0.2, size=n)
    sessions = 1 + rng.poisson(1.0 * engagement * (1 + 0.5 * effect))
    clicks = rng.binomial(sessions * 3, rng.beta(0.5, 4.5, size=n))   # each user has their own click habit

    df = pd.DataFrame({
        "user_id": np.arange(n), "variant": variant, "device": device, "country": country,
        "day": day, "pre_revenue": pre_revenue.round(2), "pre_sessions": pre_sessions,
        "sessions": sessions, "clicks": clicks, "converted": converted.astype(int),
        "revenue": revenue.round(2),
    })
    if srm:                                                   # a logging bug drops low-engagement treatment users
        lost = (df.variant == "treatment") & (engagement < 0.4) & (rng.random(n) < 0.5)
        df = df[~lost].reset_index(drop=True)
    return df

if __name__ == "__main__":
    df = simulate_experiment()
    df.to_csv("experiment.csv", index=False)
    print(df.head())
    print(df.groupby("variant")[["converted", "revenue", "pre_revenue"]].mean())
```

Each user has hidden traits: a propensity to buy, a typical basket size and a click habit. The same
traits drive both the pre-experiment columns (`pre_revenue`, `pre_sessions`) and the
outcomes, which is why module 4 can use the pre-period to reduce noise. The treatment
multiplies the purchase rate by `1 + lift`, so the true relative lift in orders is
5% by default. Two switches create realistic problems for later modules: `srm=True`
loses some treatment users through a logging bug, and `novelty=True` makes the effect
larger in the first days.

Run `python abtest_sim.py` to write `experiment.csv`. With the default seed you should
see a control conversion rate of about 6.8% and a treatment rate about 4% higher.
Is that difference real, or could chance produce it?

## A p-value from first principles

If the variant had no effect, the labels "control" and "treatment" would be arbitrary.
Shuffle them, recompute the difference, and repeat: the results show what differences
chance alone produces. The share of shuffled differences at least as extreme as the
one observed is the p-value.

```python title="null.py"
import numpy as np
from abtest_sim import simulate_experiment

df = simulate_experiment()
rng = np.random.default_rng(0)
y = df["converted"].to_numpy()
is_t = (df["variant"] == "treatment").to_numpy()
observed = y[is_t].mean() - y[~is_t].mean()

# Permutation test: if the variant label did not matter, shuffling it changes nothing.
null = np.empty(2000)
for i in range(len(null)):
    shuffled = rng.permutation(is_t)
    null[i] = y[shuffled].mean() - y[~shuffled].mean()
p_value = (np.abs(null) >= abs(observed)).mean()
print(f"observed difference {observed:.5f}, permutation p-value {p_value:.4f}")
```

With the default data the observed difference is about 0.29 percentage points and the
p-value about 0.01. Read it precisely: if the checkout redesign did nothing, a gap this
large would appear in roughly 1% of experiments of this size. It does not say there is
a 99% chance the redesign works. The standard z-test you will use in module 3 gives
almost the same answer in a fraction of a second, because with this many users the
difference is very close to normally distributed.

## Errors you choose to accept

Two kinds of mistakes are possible. A **false positive** (type I error) declares an
effect when there is none; the significance level alpha, usually 0.05, caps how often
that happens when the null is true. A **false negative** (type II error) misses a real
effect; **power** is the probability of avoiding it, conventionally targeted at 80%.
Alpha is set by convention and the cost of a wrong launch; power is set by sample size,
which module 2 calculates.

## Checking intervals and power by simulation

Formulas for confidence intervals rest on approximations. You can check them directly:
simulate thousands of experiments with a known true effect, build the interval each
time, and count how often it contains the truth.

```python title="coverage.py"
import numpy as np

rng = np.random.default_rng(1)
p_c, p_t, n = 0.068, 0.068 * 1.05, 100_000     # true rates per arm, users per arm
true_diff, covered, rejected = p_t - p_c, 0, 0
for _ in range(5_000):
    c = rng.binomial(n, p_c) / n
    t = rng.binomial(n, p_t) / n
    se = np.sqrt(c * (1 - c) / n + t * (1 - t) / n)
    lo, hi = (t - c) - 1.96 * se, (t - c) + 1.96 * se
    covered += lo <= true_diff <= hi
    rejected += lo > 0 or hi < 0
print(f"95% CI coverage {covered / 5000:.3f}, power (share significant) {rejected / 5000:.3f}")
```

You should see coverage of about 0.95, confirming the normal approximation is fine at
this scale, and a power of about 0.84: with 100,000 users per arm, a true 5% lift on a
6.8% base rate is detected in about five experiments out of six. In other words, even a
correctly designed experiment for a real effect fails to reach significance one time
in six. Keep that in mind the next time a "failed" test is used as proof that an idea
does not work.

## Why simulation is worth the habit

Simulation is not only a teaching device. Practitioners use it to check an unusual
metric's false positive rate, to validate a new analysis method before trusting it, and
to estimate power when no formula exists. A few dozen lines of NumPy can settle
questions that would otherwise be argued about in meetings.

### Key takeaways

- The simulator gives you data with a known truth; use it to check every method.
- A p-value is the chance of a result this extreme if there were no effect, nothing more.
- Alpha bounds false positives; power is the chance of catching a real effect.
- Simulate to check coverage, error rates and power whenever you are unsure.
