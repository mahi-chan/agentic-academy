---
title: "Revenue, skewed metrics and ratio metrics"
type: handsOn
estimatedMinutes: 85
objectives:
  - "Analyse heavy-tailed revenue with Welch's t-test, the bootstrap and capping"
  - "Compute correct standard errors for ratio metrics with the delta method"
  - "Confirm a delta-method result with a user-level bootstrap"
resources:
  - title: "Applying the Delta Method in Metric Analytics"
    url: "https://arxiv.org/abs/1803.06336"
    type: paper
    source: "Deng, Knoblich and Lu"
    note: "The formula used here, with worked examples and extensions."
  - title: "scipy.stats.bootstrap"
    url: "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html"
    type: documentation
    source: "SciPy"
    note: "Percentile and BCa intervals, multi-sample statistics and vectorised resampling."
exercises:
  - title: "How much does the naive method lie?"
    prompt: |
      Run 500 A/A experiments with the simulator (lift=0, 20,000 users, different seeds).
      For each, test the click-per-session difference twice: with the session-level naive
      standard error and with the delta-method standard error. What share of experiments
      is "significant" at 0.05 under each method?
    hint: "Reuse ratio_mean_var from ratio.py, and compute the naive SE the same way as in the lesson."
    solution: |
      ```python
      import numpy as np
      from scipy import stats
      from abtest_sim import simulate_experiment
      from ratio import ratio_mean_var  # put the script body under if __name__ == "__main__" first

      fp_naive = fp_delta = 0
      for seed in range(500):
          d = simulate_experiment(n_users=20_000, lift=0.0, seed=seed)
          r, v, s = {}, {}, {}
          for k, g in d.groupby("variant"):
              r[k], v[k] = ratio_mean_var(g["clicks"].to_numpy(float), g["sessions"].to_numpy(float))
              s[k] = g["sessions"].sum()
          diff = r["treatment"] - r["control"]
          se_delta = np.sqrt(v["treatment"] + v["control"])
          se_naive = np.sqrt(r["treatment"] / s["treatment"] + r["control"] / s["control"])
          fp_delta += 2 * stats.norm.sf(abs(diff / se_delta)) < 0.05
          fp_naive += 2 * stats.norm.sf(abs(diff / se_naive)) < 0.05
      print(fp_naive / 500, fp_delta / 500)
      ```
      The delta method gives a false positive rate close to the promised 5%. The naive
      method, which underestimates the standard error by about a third, gives roughly
      15%: about three times as many false positives. Every team that analyses ratio metrics at the wrong
      level ships some of those false wins.
quiz:
  - question: "Why is revenue per user much harder to detect changes in than conversion?"
    options:
      - "Revenue is not normally distributed and has a very large variance relative to its mean"
      - "Revenue cannot be averaged"
      - "Revenue is not affected by checkout changes"
    answer: 0
    explanation: "Most users spend nothing and a few spend a lot, so the standard deviation is several times the mean. Required sample size scales with variance."
  - question: "When is it legitimate to cap revenue at the 99.9th percentile?"
    options:
      - "Whenever it makes the result significant"
      - "When the cap and its percentile are chosen in the plan, applied to both arms from pooled data, and reported"
      - "Only for the treatment group"
    answer: 1
    explanation: "Capping is a variance-reduction choice that slightly changes the metric's meaning. It is fine if decided in advance and applied symmetrically."
  - question: "Clicks per session is computed as total clicks divided by total sessions in each arm. What is the independent unit for its standard error?"
    options:
      - "The session"
      - "The click"
      - "The user, because users were randomised and their sessions are correlated"
    answer: 2
    explanation: "Independence comes from randomisation, which happened at the user level. The delta method computes the ratio's variance from user-level sums."
videos:
  - youtubeId: "Xz0x-8-cgaQ"
    title: "Bootstrapping Main Ideas!!!"
    channel: "StatQuest with Josh Starmer"
---

Conversion is a friendly metric. Revenue and ratio metrics are not: revenue is
dominated by a few large spenders, and ratios such as clicks per session have a
denominator that is itself random and clustered within users. Both are routinely
analysed wrongly. In this lesson you analyse revenue per user three ways and compute
the click-per-session metric with a correct standard error.

## Revenue per user

Revenue per assigned user includes every user, mostly zeros. Its distribution has a
huge spike at zero and a long right tail. The central limit theorem still applies to
the mean with 100,000 users per arm, so Welch's t-test (which does not assume equal
variances) is usually fine. The bootstrap is a check that needs no normality
assumption, and capping extreme values is a pre-registered way to reduce variance.

```python title="revenue.py"
import numpy as np
from scipy import stats
from abtest_sim import simulate_experiment

df = simulate_experiment()
t = df.loc[df.variant == "treatment", "revenue"].to_numpy()
c = df.loc[df.variant == "control", "revenue"].to_numpy()

# 1. Welch's t-test and a normal-approximation interval
res = stats.ttest_ind(t, c, equal_var=False)
ci = res.confidence_interval(confidence_level=0.95)
print(f"revenue/user  control {c.mean():.3f}  treatment {t.mean():.3f}  "
      f"diff {t.mean() - c.mean():+.3f}  95% CI [{ci.low:+.3f}, {ci.high:+.3f}]  p = {res.pvalue:.3f}")

# 2. Bootstrap interval for the difference in means (no normality assumption)
boot = stats.bootstrap((t, c), lambda a, b, axis: a.mean(axis) - b.mean(axis),
                       n_resamples=2000, method="percentile", vectorized=True,
                       random_state=np.random.default_rng(0))
print("bootstrap 95% CI", boot.confidence_interval)

# 3. Capping extreme values at a pre-registered percentile of the pooled data
cap = np.percentile(np.concatenate([t, c]), 99.9)
res_cap = stats.ttest_ind(np.minimum(t, cap), np.minimum(c, cap), equal_var=False)
print(f"capped at {cap:.0f}: p = {res_cap.pvalue:.3f}")
```

With the default seed: control about 2.96 and treatment about 3.10 per user, a
difference of about +0.13 with a 95% interval of roughly [+0.02, +0.25] and p about
0.025. The bootstrap interval agrees closely, confirming the normal approximation is
fine at this sample size. Capping at the 99.9th percentile changes little here because
the simulator has no extreme wholesale buyers; in real shops it often removes a large
share of the variance.

The revenue result is significant in this run, but remember the plan: revenue needed
about 120,000 users per arm for 80% power at a 5% effect, and the test had about
100,000. A significant result from an underpowered test is more likely than usual to
overestimate the effect (the "winner's curse"), so treat the size with caution.

## Ratio metrics and the delta method

Clicks per session is computed as total clicks divided by total sessions in each arm.
Users were randomised, not sessions, and a user's sessions are correlated: some users
click a lot in every session, others rarely. Treating each session as an independent
observation underestimates the variance.

The delta method approximates the variance of a ratio of two means. With per-user
numerator X and denominator Y, the variance of mean(X) / mean(Y) is approximately
Var(X)/(n m_Y^2) - 2 m_X Cov(X,Y)/(n m_Y^3) + m_X^2 Var(Y)/(n m_Y^4), all computed over
users.

```python title="ratio.py"
import numpy as np
from scipy import stats
from abtest_sim import simulate_experiment

df = simulate_experiment()

def ratio_mean_var(num, den):
    """Ratio of sums and its delta-method variance, with users as the independent unit."""
    n = len(num)
    mx, my = num.mean(), den.mean()
    vx, vy = num.var(ddof=1), den.var(ddof=1)
    cxy = np.cov(num, den, ddof=1)[0, 1]
    r = mx / my
    var = (vx / my**2 - 2 * mx * cxy / my**3 + mx**2 * vy / my**4) / n
    return r, var

out = {}
for v, g in df.groupby("variant"):
    out[v] = ratio_mean_var(g["clicks"].to_numpy(float), g["sessions"].to_numpy(float))

(r_t, v_t), (r_c, v_c) = out["treatment"], out["control"]
diff, se = r_t - r_c, np.sqrt(v_t + v_c)
p = 2 * stats.norm.sf(abs(diff / se))
print(f"CTR control {r_c:.4f} treatment {r_t:.4f} diff {diff:+.5f} "
      f"95% CI [{diff - 1.96 * se:+.5f}, {diff + 1.96 * se:+.5f}] p = {p:.3f}")

# Check with a user-level bootstrap: resample users, keep each user's clicks and sessions together
rng = np.random.default_rng(0)
boots = []
for _ in range(500):
    r = {}
    for v, g in df.groupby("variant"):
        idx = rng.integers(0, len(g), len(g))
        r[v] = g["clicks"].to_numpy()[idx].sum() / g["sessions"].to_numpy()[idx].sum()
    boots.append(r["treatment"] - r["control"])
print(f"bootstrap SE {np.std(boots, ddof=1):.5f}")

# The wrong way: treating every session as independent (Poisson clicks per session)
n_t = df.loc[df.variant == "treatment", "sessions"].sum()
n_c = df.loc[df.variant == "control", "sessions"].sum()
naive_se = np.sqrt(r_t / n_t + r_c / n_c)
print(f"session-level naive SE {naive_se:.5f} vs delta-method SE {se:.5f}")
```

You should see the delta-method and bootstrap standard errors agree (about 0.0024 to
0.0025), while the session-level naive standard error is about a third smaller. That
gap is not academic: as the exercise shows, it roughly triples the false positive rate.

## Choosing between methods

- **Means of per-user values** (conversion, revenue per user, sessions per user): a
  z-test or Welch's t-test on one row per user.
- **Ratios whose denominator is not the randomisation unit** (clicks per session,
  revenue per order, latency per request): the delta method, or a bootstrap that
  resamples users.
- **Percentiles** such as 95th-percentile latency: bootstrap by user, or specialised
  quantile methods.
- **Very small samples or extreme skew**: bootstrap or permutation tests, and an
  honest note that results are fragile.

The bootstrap is general but slow at scale; the delta method is instant. Platforms use
the delta method in production and the bootstrap to validate it, exactly as you did
here.

## Reporting relative effects for means

Product managers usually think in relative terms: "revenue per user rose 4.5%". The
relative lift is itself a ratio, of the treatment mean to the control mean, so its
interval should also come from the delta method or a bootstrap rather than from
dividing the absolute interval by the control mean. With the bootstrap you simply
change the statistic to `a.mean(axis) / b.mean(axis) - 1`. Report both the absolute
and the relative effect, as you did for conversion, and keep the units explicit.

### Key takeaways

- Revenue per user is noisy; plan for it and consider pre-registered capping.
- Welch's t-test with a bootstrap check is a solid default for means.
- Ratio metrics need user-level standard errors: delta method or user bootstrap.
- Naive session-level analysis can triple the false positive rate.
