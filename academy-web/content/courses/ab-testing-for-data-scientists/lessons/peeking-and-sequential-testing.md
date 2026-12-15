---
title: "Peeking and sequential testing"
type: handsOn
estimatedMinutes: 80
objectives:
  - "Show by simulation how stopping at the first significant look inflates false positives"
  - "Compute always-valid p-values with a mixture sequential probability ratio test"
  - "Choose between fixed-horizon, group sequential and always-valid designs"
resources:
  - title: "Always Valid Inference: Bringing Sequential Analysis to A/B Testing"
    url: "https://arxiv.org/abs/1512.04922"
    type: paper
    source: "Johari, Pekelis and Walsh"
    note: "The always-valid p-values implemented in this lesson, and why peeking breaks ordinary ones."
  - title: "Trustworthy Online Controlled Experiments (book site)"
    url: "https://experimentguide.com"
    type: article
    source: "Kohavi, Tang and Xu"
    note: "Practical guidance on how long to run and when early stopping is acceptable."
exercises:
  - title: "Peek less often"
    prompt: |
      Modify peeking.py so the analyst only looks at the end of each week (days 7 and 14)
      and stops if either look is significant at 0.05. What is the false positive rate
      now? Then find, by trial, a single per-look threshold that brings the overall rate
      back to about 5% for two looks.
    hint: "Index the cumulative p-values at positions 6 and 13. Try thresholds between 0.025 and 0.035."
    solution: |
      ```python
      looks = pvals[[6, 13]]
      fp_two += (looks < 0.05).any()        # about 0.08
      fp_adj += (looks < 0.029).any()       # close to 0.05
      ```
      Two looks at 0.05 give roughly an 8% false positive rate. A per-look threshold of
      about 0.029 restores 5% overall, because the two looks are strongly correlated (the
      second contains the first week's data). This is the idea behind group sequential
      designs such as Pocock boundaries; O'Brien-Fleming boundaries instead spend very
      little alpha early and keep the final threshold close to 0.05.
quiz:
  - question: "Why does checking a fixed-horizon p-value every day and stopping at the first p < 0.05 inflate false positives?"
    options:
      - "Each look is another chance for random fluctuation to cross the threshold, and the procedure stops on the lucky ones"
      - "The data changes between days"
      - "P-values only work on Mondays"
    answer: 0
    explanation: "Under the null, the running p-value wanders. Stopping the first time it dips below 0.05 picks those dips, giving a false positive rate far above 5%."
  - question: "What does an always-valid p-value guarantee?"
    options:
      - "It is always below 0.05"
      - "The false positive rate stays at most alpha no matter when you stop, even if you look continuously"
      - "It has more power than a fixed-horizon test"
    answer: 1
    explanation: "Always-valid inference controls error under optional stopping. The price is lower power than a fixed test that looks only once at the same sample size."
  - question: "When is a fixed-horizon test with one look the best choice?"
    options:
      - "When you can wait for the planned end and want the most power for the traffic"
      - "When you must monitor for harm every hour"
      - "Never"
    answer: 0
    explanation: "A single pre-planned look is the most powerful design at a given sample size. Sequential designs trade some power for the ability to stop early."
videos:
  - youtubeId: "IFhbp8VHjUo"
    title: "Anytime-valid testing and confidence intervals in contingency tables (Rosanne Turner)"
    channel: "Centrum Wiskunde & Informatica"
---

Everyone wants to look at results early. Product managers check dashboards daily, and
when the p-value dips below 0.05 on day four the pressure to stop and ship is intense.
This lesson shows, with a simulation, why that habit quietly turns a 5% false positive
rate into more than 20%, and how sequential methods let you look as often as you like
without cheating.

## Peeking by simulation

The simulation below runs 2,000 A/A experiments, in which both arms convert at
exactly 6.8%. Each day adds about 7,150 users per arm. One analyst looks only at the
planned end; another checks every day and stops the first time p < 0.05.

```python title="peeking.py"
import numpy as np
from scipy import stats

rng = np.random.default_rng(0)
p, daily, days, sims = 0.068, 7_150, 14, 2_000     # A/A: both arms convert at 6.8%

def z_pvalue(x_t, n_t, x_c, n_c):
    pt, pc = x_t / n_t, x_c / n_c
    pool = (x_t + x_c) / (n_t + n_c)
    se = np.sqrt(pool * (1 - pool) * (1 / n_t + 1 / n_c))
    return 2 * stats.norm.sf(np.abs(pt - pc) / se)

fp_end = fp_peek = 0
for _ in range(sims):
    x_t = np.cumsum(rng.binomial(daily, p, days))   # cumulative conversions by day
    x_c = np.cumsum(rng.binomial(daily, p, days))
    n = daily * np.arange(1, days + 1)
    pvals = z_pvalue(x_t, n, x_c, n)
    fp_end += pvals[-1] < 0.05                      # one look, at the planned end
    fp_peek += (pvals < 0.05).any()                 # stop on the first significant day
print(f"false positive rate, single look: {fp_end / sims:.3f}")
print(f"false positive rate, peeking daily: {fp_peek / sims:.3f}")
```

The single look gives about 5% false positives, as promised. The daily peeker gets
about 22%: more than four times as many false wins, without doing anything that feels
wrong. The more often you look, the worse it gets; continuous monitoring with ordinary
p-values eventually declares significance in almost every null experiment.

## Always-valid p-values

Sequential tests are designed for repeated looks. The mixture sequential probability
ratio test (mSPRT) computes, at each look, a likelihood ratio comparing "some effect,
drawn from a prior of width tau" against "no effect". By a classical result about
likelihood ratios, the chance that this ratio ever exceeds 1/alpha under the null is at
most alpha. Its reciprocal, kept as a running minimum, is an always-valid p-value: stop
whenever it drops below 0.05, and the false positive rate stays below 5%.

```python title="msprt.py"
import numpy as np

def msprt_pvalues(x_t, n_t, x_c, n_c, tau2=1e-5):
    """Always-valid p-values for a difference in proportions (normal mixture SPRT).

    Inputs are cumulative counts at each look. tau2 is the variance of the mixing
    prior on the true difference; choose it near the squared size of effects you expect.
    """
    pt, pc = x_t / n_t, x_c / n_c
    v = pt * (1 - pt) / n_t + pc * (1 - pc) / n_c          # variance of the difference
    diff = pt - pc
    lam = np.sqrt(v / (v + tau2)) * np.exp(tau2 * diff**2 / (2 * v * (v + tau2)))
    return np.minimum.accumulate(np.minimum(1.0, 1.0 / lam))  # p-value never goes up

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    p, daily, days, sims = 0.068, 7_150, 14, 2_000
    for lift, label in [(0.0, "A/A false positive rate"), (0.05, "power at a 5% lift")]:
        hits = 0
        for _ in range(sims):
            x_t = np.cumsum(rng.binomial(daily, p * (1 + lift), days))
            x_c = np.cumsum(rng.binomial(daily, p, days))
            n = daily * np.arange(1, days + 1)
            hits += (msprt_pvalues(x_t, n, x_c, n) < 0.05).any()
        print(f"{label}, peeking daily with always-valid p-values: {hits / sims:.3f}")
```

The A/A false positive rate with daily peeking is about 1%, well under the 5% cap. The
price shows in the second line: with the same 14 days and a true 5% lift, the
sequential test detects the effect in only about 57% of experiments, against about 84%
for a single fixed-horizon look. Sequential tests buy the freedom to stop early, and
they pay for it with power when the effect is small. They shine when effects are large
(you stop days early) or when you must stop quickly on harm.

The `tau2` parameter is the prior variance of the effect. Set it near the square of the
effects you expect (here about 0.0032 squared, so 1e-5). Results are not very sensitive
to it within a factor of a few.

## Three designs

- **Fixed horizon:** plan the sample size, look once at the end. Most power, no early
  stopping. Dashboards should hide p-values until the end, or label them as not for
  decisions.
- **Group sequential:** plan a few looks (for example weekly) with adjusted
  thresholds, such as O'Brien-Fleming boundaries that are very strict early and close
  to 0.05 at the end. Little power lost, some early stopping.
- **Always valid:** look continuously with mSPRT or similar methods. Maximum
  flexibility, the most power lost for small effects. Common in platforms that let
  anyone view results at any time.

Whatever you choose, write it in the plan before launch.

## Stopping for harm

Guardrails are a different case. If the new checkout breaks payments for some users, you
want to stop within hours, not weeks. Monitoring guardrails with sequential tests or
simple alert thresholds is good practice, and stopping a harmful experiment early is
always acceptable; it is stopping early for success that needs a valid method.

### Key takeaways

- Peeking at fixed-horizon p-values and stopping on significance inflates false positives dramatically.
- Always-valid p-values control error under any stopping rule, at a cost in power.
- Group sequential designs with a few planned looks are a good middle ground.
- Decide the analysis schedule before launch; stopping early for harm is always fine.
