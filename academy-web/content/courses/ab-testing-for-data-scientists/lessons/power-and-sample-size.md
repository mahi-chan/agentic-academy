---
title: "Power, sample size and duration"
type: handsOn
estimatedMinutes: 75
objectives:
  - "Compute sample size for proportion and mean metrics with statsmodels"
  - "Turn available traffic into a minimum detectable effect and a duration in whole weeks"
  - "Validate a power calculation by simulation"
resources:
  - title: "statsmodels power_proportions_2indep"
    url: "https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.power_proportions_2indep.html"
    type: documentation
    source: "statsmodels"
    note: "Power for two independent proportions, a useful cross-check for the effect-size approach."
  - title: "statsmodels: Statistics stats"
    url: "https://www.statsmodels.org/stable/stats.html"
    type: documentation
    source: "statsmodels"
    note: "Lists NormalIndPower, TTestIndPower and the other power classes."
exercises:
  - title: "Plan for revenue too"
    prompt: |
      The product manager also wants to detect a 5% change in revenue per user. Using the
      standard deviation of revenue from the simulator, compute the sample size per arm
      with TTestIndPower. How many days of traffic is that at about 14,300 eligible users
      per day? What duration would you recommend, and what alternative could avoid a
      longer test?
    hint: "Cohen's d for a mean difference is the difference divided by the standard deviation."
    solution: |
      ```python
      from statsmodels.stats.power import TTestIndPower
      from abtest_sim import simulate_experiment
      d = simulate_experiment()
      m, sd = d["revenue"].mean(), d["revenue"].std()
      n = TTestIndPower().solve_power(effect_size=0.05 * m / sd, alpha=0.05, power=0.8)
      print(round(n), "per arm,", round(2 * n / 14_300, 1), "days")
      ```
      Revenue per user has a standard deviation more than four times its mean, so about
      120,000 users per arm are needed, roughly 17 days of traffic. Rounding up to whole
      weeks gives three weeks. Alternatives are to keep conversion as the primary metric
      and treat revenue as a guardrail with a looser threshold, or to reduce revenue's
      variance with CUPED and outlier capping (module 4), which can bring it back within
      two weeks.
quiz:
  - question: "Holding everything else fixed, how does the required sample size change if you halve the minimum detectable effect?"
    options:
      - "It doubles"
      - "It roughly quadruples"
      - "It halves"
    answer: 1
    explanation: "Sample size scales with one over the effect squared. Halving the effect multiplies the sample size by about four."
  - question: "Why round experiment duration up to whole weeks?"
    options:
      - "Statistical tests require it"
      - "User behaviour differs by day of week, so partial weeks over-represent some days"
      - "It reduces variance"
    answer: 1
    explanation: "Weekend and weekday users behave differently. Whole weeks give every day equal weight and make the result more representative."
  - question: "An experiment is planned with 80% power for a 5% lift. The true effect is 2%. What is likely to happen?"
    options:
      - "The test will almost certainly detect it"
      - "The test is underpowered for 2% and will usually not reach significance"
      - "The false positive rate rises"
    answer: 1
    explanation: "Power is specific to an effect size. For smaller true effects the same sample has much lower power."
videos:
  - youtubeId: "Rsc5znwR5FA"
    title: "Statistical Power, Clearly Explained!!!"
    channel: "StatQuest with Josh Starmer"
  - youtubeId: "VX_M3tIyiYk"
    title: "Power Analysis, Clearly Explained!!!"
    channel: "StatQuest with Josh Starmer"
---

The most common way an experiment fails is not a statistical error at the end. It is a
planning error at the start: the test was too small to detect any effect the change
could realistically have, so whatever happened, the result was "not significant". In
this lesson you compute how many users and how many days the checkout experiment
needs, and you check the calculation with the simulator.

## The four quantities

Sample size, effect size, significance level and power are linked: fix any three and the
fourth follows.

- **Alpha** (significance level), usually 0.05, two-sided.
- **Power**, usually 0.8: the probability of detecting the effect if it is real.
- **Minimum detectable effect** (MDE): the smallest effect worth detecting. It should
  come from the business, not from what is convenient. A change that costs a lot to
  maintain needs a larger effect to be worth shipping.
- **Sample size** per arm, and with it the duration.

## Sample size for conversion

For proportions, statsmodels works with Cohen's h, a variance-stabilised effect size.

```python title="plan.py"
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

baseline = 0.068                     # control conversion from historical data
mde_rel = 0.05                       # smallest relative lift worth detecting
target = baseline * (1 + mde_rel)

h = proportion_effectsize(target, baseline)
n_per_arm = NormalIndPower().solve_power(effect_size=h, alpha=0.05, power=0.8, ratio=1.0)
print(f"Cohen's h = {h:.4f}, users per arm = {n_per_arm:,.0f}")

daily_users = 14_300                 # eligible users per day, split across both arms
days = 2 * n_per_arm / daily_users
weeks = -(-days // 7)                # round up to whole weeks
print(f"{days:.1f} days of traffic -> run for {weeks:.0f} week(s)")
```

You should get about 88,000 users per arm and about 12 days, so the plan is two full
weeks. A useful rule of thumb gives nearly the same answer: n per arm is about
16 x p x (1 - p) / delta squared, where delta is the absolute difference. With p = 0.068
and delta = 0.0034, that is about 88,000.

## From traffic to minimum detectable effect

Often the traffic is fixed and the question is reversed: what can we detect in two
weeks? Solve for the effect size instead.

```python title="mde.py"
import numpy as np
from statsmodels.stats.power import NormalIndPower

baseline, n_per_arm = 0.068, 100_000
h = NormalIndPower().solve_power(nobs1=n_per_arm, alpha=0.05, power=0.8, ratio=1.0)
detectable = np.sin(np.arcsin(np.sqrt(baseline)) + h / 2) ** 2   # invert Cohen's h
print(f"MDE: {detectable - baseline:.4f} absolute, {detectable / baseline - 1:.1%} relative")
```

With 100,000 users per arm the MDE is about 4.7% relative. If the business only cares
about lifts of 10% or more, a much shorter test would do; if it wants to detect 2%, two
weeks is hopeless and the team should know that before building anything.

## Check it by simulation

Formulas rest on assumptions; the simulator does not. Run the experiment many times at
the planned size with the true lift set to the MDE, and count how often the z-test is
significant. You did this by hand in module 1 with binomial draws; with the full
simulator it looks like this:

```python title="check_power.py"
import numpy as np
from statsmodels.stats.proportion import proportions_ztest
from abtest_sim import simulate_experiment

hits = 0
for seed in range(300):
    d = simulate_experiment(n_users=176_000, lift=0.05, seed=1000 + seed)
    g = d.groupby("variant")["converted"].agg(["sum", "count"])
    hits += proportions_ztest(g["sum"].to_numpy(), g["count"].to_numpy())[1] < 0.05
print("simulated power:", hits / 300)
```

Expect a value near 0.8, within simulation noise of a few points. If a simulation
disagrees badly with a formula, trust neither until you know why.

## Practical rules

- **Run whole weeks**, at least one and preferably two, so weekday and weekend
  behaviour are both represented.
- **Decide the duration in advance** and do not stop early because the result looks
  good. Module 5 shows what happens if you do and how to plan interim looks properly.
- **Unequal splits** (for example 90/10 to limit risk) need more total traffic; set
  `ratio` accordingly.
- **Several treatments** split traffic further and need a multiple-comparison
  adjustment, which raises the sample size again.
- **Noisy metrics** like revenue need far more users; plan with the noisiest metric you
  must decide on, or reduce its variance.

## When the plan says the test cannot work

Sometimes the arithmetic is bad news: the MDE you can afford is far larger than any
effect the change could plausibly have. Running the test anyway wastes weeks and
produces a "not significant" result that people will misread as proof of no effect.
Better options are to choose a more sensitive primary metric closer to the change
(for example checkout completion among users who start checkout), to pool traffic from
more pages or countries, to use variance reduction, to accept a lower power and say so,
or to decide without an experiment and monitor after launch. Write whichever choice you
make into the plan.

### Key takeaways

- Fix alpha, power and a business-driven MDE, then compute sample size.
- Sample size grows with one over the effect squared; small effects are expensive.
- Convert sample size to whole weeks of traffic, or traffic to an MDE.
- Validate power calculations by simulation when the stakes are high.
