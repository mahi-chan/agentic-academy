---
title: "Sensitivity analysis, refutation tests and reporting a causal estimate"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Run DoWhy's placebo, random common cause and data subset refuters and interpret their p-values"
  - "Benchmark a hypothetical hidden confounder against the observed ones by leaving each out"
  - "Compute how strong an unmeasured confounder would need to be to explain an estimate away"
  - "Write up a causal estimate with its population, assumptions, checks and limits"
resources:
  - title: "Making sense of sensitivity: extending omitted variable bias"
    url: "https://ideas.repec.org/a/bla/jorssb/v82y2020i1p39-67.html"
    type: paper
    source: "Carlos Cinelli and Chad Hazlett, JRSS Series B, 2020"
    note: "The modern framework for regression sensitivity analysis, including benchmarking against observed covariates."
  - title: "DoWhy on GitHub"
    url: "https://github.com/py-why/dowhy"
    type: repository
    source: "PyWhy"
    note: "Source, examples and the link to the full documentation for every refuter."
videos:
  - youtubeId: "IXNMYqUsBBQ"
    title: "7.1 - Unobserved Confounding, Bounds Intro, and Lecture Outline"
    channel: "Brady Neal - Causal Inference"
    note: "What you can still say when you cannot rule out a hidden confounder: bounds and sensitivity."
exercises:
  - title: "Simulate a hidden confounder with DoWhy"
    prompt: |
      DoWhy's `add_unobserved_common_cause` refuter simulates a confounder that flips some customers'
      treatment and adds to their outcome, then re-estimates. Run it with
      `confounders_effect_on_treatment="binary_flip"`, `confounders_effect_on_outcome="linear"`,
      treatment strengths of 0.02, 0.05 and 0.1, and outcome strength 100 times the treatment strength.
      How fast does the estimate fall? Compare with the bias grid in robustness.py.
    hint: "Build the CausalModel as in refutations(), then call model.refute_estimate(estimand, estimate, method_name='add_unobserved_common_cause', ...)."
    solution: |
      ```python
      import warnings

      from dowhy import CausalModel

      from adjust import GRAPH
      from data import COVARIATES, load_customers, study_population

      warnings.filterwarnings("ignore")
      study = study_population(load_customers())
      cols = COVARIATES + ["joined", "spend_after", "visits_after", "survey_response"]
      model = CausalModel(data=study[cols], treatment="joined", outcome="spend_after", graph=GRAPH)
      estimand = model.identify_effect(proceed_when_unidentifiable=True)
      estimate = model.estimate_effect(estimand, method_name="backdoor.linear_regression")
      for strength in (0.02, 0.05, 0.1):
          r = model.refute_estimate(estimand, estimate, method_name="add_unobserved_common_cause",
                                    confounders_effect_on_treatment="binary_flip",
                                    confounders_effect_on_outcome="linear",
                                    effect_strength_on_treatment=strength,
                                    effect_strength_on_outcome=strength * 100)
          print(f"strength {strength}: new effect {r.new_effect:.1f}")
      ```

      The estimates come out around 56, 47 and 35, and change by a couple of dollars from run to run
      because the simulated confounder is random. Even the strongest setting, which flips a tenth of
      treatment values, leaves a clearly positive effect. Like the bias grid, it tells you how strong
      a hidden factor would have to be; it cannot tell you whether one exists.
quiz:
  - question: "DoWhy's placebo treatment refuter replaces 'joined' with a random permutation and gives a new effect of -0.2 with a p-value of 0.46. Is that a pass?"
    options:
      - "Yes: the p-value tests whether the placebo estimates are consistent with a true effect of zero, and they are"
      - "No: a pass needs a p-value below 0.05"
      - "No: the new effect should equal the original"
    answer: 0
    explanation: "For refuters, a large p-value means no evidence of a problem. A placebo estimate far from zero, with a small p-value, would suggest the method finds effects where none can exist."
  - question: "Leaving out email_opt_in moves the estimate by +1.3. What does that tell you about a hidden confounder?"
    options:
      - "A hidden confounder as strong as email opt-in would shift the estimate by about that much, so it would take something far stronger than most observed covariates to explain the effect away"
      - "That email opt-in is not a confounder"
      - "That there is no hidden confounder"
    answer: 0
    explanation: "Benchmarking calibrates the unknown against the known. Only prior_spend moves the estimate a lot; a hidden confounder would have to be roughly that strong to matter."
---

## The assumption you cannot test

Every adjustment estimate in this course rests on no unmeasured confounding. You cannot test it, but
you can ask two useful questions:

1. **Does the analysis behave as it should** when you change the data in ways that should, or should
   not, move the estimate? These are **refutation tests**.
2. **How strong would a hidden confounder have to be** to change the conclusion? That is **sensitivity
   analysis**. It turns "we might have missed something" into a number people can argue about.

## robustness.py

```python title="robustness.py"
"""How much should we trust the estimate? Refutation tests and a sensitivity analysis."""
import warnings

import numpy as np
from dowhy import CausalModel

from adjust import GRAPH, ols_effect
from data import COVARIATES, load_customers, study_population

warnings.filterwarnings("ignore")


def refutations(df, n_sims=50):
    """DoWhy's built-in checks: each changes the data in a way that should (or should not) move the estimate."""
    model = CausalModel(data=df, treatment="joined", outcome="spend_after", graph=GRAPH)
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(estimand, method_name="backdoor.linear_regression")
    checks = {
        "placebo treatment": dict(method_name="placebo_treatment_refuter", placebo_type="permute"),
        "random common cause": dict(method_name="random_common_cause"),
        "half of the data": dict(method_name="data_subset_refuter", subset_fraction=0.5),
    }
    results = {}
    for name, kwargs in checks.items():
        r = model.refute_estimate(estimand, estimate, num_simulations=n_sims, random_seed=0, **kwargs)
        results[name] = (r.new_effect, r.refutation_result["p_value"])
    return estimate.value, results


def benchmark_leave_one_out(df):
    """How far the estimate moves when each observed confounder is left out."""
    full, _ = ols_effect(df, COVARIATES)
    return full, {c: ols_effect(df, [x for x in COVARIATES if x != c])[0] - full for c in COVARIATES}


def bias_grid(estimate, gammas=(10, 25, 50, 100), deltas=(0.1, 0.25, 0.5)):
    """Omitted-variable bias for a binary hidden trait U: bias = gamma x delta.

    gamma: extra 6-month spend from having U; delta: how much more common U is among members,
    after the covariates. The estimate minus the bias is what remains of the effect.
    """
    print("remaining effect if a hidden binary trait existed (rows: gamma in $, columns: delta):")
    print("        " + "".join(f"{d:>8}" for d in deltas))
    for g in gammas:
        print(f"  {g:>4}  " + "".join(f"{estimate - g * d:8.1f}" for d in deltas))


def main():
    study = study_population(load_customers())
    cols = COVARIATES + ["joined", "spend_after", "visits_after", "survey_response"]
    value, results = refutations(study[cols])
    print(f"estimate {value:.1f}")
    for name, (new, p) in results.items():
        print(f"  {name:<20} new effect {new:7.1f}   p-value {p:.2f}")

    full, shifts = benchmark_leave_one_out(study)
    print("\nleave one confounder out (change in the estimate):")
    for c, s in sorted(shifts.items(), key=lambda kv: -abs(kv[1])):
        print(f"  without {c:<14} {s:+7.1f}")
    print()
    bias_grid(full)
    print(f"\nto explain away all of {full:.1f}, gamma x delta must reach {full:.1f}: "
          f"for example a trait worth ${full / 0.5:.0f} that is 50 points more common among members")


if __name__ == "__main__":
    main()
```

```bash title="terminal"
python robustness.py
```

```text title="output"
estimate 61.9
  placebo treatment    new effect    -0.2   p-value 0.46
  random common cause  new effect    61.9   p-value 0.45
  half of the data     new effect    62.1   p-value 0.44

leave one confounder out (change in the estimate):
  without prior_spend      +63.1
  without email_opt_in      +1.3
  without prior_visits      +1.0
  without age               -0.1
  without urban             +0.1
  without tenure_months     +0.0

remaining effect if a hidden binary trait existed (rows: gamma in $, columns: delta):
             0.1    0.25     0.5
    10      60.8    59.3    56.8
    25      59.3    55.6    49.3
    50      56.8    49.3    36.8
   100      51.8    36.8    11.8

to explain away all of 61.8, gamma x delta must reach 61.8: for example a trait worth $124 that is 50 points more common among members
```

The estimate printed first, 61.9, is DoWhy's, with its five-variable adjustment set. The sensitivity
part uses the six-covariate regression from module 2, 61.8.

## Refutation tests

DoWhy's `refute_estimate` reruns the estimate many times on altered data.

- **Placebo treatment** replaces `joined` with a shuffled copy. A shuffled treatment cannot have an
  effect, so the new estimate should be near zero. It is -0.2.
- **Random common cause** adds a column of noise as an extra confounder. Adjusting for noise should
  change nothing. The estimate stays at 61.9.
- **Data subset** re-estimates on random halves of the data. A stable method should give similar
  answers. It gives 62.1 on average.

How to read DoWhy's p-values: for these refuters, a *large* p-value is a pass. For the placebo, DoWhy
asks whether zero (the effect a placebo should have) is consistent with the spread of placebo
estimates; for the other two, it asks whether the original estimate is consistent with the spread of
re-estimates. All three p-values are around 0.45, so no test flags a problem.

Be clear about what these tests do not do. Passing them shows the code and the estimator are not
broken and the result does not hinge on a few customers. None of them can detect a confounder you did
not measure.

## Benchmarking against what you measured

The sensitivity question needs a sense of scale: how strong is "strong" for a confounder in this
data? The observed confounders give you one. `benchmark_leave_one_out` drops each in turn and records
how far the estimate moves:

- Dropping **prior_spend** moves it by +63: almost all the confounding runs through it.
- Dropping **email_opt_in** or **prior_visits** moves it by about +1.
- The rest move it by almost nothing.

So a hidden confounder would need to be about as strong as prior spend itself to remove the effect. A
trait like "loves loyalty schemes" would have to drive both joining and spending as strongly as a
customer's whole shopping history does. You can argue about whether that is plausible, but now you are
arguing about something concrete. This is the idea behind Cinelli and Hazlett's benchmarking, which
expresses the same comparison through partial R² values and is implemented in the `sensemakr`
package.

## The omitted-variable bias grid

For a linear model there is a simple formula. Suppose a hidden binary trait U exists. Let gamma be how
much extra 6-month spend U brings, and delta how much more common U is among members than among
comparable non-members. Then the bias in the estimate is about gamma × delta, and the true effect is
the estimate minus that.

`bias_grid` prints the remaining effect for a range of gammas and deltas. A trait worth $25 that is
25 points more common among members would take the estimate from $61.8 to $55.6. To remove the effect
completely, gamma × delta would need to reach $61.8: for example a trait worth $124 in six months that
is 50 points more common among members. Those are large numbers next to what the observed covariates
do once prior spend is included, which is what a reader needs to know.

## Writing it up

A causal estimate is only useful if a reader can see what it means and how far to trust it. A short
report should have:

1. **The question and the population.** "The average effect of joining Maple Rewards on six-month
   spend for pilot-region customers below the auto-enrol threshold."
2. **The estimate with an interval,** from more than one method if you have them. Agreement between
   methods with different assumptions (adjustment, DiD, RD, IV) is the strongest evidence you can give.
3. **The assumptions, in words,** and the graph. Say what would have to be true for the estimate to be
   wrong.
4. **The checks:** balance, overlap, pre-trends, placebo outcomes, refutation tests.
5. **The sensitivity analysis:** how strong a hidden confounder would need to be.
6. **What it does not cover:** customers above the cutoff, long-run effects, effects on margins
   rather than spend.

For Maple Market the headline would read something like: joining raised six-month spend by about $60
for members who chose to join (adjustment and weighting), the launch raised spend by about $21 per
pilot-region customer (DiD), and effects are largest for occasional shoppers (causal forest). The
capstone asks you to write that report from your own numbers.

### Key takeaways

- Refutation tests check that the analysis behaves sensibly; passing them does not rule out hidden
  confounding.
- Benchmark hidden confounders against observed ones: here only something as strong as prior spend
  could explain the effect away.
- The omitted-variable bias grid shows how much effect remains for any assumed strength of a hidden
  trait.
- Report the population, the assumptions, the checks and the sensitivity, not just the number.
