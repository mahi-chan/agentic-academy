---
title: "Sanity checks and sample ratio mismatch"
type: handsOn
estimatedMinutes: 70
objectives:
  - "Detect sample ratio mismatch with a chi-squared goodness-of-fit test"
  - "Diagnose which users went missing by checking segments"
  - "Use A/A tests and invariant metrics to validate an experimentation pipeline"
resources:
  - title: "Diagnosing Sample Ratio Mismatch in Online Controlled Experiments"
    url: "https://www.microsoft.com/en-us/research/?p=651990"
    type: paper
    source: "Fabijan et al., KDD 2019"
    note: "A taxonomy of SRM causes and rules of thumb from Microsoft, LinkedIn and Booking.com."
  - title: "scipy.stats.chisquare"
    url: "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chisquare.html"
    type: documentation
    source: "SciPy"
    note: "The goodness-of-fit test used for the SRM check."
exercises:
  - title: "SRM by day"
    prompt: |
      Some SRMs start mid-experiment, for example when a buggy release ships on day 6.
      Modify a copy of the simulator so the logging bug only drops treatment users who
      arrive on day 6 or later. Run the SRM check overall and by day. How would you report
      this experiment, and could you rescue any of its data?
    hint: "Add a condition on the day column to the line that defines lost users, then loop over df.groupby('day')."
    solution: |
      ```python
      # in the copy of the simulator:
      lost = (df.variant == "treatment") & (df.day >= 6) & (engagement < 0.4) & (rng.random(n) < 0.5)
      # analysis
      for day, part in df.groupby("day"):
          print(day, srm_check(part))
      ```
      The overall test still fails, and the daily checks show a clean split until day 5
      and a mismatch from day 6. The safest report is that the experiment is invalid
      from day 6. Days 0 to 5 can be analysed as a shorter experiment, but they are
      underpowered and include only early-week behaviour, so the honest outcome is to fix
      the bug and rerun.
quiz:
  - question: "An experiment designed as 50/50 has 100,245 control and 87,939 treatment users. What should you do with the treatment effect estimate?"
    options:
      - "Report it, since the sample is large"
      - "Not trust it until the cause of the mismatch is found, because the missing users are probably not random"
      - "Reweight the groups to 50/50 and report the result"
    answer: 1
    explanation: "An SRM means assignment or logging is broken. Missing users usually differ from the others, so the comparison is biased in an unknown direction."
  - question: "In the buggy simulator run, why does the treatment's conversion rate look about 16% higher instead of about 5%?"
    options:
      - "The treatment works better in the buggy run"
      - "The logging bug removed low-engagement treatment users, who rarely buy, inflating the treatment rate"
      - "Chance"
    answer: 1
    explanation: "Losing the least engaged users from one arm leaves the more engaged ones, so the arm looks better without the change doing anything extra."
  - question: "What is an A/A test?"
    options:
      - "A test with two identical variants, used to check that the pipeline produces about 5% false positives and no SRM"
      - "A test of two treatments against each other"
      - "A test run twice"
    answer: 0
    explanation: "Both arms get the same experience. Any systematic difference reveals a bug in assignment, logging or analysis."
videos:
  - youtubeId: "x6wenSpocxU"
    title: "Diagnosing Sample Ratio Mismatch in Online Controlled Experiments"
    channel: "KDD2019"
  - youtubeId: "HEGI5QN3fXE"
    title: "Ronny Kohavi: A/B Testing Pitfalls: Getting Numbers You Can Trust is Hard"
    channel: "CXL"
---

Before reading any result, check that the experiment ran the way it was designed. The
single most valuable check is the sample ratio: if you designed a 50/50 split, are the
two groups about the same size? A mismatch means something broke, and a broken
experiment can produce a spectacular result. In this lesson you run the check, see how
badly a subtle bug distorts the estimate, and find which users went missing.

## The SRM test

With a 50/50 design, the number of users in treatment follows a binomial distribution.
A chi-squared goodness-of-fit test compares the observed counts with the expected ones.
Large experiments make even small imbalances detectable, which is what you want: a
0.5% imbalance on 200,000 users is a real bug, not bad luck.

```python title="srm.py"
import pandas as pd
from scipy.stats import chisquare
from abtest_sim import simulate_experiment

def srm_check(df, expected_share=0.5):
    counts = df["variant"].value_counts().reindex(["control", "treatment"])
    expected = [counts.sum() * (1 - expected_share), counts.sum() * expected_share]
    stat, p = chisquare(counts.to_numpy(), f_exp=expected)
    return counts.to_dict(), p

if __name__ == "__main__":
    for name, data in [("clean", simulate_experiment()), ("buggy", simulate_experiment(srm=True))]:
        counts, p = srm_check(data)
        print(f"{name}: {counts}  SRM p-value = {p:.2e}")
```

The clean run has a p-value around 0.27: a normal amount of imbalance. The buggy run,
where a logging bug drops some treatment users, has 99,755 control and 87,939 treatment
users and a p-value around 1e-164. Most platforms flag an SRM when the p-value is below
0.001 (a strict threshold because the check runs on every experiment).

Now look at the conversion result on the buggy data: the treatment appears to lift
conversion by about 16%, more than three times the true 5%. Nothing about the new
checkout changed. The bug removed treatment users with low engagement, who rarely buy,
so the remaining treatment users look better. If you had skipped the check, you would
have announced a huge win.

## Finding the cause

SRMs come from many places: redirects that lose users in one arm, bot filtering that
behaves differently per variant, a crash or slow page in the treatment that prevents
logging, users being reassigned, or analysis filters that depend on the treatment.
Checking the split within segments narrows it down.

```python title="srm_diagnose.py"
import pandas as pd
from abtest_sim import simulate_experiment
from srm import srm_check

df = simulate_experiment(srm=True)
df["pre_activity"] = pd.cut(df["pre_sessions"], [0, 1, 2, 4, 1000],
                            labels=["1 session", "2", "3-4", "5+"])
for col in ["device", "country", "pre_activity"]:
    print(f"\n{col}")
    for level, part in df.groupby(col, observed=True):
        counts, p = srm_check(part)
        share = counts["treatment"] / sum(counts.values())
        print(f"  {str(level):10s} treatment share {share:.3f}  p = {p:.1e}")
```

Device and country show the same modest imbalance everywhere, which says the cause is
not specific to a platform or market. Pre-experiment activity tells the story: among
users with a single pre-period session, treatment's share is only about 41%; among the
most active users it is a normal 50%. The bug loses low-activity treatment users, which
points engineers to something like a timeout or a tracking event that fires only after
the new page fully loads.

## Other sanity checks

- **Invariant metrics:** quantities the treatment cannot affect, such as the share of
  users by country or pre-experiment revenue, should match between arms. A difference in
  pre-period metrics means randomisation is not working.
- **A/A tests:** run the pipeline with identical variants. Over many A/A runs, about 5%
  of metrics should be significant at 0.05 and p-values should be uniform. You did the
  simulated version in module 1; platforms run real A/A tests continuously.
- **Exposure logging:** confirm both arms log the exposure event in the same way. A
  treatment that logs exposure later than control creates a classic SRM.
- **Guardrails for trust:** page load time, error rates and crash rates. A treatment
  that crashes for some users will lose them from the data.

## What to do when the check fails

Do not report the treatment effect. Find the cause, fix it and rerun. Reweighting the
groups to 50/50 does not help, because the problem is not the count but which users are
missing. Some experiments can be partly rescued when the bug started on a known date, as
the exercise shows, but the default answer is to rerun.

### Key takeaways

- Check the sample ratio first, every time, with a chi-squared test and a strict threshold.
- An SRM can make a null change look like a large win.
- Segment-level checks reveal which users went missing and point to the bug.
- Use invariant metrics and A/A tests to trust the pipeline itself.
