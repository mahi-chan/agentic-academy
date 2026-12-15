---
title: "Multiple comparisons and segment analysis"
type: handsOn
estimatedMinutes: 65
objectives:
  - "Quantify how testing many metrics or segments produces false discoveries"
  - "Apply Holm and Benjamini-Hochberg corrections with statsmodels"
  - "Report segment results as hypotheses and plan follow-up tests"
resources:
  - title: "statsmodels.stats.multitest.multipletests"
    url: "https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html"
    type: documentation
    source: "statsmodels"
    note: "All the correction methods used here, including holm and fdr_bh."
  - title: "Trustworthy Online Controlled Experiments (book site)"
    url: "https://experimentguide.com"
    type: article
    source: "Kohavi, Tang and Xu"
    note: "Advice on segments, heterogeneous effects and the multiple-comparisons problem in practice."
exercises:
  - title: "How often does a null experiment produce a 'winning segment'?"
    prompt: |
      Run 300 A/A experiments (lift=0, 40,000 users, different seeds). For each, compute
      the 15 country-by-device segment p-values. What share of experiments has at least
      one segment with raw p < 0.05? What share after Holm correction?
    hint: "Wrap the segment loop from segments.py in a function that takes a data frame and returns the list of p-values."
    solution: |
      ```python
      import numpy as np
      from statsmodels.stats.multitest import multipletests
      any_raw = any_holm = 0
      for seed in range(300):
          d = simulate_experiment(n_users=40_000, lift=0.0, seed=seed)
          p = segment_pvalues(d)            # 15 p-values
          any_raw += min(p) < 0.05
          any_holm += multipletests(p, method="holm")[0].any()
      print(any_raw / 300, any_holm / 300)
      ```
      Roughly 45 to 55% of null experiments contain at least one "significant" segment
      (theory for 15 independent tests: 1 - 0.95^15, about 54%). With Holm correction the
      share drops below the 5% family-wise error rate it promises; here it is closer to
      1 or 2%, because the tiny tablet segments rarely reach significance at all.
quiz:
  - question: "You test 20 independent metrics at alpha 0.05 in an experiment where nothing changed. How many significant results do you expect?"
    options:
      - "0"
      - "About 1"
      - "About 5"
    answer: 1
    explanation: "Each test has a 5% false positive rate, so 20 tests produce about one false positive on average."
  - question: "What is the difference between Holm and Benjamini-Hochberg corrections?"
    options:
      - "Holm controls the chance of any false positive (family-wise error); Benjamini-Hochberg controls the expected share of false positives among discoveries"
      - "They are identical"
      - "Benjamini-Hochberg is stricter"
    answer: 0
    explanation: "Holm is appropriate when any false claim is costly; Benjamini-Hochberg suits screening many metrics where some false discoveries are acceptable."
  - question: "One segment shows a 9% lift with raw p = 0.047 among 15 segments, and nothing survives correction. What should the report say?"
    options:
      - "The treatment works especially well in this segment"
      - "The segment result is exploratory and consistent with noise; it could be tested in a follow-up experiment"
      - "The segment should be excluded"
    answer: 1
    explanation: "With 15 looks, one raw p near 0.05 is expected by chance. Treat it as a hypothesis, not a finding."
videos:
  - youtubeId: "K8LQSvtjcEo"
    title: "False Discovery Rates, FDR, clearly explained"
    channel: "StatQuest with Josh Starmer"
  - youtubeId: "HDCOUXE3HMM"
    title: "p-hacking: What it is and how to avoid it!"
    channel: "StatQuest with Josh Starmer"
---

After the main result, the questions start. Did it work on mobile? In Bangladesh? For
new users? For revenue and sessions and add-to-cart and ten other metrics? Each
question is a new statistical test, and each test is a new chance of a false positive.
This lesson shows how fast those chances add up and how to answer segment and metric
questions without fooling yourself.

## The arithmetic of many tests

With one test at alpha 0.05 and no real effect, the false positive chance is 5%. With
15 independent tests, the chance that at least one is significant is
1 - 0.95^15, about 54%. Dashboards with 50 metrics and 10 segments almost guarantee
"surprising" findings every week. The problem is not the tests; it is reporting the
significant ones as discoveries.

## Segments in the checkout experiment

The simulator gives every user the same true 5% lift, whatever their country or device.
Here is what a segment analysis finds anyway.

```python title="segments.py"
import pandas as pd
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.multitest import multipletests
from abtest_sim import simulate_experiment

df = simulate_experiment()
rows = []
for (country, device), part in df.groupby(["country", "device"]):
    g = part.groupby("variant")["converted"].agg(["sum", "count"]).reindex(["treatment", "control"])
    rate = g["sum"] / g["count"]
    p = proportions_ztest(g["sum"].to_numpy(), g["count"].to_numpy())[1]
    rows.append({"segment": f"{country}/{device}", "users": int(g["count"].sum()),
                 "lift": rate["treatment"] / rate["control"] - 1, "p": p})
seg = pd.DataFrame(rows)
seg["p_holm"] = multipletests(seg["p"], alpha=0.05, method="holm")[1]
seg["p_bh"] = multipletests(seg["p"], alpha=0.05, method="fdr_bh")[1]
print(seg.sort_values("p").round(4).to_string(index=False))
print("raw p < 0.05:", (seg.p < 0.05).sum(), " Holm:", (seg.p_holm < 0.05).sum(),
      " BH:", (seg.p_bh < 0.05).sum())
```

With the default seed, one segment out of 15 is "significant": Bangladeshi desktop users
show a 9.3% lift with p = 0.047. A tablet segment in Germany shows a 24% drop, based on
about 1,000 users. Neither means anything: the truth is a uniform 5% lift. After Holm or
Benjamini-Hochberg correction, no segment is significant. Notice also how wildly the
small segments vary; tiny samples produce extreme estimates in both directions.

## Two kinds of correction

**Family-wise error rate (FWER)** methods control the probability of making any false
claim. Bonferroni divides alpha by the number of tests; Holm is a step-down version that
is uniformly more powerful and just as safe. Use them when any single false claim is
costly, for example a launch decision based on a secondary metric.

**False discovery rate (FDR)** methods, such as Benjamini-Hochberg, control the expected
share of false discoveries among the results you call significant. They are less strict
and suit screening: scanning many diagnostic metrics to decide what to investigate.

`multipletests` returns adjusted p-values for each method, which are easier to report
than adjusted thresholds.

## A sensible policy

1. **Pre-register the primary metric and a short list of secondary metrics.** The
   primary metric needs no correction; secondaries are corrected among themselves.
2. **Treat unplanned segments as exploratory.** Report them, label them clearly and
   correct them, but do not make decisions on them.
3. **Look for heterogeneity with one test, not many.** A single interaction test
   (for example, does the lift differ by device?) is more honest than comparing each
   device separately.
4. **Confirm surprising segments with a new experiment** targeted at that segment.
5. **Beware Simpson's paradox.** If the mix of segments differs between arms (which
   randomisation prevents unless something is broken), the overall result can point the
   opposite way from every segment.

## Metrics multiply too

Segments are only half the problem. The checkout experiment also reports revenue,
sessions, click-through, add-to-cart, page load time and more. If any of those is used
to argue for a launch, it needs the same discipline: decide in the plan which secondary
metrics could support a decision, correct across them, and treat the rest as
diagnostics that explain the primary result rather than replace it. A common failure
is the "rescue": the primary metric is flat, so the team searches the dashboard for any
metric that moved and presents it as the real goal. Pre-registration is the cure.

## Reporting segment results

A segment table should show every segment, not just the interesting ones, with sample
sizes, estimates, intervals, raw and adjusted p-values, and a sentence saying what was
planned and what was exploratory. That transparency is what lets readers judge a claim
like "it works especially well on desktop" for themselves.

### Key takeaways

- Every extra metric or segment is another chance for a false positive.
- Use Holm when any false claim is costly and Benjamini-Hochberg for screening.
- Small segments produce extreme estimates; show sample sizes next to them.
- Treat unplanned segment findings as hypotheses for a follow-up test.
