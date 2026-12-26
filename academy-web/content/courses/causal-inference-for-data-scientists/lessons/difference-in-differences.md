---
title: "Difference-in-differences: pilot regions against the rest"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Explain how difference-in-differences removes fixed differences between groups and shared time shocks"
  - "Compute the 2x2 estimate from four means and the same number with a two-way fixed effects regression"
  - "Cluster standard errors at the level where treatment was assigned and explain why few clusters are a problem"
  - "Turn the effect of launching the programme into an effect per member, and state the assumption that needs"
resources:
  - title: "Causal Inference: The Remix, Difference-in-Differences Fundamentals"
    url: "https://mixtape.scunning.com/09-difference_in_differences"
    type: article
    source: "Scott Cunningham"
    note: "The 2x2 design, its regression form and the parallel trends and no-anticipation assumptions."
  - title: "13 - Difference-in-Differences"
    url: "https://matheusfacure.github.io/python-causality-handbook/13-Difference-in-Differences.html"
    type: article
    source: "Causal Inference for the Brave and True"
    note: "A billboard campaign example in Python, with the regression form."
videos:
  - youtubeId: "0v1aE70FhsQ"
    title: "PMAP 8521 • (8/9) Difference-in-differences I & II: (3) Two wrongs make a right"
    channel: "Andrew Heiss"
    note: "Why subtracting two biased comparisons gives an unbiased one, drawn as a 2x2 table."
  - youtubeId: "tT8xLRS_cRQ"
    title: "9.1 - Difference-in-Differences Motivation and Preliminaries"
    channel: "Brady Neal - Causal Inference"
    note: "The same design in potential outcomes notation."
exercises:
  - title: "Why not just before and after?"
    prompt: |
      Compute the before-after change in pilot regions alone (mean monthly spend after the launch
      minus before), ignoring the other regions. Compare it with the DiD estimate of 3.52 per month.
      What does the difference consist of?
    hint: "Filter region_months to pilot == 1 and compare the two means by post."
    solution: |
      ```python
      from data import load_customers, load_monthly
      from did import region_months

      rm = region_months(load_monthly(), load_customers())
      pilot = rm[rm["pilot"] == 1]
      before_after = pilot.loc[pilot["post"] == 1, "spend"].mean() - pilot.loc[pilot["post"] == 0, "spend"].mean()
      print(f"before-after in pilot regions {before_after:.2f} per month")
      ```

      It prints 8.07, more than twice the DiD estimate. The extra 4.55 is the change that happened
      everywhere: the other regions also rose by 4.55 a month, from seasonality and a slow upward
      trend in grocery spend. A before-after comparison credits the programme with the calendar.
quiz:
  - question: "Pilot regions spent about $10 a month more than other regions before the launch. Does that break difference-in-differences?"
    options:
      - "Yes, the groups must have the same level before treatment"
      - "No, a fixed difference in levels is subtracted away; what DiD needs is the same trend"
      - "Only if the difference is statistically significant"
    answer: 1
    explanation: "DiD compares changes, not levels. Pilot regions can be richer, busier or more urban, as long as their spend would have moved like the other regions' without the programme."
  - question: "Why are the standard errors clustered by region?"
    options:
      - "Because the programme was switched on region by region, so customers in a region share shocks and are not independent evidence"
      - "Because statsmodels requires clusters for fixed effects"
      - "To make the confidence interval narrower"
    answer: 0
    explanation: "Cluster at the level where treatment was assigned. With only 12 clusters the clustered standard errors are themselves noisy, and a wild cluster bootstrap is the usual safer choice."
---

## A different source of comparison

Modules 2 and 3 compared members with non-members in the same regions and needed every confounder
to be measured. Difference-in-differences (DiD) uses a different comparison and a different
assumption. Maple Market launched the programme in six pilot regions in month 0 and nowhere else.
So you can ask a region-level question: **what did launching the programme do to spend in the
pilot regions?**

The obvious comparisons are both biased:

- **Pilot regions after versus before** credits the programme with anything else that changed over
  time: the season, prices, a competitor closing.
- **Pilot regions versus other regions after the launch** credits the programme with whatever made
  pilot regions different in the first place. They were chosen for being urban, and they already
  spent more.

DiD subtracts one bias with the other. Take the change in pilot regions, and subtract the change in
the other regions over the same period:

```text
DiD = (pilot after - pilot before) - (others after - others before)
```

The fixed difference between the groups cancels in the first subtraction, and the shared change over
time cancels in the second. What is left is the effect, **if** the pilot regions would have changed
like the others without the programme. That is the **parallel trends** assumption. It is about the
counterfactual, so it can never be tested directly, but the next lesson shows how to test its
visible half.

## The first version of did.py

The monthly panel has one row per customer per month, 540,000 rows. The design works at the region
level, so the first step averages spend by region and month.

```python title="did.py"
"""Difference-in-differences: pilot regions against the rest, before and after the launch."""
import pandas as pd
import statsmodels.formula.api as smf

from data import load_customers, load_monthly, load_truth


def region_months(panel, customers):
    """Average spend per region and month, with the pilot flag and the post-launch flag."""
    df = panel.merge(customers[["customer_id", "region", "pilot"]], on="customer_id")
    out = df.groupby(["region", "month"], as_index=False).agg(spend=("spend", "mean"), pilot=("pilot", "first"))
    out["post"] = (out["month"] >= 0).astype(int)
    out["treated_post"] = out["pilot"] * out["post"]
    return out


def two_by_two(rm):
    """The four means and the difference of differences, per customer per month."""
    means = rm.groupby(["pilot", "post"])["spend"].mean().unstack()
    did = (means.loc[1, 1] - means.loc[1, 0]) - (means.loc[0, 1] - means.loc[0, 0])
    return means, did


def did_regression(rm):
    """Two-way fixed effects: region and month dummies, standard errors clustered by region."""
    fit = smf.ols("spend ~ treated_post + C(region) + C(month)", data=rm).fit(
        cov_type="cluster", cov_kwds={"groups": rm["region"]})
    return fit.params["treated_post"], fit.bse["treated_post"]


def main():
    customers = load_customers()
    rm = region_months(load_monthly(), customers)
    means, did = two_by_two(rm)
    print("mean monthly spend per customer:")
    print(means.round(2).rename(index={0: "other regions", 1: "pilot regions"},
                                columns={0: "before", 1: "after"}).to_string())
    print(f"\n2x2 difference-in-differences        {did:6.2f} per customer per month")

    est, se = did_regression(rm)
    print(f"two-way fixed effects                 {est:6.2f}  (se {se:.2f}, 12 region clusters)")
    pilot = customers[customers["pilot"] == 1].merge(load_truth(), on="customer_id")
    take_up = pilot["joined"].mean()
    print(f"6-month effect per pilot customer     {6 * est:6.1f}  (true {(pilot['joined'] * pilot['tau']).mean():.1f})")
    print(f"divided by take-up {take_up:.1%} = per member {6 * est / take_up:6.1f}  "
          f"(true {pilot.loc[pilot['joined'] == 1, 'tau'].mean():.1f})")


if __name__ == "__main__":
    main()
```

- `region_months` merges the panel with each customer's region and pilot flag and averages spend,
  giving 12 regions × 18 months = 216 rows. `treated_post` is 1 for pilot regions from month 0 on.
- `two_by_two` computes the four means and the difference of differences.
- `did_regression` fits the two-way fixed effects (TWFE) regression: a dummy for every region, a
  dummy for every month, and the treatment indicator. Region dummies absorb fixed differences;
  month dummies absorb shared shocks. The coefficient on `treated_post` is the DiD estimate.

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
```

## Reading the result

Before the launch, pilot regions spent $136.40 a month per customer and the others $125.87: a $10
gap that DiD does not need to explain. After the launch, the others rose by $4.55 (the calendar) and
the pilot regions by $8.07. The difference, $3.52 per customer per month, is the effect of the
launch. The 2x2 table and the regression give the same number, as they must with one treatment date.

Over six months that is $21.1 per pilot customer, exactly the true value. Notice what this number
is: the effect of **making the programme available** in a region, averaged over everyone there,
members or not. It is an intention-to-treat effect, often the number a business most needs ("what
happens to revenue if we launch here?").

## From the launch to members

If the programme only changes members' spend (no effect on non-members), then the launch effect is
the share who joined times the effect per member. Dividing by the take-up rate of 42.6% gives $49.6
per member, against a true ATT for all pilot members of $49.5.

This is a different ATT from module 3's $60.3. That one was for members *below* the $2,000 cutoff; this
one includes the auto-enrolled big spenders, who gain less. Different design, different population,
consistent answers. Also note the extra assumption: if members' friends started shopping more, or
non-members shifted spend to members' cards, the division would mislead. It is the same logic as the
instrumental variables in module 5, with the launch as the instrument.

## Standard errors: cluster where treatment was assigned

The programme was switched on region by region, so all customers in a region share region-level
shocks: a new store opening, a local event. Treating 540,000 customer-months as independent would
make the estimate look far more precise than it is. The rule is to **cluster at the level of
assignment**, here the region, which is what `cov_type="cluster"` with `groups=rm["region"]` does.

With only 12 clusters, even clustered standard errors are unreliable: they tend to be too small.
Here the effect is many standard errors from zero, so the conclusion is safe, but on a borderline
result you should use a **wild cluster bootstrap** or randomisation inference over which regions
could have been the pilots. Fewer than about 30 to 50 clusters is the usual warning zone.

## When DiD works and when it does not

DiD is the workhorse for evaluating launches, policy changes and pricing changes rolled out to some
markets first, because it does not need individual confounders. It needs:

1. **Parallel trends:** without treatment, both groups' outcomes would have moved together.
2. **No anticipation:** the treated group did not change behaviour before the start (for example,
   by holding back purchases to earn welcome points).
3. **Stable composition:** the same kind of units before and after. If the launch drew new
   customers into pilot regions, a customer-level panel like ours is safer than store totals.
4. **No spillover:** the control regions were not affected. If pilot-region customers moved their
   shopping from nearby control-region stores, DiD would overstate the effect.

In this simulation, the calendar shift is the same in dollars for every customer, so trends are
parallel in levels. In real data, groups with very different levels often have proportional rather
than equal trends, and DiD on logs can be more plausible than DiD on dollars. The next lesson shows
how to look at the evidence.

### Key takeaways

- DiD subtracts the control group's change from the treated group's change, removing fixed
  differences and shared shocks.
- The 2x2 estimate and the two-way fixed effects regression agree: $3.52 per customer per month.
- The result is the effect of the launch per pilot customer; dividing by take-up gives an effect per
  member if non-members are unaffected.
- Cluster standard errors by the unit of assignment, and be careful with few clusters.
