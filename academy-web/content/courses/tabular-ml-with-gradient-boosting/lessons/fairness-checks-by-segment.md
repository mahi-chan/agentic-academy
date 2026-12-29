---
title: "Fairness checks by segment"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Report accuracy, calibration and decision rates for each segment of applicants"
  - "Distinguish allocation harms from quality-of-service harms and read the four-fifths ratio"
  - "Show why removing a sensitive feature does not remove disparity, and what to do instead"
resources:
  - title: "Fairness in Machine Learning"
    url: "https://fairlearn.org/main/user_guide/fairness_in_machine_learning.html"
    type: documentation
    source: "Fairlearn user guide"
    note: "Allocation and quality-of-service harms, demographic parity, equalized odds and disparity metrics."
  - title: "Model Cards for Model Reporting"
    url: "https://arxiv.org/abs/1810.03993"
    type: paper
    source: "Mitchell et al., FAT* 2019"
    note: "Why evaluation should be broken down by demographic and intersectional groups."
videos:
  - youtubeId: "NIwexiIjASA"
    title: "Machine Learning Crash Course: Fairness"
    channel: "Google for Developers"
    note: "Types of bias and how they enter a model, in a few minutes."
exercises:
  - title: "Another segment"
    prompt: |
      Run segment_report for home_ownership on the validation window with the tuned model and the
      cost-based threshold. Which group has the lowest approval rate, and is the model less accurate
      or less calibrated for it?
    hint: "segment_report works for any column of the frame; show() prints it."
    solution: |
      ```python title="by_home.py"
      from calibrate import decision_threshold
      from data import load, split_by_time, xy
      from fairness import segment_report, show
      from tune import train_tuned

      train, valid, _ = split_by_time(load())
      model = train_tuned(train, valid)
      p = model.predict_proba(xy(valid)[0])[:, 1]
      show("by home ownership:", segment_report(valid, p, "home_ownership", decision_threshold()))
      ```

      ```text title="output"
      by home ownership:
                loans default_rate predicted    auc approval_rate good_declined bad_approved approval_ratio
      mortgage  2,618         7.3%      7.2%  0.819         89.7%          7.5%        54.5%           0.97
      own       1,965         5.5%      5.9%  0.784         92.7%          5.3%        59.6%           1.00
      rent      2,138         8.5%      7.8%  0.855         87.5%          8.5%        44.2%           0.94
      ```

      Renters have the lowest approval rate, 87.5%, but also the highest real default rate, and the
      model ranks them best (AUC 0.855). It slightly underestimates their risk, 7.8% against 8.5%.
      The approval ratio of 0.94 is well above the 0.8 rule of thumb. Owners have the weakest AUC,
      0.784, a quality-of-service gap worth noting in the model card.
quiz:
  - question: "Applicants aged 21-29 are approved at 80.4% against 93.2% for 45-59. Their approval ratio is 0.86. What does that tell you?"
    options:
      - "The four-fifths screen passes, but there is a gap to explain: the younger group's real default rate is more than twice as high"
      - "The model is unfair and must be retrained"
      - "Nothing, because ratios are only for employment"
    answer: 0
    explanation: "A ratio above 0.8 passes the common screen. The gap matches a real difference in observed default (13.5% against 6.1%), and the model is well calibrated for the group, which is the evidence a reviewer will ask for."
  - question: "Removing age from the model lowered the predicted risk of 21-29 year olds to 9.1% against 13.5% observed. What happened?"
    options:
      - "The model is now miscalibrated for that group: their risk is attributed to features they share with others, so more of their defaults are approved"
      - "The model became fairer in every sense"
      - "Age had no effect"
    answer: 0
    explanation: "Fairness through unawareness changes who absorbs the errors. Approvals for the group rose, but so did defaults let through (bad_approved from 43.5% to 50.0%), and lower AUC overall."
  - question: "Why is the bad_approved figure of 66.7% for applicants over 60 not strong evidence of anything?"
    options:
      - "The group has 398 loans and only about 21 defaults, so one or two defaults move the rate a lot"
      - "Older applicants never default"
      - "The figure is computed wrongly"
    answer: 0
    explanation: "Small segments give noisy rates. Report the counts beside every rate and use confidence intervals or several windows before drawing conclusions."
---

A model can be accurate on average and still treat one group of applicants worse. In lending that
is not only an ethical problem; anti-discrimination law in many countries covers credit decisions,
and supervisors expect lenders to test for disparate outcomes. This lesson builds a segment report
for CreditLens, reads it carefully, and tests the most common instinctive fix: deleting the
sensitive column.

## Two kinds of harm

The Fairlearn guide distinguishes two kinds of harm, and a credit model can cause both.

- **Allocation harm:** a group is offered fewer loans, or worse terms, than it should be. You see it
  in approval rates and in how many good borrowers of each group are turned away.
- **Quality-of-service harm:** the model works worse for a group, for example ranking its
  applicants less accurately, so decisions about them are noisier. You see it in per-group AUC and
  calibration.

No single number captures fairness, and some definitions conflict with each other. When groups
have different real default rates, a model cannot in general be calibrated within every group and
also have equal error rates across groups. The practical goal is to **measure** several views,
understand the gaps, and make a documented decision with the people responsible for the policy.

## Choosing segments

Segments should include the characteristics protected in your market (often age, sex, ethnicity,
disability, marital status), proxies the model can see (location, here `region` and `branch_id`),
and business segments where quality matters (product, channel). CreditLens has age and region.
Many real datasets do not record protected characteristics at all, and teams then estimate them
for testing only, under strict controls, which is beyond this course.

## Write fairness.py

```python title="fairness.py"
"""Check the loan model segment by segment: is it as accurate, as calibrated and as fair for each group?"""
import pandas as pd
from sklearn.metrics import roc_auc_score

from calibrate import decision_threshold
from data import FEATURES, load, split_by_time, xy
from tune import train_tuned

AGE_BANDS = [20, 29, 44, 59, 120]
AGE_LABELS = ["21-29", "30-44", "45-59", "60+"]


def add_segments(df):
    df = df.copy()
    df["age_band"] = pd.cut(df["age"], AGE_BANDS, labels=AGE_LABELS)
    return df


def segment_report(df, p, by, threshold):
    """One row per segment: size, real and predicted default rate, AUC and what the decision does."""
    d = pd.DataFrame({"segment": df[by].to_numpy(), "y": df["default"].to_numpy(), "p": p})
    d["approved"] = d["p"] < threshold
    rows = {}
    for seg, g in d.groupby("segment", observed=True):
        good, bad = g[g["y"] == 0], g[g["y"] == 1]
        rows[seg] = {
            "loans": len(g),
            "default_rate": g["y"].mean(),
            "predicted": g["p"].mean(),
            "auc": roc_auc_score(g["y"], g["p"]) if g["y"].nunique() == 2 else float("nan"),
            "approval_rate": g["approved"].mean(),
            "good_declined": 1 - good["approved"].mean(),     # repaid loans we would have refused
            "bad_approved": bad["approved"].mean(),           # defaults we would have let through
        }
    out = pd.DataFrame(rows).T
    out["approval_ratio"] = out["approval_rate"] / out["approval_rate"].max()   # the four-fifths check
    return out


def show(title, table):
    print(title)
    fmt = {"loans": "{:,.0f}", "auc": "{:.3f}", "approval_ratio": "{:.2f}"}
    print(table.apply(lambda col: col.map((fmt.get(col.name) or "{:.1%}").format)).to_string())


def main():
    train, valid, _ = split_by_time(load())
    valid = add_segments(valid)
    t = decision_threshold()

    model = train_tuned(train, valid)
    p = model.predict_proba(xy(valid)[0])[:, 1]
    show("by age band:", segment_report(valid, p, "age_band", t))
    show("by region:", segment_report(valid, p, "region", t))

    without_age = [f for f in FEATURES if f != "age"]
    no_age = train_tuned(train, valid, features=without_age)
    p2 = no_age.predict_proba(valid[without_age])[:, 1]
    print(f"without age: AUC {roc_auc_score(valid['default'], p2):.4f} "
          f"(with age {roc_auc_score(valid['default'], p):.4f})")
    show("by age band, model without age:", segment_report(valid, p2, "age_band", t))


if __name__ == "__main__":
    main()
```

For each segment, `segment_report` reports:

| Column | Question it answers |
|---|---|
| `default_rate`, `predicted` | Is the model calibrated for this group? |
| `auc` | Does it rank this group's applicants as well as others? |
| `approval_rate` | How often does the group get a loan? |
| `good_declined` | Of the group's borrowers who repaid, what share would we have refused? |
| `bad_approved` | Of the group's defaulters, what share would we have let through? |
| `approval_ratio` | Approval rate relative to the most-approved group |

`good_declined` is the error that harms applicants (a false refusal); `bad_approved` is the error
that harms the lender. Comparing both across groups is the idea behind equalized odds.
`approval_ratio` implements the **four-fifths rule**, a screen from US employment guidance that is
widely used as a first check in lending reviews: a ratio below 0.8 flags a disparity that needs
explanation.

```bash title="terminal"
python fairness.py
```

```text title="output"
by age band:
       loans default_rate predicted    auc approval_rate good_declined bad_approved approval_ratio
21-29  1,139        13.5%     11.7%  0.803         80.4%         13.8%        43.5%           0.86
30-44  3,008         5.8%      6.4%  0.823         90.6%          7.2%        55.2%           0.97
45-59  2,176         6.1%      5.5%  0.815         93.2%          4.3%        54.5%           1.00
60+      398         5.3%      6.1%  0.787         93.0%          5.6%        66.7%           1.00
by region:
         loans default_rate predicted    auc approval_rate good_declined bad_approved approval_ratio
central  1,185         6.9%      7.1%  0.798         89.8%          7.4%        52.4%           0.99
east     1,050         7.1%      6.9%  0.842         90.2%          7.0%        53.3%           1.00
north    1,074         8.8%      7.5%  0.837         89.1%          6.8%        46.8%           0.99
south    1,190         6.8%      7.2%  0.814         89.3%          7.9%        51.9%           0.99
west     2,222         6.7%      6.7%  0.833         90.5%          6.9%        53.7%           1.00
without age: AUC 0.8204 (with age 0.8256)
by age band, model without age:
       loans default_rate predicted    auc approval_rate good_declined bad_approved approval_ratio
21-29  1,139        13.5%      9.1%  0.804         85.2%          9.3%        50.0%           0.91
30-44  3,008         5.8%      7.0%  0.830         89.7%          8.0%        52.3%           0.96
45-59  2,176         6.1%      6.1%  0.810         91.9%          5.5%        51.5%           0.98
60+      398         5.3%      5.2%  0.779         93.7%          4.8%        66.7%           1.00
```

## Read the age report

Young applicants are approved less often: 80.4% against 93.2% for ages 45 to 59, a ratio of 0.86.
That passes the four-fifths screen, but it is the largest gap in the table. Is it the model being
unfair, or the world being different? The other columns answer that. The group's **observed**
default rate is 13.5%, more than twice the others', and the model predicts 11.7% for it: if
anything, it slightly underestimates their risk. Its AUC for the group, 0.803, is close to the
others. So the gap in approvals follows a real gap in outcomes, and the model is not inflating it.

Look also at `good_declined`: 13.8% of young borrowers who repaid would have been refused, against
4.3% for ages 45 to 59. Even with a well-calibrated model, a single threshold refuses more good
borrowers from a riskier group, because more of them sit near the line. Whether that is acceptable
is a policy decision, not a modelling one. Options include a different product for thin-file young
applicants, a manual review band, or using the referral queue rather than declines, which CreditLens
already does.

## Read the region report

Regions look even: approval ratios of 0.99 to 1.00 and similar AUCs. North has the highest default
rate and is slightly underpredicted (7.5% against 8.8%), which is worth watching. Remember from the
SHAP lesson that `branch_id` is the fourth most important feature. Branch is a location, and
location can stand in for the demographics of a neighbourhood. An even region table does not prove
the branch effect is harmless; a fuller review would compare branch effects with neighbourhood data
and ask whether the business reason for each branch effect is legitimate.

## Does removing age help?

The instinctive fix is to delete the sensitive column, sometimes called fairness through
unawareness. The third table shows what happens.

- Overall AUC drops from 0.8256 to 0.8204.
- Approvals for 21 to 29 year olds rise to 85.2% and the ratio to 0.91.
- But the model is now **miscalibrated** for them: 9.1% predicted against 13.5% observed. Their risk is
  spread over features they share with older applicants.
- More of their defaults are approved: `bad_approved` rises from 43.5% to 50.0%.

Removing age moved errors around rather than removing them. The young group gets more loans, more
of which default, and in real life defaults hurt borrowers too. Some jurisdictions restrict or forbid
the use of age in credit decisions, in which case you must remove it whatever the cost; others
allow it in specific ways. That is a legal question for your compliance team, and the model card
must record the choice. The technical point stands either way: **measure outcomes by group with and
without the feature**, because deleting a column does not delete its information. Other features,
such as employment years, income and home ownership, carry part of it.

## Small groups are noisy

The 60+ group has 398 loans and about 21 defaults. Its `bad_approved` of 66.7% is 14 of those 21; one
more caught default would change it by five points. Always print counts beside rates, and before
acting on a small group's figure, check it on another window or compute a confidence interval.
Intersections, such as young renters in the north, get small even faster.

### Key takeaways

- Report calibration, AUC and decision rates for every segment, with counts.
- Separate allocation harm (who gets loans) from quality-of-service harm (how well the model works).
- A four-fifths ratio is a screen, not a verdict; check whether gaps follow real outcome differences.
- Dropping a sensitive feature shifts errors and can miscalibrate the group; decide with legal and policy owners and document it.
