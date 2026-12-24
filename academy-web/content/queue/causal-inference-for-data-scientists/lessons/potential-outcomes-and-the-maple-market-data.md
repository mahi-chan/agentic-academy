---
title: "Potential outcomes and the Maple Market data"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Define potential outcomes, the individual effect, the ATE, the ATT and the ATU"
  - "State the four assumptions behind adjustment: consistency, no interference, no unmeasured confounding and positivity"
  - "Generate the Maple Market data with a seeded script and load it with data.py"
  - "Split the naive difference into the true effect plus selection bias"
resources:
  - title: "Causal Inference: The Remix, Potential Outcomes and Randomization"
    url: "https://mixtape.scunning.com/03-potential_outcomes_and_randomization"
    type: article
    source: "Scott Cunningham"
    note: "The potential outcomes notation and the bias decomposition used in this lesson, with more examples."
videos:
  - youtubeId: "q8x9aetyok0"
    title: "2.1 - What are Potential Outcomes?"
    channel: "Brady Neal - Causal Inference"
    note: "A clear first pass at Y(1), Y(0) and why only one is ever seen."
  - youtubeId: "0pOA8y3YASA"
    title: "PMAP 8521 • (5) DAGs and potential outcomes: (2) Potential outcomes"
    channel: "Andrew Heiss"
    note: "The same ideas with ATE, ATT and ATU worked through on a small table."
exercises:
  - title: "The effect for the people who did not join"
    prompt: |
      Using the truth file, compute the ATU (the average effect for non-members in the study
      population) and check that ATE = share joined x ATT + (1 - share joined) x ATU. Is the ATU
      above or below the ATT? Using what you know about who joins and who gains most, explain why.
    hint: "Merge load_truth() into the study population and average tau within each group."
    solution: |
      ```python
      from data import load_customers, load_truth, study_population

      study = study_population(load_customers()).merge(load_truth(), on="customer_id")
      t = study["joined"] == 1
      att, atu, ate = study.loc[t, "tau"].mean(), study.loc[~t, "tau"].mean(), study["tau"].mean()
      share = t.mean()
      print(f"ATT {att:.1f}  ATU {atu:.1f}  ATE {ate:.1f}  check {share * att + (1 - share) * atu:.1f}")
      ```

      It prints `ATT 60.3  ATU 67.8  ATE 66.1  check 66.1`. The ATU is higher: members are the
      frequent shoppers, and the simulation gives frequent shoppers smaller effects because they
      were already coming in every week. Non-members, who visit less, would gain more. This is a
      common pattern in real programmes too, and it is why "the effect" needs a population.
quiz:
  - question: "Why can you never compute an individual customer's effect Y(1) - Y(0) from real data?"
    options:
      - "Because the outcome is measured with noise"
      - "Because each customer either joined or did not, so one of the two potential outcomes is never observed"
      - "Because individual effects are always zero"
    answer: 1
    explanation: "This is the fundamental problem of causal inference. Every method estimates averages over groups by finding a stand-in for the missing potential outcome."
  - question: "The naive difference is 195.1 and the true ATT is 60.3. What is the remaining 134.8?"
    options:
      - "Random noise that a larger sample would remove"
      - "Selection bias: members would have spent 134.8 more than non-members even without the programme"
      - "The effect of the programme on non-members"
    answer: 1
    explanation: "Naive difference = ATT + (E[Y(0) | joined] - E[Y(0) | not joined]). The second term is selection bias, and more data does not shrink it."
  - question: "Why does the course study only pilot customers below the $2,000 auto-enrol cutoff when it adjusts for confounders?"
    options:
      - "Above the cutoff everyone was enrolled, so there is no comparable non-member and positivity fails"
      - "Big spenders have no effect"
      - "To make the code run faster"
    answer: 0
    explanation: "Adjustment compares members and non-members with the same covariates. Above $2,000 every customer is a member, so the comparison does not exist there. Module 5 uses the cutoff itself instead."
---

## Two outcomes per customer, one observed

The language of this course is **potential outcomes**. For each customer *i*, imagine two numbers:

- *Y_i(1)*: their 6-month spend if they join Maple Rewards.
- *Y_i(0)*: their 6-month spend if they do not.

The **individual effect** is *Y_i(1) - Y_i(0)*. A customer who would spend $640 as a member and $580
otherwise has an effect of $60. The catch, called the fundamental problem of causal inference, is
that you only ever see one of the two. A member's *Y(0)* and a non-member's *Y(1)* are
*counterfactual*: what would have happened in a world that did not occur.

So we give up on individuals and estimate averages:

| Name | Definition | In words |
|---|---|---|
| ATE | E[Y(1) - Y(0)] | average effect over everyone in the population |
| ATT | E[Y(1) - Y(0) \| joined] | average effect for the members |
| ATU | E[Y(1) - Y(0) \| not joined] | average effect for the non-members |

They answer different business questions. The ATT asks "was the programme worth it for the people
who joined?" The ATE asks "what if everyone joined?" The ATU asks "what would we gain by recruiting
the rest?" When effects vary between customers and the people who join are different from the
people who do not, these three numbers differ.

## Where the naive difference goes wrong

The naive difference compares the average spend of members with that of non-members. With
potential outcomes you can see exactly what it contains. Members show *Y(1)*, non-members show
*Y(0)*, so:

```text
naive = E[Y(1) | joined] - E[Y(0) | not joined]
      = E[Y(1) - Y(0) | joined]  +  ( E[Y(0) | joined] - E[Y(0) | not joined] )
      =          ATT             +            selection bias
```

The selection bias is how much more members would have spent *without* the programme. If heavy
shoppers join, it is large and positive. Notice that sample size does not appear anywhere: a
million customers give you a very precise estimate of the wrong thing.

Randomisation makes the selection bias zero by design, because a coin flip makes members and
non-members alike on average. Without randomisation you need assumptions. The four that adjustment
methods rely on are:

1. **Consistency:** the observed spend of a member is their *Y(1)*. There is one version of "joined".
2. **No interference (SUTVA):** one customer's membership does not change another customer's spend.
   A household where one partner joins and both shop would bend this.
3. **No unmeasured confounding (ignorability):** once you compare customers with the same measured
   covariates, joining is as good as random. In symbols, *Y(0), Y(1)* are independent of joining
   given *X*.
4. **Positivity (overlap):** every kind of customer had some chance of joining and some chance of not
   joining.

Assumption 3 cannot be tested from data. Assumption 4 can, and you will check it in module 3.

## Build the data

Make one folder for the whole course and keep every file in it.

```text title="requirements.txt"
numpy==2.5.5
pandas==3.1.2
scipy==1.18.1
statsmodels==0.15.0
scikit-learn==1.9.1
linearmodels==7.1
dowhy==0.14
econml==0.17.1
```

```bash title="terminal"
mkdir maple-loyalty && cd maple-loyalty
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

These are the versions every output in the course was produced with, on Python 3.13. DoWhy and
EconML move quickly; if you use newer versions, the method names below are the current ones but small
numerical differences are possible.

Now the simulator. Read it once: every line is a choice about how the world works, and each later
module exploits one of them.

```python title="make_data.py"
"""Simulate Maple Market: 30,000 grocery customers, 18 months of spend, and a loyalty programme.

The programme (Maple Rewards) launched in month 0 in the six pilot regions. Customers chose to join,
so members differ from non-members before the launch. Because we simulate the data, we also know
each customer's true effect, which no real dataset gives you.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 7
N = 30_000
N_REGIONS = 12
MONTHS = np.arange(-12, 6)        # 12 months before launch, 6 months after (0..5)
AUTO_ENROL = 2_000                # 12-month spend that triggers automatic enrolment
OUT = Path("data")


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def main():
    rng = np.random.default_rng(SEED)
    OUT.mkdir(exist_ok=True)

    # Regions: the six most urban regions were picked for the pilot (not at random)
    urban_share = np.sort(rng.uniform(0.25, 0.85, N_REGIONS))[::-1]
    region = rng.integers(0, N_REGIONS, N)
    pilot = (region < 6).astype(int)

    # Customer traits measured before the launch
    urban = rng.binomial(1, urban_share[region])
    age = np.clip(rng.normal(45, 14, N), 18, 85).round().astype(int)
    tenure = np.clip(rng.gamma(2.0, 20.0, N), 3, 120).round().astype(int)
    email = rng.binomial(1, sigmoid(0.4 - 0.03 * (age - 45) + 0.3 * urban))

    # Baseline monthly spend and basket size (hidden; we only observe what they produce)
    log_mu = np.log(85) + 0.25 * urban + 0.004 * tenure + 0.004 * (age - 45) + rng.normal(0, 0.45, N)
    mu = np.exp(log_mu)
    basket = np.exp(rng.normal(np.log(28), 0.35, N))   # dollars per visit
    visit_rate = mu / basket                            # visits per month

    # Monthly spend before the launch: baseline, a calendar shift shared by everyone, and noise
    shift = 6 * np.sin(2 * np.pi * (MONTHS + 3) / 12) + 0.4 * (MONTHS + 12)
    pre = MONTHS < 0
    noise = rng.gamma(20.0, 1 / 20.0, (N, len(MONTHS)))
    monthly = np.clip(mu[:, None] * noise + shift[None, :], 0, None)
    prior_spend = monthly[:, pre].sum(1).round(2)
    prior_visits = rng.poisson(12 * visit_rate)

    # True effect of membership on 6-month spend: rewards pull occasional shoppers back the most
    tau = 20 + 140 * np.exp(-prior_visits / 25) + 25 * email + rng.normal(0, 10, N)

    # Who joins (pilot regions only). The invitation letter went to a random half of pilot customers.
    invited = pilot * rng.binomial(1, 0.5, N)
    z_spend = (np.log(prior_spend) - np.log(prior_spend).mean()) / np.log(prior_spend).std()
    z_visits = (prior_visits - prior_visits.mean()) / prior_visits.std()
    score = -2.4 + 1.0 * z_spend + 0.5 * z_visits + 0.8 * email + 0.3 * urban - 0.01 * (age - 45)
    u = rng.uniform(size=N)
    join_if_not_invited = u < sigmoid(score)
    join_if_invited = u < sigmoid(score + 1.3)
    auto = prior_spend >= AUTO_ENROL
    voluntary = np.where(invited == 1, join_if_invited, join_if_not_invited)
    joined = (pilot * (auto | voluntary)).astype(int)

    # Spend after the launch: members get tau spread evenly over the six months
    post = ~pre
    monthly[:, post] += joined[:, None] * tau[:, None] / post.sum()
    spend_after = monthly[:, post].sum(1).round(2)

    # Measured after the launch (never adjust for these)
    visits_after = rng.poisson(spend_after / basket)
    survey = rng.binomial(1, sigmoid(-2.0 + 1.0 * joined + 0.003 * (spend_after - 600)))

    customers = pd.DataFrame({
        "customer_id": np.arange(N), "region": region, "pilot": pilot, "urban": urban, "age": age,
        "tenure_months": tenure, "email_opt_in": email, "prior_spend": prior_spend,
        "prior_visits": prior_visits, "invited": invited, "joined": joined,
        "spend_after": spend_after, "visits_after": visits_after, "survey_response": survey,
    })
    customers.to_csv(OUT / "customers.csv", index=False)

    panel = pd.DataFrame({
        "customer_id": np.repeat(np.arange(N), len(MONTHS)),
        "month": np.tile(MONTHS, N),
        "spend": monthly.round(2).ravel(),
    })
    panel.to_csv(OUT / "monthly.csv", index=False)

    complier = (pilot == 1) & join_if_invited & ~join_if_not_invited & ~auto
    truth = pd.DataFrame({"customer_id": np.arange(N), "tau": tau.round(2), "complier": complier.astype(int)})
    truth.to_csv(OUT / "truth.csv", index=False)

    study = (pilot == 1) & ~auto                       # pilot customers who chose for themselves
    near = (pilot == 1) & (np.abs(prior_spend - AUTO_ENROL) < 200)
    print(f"customers {N:,}  pilot customers {pilot.sum():,}  monthly rows {len(panel):,}")
    print(f"members {joined.sum():,}  auto-enrolled {int((auto & (pilot == 1)).sum()):,}  "
          f"study population {study.sum():,} ({joined[study].mean():.1%} joined)")
    print("true effects on 6-month spend, in dollars (for checking only):")
    print(f"  ATE, study population        {tau[study].mean():6.1f}")
    print(f"  ATT, members in the study    {tau[study & (joined == 1)].mean():6.1f}")
    print(f"  LATE, invitation compliers   {tau[complier].mean():6.1f}")
    print(f"  near the auto-enrol cutoff   {tau[near].mean():6.1f}")
    print(f"  launch, per pilot customer   {(joined * tau)[pilot == 1].mean():6.1f}")
    print(f"  ATT, all pilot members       {tau[joined == 1].mean():6.1f}")


if __name__ == "__main__":
    main()
```

```bash title="terminal"
python make_data.py
```

```text title="output"
customers 30,000  pilot customers 14,910  monthly rows 540,000
members 6,358  auto-enrolled 3,805  study population 11,105 (23.0% joined)
true effects on 6-month spend, in dollars (for checking only):
  ATE, study population          66.1
  ATT, members in the study      60.3
  LATE, invitation compliers     62.4
  near the auto-enrol cutoff     47.8
  launch, per pilot customer     21.1
  ATT, all pilot members         49.5
```

What the script builds, in plain words:

- **30,000 customers in 12 regions.** The six most urban regions got the programme first. That is a
  realistic choice (launch where the stores are busiest) and it means pilot regions differ from the
  rest. Module 4 has to deal with that.
- **Hidden baseline spend `mu`.** Each customer has a typical monthly spend that depends on where they
  live, age and tenure, plus a lot of individual variation. You never see `mu` directly; you see its
  footprint, `prior_spend`, the 12 months before launch, and `prior_visits`.
- **A true effect `tau` for every customer.** It is about $35 for someone who shops every week and
  up to about $145 for someone who barely visits, plus $25 for customers who read marketing emails (the
  programme is mostly promoted by email). It is written to `truth.csv` and never used by any
  estimate.
- **Joining.** In pilot regions, customers who spend more, visit more and read email are more likely
  to join. A random half got an invitation letter, which raises the chance of joining. Anyone with
  `prior_spend` of at least $2,000 was enrolled automatically.
- **Things measured after the launch.** `visits_after` and `survey_response` are affected by the
  programme or by spend. They look like innocent columns. Module 2 shows why you must not adjust for
  them.

The true effects printed at the end are different numbers because they average over different
people. That is not a bug; it is the main reason to always name the population.

## Load it

Every later script imports the same small module, so there is one place that defines the study
population and the list of confounders.

```python title="data.py"
"""Load the Maple Market data and pick out the customers each method studies."""
from pathlib import Path

import pandas as pd

DATA = Path("data")
AUTO_ENROL = 2_000   # pilot customers at or above this 12-month spend were enrolled automatically
COVARIATES = ["prior_spend", "prior_visits", "email_opt_in", "urban", "age", "tenure_months"]


def load_customers():
    return pd.read_csv(DATA / "customers.csv")


def load_monthly():
    return pd.read_csv(DATA / "monthly.csv")


def load_truth():
    """The simulated true effects. Use them only to check an estimate, never inside one."""
    return pd.read_csv(DATA / "truth.csv")


def study_population(customers):
    """Pilot-region customers below the auto-enrol cutoff: the ones who chose whether to join."""
    keep = (customers["pilot"] == 1) & (customers["prior_spend"] < AUTO_ENROL)
    return customers[keep].reset_index(drop=True)
```

`study_population` keeps pilot customers below the auto-enrol cutoff. Above the cutoff every
customer is a member, so there is no non-member with the same spend to compare with: positivity
fails there by construction. Rather than extrapolate, we state the estimand honestly: the effect for
customers who *chose* whether to join. Module 5 studies the cutoff itself.

## The naive comparison, taken apart

```python title="naive.py"
"""The naive comparison of members and non-members, and why it is wrong."""
from data import COVARIATES, load_customers, load_truth, study_population


def naive_difference(df, outcome="spend_after", treatment="joined"):
    """Mean outcome of the treated minus mean outcome of the untreated."""
    means = df.groupby(treatment)[outcome].mean()
    return means[1] - means[0]


def main():
    study = study_population(load_customers()).merge(load_truth(), on="customer_id")
    members, others = study[study["joined"] == 1], study[study["joined"] == 0]
    print(f"study population {len(study):,}  members {len(members):,}  non-members {len(others):,}")
    print("\nbefore the launch, members already looked different:")
    print(study.groupby("joined")[COVARIATES].mean().round(1).T.to_string())

    naive = naive_difference(study)
    att = members["tau"].mean()
    # Only a simulation lets us see Y(0) for members: their spend minus their own effect
    y0_members = (members["spend_after"] - members["tau"]).mean()
    bias = y0_members - others["spend_after"].mean()
    print(f"\nnaive difference in 6-month spend  {naive:7.1f}")
    print(f"true ATT (members)                 {att:7.1f}")
    print(f"selection bias E[Y0|T=1]-E[Y0|T=0] {bias:7.1f}")
    print(f"ATT + selection bias               {att + bias:7.1f}")


if __name__ == "__main__":
    main()
```

```bash title="terminal"
python naive.py
```

```text title="output"
study population 11,105  members 2,553  non-members 8,552

before the launch, members already looked different:
joined              0       1
prior_spend    1194.6  1462.6
prior_visits     43.6    58.3
email_opt_in      0.6     0.8
urban             0.7     0.8
age              45.0    43.5
tenure_months    36.0    39.2

naive difference in 6-month spend    195.1
true ATT (members)                    60.3
selection bias E[Y0|T=1]-E[Y0|T=0]   134.8
ATT + selection bias                 195.1
```

Before the launch, members had spent $268 more over the previous year, visited about 15 more times
and were more likely to read email. The naive difference of $195 is more than three times the true
ATT of $60. Because this is a simulation, the script can compute each member's *Y(0)* (spend minus
their own effect) and show that the gap is exactly ATT plus selection bias: 60.3 + 134.8 = 195.1.

You will never be able to compute that selection bias at work. The rest of the course is about
removing it with assumptions you can defend.

## Pitfalls

- **Do not use `tau` or `complier` in an estimate.** They exist only to grade your methods. A real
  dataset would not have them.
- **Do not drop the cutoff silently.** If you report a number for the study population, say so;
  "the effect of the programme" without a population invites misuse.
- **Do not trust a tidy table of covariate means.** Balance on what you measured says nothing about
  what you did not measure.

### Key takeaways

- Each customer has two potential outcomes; only one is ever observed.
- ATE, ATT and ATU are averages over different people and answer different questions.
- Naive difference = ATT + selection bias, and selection bias does not shrink with more data.
- The Maple Market data hides a known true effect for every customer, so every method can be checked.
