---
title: "Bayesian A/B testing"
type: handsOn
estimatedMinutes: 70
objectives:
  - "Compute posterior distributions for conversion rates with a beta-binomial model"
  - "Report the probability that treatment beats control and a credible interval for the lift"
  - "Use expected loss to make a decision that accounts for the size of possible mistakes"
resources:
  - title: "scipy.stats.beta"
    url: "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.beta.html"
    type: documentation
    source: "SciPy"
    note: "The beta distribution used as the conjugate posterior for conversion rates."
  - title: "Trustworthy Online Controlled Experiments (book site)"
    url: "https://experimentguide.com"
    type: article
    source: "Kohavi, Tang and Xu"
    note: "A practitioner's view of when Bayesian summaries help and the pitfalls of priors."
exercises:
  - title: "The effect of a prior"
    prompt: |
      Re-run the analysis with an informative prior that encodes "most checkout changes
      do nothing": centre both arms on 6.8% with the strength of 20,000 prior users
      (Beta(1360, 18640)) for control and treatment alike. How do P(treatment > control)
      and the credible interval change? Then repeat with only 2,000 users of data per
      arm. When does the prior matter?
    hint: "Add the prior's two parameters to the success and failure counts. Take a random subset of 2,000 users per arm with DataFrame.groupby('variant').sample(2000, random_state=0)."
    solution: |
      ```python
      a0, b0 = 1360, 18640
      post = {v: stats.beta(a0 + g.loc[v, "sum"], b0 + g.loc[v, "count"] - g.loc[v, "sum"])
              for v in ["control", "treatment"]}
      ```
      With 100,000 users per arm the prior's 20,000 pseudo-users shrink the lift a little
      towards zero (the probability of beating control drops slightly, to around 0.99)
      but the data dominate. With 2,000 users per arm the prior dominates: the posterior
      lift is pulled strongly towards zero and its interval is much narrower than the
      data alone would give. Priors matter most when data are scarce, which is exactly
      when you should be most careful about choosing them.
quiz:
  - question: "P(treatment > control) = 0.994. What does this mean?"
    options:
      - "Given the model, the prior and the data, there is a 99.4% probability that treatment's true rate is higher"
      - "The p-value is 0.006"
      - "99.4% of users preferred treatment"
    answer: 0
    explanation: "Bayesian probabilities are statements about the parameters given the data. They are conditional on the prior and model, which should be stated."
  - question: "Why can expected loss be a better decision rule than 'P(beat control) > 95%'?"
    options:
      - "It ignores uncertainty"
      - "It weighs how bad a wrong choice would be, not only how likely, so tiny possible downsides can be accepted"
      - "It always ships the treatment"
    answer: 1
    explanation: "If the worst plausible downside is negligible, shipping can be sensible even at moderate probabilities. If the downside is large, a high probability may not be enough."
  - question: "Does using a Bayesian analysis make peeking safe?"
    options:
      - "Yes, always"
      - "Not automatically; stopping when the probability crosses a threshold still increases wrong decisions unless the procedure is designed for it"
      - "Only with a uniform prior"
    answer: 1
    explanation: "Posterior statements are coherent at any time, but a decision rule applied repeatedly still has error rates that should be checked by simulation."
videos:
  - youtubeId: "HZGCoVF3YvM"
    title: "Bayes theorem, the geometry of changing beliefs"
    channel: "3Blue1Brown"
  - youtubeId: "UxEFAkDlkiA"
    title: "Bayesian A/B Testing - Marc Garcia"
    channel: "PyData"
---

The frequentist tools from earlier modules answer "how surprising is this data if
there is no effect?". Stakeholders usually ask a different question: "how likely is it
that the new checkout is better, and by how much?". Bayesian analysis answers that
directly, at the cost of stating a prior. In this lesson you compute posteriors for the
checkout experiment, summarise them clearly, and use expected loss to decide.

## The beta-binomial model

For a conversion rate, the beta distribution is a convenient prior: if the prior is
Beta(a, b) and you observe x conversions among n users, the posterior is
Beta(a + x, b + n - x). A Beta(1, 1) prior is uniform over 0 to 1, a reasonable default
when you have lots of data. Drawing samples from both posteriors and comparing them
gives any summary you want.

```python title="bayes.py"
import numpy as np
from scipy import stats
from abtest_sim import simulate_experiment

df = simulate_experiment()
g = df.groupby("variant")["converted"].agg(["sum", "count"])
rng = np.random.default_rng(0)

# Beta(1, 1) prior is uniform; the posterior is Beta(1 + conversions, 1 + non-conversions)
post = {v: stats.beta(1 + g.loc[v, "sum"], 1 + g.loc[v, "count"] - g.loc[v, "sum"])
        for v in ["control", "treatment"]}
draws = {v: post[v].rvs(200_000, random_state=rng) for v in post}
lift = draws["treatment"] / draws["control"] - 1

print(f"P(treatment > control) = {(lift > 0).mean():.3f}")
print(f"posterior mean lift {lift.mean():+.2%}, 95% credible interval "
      f"[{np.percentile(lift, 2.5):+.2%}, {np.percentile(lift, 97.5):+.2%}]")
print(f"P(lift > 2%) = {(lift > 0.02).mean():.3f}")

# Expected loss: how much conversion we expect to give up if we pick a variant and are wrong
diff = draws["treatment"] - draws["control"]
loss_ship = np.maximum(-diff, 0).mean()        # ship treatment, but control was better
loss_keep = np.maximum(diff, 0).mean()         # keep control, but treatment was better
print(f"expected loss if we ship: {loss_ship:.6f} ({loss_ship / draws['control'].mean():.3%} of baseline)")
print(f"expected loss if we keep control: {loss_keep:.6f}")
```

With the default seed:

- P(treatment > control) is about 0.994.
- The posterior mean lift is about +4.2%, with a 95% credible interval of roughly
  [+0.9%, +7.6%], almost identical to the frequentist interval from module 3. With
  this much data and a flat prior, the two approaches agree numerically.
- P(lift > 2%) is about 0.90, which speaks directly to the business question "is it
  likely to be worth the maintenance cost?".

## Expected loss

A probability of being better ignores how much better or worse. Expected loss asks:
if we choose this variant and we are wrong, how much do we lose on average? Shipping
the treatment here has an expected loss of about 0.000002 in conversion rate, a few
thousandths of a percent of the baseline, while keeping control forgoes about 0.0029.
A common rule is to ship when the expected loss of shipping falls below a small
"threshold of caring", for example 0.1% of the baseline. That rule naturally accepts
changes with a tiny downside and protects against risky ones.

## Revenue and other metrics

For skewed metrics like revenue, conjugate models get complicated. Two practical options
are a normal approximation for the difference in means (justified at large samples, as
in module 3) or a Bayesian bootstrap, which reweights users with random Dirichlet
weights. Both give posterior draws that plug into the same probability and loss
summaries.

## Priors honestly

A flat prior says every conversion rate between 0 and 1 is equally plausible, which is
silly but harmless with 100,000 users. Informative priors encode real knowledge, such
as "most changes have effects within plus or minus 2%", learned from past experiments.
They reduce false excitement about small samples but can also hide real effects if
chosen badly. State the prior in every report, and show that the conclusion is robust
to reasonable alternatives.

## Communicating the result

A Bayesian summary is only useful if it is read correctly. Write it as a sentence a
product manager can repeat: "There is about a 99% chance the new checkout converts
better; the most likely lift is around 4%, and it is very probably between 1% and 8%."
Avoid mixing the language of the two schools, such as calling a credible interval a
confidence interval, and always say which prior you used. Show the posterior of the lift
as a histogram next to the frequentist estimate, so readers can see that the two agree
here and why they might not with less data.

## Bayesian versus frequentist in practice

Neither approach rescues a broken experiment: SRM checks, correct units, pre-registered
metrics and adequate sample sizes matter just as much. Bayesian summaries are often
easier for decision makers to read, and expected loss gives a principled way to decide
under uncertainty. Frequentist error rates are easier to audit across thousands of
experiments. Many teams report a frequentist interval and a probability of improvement
side by side, as you will in the decision memo.

### Key takeaways

- Beta priors plus binomial data give beta posteriors you can sample directly.
- Report P(better), a credible interval, and P(lift above a meaningful threshold).
- Expected loss weighs both the chance and the size of a wrong decision.
- State priors explicitly, and remember that peeking risks do not disappear.
