---
title: "Choosing metrics and the unit of analysis"
type: concept
estimatedMinutes: 55
objectives:
  - "Define a primary metric, guardrail metrics and diagnostic metrics for an experiment"
  - "Match the unit of randomisation and the unit of analysis, and know when they differ"
  - "Spot metrics that are easy to move but bad for the business"
resources:
  - title: "Trustworthy Online Controlled Experiments (book site)"
    url: "https://experimentguide.com"
    type: article
    source: "Kohavi, Tang and Xu"
    note: "The chapters on metrics and the overall evaluation criterion go deeper than this lesson."
  - title: "Applying the Delta Method in Metric Analytics"
    url: "https://arxiv.org/abs/1803.06336"
    type: paper
    source: "Deng, Knoblich and Lu"
    note: "Section 2 explains why ratio metrics need special standard errors when units differ."
exercises:
  - title: "Write the metric spec"
    prompt: |
      For the checkout redesign, write a metric specification with: one primary metric,
      two guardrail metrics, and two diagnostic metrics. For each, give the exact
      definition (numerator, denominator, unit, time window), the direction you hope for,
      and for guardrails the largest acceptable degradation.
    hint: "The primary metric should reflect the goal of the change. Guardrails protect what the change could accidentally harm."
    solution: |
      Primary: purchase conversion = users with at least one order during the
      experiment divided by users assigned, per user, hoping for an increase.
      Guardrails: revenue per user (all assigned users, including zeros) must not fall
      by more than 1%; checkout page load time at the 75th percentile must not rise by
      more than 100 ms. Diagnostics: checkout start rate (users who reach the checkout
      page / assigned users) to see where in the funnel any effect arises, and
      click-through rate on the payment button (clicks / sessions on the checkout page)
      to check that the new layout is used as intended. Each window is the full
      experiment period, measured per assigned user.
quiz:
  - question: "Users are randomised, but the metric is clicks divided by page views. Why does a naive t-test on page views give a wrong standard error?"
    options:
      - "Page views from the same user are correlated, so they are not independent observations"
      - "Clicks cannot be averaged"
      - "Page views are not numbers"
    answer: 0
    explanation: "The independent unit is the user. Treating each page view as independent understates the variance and produces too many false positives. The delta method or a user-level bootstrap fixes it."
  - question: "What is the main job of a guardrail metric?"
    options:
      - "To be the metric the change is designed to improve"
      - "To catch harm the change might cause elsewhere, such as slower pages or lower revenue"
      - "To increase statistical power"
    answer: 1
    explanation: "Guardrails protect the business and the experiment's trustworthiness. A launch can be blocked by a guardrail even if the primary metric improves."
  - question: "Why should the primary metric usually be computed over all assigned users rather than only users who purchased?"
    options:
      - "It is faster to compute"
      - "Conditioning on a post-treatment outcome breaks randomisation, because the treatment can change who purchases"
      - "Purchasers are not randomised"
    answer: 1
    explanation: "If the treatment changes who buys, the purchasers in each group are no longer comparable. Average order value among buyers can rise simply because marginal buyers dropped out."
videos:
  - youtubeId: "Ilw_voD95Fs"
    title: "Metric Selection in A/B Testing: Easy Explanation for Data Science Interviews"
    channel: "Emma Ding"
---

An experiment can only answer the question its metrics ask. Teams that skip this step
end up with dozens of numbers after the test and an argument about which ones matter.
In this lesson you decide, before launch, what success means, what must not get worse,
and how each metric is computed so the analysis is valid.

## Three roles for metrics

**The primary metric** (sometimes the overall evaluation criterion) is the one number
the decision mainly rests on. It should be sensitive enough to move in a few weeks,
aligned with long-term value, and hard to game. For the checkout redesign, purchase
conversion per user is a good choice: the change targets the checkout and conversion
reacts quickly.

**Guardrail metrics** protect against harm. Some protect the business (revenue per
user, refund rate, customer support contacts). Others protect the experiment's
trustworthiness (sample ratio, page load time, error rates). You agree in advance how
much degradation is acceptable; a guardrail breach can block a launch even when the
primary metric wins.

**Diagnostic metrics** explain why the primary metric moved: funnel steps, clicks on a
new element, time on page. They are not decision metrics, and you should expect some
to move by chance when you look at many.

## Write the definition precisely

Every metric needs a numerator, a denominator, a unit and a time window. "Conversion"
could mean orders per session, buyers per visitor or orders per user, and these can move
in different directions. Write the SQL or pandas definition into the plan. Keep the
denominator at the level of **all assigned (or exposed) units**, so that every user
counts whether or not they did anything.

Be careful with metrics conditioned on a post-treatment event. Average order value
among buyers looks natural, but if the new checkout converts more hesitant users who
place smaller orders, average order value falls even though revenue per user rises.
Revenue per assigned user avoids this trap.

## Unit of randomisation and unit of analysis

Randomise at the level where the experience must be consistent, usually the user, so
nobody sees the old checkout on Monday and the new one on Tuesday. Analyse at the same
level when you can, with one row per user.

Ratio metrics such as click-through rate (clicks per page view) have a denominator at a
finer level than the user. The ratio of totals is a fine point estimate, but page views
from the same user are correlated, so a test that treats each page view as independent
underestimates the variance. Compute the standard error at the user level, with the delta
method or a user-level bootstrap, as you will in module 3.

Sometimes you must randomise larger units: whole cities for a delivery-pricing test, or
whole classrooms for an education feature. Then the effective sample size is the number
of clusters, not people, and power drops sharply.

## Sensitivity versus meaning

Metrics trade off sensitivity (how easily they detect a change) against meaning (how
well they track what matters). Revenue is meaningful but very noisy, because a few big
spenders dominate. Conversion is less noisy. Clicks are very sensitive but easy to
inflate with a design that is merely more noticeable. Good practice is a meaningful
primary metric, noise-reducing tools such as capping outliers and CUPED, and sensitive
diagnostics that you do not over-interpret.

## Metrics that lie

- **Gameable metrics:** a bigger button raises clicks without raising purchases.
- **Short-term versus long-term:** aggressive promotions raise this week's revenue and
  next quarter's churn.
- **Metrics with heavy tails:** one wholesale buyer can swing average revenue; cap or
  winsorise at a pre-chosen percentile and say so.
- **Metrics affected by logging changes:** if the treatment fires an event differently,
  the metric changes even when behaviour does not.

## Write it down before launch

The output of this lesson is the first half of your experiment plan: the hypothesis,
the primary metric, the guardrails with thresholds, and the diagnostics, all defined
precisely. Writing this before seeing data protects you from the temptation to choose
whichever metric happens to look good afterwards.

### Key takeaways

- One primary metric for the decision, guardrails for harm, diagnostics for explanation.
- Define every metric precisely, with all assigned users in the denominator.
- Analyse at the unit of randomisation; ratio metrics need user-level standard errors.
- Fix the metric plan before launch to avoid choosing metrics after the fact.
