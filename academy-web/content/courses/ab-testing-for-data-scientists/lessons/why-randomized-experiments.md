---
title: "Why randomized experiments work"
type: concept
estimatedMinutes: 50
objectives:
  - "Explain why correlation in observational data is not causation and how randomisation fixes it"
  - "Name the parts of an online controlled experiment and the assumptions behind it"
  - "Recognise situations where an A/B test is the wrong tool"
resources:
  - title: "Trustworthy Online Controlled Experiments (book site)"
    url: "https://experimentguide.com"
    type: article
    source: "Kohavi, Tang and Xu"
    note: "Chapter 1, free on the site, covers the motivation and terminology used here."
  - title: "Sample ratio mismatch"
    url: "https://en.wikipedia.org/wiki/Sample_ratio_mismatch"
    type: article
    source: "Wikipedia"
    note: "A short preview of the most common way randomisation silently breaks, covered in module 4."
exercises:
  - title: "Spot the confounder"
    prompt: |
      A team reports: "Users who used our new saved-cart feature spent 40% more last
      month than users who did not. The feature drives revenue." Name two confounders
      that could explain the gap without the feature causing anything, and describe the
      experiment that would answer the question properly, including the unit of
      randomisation and the primary metric.
    hint: "Ask who chooses to use a saved cart in the first place."
    solution: |
      Heavy shoppers are both more likely to discover and use a saved cart and more
      likely to spend more anyway (engagement confounds), and users on desktop may both
      see the feature more and spend more per order (device confounds). A proper test
      randomises users (not sessions, since carts persist across sessions) to have the
      feature available or not, and compares revenue per user across all users in each
      group, including those who never use the feature, for a whole number of weeks.
quiz:
  - question: "Why does random assignment allow a causal conclusion that observational comparisons do not?"
    options:
      - "It guarantees the groups are identical"
      - "It makes the treatment independent of every user characteristic, observed or not, so only chance and the treatment differ"
      - "It increases the sample size"
    answer: 1
    explanation: "Randomisation balances confounders in expectation, including ones you never measured. Remaining differences are chance, which statistics quantifies."
  - question: "Which situation is a poor fit for a standard user-level A/B test?"
    options:
      - "Testing a new button colour on a high-traffic page"
      - "Testing a pricing change in a two-sided marketplace where treated buyers compete with control buyers for the same sellers"
      - "Testing a new recommendation model on the home page"
    answer: 1
    explanation: "When treatment and control users interact through shared supply, the control group is affected too (interference), and the simple comparison is biased. Cluster or switchback designs are needed."
videos:
  - youtubeId: "kTAFOCynWIg"
    title: "Trustworthy Online Controlled Experiments at Large Scale w/ Ronny Kohavi"
    channel: "Split"
---

Every product team has opinions about what users want, and most of those opinions
are wrong. Published numbers from large companies are humbling: only a minority of
carefully designed ideas improve the metric they were meant to improve, and some make
it worse. A/B testing is how teams find out which ideas work, and the data scientist is
the person who makes sure the answer can be trusted. This lesson explains why
experiments can establish cause and effect, and when they cannot.

## The problem with looking at data

Suppose users who open the new recommendations panel buy twice as often. Did the
panel cause the purchases? Perhaps. But the users who open a new panel are also the
most engaged users, and engaged users buy more whatever they see. Engagement is a
**confounder**: it influences both who gets the "treatment" and the outcome. In
observational data, confounders are everywhere: device, country, season, how a user
found the site, how long they have been a customer. You can adjust for the ones you
measure, but never for the ones you do not.

## What randomisation buys

In a randomised controlled experiment, a coin flip (in practice, a hash of the user
ID) decides who sees the change. Because the coin knows nothing about the user, every
characteristic, measured or not, is distributed the same way in both groups on
average. The only systematic difference between the groups is the treatment. Any
remaining difference in outcomes is either caused by the treatment or is chance, and
statistics tells you how much chance can explain.

That is the whole logic of A/B testing. Everything else in this course (power, standard
errors, sanity checks, corrections) is about making that logic hold in messy reality and
about measuring chance correctly.

## Anatomy of an online experiment

- **Unit of randomisation:** usually the user, identified by an account or a cookie.
  Sometimes a session, a page view, a device, or a whole cluster such as a city.
- **Variants:** control (the current experience) and one or more treatments.
- **Assignment:** a deterministic hash of unit ID and experiment ID, so a user sees
  the same variant every visit.
- **Exposure:** the moment a user actually encounters the changed experience. Analyses
  often include only exposed users, which is valid as long as exposure is decided the
  same way in both groups.
- **Metrics:** the outcomes you compare, computed per unit.
- **Analysis:** an estimate of the difference with a confidence interval, plus checks
  that the experiment ran correctly.

## The assumptions behind the comparison

1. **Correct randomisation.** The split really is random and the observed group sizes
   match the design. Module 4's sample ratio mismatch test checks this.
2. **No interference.** One user's treatment does not change another user's outcome.
   This fails in marketplaces, social networks and shared-inventory systems.
3. **Stable treatment.** The effect you measure in two weeks is the effect you will
   get after launch. Novelty and learning effects violate this.
4. **Correct measurement.** Logging works the same way in both variants. A treatment
   that breaks a tracking event will look like a dramatic effect.

When any of these fail, the experiment still produces a number, and the number is
wrong. Much of a good experimenter's skill is suspicion: Twyman's law says any figure
that looks interesting or different is usually wrong.

## When not to A/B test

- **Too little traffic** to detect any plausible effect (module 2 shows how to tell).
- **Changes you must make anyway**, such as legal or security fixes.
- **Strong interference**, where cluster randomisation or switchback designs are
  better.
- **Long-term outcomes** such as retention over a year; you need proxies, holdouts or
  observational methods.
- **Ethically unacceptable treatments**: an experiment that would harm users is not
  justified by what you might learn.

## The running example

All lessons use one simulated experiment: an online shop testing a redesigned checkout.
A script you will write in the next lesson generates 200,000 users with their variant,
device, country, pre-experiment behaviour and outcomes, with a known true lift built
in. Because you know the truth, you can check whether each method recovers it, which
is the best way to build trust in your own analysis.

### Key takeaways

- Confounders make observational comparisons unreliable; randomisation balances them.
- An experiment's validity rests on correct randomisation, no interference, stable effects and correct logging.
- Treat surprising results with suspicion before celebrating them.
- Some questions need other designs; know when an A/B test cannot answer.
