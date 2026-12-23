---
title: "Online testing and feedback loops"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Plan an A/B test: choose a metric, a guardrail and the sample size for a given lift"
  - "Analyse a test with a two-proportion z-test and a confidence interval"
  - "Explain why offline and online results differ, and how feedback loops shape future training data"
resources:
  - title: "Trustworthy Online Controlled Experiments"
    url: "https://experimentguide.com/"
    type: article
    source: "Kohavi, Tang and Xu"
    note: "The standard book on running A/B tests well, with its common pitfalls."
  - title: "scipy.stats.norm"
    url: "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html"
    type: documentation
    source: "SciPy"
    note: "The normal distribution used for the z-test and sample size."
videos:
  - youtubeId: "JEAsoUrX6KQ"
    title: "Sample Size Estimation in A/B Tests Explained!"
    channel: "Emma Ding"
quiz:
  - question: "The control shelf converts 22.9% of readers. About how many readers per group do you need to detect a lift of 1 point?"
    options:
      - "About 28,000"
      - "About 300"
      - "About 2,700"
    answer: 0
    explanation: "Small lifts on a base rate near 23% need large samples: the script gives 28,166 per group for 1 point, 1,188 for 5 points and 313 for 10."
  - question: "Shelf B shows far fewer of the 50 most read books. Why track that as a guardrail?"
    options:
      - "A shelf can win on conversion while narrowing or skewing what people read; a guardrail catches changes you did not intend"
      - "Popular books are bad"
      - "It is required for the z-test"
    answer: 0
    explanation: "Guardrails are metrics that should not get worse, or should be watched, whatever the main metric says: concentration on a few books, load time, complaints, new-book exposure."
exercises:
  - title: "Run A/A tests"
    prompt: |
      Give every test reader the popularity shelf, split them randomly into two groups 1,000 times, and
      run the z-test each time. What share of these A/A tests has p below 0.05? What does that tell you
      about checking many metrics or peeking at results every day?
    hint: "Compute each reader's conversion once, then only the random split changes."
    solution: |
      ```python
      import numpy as np

      from ab_test import two_proportion_test
      from baselines import recommend_all
      from data import TEST_START, interaction_matrix, load, time_split

      items, events = load()
      train, targets = time_split(events, TEST_START)
      X = interaction_matrix(train, events["user_id"].max() + 1, len(items))
      recent = train[train["day"] >= TEST_START - 30]
      counts = np.bincount(recent["item_id"], minlength=len(items)).astype(float)
      shelf = recommend_all(lambda u: counts, targets, X)
      users = np.array(sorted(targets))
      conv = np.array([bool(set(shelf[u][:10]) & targets[u]) for u in users])

      p_values = []
      for seed in range(1000):
          g = np.random.default_rng(seed).random(len(users)) < 0.5
          *_, p, _ = two_proportion_test(conv[~g].sum(), (~g).sum(), conv[g].sum(), g.sum())
          p_values.append(p)
      print(f"A/A tests with p below 0.05: {np.mean(np.array(p_values) < 0.05):.1%} of 1,000")
      ```

      ```text title="output"
      A/A tests with p below 0.05: 4.7% of 1,000
      ```

      About 5% of tests where nothing changed still come out "significant", as the threshold
      promises. Check twenty metrics and one will likely look significant by chance; look at a test
      every day and stop at the first good-looking day, and the false-win rate climbs far above 5%.
      Fix the metric, the sample size and the end date before starting, and run an A/A test on your
      own system to check that the split and logging are sound.
---

## Offline is not the end

Every number so far came from replaying the past. That tells you whether a model predicts what
readers did when they saw the old shelf. It cannot tell you what they would do if they saw a new one:
whether a fantasy book on a mystery reader's shelf leads to a new favourite or is ignored. Only an
experiment on real readers answers that.

## Plan the test

An A/B test assigns readers at random to the current shelf (A, the control) or the new one (B), and
compares one main metric. Decide, before starting:

- **The metric.** Here: the share of readers who start at least one book from their shelf. Use
  something close to what the product wants, measured per reader, not per page view.
- **Guardrails.** Metrics that must not get worse: page load time, how concentrated reading becomes,
  exposure for new books.
- **The smallest lift worth detecting**, and so the sample size and the end date.

```python title="ab_test.py"
"""Plan and read an A/B test of two shelves, using the test window as a stand-in for live traffic."""
import json

import numpy as np
from scipy import stats

from baselines import recommend_all
from data import TEST_START, interaction_matrix, load, time_split


def sample_size(p_base, lift, alpha=0.05, power=0.8):
    """Readers needed per group to detect an absolute lift in a conversion rate."""
    p_new = p_base + lift
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    var = p_base * (1 - p_base) + p_new * (1 - p_new)
    return int(np.ceil((z_a + z_b) ** 2 * var / lift ** 2))


def two_proportion_test(conv_a, n_a, conv_b, n_b):
    pa, pb = conv_a / n_a, conv_b / n_b
    pooled = (conv_a + conv_b) / (n_a + n_b)
    z = (pb - pa) / np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    se = np.sqrt(pa * (1 - pa) / n_a + pb * (1 - pb) / n_b)
    return pa, pb, z, p_value, (pb - pa - 1.96 * se, pb - pa + 1.96 * se)


def main():
    items, events = load()
    n_users, n_items = events["user_id"].max() + 1, len(items)
    train, targets = time_split(events, TEST_START)
    X = interaction_matrix(train, n_users, n_items)

    recent = train[train["day"] >= TEST_START - 30]
    recent_counts = np.bincount(recent["item_id"], minlength=n_items).astype(float)
    shelf_a = recommend_all(lambda u: recent_counts, targets, X)
    with open("data/final_recs.json") as f:
        shelf_b = {int(u): r for u, r in json.load(f).items()}

    # A reader "converts" if they go on to start at least one book from the shelf they were shown.
    converted = lambda shelf, u: bool(set(shelf[u][:10]) & targets[u])
    rng = np.random.default_rng(42)
    users = np.array(sorted(targets))
    in_b = rng.random(len(users)) < 0.5
    a_users, b_users = users[~in_b], users[in_b]

    base = np.mean([converted(shelf_a, u) for u in a_users])
    print(f"planning: control converts {base:.1%}; readers per group needed to detect")
    for lift in (0.01, 0.02, 0.05, 0.10):
        print(f"  a lift of {lift * 100:.0f} point{'s' if lift > 0.01 else ''}: {sample_size(base, lift):,}")

    ca = sum(converted(shelf_a, u) for u in a_users)
    cb = sum(converted(shelf_b, u) for u in b_users)
    pa, pb, z, p, (lo, hi) = two_proportion_test(ca, len(a_users), cb, len(b_users))
    print(f"\nresult: A (popular 30d) {ca}/{len(a_users)} = {pa:.1%}   B (two-stage shelf) {cb}/{len(b_users)} = {pb:.1%}")
    p_text = "below 0.001" if p < 0.001 else f"{p:.3f}"
    print(f"difference {(pb - pa) * 100:+.1f} points, 95% interval {lo * 100:+.1f} to {hi * 100:+.1f}, "
          f"z = {z:.1f}, p {p_text}")

    # A guardrail: are we narrowing what people read? Share of shown books from the 50 most read.
    top50 = set(np.argsort(-np.asarray(X.sum(0)).ravel())[:50])
    for name, shelf, group in (("A", shelf_a, a_users), ("B", shelf_b, b_users)):
        share = np.mean([i in top50 for u in group for i in shelf[u][:10]])
        print(f"guardrail {name}: {share:.0%} of shown books are in the 50 most read")


if __name__ == "__main__":
    main()
```

The script uses the test window as a stand-in for live traffic: a reader "converts" if they went on
to start a book from the shelf they were assigned. It is an approximation, because the real readers
saw neither shelf, but it is grounded in what they did and lets you practise the whole analysis.

## Sample size

`sample_size` uses the standard formula for comparing two proportions at 5% significance and 80%
power. The base rate matters: with the control converting 22.9%, detecting a 1-point lift needs about
28,000 readers per group, while a 10-point lift needs about 300. Real changes to a mature
recommender usually move metrics by a fraction of a point, which is why large services run tests on
millions of users for weeks.

## Read the result

```bash title="terminal"
python ab_test.py
```

```text title="output"
planning: control converts 22.9%; readers per group needed to detect
  a lift of 1 point: 28,166
  a lift of 2 points: 7,142
  a lift of 5 points: 1,188
  a lift of 10 points: 313

result: A (popular 30d) 306/1334 = 22.9%   B (two-stage shelf) 752/1359 = 55.3%
difference +32.4 points, 95% interval +28.9 to +35.9, z = 17.2, p below 0.001
guardrail A: 86% of shown books are in the 50 most read
guardrail B: 37% of shown books are in the 50 most read
```

The two-stage shelf converts 55.3% of its readers against 22.9% for recent popularity: a difference of
32 points with a 95% interval of 29 to 36 points. The z-test's p-value is far below 0.001. A result
this large is unusual in practice; it reflects how much better personal shelves are than a single
popular list in data where readers have strong tastes. A real test between two personal models would
show a much smaller gap and need many more readers.

The guardrail shows the change in what people see: 86% of the control shelf comes from the 50 most
read books, against 37% for shelf B. That is mostly good news for discovery, and it is the kind of
shift to discuss with editors and authors before a launch.

## Feedback loops

Whatever ships becomes the source of next month's training data. Books on the shelf get more reads;
books left off get fewer. Train on that data without care and the model learns its own past choices,
narrowing over time. Teams counter this with:

- **Exploration**: a small share of slots for books the model is unsure about, like the new-book slot.
- **Logging what was shown**, not only what was read, so later models can tell "not shown" from
  "shown and ignored".
- **Holdouts**: a small group that keeps the old shelf for months, to measure long-term effects.

## Interleaving: a faster comparison

When two rankers are close, an A/B test can take weeks. Interleaving is a quicker alternative used by
several large services: each reader sees one shelf that mixes results from both rankers, and the
ranker whose books get chosen more wins. Because every reader compares both at once, the differences
between readers cancel out, and far fewer readers are needed. It answers "which ranker do readers
prefer", not "how much does it move the business metric", so teams use it to pick candidates and a
regular A/B test to confirm the winner.

## Where to go next

You now have the full set: data and a time split, honest metrics and baselines, neighbours,
factorisation, pairwise ranking, a two-tower model, content and hybrids, a two-stage shelf with
re-ranking rules, and a plan for testing it on real readers. The capstone applies them to a dataset
of your choice.
