---
title: "Logging predictions and tracking live performance"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Replay realistic traffic through the API and keep a complete prediction log"
  - "Join predictions with outcomes when they arrive, allowing for the delay"
  - "Read live quality as two numbers: how well the model ranks and how honest its probabilities are"
resources:
  - title: "Monitoring machine learning models in production"
    url: "https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning"
    type: article
    source: "Google Cloud"
    note: "Where monitoring fits in an automated ML pipeline, from manual to fully automated levels."
  - title: "Probability calibration"
    url: "https://scikit-learn.org/stable/modules/calibration.html"
    type: documentation
    source: "scikit-learn"
    note: "What it means for predicted probabilities to match real frequencies, and how to check it."
  - title: "pandas: reading JSON Lines"
    url: "https://pandas.pydata.org/docs/reference/api/pandas.read_json.html"
    type: documentation
    source: "pandas"
    note: "read_json with lines=True, used to load the prediction log."
videos:
  - youtubeId: "bmU4SLf1cjM"
    title: "Data Drift Monitoring Explained | Why AI/ML Models Fail & How MLOps Fixes It"
    channel: "CodeCraft Academy"
quiz:
  - question: "In week 6 the model's ROC AUC is 0.778, better than at validation, yet the report shows a gap of +9.6%. What does that mean?"
    options:
      - "The model still ranks customers well, but its probabilities are too low: more customers churn than it predicts"
      - "The model is fine and the gap can be ignored"
      - "The model ranks customers worse than at validation"
    answer: 0
    explanation: "Ranking and calibration are different. A team that only calls the top 10% may not notice; a team that plans budgets from the probabilities will be badly wrong."
  - question: "Why does the report leave weeks 7 and 8 without quality numbers?"
    options:
      - "Their outcomes are not known yet, because churn is only confirmed two weeks after a prediction"
      - "Because the API failed in those weeks"
      - "Because those weeks have too few requests"
    answer: 0
    explanation: "Computing quality before labels arrive would mean treating unknown outcomes as 'did not churn', which makes the model look worse or better at random."
exercises:
  - title: "Run the report as of week 6"
    prompt: |
      Run `python live_quality.py 6`. Which weeks have quality numbers now? If this were the real
      week 6, what would you know about the price change, and what would you not know yet?
    hint: "Labels lag by two weeks."
    solution: |
      Quality numbers appear for weeks 1 to 4 only. Week 5's mean score has jumped to 18.0%, so you
      can see that the inputs changed, but every week with labels still looks healthy and the
      under-prediction from the price change in week 6 will not show up in quality numbers until week
      8. That gap is why the next lesson watches the inputs and scores directly: they warn you weeks
      before the labels can.
---

## What you can know, and when

Once the model is serving, two kinds of information come back at different speeds.

**At once:** every request and the score the model gave it. You can count requests, see the mix of
customers and watch the distribution of scores, from the first minute.

**Later:** whether the customer actually churned. FreshBox only treats a customer as churned once
their subscription has lapsed for two weeks, so the true answer for a prediction made today arrives two
weeks from now. Many problems are like this, and some take months.

Live quality is therefore always reported a little late, and the report must be honest about which
weeks it cannot judge yet.

## Replay eight weeks of traffic

To get a realistic log, send each live week through the API exactly as a client would. `replay.py`
posts every row of a CSV to `/predict`:

```python title="replay.py"
"""Send every row of a CSV through the running API, like a day of real traffic."""
import sys

import httpx
import pandas as pd

from features import FEATURES

url, path = sys.argv[1], sys.argv[2]
rows = pd.read_csv(path)[["customer_id"] + FEATURES].to_dict("records")
with httpx.Client(base_url=url, timeout=5) as client:
    codes = [client.post("/predict", json=row).status_code for row in rows]
print(f"sent {len(codes)} requests: {codes.count(200)} ok, {len(codes) - codes.count(200)} failed")
```

Start the API with the champion and replay all eight weeks:

```bash title="terminal"
uvicorn serve:app --port 8000 &
for w in 1 2 3 4 5 6 7 8; do python replay.py http://localhost:8000 data/live/week_0$w.csv; done
```

Each week prints `sent 600 requests: 600 ok, 0 failed`. The log now holds 4,800 lines, one per
prediction, each with the request id, the score, the risk band, the model version and the inputs.

Replaying real traffic is a useful tool beyond this lesson. You can replay last week's requests against
a new model before switching to it, or against a new server to check its speed, without involving a
single real user.

## Join predictions with outcomes

```python title="live_quality.py"
"""Join the prediction log with outcomes as they arrive, and report live quality per week."""
import sys

import pandas as pd
from sklearn.metrics import roc_auc_score

LABEL_DELAY_WEEKS = 2      # we only know who churned two weeks after the prediction

today = int(sys.argv[1]) if len(sys.argv) > 1 else 8
log = pd.read_json("logs/predictions.jsonl", lines=True)

# Outcomes come from the business systems; here they are the churned column of each week's file.
outcomes = pd.concat(pd.read_csv(f"data/live/week_{w:02d}.csv")[["customer_id", "week", "churned"]]
                     for w in range(1, 9))
df = log.merge(outcomes, on="customer_id", how="left")

print(f"report for week {today}; labels known up to week {today - LABEL_DELAY_WEEKS}")
print("week  requests  versions             mean_score  churn_rate  roc_auc  gap")
for week, g in df[df.week <= today].groupby("week"):
    versions = ",".join(sorted(g.model_version.unique()))
    line = f"{week:>4}  {len(g):>8}  {versions:<20} {g.churn_probability.mean():>10.1%}"
    if week <= today - LABEL_DELAY_WEEKS:
        gap = g.churned.mean() - g.churn_probability.mean()
        line += (f"  {g.churned.mean():>10.1%}  {roc_auc_score(g.churned, g.churn_probability):>7.3f}"
                 f"  {gap:+.1%}")
    else:
        line += "  (labels not in yet)"
    print(line)
```

```bash title="terminal"
python live_quality.py 8
```

```text title="output"
report for week 8; labels known up to week 6
week  requests  versions             mean_score  churn_rate  roc_auc  gap
   1       600  freshbox-churn-v1         11.2%       11.3%    0.813  +0.1%
   2       600  freshbox-churn-v1         12.1%       13.0%    0.818  +0.9%
   3       600  freshbox-churn-v1         11.9%       11.5%    0.786  -0.4%
   4       600  freshbox-churn-v1         10.9%       11.7%    0.772  +0.7%
   5       600  freshbox-churn-v1         18.0%       19.3%    0.758  +1.4%
   6       600  freshbox-churn-v1         17.5%       27.2%    0.778  +9.6%
   7       600  freshbox-churn-v1         17.7%  (labels not in yet)
   8       600  freshbox-churn-v1         17.4%  (labels not in yet)
```

The script reads the log with `pd.read_json(..., lines=True)` and joins it to outcomes by customer id.
In a real system the outcomes would come from the subscription database; here they come from each
week's file. The `versions` column matters once more than one model has served traffic: you always want
to know which model made the predictions you are judging.

## Two numbers, two questions

**ROC AUC asks: does the model still put churners above non-churners?** It stays between 0.76 and 0.82
in every week with labels. By that measure alone, nothing is wrong.

**The gap asks: do the probabilities match reality?** It is the real churn rate minus the mean
predicted probability. For four weeks it stays within one point. In week 5 it is +1.4%. In week 6 it
jumps to +9.6%: the model said 17.5% of those customers would churn, and 27.2% did.

Week 6 is when the basic plan's price went up. The model still ranks customers sensibly, because the
same signals still mark risky customers, but it has no idea that basic customers are now much likelier
to leave. Its probabilities are too low across the board. If the retention team only calls the top
tenth, they might not notice. If finance uses the average probability to forecast revenue, the forecast
is wrong by about ten points of churn.

This is why the course reports both. A model can rank well and be badly calibrated, or be well
calibrated and rank poorly. Different users of the same prediction care about different halves.

## Why week 5 matters already

Look at the `mean_score` column. In weeks 1 to 4 the average score is around 11 to 12%. From week 5
it jumps to about 18% and stays there, two weeks before any label could tell you something happened.
The scores moved because the inputs moved: a campaign brought in many new, discounted customers. That is
the early warning the next lesson turns into a proper alert.

## Keep the log useful

- **Log the model version with every prediction.** Without it you cannot tell which model to blame.
- **Log inputs exactly as the model saw them,** after validation, not as the client sent them.
- **Give every prediction an id** and pass it back to the caller, so outcomes and complaints can be
  joined to the exact prediction.
- **Decide how long to keep it.** Inputs contain customer data. Keep what monitoring and audits need,
  for as long as your rules allow, and no longer.

## What you have now

A complete prediction log from eight weeks of traffic and a weekly report that joins outcomes as they
arrive, showing that from week 6 the model's probabilities are about ten points too low. Next you catch
the change earlier, from the inputs and scores alone.
