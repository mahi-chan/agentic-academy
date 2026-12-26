---
title: "Causal graphs: confounders, mediators and colliders"
type: concept
estimatedMinutes: 50
objectives:
  - "Draw a directed acyclic graph (DAG) for a business problem and read the assumptions it makes"
  - "Recognise forks, chains and colliders, and say which paths adjustment opens or closes"
  - "Apply the backdoor criterion to choose an adjustment set, by hand and with networkx"
  - "Show with a simulation how conditioning on a collider creates bias"
resources:
  - title: "Causal Inference: The Remix, Directed Acyclic Graphs"
    url: "https://mixtape.scunning.com/04-directed_acyclical_graphs"
    type: article
    source: "Scott Cunningham"
    note: "Backdoor paths, colliders and worked examples, at the level of this lesson."
  - title: "D-Separation"
    url: "https://networkx.org/documentation/latest/reference/algorithms/d_separation.html"
    type: documentation
    source: "NetworkX"
    note: "is_d_separator and find_minimal_d_separator, used in dag_check.py."
videos:
  - youtubeId: "_qs_1B4ySWY"
    title: "PMAP 8521 • (4) Measurement and DAGs: (3) Paths, doors, and adjustment"
    channel: "Andrew Heiss"
    note: "Front doors, back doors and what closing a path means, with clear drawings."
  - youtubeId: "Go4EkHN_PcA"
    title: "3.1 - Graphical Models (Intro and Outline)"
    channel: "Brady Neal - Causal Inference"
    note: "The start of the graphical models lecture; the rest of the playlist covers d-separation formally."
exercises:
  - title: "Let networkx choose the set"
    prompt: |
      Use `nx.find_minimal_d_separator` on the backdoor graph (GRAPH with the arrows out of
      `joined` removed) to find a smallest set that blocks every backdoor path from `joined` to
      `spend_after`. Which covariate does it leave out, and why is leaving it out allowed?
    hint: "Copy the graph, remove GRAPH.out_edges('joined'), then call the function with {'joined'} and {'spend_after'}."
    solution: |
      ```python
      import networkx as nx

      from adjust import GRAPH

      g = GRAPH.copy()
      g.remove_edges_from(list(GRAPH.out_edges("joined")))
      print(sorted(nx.find_minimal_d_separator(g, {"joined"}, {"spend_after"})))
      ```

      It prints `['age', 'email_opt_in', 'prior_spend', 'prior_visits', 'urban']`. Tenure is left
      out because in our graph it reaches `joined` only through `prior_spend`, and `prior_spend` is
      already in the set. Tenure still affects spend, so including it is allowed and can make the
      estimate a little more precise, but it is not needed to remove bias.
quiz:
  - question: "In the path joined → survey_response ← spend_after, what happens if you analyse only customers who answered the survey?"
    options:
      - "Nothing, because the path was already blocked"
      - "The path opens, because survey_response is a collider and selecting on it creates a link between joining and spend"
      - "The bias disappears, because responders are a cleaner sample"
    answer: 1
    explanation: "A collider blocks a path until you condition on it. Restricting to responders is conditioning, and the simulation shows the member gap falls from about 60 to about 46."
  - question: "Which variable is a confounder of joined and spend_after in our graph?"
    options:
      - "visits_after"
      - "prior_visits"
      - "survey_response"
    answer: 1
    explanation: "prior_visits causes both joining and spend and is measured before the launch. visits_after and survey_response are descendants of the treatment or outcome."
  - question: "What does a missing arrow in a DAG claim?"
    options:
      - "That the effect is small"
      - "That there is no direct causal effect between the two variables"
      - "That the variables are uncorrelated"
    answer: 1
    explanation: "Missing arrows are the strongest assumptions in a graph. Two variables can still be correlated through other paths."
---

## Why draw a graph

In the last lesson the naive comparison was biased because heavy shoppers join more. The fix is to
compare customers who are alike before the launch. But alike on *what*? Every column? Only some?
A causal graph is how you answer that without guessing. It makes your assumptions explicit, other
people can argue with them, and a few rules then tell you which variables to adjust for, which to
leave alone, and which would make things worse.

A **directed acyclic graph** (DAG) has one node per variable and an arrow from A to B when A has a
direct causal effect on B. *Acyclic* means you cannot follow arrows round in a circle: time moves
forward. The arrows you draw are claims, and so are the arrows you leave out. A missing arrow says
"no direct effect", which is usually the bolder claim.

## Three building blocks

Every path between treatment and outcome is made of three kinds of junction.

| Junction | Shape | Example | Path is open... | Adjusting for the middle... |
|---|---|---|---|---|
| Fork | A ← C → B | joined ← prior_visits → spend_after | yes | blocks it |
| Chain | A → M → B | joined → visits_after → (a later outcome) | yes | blocks it |
| Collider | A → S ← B | joined → survey_response ← spend_after | no | **opens** it |

A **fork** is confounding: C causes both, so A and B move together even if A does nothing to B.
Comparing customers with the same C closes the path.

A **chain** carries causation. If the programme raises spend *through* more visits, then visits are
a mediator, and adjusting for them removes the part of the effect that flows through them. You
would only do that if you wanted a direct effect, and that needs extra assumptions.

A **collider** is the surprise. If two independent things both cause S, then among units with the
same S they become related. Among survey responders, a member who spends little is more likely to
be there because being a member made them respond, and a non-member who is there is more likely to
be a big spender. Selection on S creates a correlation that is not in the population. A collider
path is blocked as long as you leave the collider (and its descendants) alone.

## The backdoor criterion

A **backdoor path** from treatment T to outcome Y is any path that starts with an arrow *into* T.
These are the non-causal paths, the ones that carry confounding. The backdoor criterion says a set
of variables Z is enough to identify the effect of T on Y by adjustment when:

1. no variable in Z is a descendant of T (nothing caused by the treatment), and
2. Z blocks every backdoor path from T to Y.

If a valid Z exists, then E[Y(t)] = E over Z of E[Y | T = t, Z], which is exactly the "compare like
with like, then average" you did by hand in the Simpson exercise. Module 3's weighting and matching
use the same Z.

## Our graph

Here is the graph for Maple Market. Start `adjust.py` with it; the next lesson adds the estimation
code to the same file.

```python title="adjust.py"
"""Regression adjustment: what to control for, checked with a causal graph and DoWhy."""
import networkx as nx

# Our assumptions about how the data came about. Every arrow is a claim you can argue with.
EDGES = [
    ("urban", "prior_spend"), ("age", "prior_spend"), ("tenure_months", "prior_spend"),
    ("age", "email_opt_in"), ("urban", "email_opt_in"),
    ("prior_spend", "prior_visits"),
    ("prior_spend", "joined"), ("prior_visits", "joined"), ("email_opt_in", "joined"),
    ("urban", "joined"), ("age", "joined"),
    ("prior_spend", "spend_after"), ("prior_visits", "spend_after"), ("email_opt_in", "spend_after"),
    ("urban", "spend_after"), ("age", "spend_after"), ("tenure_months", "spend_after"),
    ("joined", "spend_after"),
    ("spend_after", "visits_after"),                                  # a consequence of the outcome
    ("joined", "survey_response"), ("spend_after", "survey_response"),  # a collider
]
GRAPH = nx.DiGraph(EDGES)
```

Some arrows deserve a word. The true driver of spend is the hidden baseline `mu`, and
`prior_spend` is its footprint. Strictly, the graph has a hidden `U` with `U → prior_spend` and
`U → spend_after`. Joining depends on `prior_spend` itself (what a customer sees at the till is
their own habit), so adjusting for `prior_spend` still blocks the path
`joined ← prior_spend ← U → spend_after`. We draw `prior_spend → spend_after` as shorthand. If you
believed joining depended on `U` directly, you would need a different design, and that is exactly
the kind of argument a graph makes possible.

`visits_after` hangs off the outcome and `survey_response` is a collider of treatment and outcome.
Neither belongs in an adjustment set.

## Checking adjustment sets with code

You can apply the backdoor criterion by hand on a small graph. On a real one, let code do it.
networkx can test d-separation, the graph version of "this set blocks every path".

```python title="dag_check.py"
"""Check candidate adjustment sets against the backdoor criterion on our graph."""
import networkx as nx

from adjust import GRAPH


def satisfies_backdoor(graph, treatment, outcome, adjust_for):
    """True if `adjust_for` blocks every backdoor path and contains no descendant of the treatment."""
    adjust_for = set(adjust_for)
    if adjust_for & nx.descendants(graph, treatment):
        return False
    backdoor_graph = graph.copy()
    backdoor_graph.remove_edges_from(list(graph.out_edges(treatment)))   # keep only paths into T
    return nx.is_d_separator(backdoor_graph, {treatment}, {outcome}, adjust_for)


candidates = {
    "nothing": [],
    "prior_spend only": ["prior_spend"],
    "all six pre-launch covariates": ["prior_spend", "prior_visits", "email_opt_in", "urban", "age", "tenure_months"],
    "five (no tenure_months)": ["prior_spend", "prior_visits", "email_opt_in", "urban", "age"],
    "five, without prior_visits": ["prior_spend", "email_opt_in", "urban", "age", "tenure_months"],
    "six + visits_after": ["prior_spend", "prior_visits", "email_opt_in", "urban", "age", "tenure_months", "visits_after"],
    "six + survey_response": ["prior_spend", "prior_visits", "email_opt_in", "urban", "age", "tenure_months", "survey_response"],
}
print("parents of joined:", sorted(GRAPH.predecessors("joined")))
print("descendants of joined:", sorted(nx.descendants(GRAPH, "joined")))
for name, z in candidates.items():
    print(f"{name:<32} {'valid' if satisfies_backdoor(GRAPH, 'joined', 'spend_after', z) else 'NOT valid'}")
```

```bash title="terminal"
python dag_check.py
```

```text title="output"
parents of joined: ['age', 'email_opt_in', 'prior_spend', 'prior_visits', 'urban']
descendants of joined: ['spend_after', 'survey_response', 'visits_after']
nothing                          NOT valid
prior_spend only                 NOT valid
all six pre-launch covariates    valid
five (no tenure_months)          valid
five, without prior_visits       NOT valid
six + visits_after               NOT valid
six + survey_response            NOT valid
```

Read the result line by line:

- **Nothing** leaves every fork open.
- **prior_spend only** leaves the forks through `prior_visits`, `email_opt_in`, `urban` and `age`
  open: each causes both joining and spend.
- **All six** covariates and **five without tenure** both work. Tenure affects spend but reaches
  joining only through `prior_spend`, so it is not needed to remove bias. Including it is harmless
  and can reduce noise.
- **Without prior_visits** fails, because frequent shoppers join more *and* have smaller effects and
  different spend.
- **Adding visits_after** or **survey_response** fails rule 1: they are descendants of the
  treatment. More controls is not always better.

DoWhy, which you meet in the next lesson, runs the same identification step and returns a set
for you. It is worth knowing how to check it yourself, because the answer is only as good as the
graph.

## A collider in thirty lines

To feel collider bias, simulate a world with *no confounding at all*: membership assigned at random,
a true effect of $60, and a survey that members and big spenders are more likely to answer.

```python title="collider_demo.py"
"""Two independent traits become correlated once you select on their common effect."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
n = 100_000
joined = rng.binomial(1, 0.3, n)               # randomly assigned here, so no confounding at all
spend = rng.normal(600, 150, n) + 60 * joined  # the true effect is 60
answered = rng.binomial(1, 1 / (1 + np.exp(-(-2 + 1.0 * joined + 0.004 * (spend - 600)))))
df = pd.DataFrame({"joined": joined, "spend": spend, "answered": answered})

everyone = df.groupby("joined")["spend"].mean().diff().iloc[-1]
responders = df[df["answered"] == 1].groupby("joined")["spend"].mean().diff().iloc[-1]
print(f"difference, everyone            {everyone:6.1f}")
print(f"difference, survey responders   {responders:6.1f}")
```

```bash title="terminal"
python collider_demo.py
```

```text title="output"
difference, everyone              60.5
difference, survey responders     45.9
```

Among everyone, the randomised comparison recovers the effect. Among survey responders it drops by
a quarter, with nothing confounded and nothing wrong in the arithmetic. This is why "we analysed the
customers who answered the survey" or "we looked at customers who are still active" can bias a
study that would otherwise be fine. Survivorship, response, and "only customers who logged in" are
all colliders in disguise.

## How to build a graph in practice

1. **List the treatment, the outcome and when each is measured.** Anything measured after the
   treatment starts is a suspect for a bad control.
2. **Ask why units got the treatment.** Talk to whoever ran the programme. Every reason is an arrow
   into T.
3. **Ask what else drives the outcome.** Arrows into Y from things that also cause T are
   confounders; arrows into Y alone are optional precision variables.
4. **Mark what you cannot measure.** A hidden common cause of T and Y with no way to block it means
   adjustment cannot work, and you should look for a design from modules 4 and 5.
5. **Write it in code** so the graph and the analysis can never drift apart.

### Key takeaways

- A DAG writes down your causal assumptions; missing arrows are claims too.
- Adjusting closes forks and chains but opens colliders.
- The backdoor criterion picks a set that blocks every non-causal path and contains no descendant of
  the treatment.
- Selecting on a collider, such as survey responders, biases even a randomised comparison.
