---
title: "Bandits and the exploration problem"
type: handsOn
estimatedMinutes: 45
objectives:
  - "Explain the exploration-exploitation trade-off with the multi-armed bandit"
  - "Implement sample-average estimates, epsilon-greedy, optimistic starts and UCB"
  - "Compare strategies fairly by averaging over many independent runs"
resources:
  - title: "Multi-armed bandit"
    url: "https://en.wikipedia.org/wiki/Multi-armed_bandit"
    type: article
    source: "Wikipedia"
    note: "Background on regret, UCB and Thompson sampling, with references to the original papers."
videos:
  - youtubeId: "sGuiWX07sKw"
    title: "RL Course by David Silver - Lecture 9: Exploration and Exploitation"
    channel: "Google DeepMind"
    note: "The first half covers multi-armed bandits, regret, optimism and UCB."
exercises:
  - title: "Fix the optimistic start"
    prompt: |
      With sample averages, optimism lasts exactly one pull per arm: the first reward replaces the
      initial value of 5. Add a `step_size` argument to `EpsilonGreedy` so it can use a constant
      step size instead (q += step_size * (reward - q)). Run optimistic Q0 = 5 with step size 0.1
      and compare its % optimal (last 100 steps) with the sample-average version in the lesson.
    hint: "Keep the default `step_size=None` meaning 1 / n, so the rest of the code still works."
    solution: |
      ```python
      import numpy as np
      from rl_lab.bandits import EpsilonGreedy, run_bandit

      class ConstantStep(EpsilonGreedy):
          def __init__(self, k, step_size=0.1, **kwargs):
              super().__init__(k, **kwargs)
              self.step_size = step_size

          def update(self, arm, reward):
              self.n[arm] += 1
              self.q[arm] += self.step_size * (reward - self.q[arm])

      reward, optimal = run_bandit(lambda k, s: ConstantStep(k, epsilon=0.0, initial_value=5.0, seed=s))
      print(f"{100 * optimal[-100:].mean():.1f}% optimal")
      ```

      A constant step size lets the optimism fade over many pulls instead of one, so every arm is
      tried several times before the agent settles. In our run it picks the best arm 82.5% of the
      time in the last 100 steps, up from 68.5% and close to UCB's 86.3%. A constant step size also tracks
      arms whose payout drifts over time, which sample averages cannot.
quiz:
  - question: "Why does the pure greedy strategy (epsilon = 0) pick the best arm only about a third of the time?"
    options:
      - "It locks onto whichever arm looked good early and never collects the evidence that another arm is better"
      - "It explores too much"
      - "The rewards are too noisy for any strategy"
    answer: 0
    explanation: "An arm that pays badly on its first pulls is never tried again. Without exploration, early luck decides the outcome."
  - question: "What does UCB add to each arm's estimate before choosing?"
    options:
      - "Random noise"
      - "A bonus that is large for arms pulled few times and shrinks as an arm is tried more"
      - "The reward of the best arm"
    answer: 1
    explanation: "The bonus c * sqrt(ln t / n) is an optimistic allowance for uncertainty. Rarely tried arms get the benefit of the doubt until the data say otherwise."
  - question: "Why does run_bandit average 200 runs, each on a different random bandit?"
    options:
      - "A single run is dominated by luck; only the average over many runs shows which strategy is better"
      - "To make it slower"
      - "Each strategy needs a different bandit"
    answer: 0
    explanation: "RL results are noisy. The same lesson returns in module 6 when you train deep agents with several seeds."
---

Before states and long horizons, look at the simplest decision problem there is. You face k slot
machines ("one-armed bandits"). Each pays a random reward from its own distribution, which you do not
know. You have 1,000 pulls. How do you maximise the total?

There is no state and no future here: each pull is a fresh decision. Yet the core tension of
reinforcement learning is already present. To earn reward you should pull the arm that looks best
(**exploit**). To know which arm is best you must pull the others too (**explore**). Every pull spent
exploring is a pull not spent on the best known arm, and every pull spent exploiting is a missed
chance to learn. This lesson builds `rl_lab/bandits.py` and measures four answers to that tension.

## Estimating an arm's value

The value of arm a is its mean reward, q*(a). The obvious estimate is the average of the rewards it
has paid so far. You do not need to store every reward; the average can be updated one sample at a
time:

Q_new = Q_old + (1 / n) · (reward − Q_old)

Read it as "move the estimate a fraction of the way towards the new sample". The term in brackets is
an **error**: what you got minus what you expected. You will see this shape, estimate plus step size
times error, in every learning rule in the course. Q-learning, DQN and the PPO critic are all
versions of it.

## Four strategies

- **Greedy.** Always pull the arm with the highest estimate. Simple, and badly wrong: an arm that
  pays poorly on its first pull may be abandoned forever.
- **Epsilon-greedy.** Pull the best-looking arm, except with probability ε pick an arm at random.
  The constant trickle of random pulls guarantees every arm is eventually tried many times.
- **Optimistic initial values.** Start every estimate high (here 5, when real values are near 0).
  Each arm disappoints on its first pull, so a greedy agent is pushed to try them all.
- **Upper confidence bound (UCB).** Pick the arm with the largest estimate plus a bonus,
  c · sqrt(ln t / n_a), which is large for arms pulled rarely. Exploration is directed at arms
  whose value is uncertain, instead of being spread at random.

## The code

```python title="rl_lab/bandits.py"
"""Multi-armed bandits: exploration with no states, only actions and rewards."""
import numpy as np


class GaussianBandit:
    """k arms; arm a pays a reward drawn from Normal(q_star[a], 1)."""

    def __init__(self, k=10, seed=0):
        self.rng = np.random.default_rng(seed)
        self.q_star = self.rng.normal(0.0, 1.0, size=k)
        self.k = k

    def pull(self, arm):
        return self.rng.normal(self.q_star[arm], 1.0)

    @property
    def best_arm(self):
        return int(np.argmax(self.q_star))


class EpsilonGreedy:
    """Exploit the best estimate, but pick a random arm with probability epsilon."""

    def __init__(self, k, epsilon=0.1, initial_value=0.0, seed=0):
        self.epsilon = epsilon
        self.q = np.full(k, initial_value, dtype=float)
        self.n = np.zeros(k, dtype=int)
        self.rng = np.random.default_rng(seed)

    def select(self):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(self.q)))
        best = np.flatnonzero(self.q == self.q.max())
        return int(self.rng.choice(best))  # break ties at random

    def update(self, arm, reward):
        self.n[arm] += 1
        self.q[arm] += (reward - self.q[arm]) / self.n[arm]  # incremental sample average


class UCB(EpsilonGreedy):
    """Upper confidence bound: prefer arms whose value is still uncertain."""

    def __init__(self, k, c=2.0, seed=0):
        super().__init__(k, epsilon=0.0, seed=seed)
        self.c = c
        self.t = 0

    def select(self):
        self.t += 1
        untried = np.flatnonzero(self.n == 0)
        if len(untried):
            return int(untried[0])
        bonus = self.c * np.sqrt(np.log(self.t) / self.n)
        return int(np.argmax(self.q + bonus))


def run_bandit(make_agent, steps=1_000, runs=200, k=10):
    """Average reward and % optimal action per step, over `runs` fresh bandits."""
    rewards = np.zeros((runs, steps))
    optimal = np.zeros((runs, steps))
    for r in range(runs):
        bandit = GaussianBandit(k, seed=r)
        agent = make_agent(k, r)
        for t in range(steps):
            arm = agent.select()
            reward = bandit.pull(arm)
            agent.update(arm, reward)
            rewards[r, t] = reward
            optimal[r, t] = arm == bandit.best_arm
    return rewards.mean(axis=0), optimal.mean(axis=0)
```

Two details are easy to miss. Ties are broken at random: at the start every estimate is 0, and
`argmax` alone would always choose arm 0, which quietly biases the greedy agent. And UCB pulls every
arm once before using the formula, because the bonus divides by the pull count.

The testbed follows the classic setup from Sutton and Barto: ten arms, each true value drawn from a
standard normal, rewards with noise of standard deviation 1. A single run says little, because one
bandit may be easy and the next hard, so `run_bandit` averages 200 fresh bandits per strategy.

```python title="run_bandits.py"
"""Compare exploration strategies on the 10-armed testbed."""
from rl_lab.bandits import UCB, EpsilonGreedy, run_bandit

strategies = {
    "greedy (eps=0)": lambda k, s: EpsilonGreedy(k, epsilon=0.0, seed=s),
    "eps-greedy 0.01": lambda k, s: EpsilonGreedy(k, epsilon=0.01, seed=s),
    "eps-greedy 0.1": lambda k, s: EpsilonGreedy(k, epsilon=0.1, seed=s),
    "optimistic Q0=5": lambda k, s: EpsilonGreedy(k, epsilon=0.0, initial_value=5.0, seed=s),
    "UCB c=2": lambda k, s: UCB(k, c=2.0, seed=s),
}
print(f"{'strategy':<17} {'avg reward':>10} {'last 100':>9} {'% optimal (last 100)':>21}")
for name, make in strategies.items():
    reward, optimal = run_bandit(make, steps=1_000, runs=200)
    print(f"{name:<17} {reward.mean():>10.3f} {reward[-100:].mean():>9.3f} {100 * optimal[-100:].mean():>20.1f}%")
```

```bash title="terminal"
python run_bandits.py   # about 20 seconds
```

```text title="output"
strategy          avg reward  last 100  % optimal (last 100)
greedy (eps=0)         0.962     0.981                 32.5%
eps-greedy 0.01        1.124     1.283                 57.8%
eps-greedy 0.1         1.278     1.352                 78.8%
optimistic Q0=5        1.365     1.394                 68.5%
UCB c=2                1.353     1.469                 86.3%
```

## Reading the results

- **Greedy** picks the best arm only about a third of the time. It commits early and stays wrong.
- **ε = 0.01** explores so little that after 1,000 steps it has still not found the best arm in
  many runs. Given 10,000 steps it would overtake ε = 0.1, because it wastes less time on random
  pulls once it knows. The best ε depends on how long you will play.
- **ε = 0.1** is a solid default: about four times in five it is on the best arm by the end.
- **Optimistic starts** have the best average reward over the whole run, because they explore
  early and stop. With sample averages, though, the optimism vanishes after one pull per arm, so
  in the last 100 steps they pick the best arm less often than ε = 0.1. The exercise fixes that.
- **UCB** has the best end-of-run choice. Directed exploration beats random exploration when you
  can measure uncertainty.

## From bandits to full RL

Full RL problems add states and delayed consequences, but exploration works the same way. The
tabular agents in module 3 and DQN in module 4 use ε-greedy with ε decaying from 1 to a small
value: lots of exploration while the agent knows nothing, little once it does. Policy-gradient
methods in module 5 explore differently: the policy itself is a probability distribution, and the
agent samples from it. Directed, UCB-style exploration is much harder with neural networks and is
still an active research area.

Bandits are also useful on their own. Recommendation systems, ad selection and adaptive experiments
(sending more traffic to the variant that is winning) are bandit problems, often with context
features added, which makes them contextual bandits.

## Pitfalls to avoid

- **Judging a strategy on one run.** The spread between runs is larger than the difference between
  good strategies. Average many runs, or later many seeds.
- **Deterministic tie-breaking.** `np.argmax` returns the first maximum. With many equal estimates
  that is a hidden bias.
- **Reporting only total reward.** Total reward and "is it now picking the best arm" can rank
  strategies differently, as optimistic starts show. Decide which one your problem cares about.

### Key takeaways

- Exploration costs reward now; skipping it costs much more later.
- The update estimate += step size × (target − estimate) is the template for every learner in the course.
- ε-greedy is simple and robust; UCB explores where it is uncertain; optimism explores early.
- Compare strategies over many runs, never one.
