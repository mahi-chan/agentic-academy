---
title: "Temporal-difference learning and Q-learning on FrozenLake"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Explain temporal-difference learning and how it differs from Monte Carlo and dynamic programming"
  - "Implement a tabular Q-learning agent with a decaying epsilon-greedy policy"
  - "Train it on slippery FrozenLake and check it against the value-iteration optimum"
resources:
  - title: "Solving Frozenlake with Tabular Q-Learning"
    url: "https://gymnasium.farama.org/tutorials/training_agents/frozenlake_q_learning/"
    type: documentation
    source: "Gymnasium"
    note: "The official tutorial on the same task, with plots of how map size changes learning."
videos:
  - youtubeId: "PnHCvfgC_ZA"
    title: "RL Course by David Silver - Lecture 4: Model-Free Prediction"
    channel: "Google DeepMind"
    note: "Monte Carlo versus temporal-difference learning, the idea that Q-learning is built on."
exercises:
  - title: "How much does the learning rate matter?"
    prompt: |
      Train `QLearningAgent` on slippery FrozenLake for 200,000 steps with alpha = 0.01, 0.05, 0.2
      and 0.5, keeping everything else as in the lesson. Evaluate each with 1,000 episodes. Which
      values reach the optimum of about 0.73, and what goes wrong with the others?
    hint: "Loop over alphas; build a fresh environment and agent for each one so runs do not share state."
    solution: |
      ```python
      import gymnasium as gym
      from rl_lab.loop import evaluate, train
      from rl_lab.tabular import QLearningAgent

      for alpha in (0.01, 0.05, 0.2, 0.5):
          env = gym.make("FrozenLake-v1", is_slippery=True)
          agent = QLearningAgent(16, 4, alpha=alpha, eps_steps=150_000, seed=0)
          train(agent, env, total_steps=200_000, seed=0)
          mean, _ = evaluate(agent, "FrozenLake-v1", n_episodes=1_000, is_slippery=True)
          print(alpha, round(mean, 3))
      ```

      In our run alpha = 0.01 reached only 0.621: each update moves the estimate 1% of the way,
      so after 200,000 steps the goal's value has not yet spread back to every state. Alpha = 0.05,
      0.2 and 0.5 all reached the optimum (0.729, 0.737 and 0.737; with 1,000 episodes the standard
      error is about 0.014, so those three are a tie). Large step sizes make the Q values noisier on
      slippery ice, but the greedy policy only needs the right action to stay on top in each state,
      and here it did. Re-run the comparison with another seed before trusting it: a single seed can
      mislead.
quiz:
  - question: "What is the Q-learning target for a non-terminal transition (s, a, r, s')?"
    options:
      - "r"
      - "r + gamma * max over a' of Q(s', a')"
      - "The full return of the episode"
    answer: 1
    explanation: "Q-learning bootstraps: it replaces the unknown future with its own current estimate of the best next action. That is what makes it temporal-difference learning."
  - question: "Why is Q-learning called off-policy?"
    options:
      - "It does not use a policy"
      - "It learns the value of the greedy policy while behaving with an exploratory epsilon-greedy policy"
      - "It is trained offline only"
    answer: 1
    explanation: "The max in the target assumes the best action next, whatever the agent actually does. So it learns about the greedy policy from data collected by a different, exploring one."
  - question: "Why break ties at random in greedy() when Q starts at zero?"
    options:
      - "It is faster"
      - "With argmax alone every untried state would always choose action 0, which biases exploration towards one direction"
      - "Gymnasium requires random actions"
    answer: 1
    explanation: "On FrozenLake action 0 is left. A silent bias towards left changes which states get visited early and can slow learning a lot."
---

Value iteration found the best FrozenLake policy, but only because it could read the transition
probabilities from the environment. A real agent does not get that table. It can only act and watch
what happens. In this lesson you build an agent that learns Q values from experience alone, one
transition at a time, and reaches the same optimal policy.

## Learning from samples: Monte Carlo versus TD

There are two ways to learn values without a model.

**Monte Carlo** waits until an episode ends, computes the actual return G_t from each step, and moves
the estimate towards it: V(s) ← V(s) + α (G_t − V(s)). It is unbiased, but it must wait for the end,
and returns are noisy because they sum many random rewards and transitions.

**Temporal-difference (TD) learning** does not wait. After one step it already has a reward and a
next state, so it uses the Bellman equation with its own estimate standing in for the rest:

V(s) ← V(s) + α (r + γ V(s') − V(s))

The bracket is the **TD error**: how surprised the agent was by one step. Using an estimate to update
an estimate is called **bootstrapping**. It introduces some bias, because early estimates are wrong,
but it cuts variance sharply and lets the agent learn during an episode. Almost every practical RL
method bootstraps, including DQN and PPO's critic.

## Q-learning

To choose actions without a model you need action values, Q(s, a). Q-learning applies the TD idea
to the Bellman *optimality* equation:

Q(s, a) ← Q(s, a) + α [ r + γ max_{a'} Q(s', a') − Q(s, a) ]

If the episode terminated at s', there is no future, and the target is just r. If it was truncated
by the time limit, the target still bootstraps, because s' is not a real end. The agent behaves
ε-greedily (mostly the best action, sometimes a random one) but the max in the target always
assumes the best action next. So Q-learning learns about the greedy policy while following an
exploring one. That makes it **off-policy**, and it is why it can learn the optimal policy even while
it keeps exploring. Under mild conditions (every state-action pair visited infinitely often, a
decaying step size), tabular Q-learning provably converges to Q*.

## The agent

This is the first part of `rl_lab/tabular.py`. The next lesson adds SARSA below it.

```python title="rl_lab/tabular.py"
"""Tabular TD control: Q-learning (off-policy) and SARSA (on-policy)."""
import numpy as np


def linear_schedule(start, end, duration, t):
    """Goes from `start` to `end` over `duration` steps, then stays at `end`."""
    frac = min(t / duration, 1.0)
    return start + frac * (end - start)


class QLearningAgent:
    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.99,
                 eps_start=1.0, eps_end=0.05, eps_steps=50_000, seed=0):
        self.Q = np.zeros((n_states, n_actions))
        self.alpha, self.gamma = alpha, gamma
        self.eps_start, self.eps_end, self.eps_steps = eps_start, eps_end, eps_steps
        self.rng = np.random.default_rng(seed)
        self.steps = 0

    @property
    def epsilon(self):
        return linear_schedule(self.eps_start, self.eps_end, self.eps_steps, self.steps)

    def greedy(self, s):
        best = np.flatnonzero(self.Q[s] == self.Q[s].max())
        return int(self.rng.choice(best))  # random tie-break matters when Q starts at zero

    def act(self, obs, explore=True):
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.Q.shape[1]))
        return self.greedy(obs)

    def td_target(self, reward, next_obs, terminated):
        # Off-policy: bootstrap from the best next action, whatever we will actually do.
        return reward + self.gamma * self.Q[next_obs].max() * (not terminated)

    def observe(self, obs, action, reward, next_obs, terminated, truncated):
        self.steps += 1
        target = self.td_target(reward, next_obs, terminated)
        self.Q[obs, action] += self.alpha * (target - self.Q[obs, action])
```

The design choices:

- **ε decays linearly** from 1.0 to 0.05 over `eps_steps` environment steps. At the start the agent
  knows nothing, so it explores almost entirely; by the end it mostly exploits. The schedule is a
  function of `steps`, which `observe` counts, so it is reproducible.
- **`td_target` is its own method.** SARSA in the next lesson changes only this method. Keeping the
  target in one place makes the difference between the two algorithms one function.
- **Random tie-breaking** in `greedy`. A zero-initialised table has ties everywhere; `np.argmax`
  would always pick action 0 (left) and quietly bias the walk.
- **`act(obs, explore=False)`** is pure greedy. `evaluate` calls it that way.

## Training on slippery FrozenLake

```python title="run_q_frozenlake.py"
"""Q-learning on slippery FrozenLake, checked against the value-iteration optimum."""
import gymnasium as gym
import numpy as np

from rl_lab.loop import evaluate, train
from rl_lab.planning import value_iteration
from rl_lab.tabular import QLearningAgent

env = gym.make("FrozenLake-v1", is_slippery=True)
agent = QLearningAgent(env.observation_space.n, env.action_space.n,
                       alpha=0.05, gamma=0.99, eps_steps=150_000, seed=0)
returns, _ = train(agent, env, total_steps=200_000, seed=0, log_every=40_000)
mean, _ = evaluate(agent, "FrozenLake-v1", n_episodes=1_000, is_slippery=True)
print(f"Q-learning success rate over 1,000 evaluation episodes: {mean:.3f}")

_, optimal, _ = value_iteration(env.unwrapped.P, 16, 4, gamma=0.99)
non_terminal = [s for s in range(16) if s not in (5, 7, 11, 12, 15)]
agree = sum(int(np.argmax(agent.Q[s]) == optimal[s]) for s in non_terminal)
print(f"greedy action matches value iteration in {agree} of {len(non_terminal)} non-terminal states")
print("learned V(s) = max_a Q(s, a):\n", np.round(agent.Q.max(axis=1).reshape(4, 4), 2))
```

```bash title="terminal"
python run_q_frozenlake.py   # about 10 seconds
```

```text title="output"
step  40,000  episodes  4752  mean return (last 20)     0.05
step  80,000  episodes  8352  mean return (last 20)     0.10
step 120,000  episodes 10803  mean return (last 20)     0.25
step 160,000  episodes 12141  mean return (last 20)     0.60
step 200,000  episodes 13232  mean return (last 20)     0.60
Q-learning success rate over 1,000 evaluation episodes: 0.729
greedy action matches value iteration in 11 of 11 non-terminal states
learned V(s) = max_a Q(s, a):
 [[0.53 0.5  0.47 0.45]
 [0.55 0.   0.39 0.  ]
 [0.58 0.66 0.68 0.  ]
 [0.   0.75 0.89 0.  ]]
```

The learning curve is slow at first. The only reward is at the goal, and with ε near 1 the agent
reaches it about one episode in a hundred, as the random baseline did. Each success pushes a little
value back one step along the path it took; over thousands of episodes that value spreads backwards
from the goal to the start. As ε falls the training return climbs, although it stays below the
evaluation score because 5% of actions are still random and the ice is still slippery.

The evaluation is the real result: 0.729, the same success rate as the value-iteration policy, and
the greedy action agrees with value iteration in all 11 non-terminal states. The learned values are
close to V* from the last lesson but not equal; tabular Q-learning converges only in the limit, and
values for states that the good policy rarely visits are learned from fewer samples.

## Hyperparameters that matter

- **α (learning rate).** FrozenLake is noisy: the same action can lead to three places. A small α
  averages over many outcomes but learns slowly; α = 0.01 had reached only 0.621 after 200,000
  steps. Larger values learn faster and make the Q values jumpier. The exercise measures this.
- **The ε schedule.** Decay too fast and the agent commits before the goal's value has spread back
  to the start. Decay too slowly and you waste steps. The schedule is given in steps, so if you
  change `total_steps`, change `eps_steps` with it.
- **γ.** With γ = 0.99 a reward 60 steps away still counts for about half its value, so the agent
  is willing to take long, safe paths. With γ = 0.9 the same reward is worth almost nothing at the
  start state, so the learning signal there is tiny and needs more samples to separate good actions
  from bad ones. On this small map the optimal policy happens to change little (value iteration
  with γ = 0.9 still succeeds 72.6% of the time), but on larger maps a short horizon can make the
  agent ignore the goal.

## Pitfalls to avoid

- **Bootstrapping through terminal states.** Without `(not terminated)`, the target at a hole would
  borrow value from whatever row of the table the hole index points to.
- **Treating truncation as termination.** FrozenLake's 100-step limit is rarely hit by a good
  policy, so the error is small here, but in CartPole it would be serious. Pass the right flag.
- **Judging by training returns.** Training returns include ε-random actions. Report `evaluate`.
- **One seed.** Run at least two seeds before believing a hyperparameter comparison.

### Key takeaways

- TD learning updates after every step using its own estimate of the future; Monte Carlo waits for the full return.
- Q-learning bootstraps from the best next action, so it learns the greedy policy while exploring.
- On slippery FrozenLake, 200,000 steps of tabular Q-learning reach the optimal 0.729 success rate.
- Learning rate and exploration schedule decide whether it gets there; tune them, and check more than one seed.
