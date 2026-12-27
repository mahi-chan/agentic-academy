---
title: "Value functions, Bellman equations and value iteration"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Write the Bellman expectation and optimality equations for V and Q"
  - "Evaluate a fixed policy and run value iteration on FrozenLake's known model"
  - "Turn optimal values into a greedy policy and check it with the shared evaluate()"
  - "Explain why learning methods are needed when the model is unknown"
resources:
  - title: "Frozen Lake"
    url: "https://gymnasium.farama.org/environments/toy_text/frozen_lake/"
    type: documentation
    source: "Gymnasium"
    note: "Describes the slippery transition probabilities that value iteration reads from env.unwrapped.P."
videos:
  - youtubeId: "Nd1-UUMVfz4"
    title: "RL Course by David Silver - Lecture 3: Planning by Dynamic Programming"
    channel: "Google DeepMind"
    note: "Policy evaluation, policy iteration and value iteration, the three algorithms behind this lesson."
  - youtubeId: "lfHX2hHRMVQ"
    title: "RL Course by David Silver - Lecture 2: Markov Decision Process"
    channel: "Google DeepMind"
    note: "Where the Bellman equations come from, if you want the derivation."
exercises:
  - title: "Policy iteration"
    prompt: |
      Write `policy_iteration(P, n_states, n_actions, gamma)` in `rl_lab/planning.py`: start from
      "always go left", evaluate the policy with `policy_evaluation`, make it greedy with
      `q_from_v`, and repeat until the policy stops changing. How many improvement rounds does it
      take on slippery FrozenLake, and does it reach the same V*(start) as value iteration?
    hint: "Stop when np.array_equal(new_policy, policy). Use the same gamma = 0.99."
    solution: |
      ```python
      import numpy as np

      def policy_iteration(P, n_states, n_actions, gamma=0.99):
          policy = np.zeros(n_states, dtype=int)  # always left
          rounds = 0
          while True:
              rounds += 1
              V = policy_evaluation(P, policy, n_states, n_actions, gamma)
              new_policy = np.array([int(np.argmax(q_from_v(P, V, s, n_actions, gamma)))
                                     for s in range(n_states)])
              if np.array_equal(new_policy, policy):
                  return V, policy, rounds
              policy = new_policy
      ```

      It converges in 7 improvement rounds, far fewer than value iteration's 324 sweeps, although
      each round contains a full policy evaluation. V*(start) comes out at 0.542, the same as value
      iteration, because both find the optimal policy.
quiz:
  - question: "What does the Bellman optimality equation say?"
    options:
      - "The value of a state is the reward of the best action"
      - "The optimal value of a state is the best, over actions, of expected reward plus discounted optimal value of the next state"
      - "Values are averages of past returns"
    answer: 1
    explanation: "V*(s) = max over a of sum over s' of P(s'|s,a) [r + gamma V*(s')]. Value iteration turns this equation into an update and repeats it until nothing changes."
  - question: "Value iteration reports V*(start) = 0.542, yet the greedy policy reaches the goal about 73% of the time. Why the gap?"
    options:
      - "A bug in value iteration"
      - "V* is a discounted return: a success that takes many slippery steps counts for less than 1"
      - "Evaluation used a different map"
    answer: 1
    explanation: "With gamma = 0.99, reaching the goal after 60 steps is worth 0.99^60, about 0.55. The success rate counts every success as 1; V* discounts the slow ones."
  - question: "Why can you not run value iteration on most real problems?"
    options:
      - "It needs the full transition model P(s'|s, a), and it sweeps every state"
      - "It only works for gamma = 1"
      - "It needs a neural network"
    answer: 0
    explanation: "Dynamic programming needs the model and a table over all states. Model-free methods such as Q-learning learn from sampled experience instead."
---

The previous lesson's bandits had no states. Real problems do, and an action now changes which
choices you have later. The tool for reasoning about that is the **value function**: how much return
you can expect from a state. In this lesson you write the Bellman equations, which tie the value of
a state to the values of its neighbours, and then use them to compute the optimal policy for
FrozenLake exactly. That gives you a gold standard to check the learning agents of module 3 against.

## Values and the Bellman expectation equation

For a policy π, the state value V^π(s) is the expected return from s. Split the return into the first
reward and the rest, G_t = r_t + γ G_{t+1}, and take expectations:

V^π(s) = Σ_a π(a | s) Σ_{s'} P(s' | s, a) [ r(s, a, s') + γ V^π(s') ]

In words: average over the action the policy picks and the state the world sends you to, of the
reward you get plus the discounted value of where you land. The action-value version is the same
idea starting from a chosen action:

Q^π(s, a) = Σ_{s'} P(s' | s, a) [ r + γ V^π(s') ]

This is the **Bellman expectation equation**. It turns a question about infinitely long futures into
a one-step relationship between neighbouring states. If you know P, you can solve it by sweeping:
start with V = 0 everywhere, replace each V(s) with the right-hand side, and repeat until the values
stop changing. That is **policy evaluation**.

## Optimality and value iteration

The optimal values satisfy the same equation with the average over actions replaced by a maximum:

V*(s) = max_a Σ_{s'} P(s' | s, a) [ r + γ V*(s') ]

This is the **Bellman optimality equation**. Sweeping it, instead of the expectation equation, is
**value iteration**: each sweep, every state takes the value of its best action under the current
estimates. It converges to V* for any γ below 1. Once you have V*, the optimal policy is greedy:
in each state pick the action with the largest one-step look-ahead value.

Terminal states need care. A hole or the goal ends the episode, so the value after reaching it is 0.
The code multiplies the next state's value by `not terminated`, exactly as later agents will.

## The code

Gymnasium's toy-text environments expose their model as `env.unwrapped.P`: a dict where
`P[s][a]` is a list of `(probability, next_state, reward, terminated)` tuples. On slippery FrozenLake,
each action has three equally likely outcomes. That is all dynamic programming needs.

```python title="rl_lab/planning.py"
"""Dynamic programming when the model is known: policy evaluation and value iteration."""
import numpy as np


def q_from_v(P, V, s, n_actions, gamma):
    """One-step look-ahead: Q(s, a) = sum over outcomes of p * (r + gamma * V(s') * not done)."""
    q = np.zeros(n_actions)
    for a in range(n_actions):
        for prob, s_next, reward, terminated in P[s][a]:
            q[a] += prob * (reward + gamma * V[s_next] * (not terminated))
    return q


def policy_evaluation(P, policy, n_states, n_actions, gamma=0.99, tol=1e-8):
    """V for a fixed deterministic policy, by sweeping the Bellman expectation equation."""
    V = np.zeros(n_states)
    while True:
        delta = 0.0
        for s in range(n_states):
            v_new = q_from_v(P, V, s, n_actions, gamma)[policy[s]]
            delta = max(delta, abs(v_new - V[s]))
            V[s] = v_new
        if delta < tol:
            return V


def value_iteration(P, n_states, n_actions, gamma=0.99, tol=1e-8):
    """Optimal V and the greedy policy, by sweeping the Bellman optimality equation."""
    V = np.zeros(n_states)
    sweeps = 0
    while True:
        sweeps += 1
        delta = 0.0
        for s in range(n_states):
            v_new = q_from_v(P, V, s, n_actions, gamma).max()
            delta = max(delta, abs(v_new - V[s]))
            V[s] = v_new
        if delta < tol:
            break
    policy = np.array([int(np.argmax(q_from_v(P, V, s, n_actions, gamma))) for s in range(n_states)])
    return V, policy, sweeps


class TablePolicyAgent:
    """Follows a fixed table of actions, so a planned policy can go through evaluate()."""

    def __init__(self, policy):
        self.policy = policy

    def act(self, obs, explore=True):
        return int(self.policy[obs])

    def observe(self, *transition):
        pass
```

`q_from_v` is the one-step look-ahead used by both algorithms. `TablePolicyAgent` wraps a table of
actions in the `act`/`observe` interface, so a planned policy goes through the same `evaluate`
function as every learned agent.

```python title="run_planning.py"
"""Value iteration on FrozenLake, checked with the shared evaluate()."""
import gymnasium as gym
import numpy as np

from rl_lab.loop import evaluate
from rl_lab.planning import TablePolicyAgent, policy_evaluation, value_iteration

env = gym.make("FrozenLake-v1", is_slippery=True)
P = env.unwrapped.P
nS, nA = env.observation_space.n, env.action_space.n

always_right = np.full(nS, 2)  # actions: 0 left, 1 down, 2 right, 3 up
V_right = policy_evaluation(P, always_right, nS, nA, gamma=0.99)
print(f"V(start) if you always press right: {V_right[0]:.3f}")

V, policy, sweeps = value_iteration(P, nS, nA, gamma=0.99)
print(f"value iteration converged in {sweeps} sweeps; V*(start) = {V[0]:.3f}")
print("optimal state values:\n", np.round(V.reshape(4, 4), 2))
arrows = np.array(list("<v>^"))[policy].reshape(4, 4)
print("greedy policy:\n", arrows)

mean, std = evaluate(TablePolicyAgent(policy), "FrozenLake-v1", n_episodes=1_000, is_slippery=True)
print(f"success rate over 1,000 evaluation episodes: {mean:.3f}")
```

```bash title="terminal"
python run_planning.py
```

```text title="output"
V(start) if you always press right: 0.029
value iteration converged in 324 sweeps; V*(start) = 0.542
optimal state values:
 [[0.54 0.5  0.47 0.46]
 [0.56 0.   0.36 0.  ]
 [0.59 0.64 0.62 0.  ]
 [0.   0.74 0.86 0.  ]]
greedy policy:
 [['<' '^' '^' '^']
 ['<' '<' '<' '<']
 ['^' 'v' '<' '<']
 ['<' '>' 'v' '<']]
success rate over 1,000 evaluation episodes: 0.729
```

## Reading the results

"Always press right" is a poor policy: on slippery ice it drifts into holes, and V(start) is 0.029.
Value iteration needs 324 sweeps to converge to a tolerance of 1e-8. Values grow towards the goal in
the bottom-right corner; holes and the goal show 0 because nothing follows them.

The greedy policy looks strange at first. In most of the top row it presses up, into the wall. On slippery
ice an action moves you the intended way only a third of the time and sideways otherwise. Pressing
up against the top wall means you either stay put or slide left or right along the row, and never
down into the hole below. The optimal policy uses the slipperiness instead of fighting it. Terminal
tiles show `<` only because `argmax` of an all-zero row is 0; their action is never used.

Evaluated over 1,000 episodes, the policy reaches the goal 72.9% of the time. This is the best any
agent can do on this map within the 100-step limit, so it is the target for Q-learning in the next
module. Note that V*(start) = 0.542 is lower than 0.729: values are discounted, so a success that
takes 60 slippery steps is worth 0.99^60, about 0.55, not 1.

## Why this is not the end

Value iteration is exact and fast here, but it needs two things you rarely have:

1. **The model.** You must know P(s' | s, a) for every state and action. A robot, a game engine or
   a user population does not hand you that table.
2. **A small state space.** Each sweep touches every state. FrozenLake has 16 states and Taxi 500.
   CartPole's state is four real numbers, so there is no table to sweep at all.

Model-free RL removes the first requirement: it learns values from sampled transitions, one step of
experience at a time, using the same Bellman equations as targets. Function approximation removes
the second: a neural network generalises across states it has never seen. Modules 3 and 4 do these
in turn. Keep this lesson's result, 0.729 on FrozenLake, at hand: when your Q-learning agent gets
there, you will know it found the optimal policy.

## Pitfalls to avoid

- **Bootstrapping through terminal states.** Forgetting the `not terminated` factor lets value leak
  out of holes and the goal; values come out too high and the policy can be wrong.
- **Confusing values with success rates.** Discounted values and undiscounted success rates
  measure different things, as the 0.542 versus 0.729 gap shows.
- **Stopping too early.** A loose tolerance can stop value iteration before the greedy policy has
  settled; check the policy, not just the values.

### Key takeaways

- The Bellman equations relate a state's value to its neighbours' values through one step of the model.
- Policy evaluation sweeps the expectation equation; value iteration sweeps the optimality equation.
- With a known model, dynamic programming finds the optimal FrozenLake policy: 72.9% success.
- Real problems lack the model and are too big for tables, which is what the rest of the course fixes.
