---
title: "SARSA, on-policy learning and Taxi"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Explain the difference between on-policy SARSA and off-policy Q-learning"
  - "Implement SARSA on top of the Q-learning agent by changing only the TD target"
  - "Train both agents on FrozenLake and Taxi and compare them with the shared evaluate()"
  - "Predict when the two algorithms learn different policies, using CliffWalking"
resources:
  - title: "Taxi"
    url: "https://gymnasium.farama.org/environments/toy_text/taxi/"
    type: documentation
    source: "Gymnasium"
    note: "The reward scheme and the 500-state encoding of Taxi-v4."
  - title: "Cliff Walking"
    url: "https://gymnasium.farama.org/environments/toy_text/cliff_walking/"
    type: documentation
    source: "Gymnasium"
    note: "The textbook example where SARSA and Q-learning learn different paths."
videos:
  - youtubeId: "0g4j2k_Ggc4"
    title: "RL Course by David Silver - Lecture 5: Model Free Control"
    channel: "Google DeepMind"
    note: "On-policy SARSA and off-policy Q-learning, with the cliff-walking example."
exercises:
  - title: "The cliff"
    prompt: |
      CliffWalking-v1 is a 4x12 grid. Every step costs -1, and stepping into the cliff along the
      bottom edge costs -100 and sends you back to the start. Train `QLearningAgent` and
      `SarsaAgent` for 20,000 steps each with alpha = 0.5 and a fixed epsilon of 0.1 (set
      eps_start = eps_end = 0.1). Compare their mean training return over the last 100 episodes
      and the return of one greedy evaluation episode. Explain the difference.
    hint: "A fixed epsilon is eps_start=0.1, eps_end=0.1, eps_steps=1. The optimal path along the cliff edge takes 13 steps."
    solution: |
      ```python title="cliff.py"
      import gymnasium as gym
      import numpy as np

      from rl_lab.loop import evaluate, train
      from rl_lab.tabular import QLearningAgent, SarsaAgent

      for Agent in (QLearningAgent, SarsaAgent):
          env = gym.make("CliffWalking-v1")
          agent = Agent(48, 4, alpha=0.5, eps_start=0.1, eps_end=0.1, eps_steps=1, seed=0)
          returns, _ = train(agent, env, total_steps=20_000, seed=0)
          greedy, _ = evaluate(agent, "CliffWalking-v1", n_episodes=1)
          print(f"{Agent.__name__:<15} mean training return (last 100 episodes) "
                f"{np.mean(returns[-100:]):7.1f}   greedy return {greedy:6.1f}")
      ```

      ```text title="output"
      QLearningAgent  mean training return (last 100 episodes)   -50.5   greedy return  -13.0
      SarsaAgent      mean training return (last 100 episodes)   -23.0   greedy return  -17.0
      ```

      Q-learning learns the optimal path right along the cliff edge (greedy return -13), but while
      it trains with epsilon = 0.1 a random step regularly throws it off the cliff, so its training
      return is poor. SARSA's target includes the exploratory actions it really takes, so it learns
      that walking next to the edge is dangerous under its own behaviour and takes the top row,
      as far from the cliff as the grid allows (greedy return -17: three steps up, eleven across,
      three down). It earns more while learning and is slightly worse once
      exploration is off. Neither is wrong: they answer different questions.
quiz:
  - question: "What is the only difference between the SARSA and Q-learning updates?"
    options:
      - "SARSA uses a neural network"
      - "SARSA bootstraps from Q(s', a') for the action a' it will actually take; Q-learning from the max over a'"
      - "SARSA does not use a discount"
    answer: 1
    explanation: "State, Action, Reward, next State, next Action: SARSA's name lists what its update uses. The max in Q-learning is what makes it off-policy."
  - question: "Why does SarsaAgent remember next_action and return it from the next act() call?"
    options:
      - "To save computation"
      - "Its update used that action, so the agent must really take it; otherwise the update describes a different policy"
      - "Gymnasium requires it"
    answer: 1
    explanation: "On-policy means learning the value of the actions you take. If act() sampled a fresh action, the target would describe an action that never happened."
  - question: "On CliffWalking with a fixed epsilon of 0.1, which agent earns more reward during training?"
    options:
      - "Q-learning, because it learns the optimal path"
      - "SARSA, because it learns a path that is safe under its own exploration"
      - "They earn the same"
    answer: 1
    explanation: "Q-learning's greedy path is optimal but runs along the edge, where random steps are costly. SARSA accounts for its own exploration and keeps away from the edge."
---

Q-learning learns about the best policy while doing something else. That is powerful, but it is not
always what you want. In this lesson you build SARSA, the on-policy alternative, by changing a single
method of your Q-learning agent. Then you put both on a second environment, Taxi, and on the
cliff-walking task where their difference becomes visible.

## On-policy versus off-policy

Q-learning's target uses max_{a'} Q(s', a'): the value of the *best* next action. Its agent may then
take a random action instead, but the update ignores that. It learns the value of the greedy policy.

SARSA uses the action it will actually take next, chosen by its own ε-greedy policy:

Q(s, a) ← Q(s, a) + α [ r + γ Q(s', a') − Q(s, a) ]

The name lists the five things the update needs: **S**tate, **A**ction, **R**eward, next **S**tate,
next **A**ction. Because a' comes from the behaviour policy, SARSA learns the value of the policy it is
following, exploration included. That makes it **on-policy**.

The difference matters most when exploration is dangerous. If a random step near a cliff is costly,
Q-learning still values the cliff-edge path by its best case; SARSA values it by what really
happens under ε-greedy, and learns to stay away. As ε goes to zero the two converge to the same
optimal policy.

## The code

Add this class to `rl_lab/tabular.py`, below `QLearningAgent`.

```python title="rl_lab/tabular.py"
class SarsaAgent(QLearningAgent):
    """On-policy: bootstrap from the action the behaviour policy will really take next."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.next_action = None

    def act(self, obs, explore=True):
        if explore and self.next_action is not None:
            action, self.next_action = self.next_action, None
            return action  # the action we already committed to in the update
        return super().act(obs, explore)

    def td_target(self, reward, next_obs, terminated):
        if terminated:
            return reward
        self.next_action = super().act(next_obs, explore=True)
        return reward + self.gamma * self.Q[next_obs, self.next_action]

    def observe(self, obs, action, reward, next_obs, terminated, truncated):
        super().observe(obs, action, reward, next_obs, terminated, truncated)
        if terminated or truncated:
            self.next_action = None  # the next episode starts from a reset state
```

The subtle part is commitment. In `td_target`, SARSA picks a' with its exploring policy and uses
Q(s', a') in the target. It then *must* take a' at the next step, otherwise the update described an
action that never happened. So it stores `next_action`, and the next `act()` returns it. Two edge
cases follow:

- **Termination.** There is no next action; the target is just the reward.
- **Truncation.** The time limit cut the episode short. The state still has a future, so the target
  bootstraps from a sampled a'. But the loop is about to reset, and the next `act()` will be called
  on a fresh start state, so `observe` clears `next_action`.

During evaluation (`explore=False`) the cached action is ignored and the agent acts greedily.

## Taxi

Taxi-v4 has 500 states: 25 taxi positions × 5 passenger locations (four depots or in the taxi) ×
4 destinations. Six actions: four moves, pick up and drop off. Every step costs -1, an illegal pick
up or drop off costs -10, and a successful delivery pays +20 and ends the episode. Unlike FrozenLake
the moves are deterministic, and the reward is dense, so learning is driven by avoiding wasted steps.
A good policy scores about +8: twenty for the delivery minus roughly a dozen steps.

## Comparing both agents on both environments

```python title="run_tabular.py"
"""Q-learning and SARSA on FrozenLake and Taxi through the shared loop."""
import gymnasium as gym

from rl_lab.loop import evaluate, train
from rl_lab.tabular import QLearningAgent, SarsaAgent

runs = [
    ("FrozenLake-v1", {"is_slippery": True}, 200_000, dict(alpha=0.05, eps_steps=150_000)),
    ("Taxi-v4", {}, 200_000, dict(alpha=0.1, eps_steps=100_000)),
]
for env_id, env_kwargs, steps, hp in runs:
    for Agent in (QLearningAgent, SarsaAgent):
        env = gym.make(env_id, **env_kwargs)
        agent = Agent(env.observation_space.n, env.action_space.n, seed=0, **hp)
        returns, _ = train(agent, env, total_steps=steps, seed=0)
        mean, std = evaluate(agent, env_id, n_episodes=1_000, **env_kwargs)
        print(f"{env_id:<14} {Agent.__name__:<15} episodes {len(returns):>6,}  "
              f"eval mean {mean:7.3f} +/- {std:.3f}")
```

```bash title="terminal"
python run_tabular.py   # about 25 seconds
```

```text title="output"
FrozenLake-v1  QLearningAgent  episodes 13,232  eval mean   0.729 +/- 0.444
FrozenLake-v1  SarsaAgent      episodes 13,979  eval mean   0.726 +/- 0.446
Taxi-v4        QLearningAgent  episodes  7,942  eval mean   7.911 +/- 2.575
Taxi-v4        SarsaAgent      episodes  7,440  eval mean   7.847 +/- 2.552
```

On FrozenLake both agents reach the optimum. Q-learning scores 0.729 and SARSA 0.726; with 1,000
evaluation episodes the standard error is about 0.014, so that is a tie. On Taxi both reach about
+7.9 with a standard deviation of about 2.5. The spread comes from the start positions: some
passengers are a few steps away, some across the map. A policy that sometimes loops would show a
much larger spread and a far lower mean.

The settings differ by environment. FrozenLake uses a small α because transitions are random. Taxi
can use α = 0.1 and learns faster per step because outcomes are deterministic, but it has 500 states
times 6 actions to fill in, so it needs 200,000 steps. With only 100,000 steps and α = 0.1, both
agents still had states where the greedy action looped until the time limit, and the mean return
fell below zero. If you see a Taxi mean far below +7, look for that: the standard deviation will be
huge.

## When to pick which

- **Q-learning** when you care about the final greedy policy and exploration during training is
  cheap, such as in a simulator. It is the basis of DQN in the next module.
- **SARSA** when the agent's behaviour during learning matters, for example a real system where
  exploratory mistakes cost money or safety, or when the final policy will keep some randomness.
- **Expected SARSA**, a middle ground, replaces Q(s', a') with the expectation over the ε-greedy
  policy. It has lower variance than SARSA and is a common improvement; try it as an extension.

## The limit of tables

Both agents store one number per state-action pair. That works for 16 or 500 states. CartPole's state
is four real numbers: an infinite number of states, almost none of which will ever be seen twice.
You could chop each number into bins, but with four dimensions and fine bins the table explodes and
the agent cannot generalise from one bin to its neighbour. Module 4 replaces the table with a
neural network.

### Key takeaways

- SARSA bootstraps from the action it will actually take; Q-learning from the best action.
- In code the difference is one method, `td_target`, plus committing to the sampled next action.
- Both solve FrozenLake and Taxi; on CliffWalking SARSA learns a safer path and earns more while training.
- Tables do not scale to continuous states, which motivates function approximation.
