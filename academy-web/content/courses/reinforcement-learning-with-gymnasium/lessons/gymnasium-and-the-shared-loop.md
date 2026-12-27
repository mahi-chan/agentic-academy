---
title: "Gymnasium and the shared training loop"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Create Gymnasium environments and read their observation and action spaces"
  - "Use the five-value step API and seed environments for reproducible runs"
  - "Write the rl_lab training and evaluation loop that every later agent uses"
  - "Measure a random baseline on FrozenLake, Taxi and CartPole"
resources:
  - title: "Basic Usage"
    url: "https://gymnasium.farama.org/introduction/basic_usage/"
    type: documentation
    source: "Gymnasium"
    note: "The official walk-through of make, reset, step, spaces and wrappers."
  - title: "Frozen Lake"
    url: "https://gymnasium.farama.org/environments/toy_text/frozen_lake/"
    type: documentation
    source: "Gymnasium"
    note: "Rewards, the slippery dynamics and the 100-step time limit of the first environment you solve."
  - title: "Taxi"
    url: "https://gymnasium.farama.org/environments/toy_text/taxi/"
    type: documentation
    source: "Gymnasium"
    note: "Rewards and observation encoding for Taxi-v4, the current version."
videos:
  - youtubeId: "FvuyrpzvwdI"
    title: "Introduction to Introduction to Gymnasium (12.1)"
    channel: "Jeff Heaton"
    note: "A short tour of the Gymnasium API from a university deep learning course."
exercises:
  - title: "Look inside one step"
    prompt: |
      Make `Taxi-v4`, reset it with seed 0, and take five random actions. Print the reward, the
      terminated and truncated flags and the `action_mask` in `info` after each step. Then decode
      the first observation into taxi row, taxi column, passenger location and destination.
    hint: "The Taxi docs give the encoding: ((taxi_row * 5 + taxi_col) * 5 + passenger_location) * 4 + destination. `env.unwrapped.decode(obs)` does it for you."
    solution: |
      ```python
      import gymnasium as gym

      env = gym.make("Taxi-v4")
      obs, info = env.reset(seed=0)
      print("start", obs, list(env.unwrapped.decode(obs)))
      env.action_space.seed(0)
      for _ in range(5):
          obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
          print(obs, reward, terminated, truncated, info["action_mask"])
      ```

      Most rewards are -1 (the cost of a step); an illegal pick-up or drop-off costs -10. The mask
      has a 1 for each action that would change the state. Neither flag turns true in five steps:
      the passenger is not delivered and the 200-step limit is far away.
quiz:
  - question: "What does env.step(action) return in Gymnasium?"
    options:
      - "obs, reward, done, info"
      - "obs, reward, terminated, truncated, info"
      - "reward, obs"
    answer: 1
    explanation: "Since the move from Gym to Gymnasium, step returns five values and done is split into terminated and truncated. Code written for the old four-value API breaks or, worse, silently treats time limits as failures."
  - question: "Why does evaluate() build a fresh environment and use seeds starting at 10,000?"
    options:
      - "Fresh environments run faster"
      - "So the score is measured on episodes the agent did not train on, with exploration switched off, the same way for every agent"
      - "Gymnasium requires it"
    answer: 1
    explanation: "Training returns mix in exploration and come from the agent's own episodes. A separate greedy evaluation on held-out seeds is the number you can compare across agents."
---

Before any learning, you need a way to run an agent in an environment, and a number that says how
well it did. In this lesson you install Gymnasium, learn its API, and write `rl_lab/loop.py`: the
loop that trains every agent in this course and the function that evaluates it. Then you score an
agent that knows nothing, so every later agent has a baseline to beat.

## Set up the project

Make one folder for the whole course. Everything lives in it: the `rl_lab` package and the small
`run_*.py` scripts that use it.

```text title="layout"
rl-lab/
├── requirements.txt
├── rl_lab/
│   ├── __init__.py
│   └── loop.py          # this lesson
└── run_random.py        # this lesson
```

```text title="requirements.txt"
gymnasium==1.4.0
stable-baselines3==2.9.2
torch==2.16.0
numpy==2.5.5
```

```bash title="terminal"
mkdir rl-lab && cd rl-lab
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mkdir rl_lab && touch rl_lab/__init__.py
```

Every script in this course was run with Python 3.13 and exactly these versions. Gymnasium is the
maintained successor of OpenAI Gym, now run by the Farama Foundation. Stable-Baselines3 and PyTorch
come in later modules, but installing them now keeps the environment in one piece. Everything runs
on a CPU; you do not need a GPU.

## Environments, spaces and the step API

An environment is created by name with `gym.make`. Three of them carry this course:

```python
import gymnasium as gym

env = gym.make("FrozenLake-v1", is_slippery=True)
print(env.observation_space, env.action_space)   # Discrete(16) Discrete(4)

obs, info = env.reset(seed=0)                     # always reset first; seed for reproducibility
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

- **FrozenLake-v1**: walk across a 4x4 lake to a goal without falling in a hole. The ice is
  slippery: by default you move the way you chose with probability 1/3 and sideways otherwise.
  The reward is 1 at the goal and 0 everywhere else. Recent Gymnasium versions add
  `success_rate` and `reward_schedule` arguments if you want to change either.
- **Taxi-v4**: pick up a passenger and drop them at their destination on a 5x5 grid. Every step
  costs -1, a delivery pays +20 and an illegal pick-up or drop-off costs -10. Note the version:
  Gymnasium 1.4 deprecates `Taxi-v3`, and `gym.make("Taxi-v3")` now raises an error telling you to
  use v4. Many older tutorials still say v3.
- **CartPole-v1**: push a cart left or right to keep a pole upright. The observation is four
  floats (cart position and velocity, pole angle and angular velocity), every step the pole stays up
  pays +1, and episodes are truncated at 500 steps.

**Spaces** describe what observations and actions look like. `Discrete(n)` means the integers 0 to
n − 1; FrozenLake and Taxi observations are a single integer naming the state. `Box` means an array
of floats with bounds; CartPole's observation is a `Box` of shape (4,). Spaces can sample random
values, and that is all a random agent needs.

`reset(seed=...)` returns the first observation and an `info` dict. `step(action)` returns five
values. `terminated` says the task itself ended (goal, hole, pole fallen). `truncated` says a
wrapper cut the episode short; `gym.make` adds a `TimeLimit` wrapper with 100 steps for FrozenLake,
200 for Taxi and 500 for CartPole. When either flag is true, you must call `reset()` before stepping
again. Seed only the first reset of a run: later resets without a seed keep drawing from the same
random generator, so the whole run is reproducible but episodes still differ.

## The agent interface

Every agent in `rl_lab` has two methods. `act(obs, explore)` returns an action; with
`explore=False` the agent should behave as well as it can, with no deliberate randomness.
`observe(obs, action, reward, next_obs, terminated, truncated)` gives it one step of experience.
The loop owns the environment and the agent decides what to do with each step. A tabular agent will
update a table immediately; a DQN agent will store the step in a buffer; REINFORCE will wait for the
episode to end; PPO will wait until it has collected 1,024 steps. The loop never needs to know.

## The shared loop

```python title="rl_lab/loop.py"
"""The shared training and evaluation loop used by every agent in rl_lab.

Every agent has the same two methods:
    act(obs, explore=True) -> action
    observe(obs, action, reward, next_obs, terminated, truncated) -> None
The loop owns the environment; the agent decides when and how to learn.
"""
import gymnasium as gym
import numpy as np


class RandomAgent:
    """Picks a uniformly random action. The baseline every agent must beat."""

    def __init__(self, action_space, seed=0):
        self.action_space = action_space
        self.action_space.seed(seed)

    def act(self, obs, explore=True):
        return self.action_space.sample()

    def observe(self, obs, action, reward, next_obs, terminated, truncated):
        pass  # a random agent never learns


def train(agent, env, total_steps, seed=0, log_every=0):
    """Run `agent` in `env` for `total_steps` steps.

    Returns two lists with one entry per finished episode: its return, and the
    environment step at which it ended (the right x-axis for a learning curve).
    """
    obs, info = env.reset(seed=seed)
    env.action_space.seed(seed)
    episode_returns, end_steps, ep_return = [], [], 0.0
    for step in range(1, total_steps + 1):
        action = agent.act(obs, explore=True)
        next_obs, reward, terminated, truncated, info = env.step(action)
        agent.observe(obs, action, reward, next_obs, terminated, truncated)
        ep_return += reward
        if terminated or truncated:
            episode_returns.append(ep_return)
            end_steps.append(step)
            ep_return = 0.0
            obs, info = env.reset()
        else:
            obs = next_obs
        if log_every and step % log_every == 0 and episode_returns:
            recent = episode_returns[-20:]
            print(f"step {step:>7,}  episodes {len(episode_returns):>5}  "
                  f"mean return (last {len(recent)}) {np.mean(recent):8.2f}")
    return episode_returns, end_steps


def steps_to_threshold(returns, end_steps, threshold, window=20):
    """First step at which the mean of the last `window` training returns reached `threshold`."""
    for i in range(window - 1, len(returns)):
        if np.mean(returns[i - window + 1:i + 1]) >= threshold:
            return end_steps[i]
    return None  # never reached


def evaluate(agent, env_id, n_episodes=100, seed=10_000, **env_kwargs):
    """Greedy returns on a fresh environment with seeds the agent never trained on."""
    env = gym.make(env_id, **env_kwargs)
    returns = []
    for i in range(n_episodes):
        obs, info = env.reset(seed=seed + i)
        done, total = False, 0.0
        while not done:
            action = agent.act(obs, explore=False)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            done = terminated or truncated
        returns.append(total)
    env.close()
    return float(np.mean(returns)), float(np.std(returns))
```

A few details are deliberate:

- `train` passes the agent both flags. Agents need them separately: a truncated step still has a
  future worth bootstrapping from, a terminated one does not.
- After an episode ends, the loop resets and the next action is chosen from the new start state,
  not from the final observation of the old episode.
- `train` returns each episode's return and the step at which it ended. Plot learning curves
  against steps, not episodes: an agent with long episodes uses many more steps per episode, so
  "episodes to solve" flatters it.
- `evaluate` uses a brand-new environment, seeds from 10,000 upward that training never used,
  `explore=False`, and reports mean and standard deviation. Every agent in the course goes through
  this same function, so their numbers are comparable.

## A random baseline

```python title="run_random.py"
"""Milestone 1: a random agent through the shared loop on three environments."""
import gymnasium as gym

from rl_lab.loop import RandomAgent, evaluate, train

for env_id, kwargs in [("FrozenLake-v1", {"is_slippery": True}), ("Taxi-v4", {}), ("CartPole-v1", {})]:
    env = gym.make(env_id, **kwargs)
    agent = RandomAgent(env.action_space, seed=0)
    returns, _ = train(agent, env, total_steps=5_000, seed=0)
    mean, std = evaluate(agent, env_id, n_episodes=100, **kwargs)
    print(f"{env_id:<14} obs {str(env.observation_space.shape or env.observation_space.n):<6} actions {env.action_space.n}  "
          f"train episodes {len(returns):>4}  eval {mean:7.2f} +/- {std:.2f}")
```

```bash title="terminal"
python run_random.py
```

```text title="output"
FrozenLake-v1  obs 16     actions 4  train episodes  619  eval    0.01 +/- 0.10
Taxi-v4        obs 500    actions 6  train episodes   25  eval -774.16 +/- 88.55
CartPole-v1    obs (4,)   actions 2  train episodes  221  eval   23.11 +/- 15.24
```

Read the baseline carefully. On FrozenLake a random walk reaches the goal about 1% of the time.
On Taxi it almost never delivers the passenger within 200 steps and racks up illegal actions, so
the return is deeply negative. On CartPole it keeps the pole up for about 20 steps. Those three
numbers are the floor. A learned agent that does not beat them clearly has a bug.

Gymnasium may print a deprecation warning the first time you touch an older environment id;
read it, because it usually means the version in a tutorial is out of date.

## Pitfalls to avoid

- **The four-value step API.** Old Gym code writes `obs, reward, done, info = env.step(a)`. In
  Gymnasium that line raises an error. Code that sets `done = terminated or truncated` and then
  uses `done` in a learning target quietly treats time limits as failures.
- **Forgetting to reset.** What an environment does if you keep stepping after an episode ends
  is undefined, and stepping before the first `reset()` raises an error.
- **Evaluating on training episodes.** The returns `train` collects include exploration noise.
  Use `evaluate` for any number you report.
- **Vector environments.** Gymnasium 1.0 changed how vectorised environments reset a finished
  sub-environment. This course uses one environment at a time, so it does not affect you here, but
  check the docs before porting older vector-env code.

### Key takeaways

- `gym.make`, `reset(seed=...)` and the five-value `step` are the whole API you need.
- Spaces tell you what observations and actions look like: `Discrete` for tables, `Box` for arrays.
- One loop and one evaluation function for every agent make results comparable.
- A random agent sets the floor: about 0.01 on FrozenLake, about -770 on Taxi, about 20 on CartPole.
