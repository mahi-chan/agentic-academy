---
title: "Stable-Baselines3 and honest evaluation"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Train PPO with Stable-Baselines3 using the same settings as your own implementation"
  - "Wrap a library model in the rl_lab agent interface so one evaluate() scores everything"
  - "Compare agents over several seeds with held-out evaluation, sample cost and compute cost"
  - "Recognise common evaluation mistakes, including ceiling effects and single-seed claims"
resources:
  - title: "RL Algorithms"
    url: "https://stable-baselines3.readthedocs.io/en/v2.9.0/guide/algos.html"
    type: documentation
    source: "Stable-Baselines3"
    note: "Which algorithms support which action spaces, and the note on reproducibility across platforms."
  - title: "Examples"
    url: "https://stable-baselines3.readthedocs.io/en/v2.9.0/guide/examples.html"
    type: documentation
    source: "Stable-Baselines3"
    note: "Training, saving, loading, vectorised environments and evaluate_policy in short scripts."
  - title: "Deep Reinforcement Learning at the Edge of the Statistical Precipice"
    url: "https://arxiv.org/abs/2108.13264"
    type: paper
    source: "Agarwal et al., 2021"
    note: "Why few-seed point estimates mislead, and the interquartile mean and interval estimates to use instead."
videos:
  - youtubeId: "XbWhJdQgi7E"
    title: "Reinforcement Learning with Stable Baselines 3 - Introduction (P.1)"
    channel: "sentdex"
    note: "Getting started with SB3 models, learn() and predict(). It predates some API details, so check the docs for current signatures."
exercises:
  - title: "Remove the ceiling"
    prompt: |
      CartPole caps returns at 500, so every good agent ties. Change `compare.py` to run on
      Acrobot-v1 instead, where the agent must swing a two-link arm above a line; every step costs
      -1 and episodes are truncated at 500 steps. Use the same budgets and a threshold of -100.
      Which agents still separate, and does the ranking match CartPole's?
    hint: "Set ENV_ID = \"Acrobot-v1\" and THRESHOLD = -100. Acrobot's observation has 6 values and 3 actions; the code reads both from the environment."
    solution: |
      ```python
      ENV_ID, SEEDS, THRESHOLD = "Acrobot-v1", [0, 1, 2], -100
      ```

      Nothing else changes, because every agent reads the observation size and action count from
      the environment. Our run, with the same seeds and versions:

      ```text title="output"
      agent      eval per seed       mean    std hit median steps minutes
      random     -500, -500, -500  -500.0    0.0 0/3      never     0.0
      dqn        -256, -500, -117  -290.9  158.4 2/3     46,501     2.6
      reinforce  -500, -500, -500  -500.0    0.0 0/3      never     3.0
      ppo        -78, -85, -80      -80.7    2.8 3/3     24,508     4.8
      sb3-ppo    -86, -87, -80      -84.6    3.4 3/3     19,898     5.9
      ```

      Now the agents separate. Both PPOs reach about -80 to -85 on every seed and agree with each
      other within seed noise. DQN is erratic: one seed reaches -117, one -256, and one never gets
      off -500 in evaluation even though two of its training curves touched -100. REINFORCE never
      learns at all. Every early episode lasts the full 500 steps with a reward of -1 per step, so
      all episodes have identical rewards; after normalisation the "advantage" depends only on how
      far into the episode a step was, not on which action was taken, and the gradient carries no
      information. A critic, as in PPO, fixes exactly that. Keep this table: it is the starting
      point of the capstone.
quiz:
  - question: "Every learned agent scores 500 on CartPole. What is the right conclusion?"
    options:
      - "All the algorithms are equally good"
      - "The benchmark has a ceiling: final score cannot separate them, so compare sample cost, stability across seeds and compute, or use a harder task"
      - "The evaluation is broken"
    answer: 1
    explanation: "A saturated metric hides differences. Steps to a threshold, the spread across seeds, and a harder environment all bring them back."
  - question: "Why does the comparison evaluate on seeds starting at 10,000 instead of reporting training returns?"
    options:
      - "Training returns include exploration and come from the agent's own, still-changing policy; held-out greedy episodes measure the final policy"
      - "Seeds above 10,000 are easier"
      - "Training returns are not recorded"
    answer: 0
    explanation: "DQN's training returns sit below its greedy score because of epsilon; PPO's include sampling noise. Report the evaluation, and say how many episodes and seeds it used."
  - question: "Your own PPO and Stable-Baselines3 PPO, with the same hyperparameters, reach a 20-episode mean of 475 at about 34,000 and 36,000 steps. What does that tell you?"
    options:
      - "Your implementation is very likely correct: it matches a well-tested reference within seed noise"
      - "Stable-Baselines3 is broken"
      - "Your implementation is faster in every case"
    answer: 0
    explanation: "Matching a reference implementation on the same task, settings and seeds is the most useful correctness test for RL code, where bugs often reduce performance instead of crashing."
---

You now have five agents that all fit one interface. Before you trust any of them, two questions
need answers. Is your PPO actually correct, or just good enough on an easy task? And how do you compare
algorithms in a way that would survive a sceptical reviewer? In this lesson you train PPO with
Stable-Baselines3 (SB3), a well-tested library, using your own implementation's settings, and then
build `compare.py`, which trains every agent with three seeds and reports what matters.

## Stable-Baselines3 in five lines

SB3 is a PyTorch library of reliable implementations: PPO, A2C, DQN, SAC, TD3 and others, with the
Gymnasium API throughout. A model is created from a policy name and an environment, trained with
`learn`, and queried with `predict`:

```python
from stable_baselines3 import PPO

model = PPO("MlpPolicy", "CartPole-v1", seed=0, verbose=1)
model.learn(total_timesteps=100_000)
action, _state = model.predict(obs, deterministic=True)
```

Its defaults for PPO are close to what you wrote: separate 64-unit tanh networks for actor and critic,
orthogonal initialisation, GAE with λ = 0.95, clip 0.2, 10 epochs, minibatches of 64. The main
difference is `n_steps=2048` by default. To compare like with like, the baseline passes every setting
explicitly, including `n_steps=1024`.

Two SB3 details matter for evaluation. Inside `learn`, SB3 wraps environments in a vectorised
environment whose `step` returns four values and resets finished episodes itself. You do not see
that API unless you call it directly, but SB3's own examples use it. And SB3 reports episode returns
through the `Monitor` wrapper, which records the return and length of every episode.

## The adapter

```python title="rl_lab/sb3_baseline.py"
"""Stable-Baselines3 PPO with the same settings as rl_lab.ppo, behind the rl_lab agent interface."""
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor


class SB3Agent:
    """Wraps a trained SB3 model so evaluate() can run it like any rl_lab agent."""

    def __init__(self, model):
        self.model = model

    def act(self, obs, explore=True):
        action, _state = self.model.predict(obs, deterministic=not explore)
        return int(action)

    def observe(self, *transition):
        pass  # SB3 collects its own experience inside model.learn()


def train_sb3_ppo(env_id="CartPole-v1", total_steps=100_000, seed=0):
    """Train SB3 PPO; return the agent plus the same (returns, end_steps) lists as rl_lab.loop.train."""
    env = Monitor(gym.make(env_id))  # Monitor records every episode's return and length
    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=64, n_epochs=10, learning_rate=3e-4,
                gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5,
                max_grad_norm=0.5, seed=seed, device="cpu", verbose=0)
    model.learn(total_timesteps=total_steps)
    returns = env.get_episode_rewards()
    end_steps = np.cumsum(env.get_episode_lengths()).tolist()
    return SB3Agent(model), returns, end_steps
```

`SB3Agent` gives the trained model the `act`/`observe` interface, so the very same `evaluate` function
scores it. `train_sb3_ppo` returns the training history in the same shape as `train`: episode returns
from `Monitor`, and the step at which each episode ended, from the cumulative sum of episode lengths.

As a sanity check, score one model with both evaluators:

```python title="run_sb3.py"
"""Stable-Baselines3 PPO on CartPole-v1, scored by rl_lab's evaluate() and by SB3's own evaluate_policy()."""
import gymnasium as gym
import torch
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

from rl_lab.loop import evaluate, steps_to_threshold
from rl_lab.sb3_baseline import train_sb3_ppo

torch.set_num_threads(1)
agent, returns, end_steps = train_sb3_ppo("CartPole-v1", total_steps=100_000, seed=0)
print(f"training episodes {len(returns)}, first reached a 20-episode mean of 475 at step "
      f"{steps_to_threshold(returns, end_steps, 475):,}")

mean, std = evaluate(agent, "CartPole-v1", n_episodes=20)
print(f"rl_lab evaluate():      {mean:.1f} +/- {std:.1f}")
sb3_mean, sb3_std = evaluate_policy(agent.model, Monitor(gym.make("CartPole-v1")), n_eval_episodes=20, deterministic=True)
print(f"SB3 evaluate_policy():  {sb3_mean:.1f} +/- {sb3_std:.1f}")
```

```text title="output"
training episodes 375, first reached a 20-episode mean of 475 at step 36,391
rl_lab evaluate():      500.0 +/- 0.0
SB3 evaluate_policy():  500.0 +/- 0.0
```

Both say 500. SB3's `evaluate_policy` warns if the environment is not wrapped in `Monitor`, which is why
the evaluation environment is wrapped too.

## A fair comparison

```python title="compare.py"
"""Train every agent with several seeds on CartPole-v1 and report what the course measures."""
import sys
import time

import gymnasium as gym
import numpy as np
import torch

from rl_lab.dqn import DQNAgent
from rl_lab.loop import RandomAgent, evaluate, steps_to_threshold, train
from rl_lab.ppo import PPOAgent
from rl_lab.reinforce import ReinforceAgent
from rl_lab.sb3_baseline import train_sb3_ppo

torch.set_num_threads(1)
ENV_ID, SEEDS, THRESHOLD = "CartPole-v1", [0, 1, 2], 475
BUDGET = {"random": 10_000, "dqn": 50_000, "reinforce": 150_000, "ppo": 100_000, "sb3-ppo": 100_000}


def make_and_train(name, seed):
    """Train one agent from scratch and return it with its training history."""
    if name == "sb3-ppo":
        return train_sb3_ppo(ENV_ID, total_steps=BUDGET[name], seed=seed)
    env = gym.make(ENV_ID)
    obs_dim, n_actions = env.observation_space.shape[0], env.action_space.n
    agent = {
        "random": lambda: RandomAgent(env.action_space, seed),
        "dqn": lambda: DQNAgent(obs_dim, n_actions, seed=seed),
        "reinforce": lambda: ReinforceAgent(obs_dim, n_actions, seed=seed),
        "ppo": lambda: PPOAgent(obs_dim, n_actions, seed=seed),
    }[name]()
    returns, end_steps = train(agent, env, total_steps=BUDGET[name], seed=seed)
    return agent, returns, end_steps


def report(name):
    start, finals, reached = time.time(), [], []
    for seed in SEEDS:
        agent, returns, end_steps = make_and_train(name, seed)
        mean, _ = evaluate(agent, ENV_ID, n_episodes=20, seed=10_000)  # seeds never used in training
        finals.append(mean)
        reached.append(steps_to_threshold(returns, end_steps, THRESHOLD))
    hit = [r for r in reached if r is not None]
    median = f"{int(np.median(hit)):,}" if hit else "never"
    print(f"{name:<10} {', '.join(f'{f:.0f}' for f in finals):<17} {np.mean(finals):>6.1f} {np.std(finals):>6.1f} "
          f"{len(hit)}/{len(SEEDS)} {median:>10} {(time.time() - start) / 60:>7.1f}", flush=True)


if __name__ == "__main__":
    names = sys.argv[1:] or list(BUDGET)
    print(f"{'agent':<10} {'eval per seed':<17} {'mean':>6} {'std':>6} hit {'median steps':>10} {'minutes':>7}")
    for name in names:
        report(name)
```

```bash title="terminal"
python compare.py            # every agent, three seeds each: 15 to 20 minutes on a laptop
python compare.py dqn ppo    # or just the agents you name
```

```text title="output"
agent      eval per seed       mean    std hit median steps minutes
random     24, 24, 20          22.7    1.7 0/3      never     0.0
dqn        500, 500, 489      496.3    5.3 1/3     45,771     2.9
reinforce  487, 500, 500      495.7    6.1 1/3    126,482     3.3
ppo        500, 500, 500      500.0    0.0 3/3     33,672     5.7
sb3-ppo    500, 500, 500      500.0    0.0 3/3     35,883     6.8
```

The columns are: the greedy evaluation of each seed's final agent (20 held-out episodes each), their
mean and standard deviation across seeds, how many seeds' training curves reached a 20-episode mean of
475 (CartPole's official "solved" threshold), the median step at which they did, and the wall-clock
minutes for all three seeds. Times depend on your machine; these were measured with four runs sharing
a four-core CPU.

## Reading the table

- **Your PPO matches SB3.** Both evaluate at 500 on every seed and reach 475 in training at a median of
  about 34,000 and 36,000 steps. Agreement with a reference implementation, on the same task and
  settings, is the strongest correctness check available for RL code, where bugs usually make
  learning worse instead of crashing.
- **The final score has hit the ceiling.** DQN, REINFORCE and both PPOs all evaluate within a few
  points of 500. On CartPole the final score cannot rank them. That is a **ceiling effect**, and it is
  why the other columns exist.
- **Training curves separate them.** Every PPO seed got to 475 during training; only one DQN seed and
  one REINFORCE seed did. DQN's ε-random actions and REINFORCE's sampling keep their training returns
  below their greedy evaluation, and DQN's curve also dips and recovers. "Reaches 475 in training" and
  "evaluates at 500" are different claims.
- **Sample cost differs.** REINFORCE needed about 126,000 steps on the one seed that reached 475; PPO
  about 34,000. Off-policy DQN evaluates well after 50,000 steps but its training curve is unsteady.
- **Compute differs too.** PPO does 10 epochs of minibatch updates per rollout, so it costs more
  wall-clock time per environment step than REINFORCE. Whether that matters depends on whether your
  environment or your gradient steps are the bottleneck.

## Evaluation pitfalls

These are the mistakes that most often make RL results wrong:

1. **One seed.** Seed-to-seed variation in deep RL is large. In module 4, the same DQN settings scored
   500 on one seed and about 290 on another. Use at least three seeds for a quick check, and many more
   (ten or so) for anything you publish, and report the spread.
2. **Reporting training returns.** They include exploration noise and come from a policy that is still
   changing. Evaluate the final policy separately, on held-out seeds, with exploration off, and say how
   many episodes you used.
3. **Tuning on the evaluation seeds.** If you pick hyperparameters by their evaluation score, that score
   is no longer an unbiased estimate. Keep a separate set of seeds for the final report.
4. **Ceilings and easy tasks.** If everything scores the maximum, the benchmark has stopped measuring.
5. **Unequal budgets.** Compare at the same number of environment steps, or plot full learning curves
   against steps, never against episodes or updates.
6. **Means of few runs.** With three to five seeds, a single bad run moves the mean a lot. The
   interquartile mean (the mean of the middle 50% of runs) with a bootstrap confidence interval is more
   robust; the `rliable` library from the paper in this lesson's resources computes both.
7. **Deterministic versus stochastic evaluation.** Policy-gradient agents can score differently when
   they sample. Say which you used; `explore=False` here.

SB3's documentation adds a reproducibility caveat worth repeating: identical seeds give identical results
only on the same platform and library versions. CPU and GPU runs can differ, and so can different
PyTorch releases. Pin versions, as `requirements.txt` does, and record them with your results.

### Key takeaways

- SB3 provides tested implementations; configured identically, it is the reference to check your own code against.
- Wrap every agent in one interface and score it with one held-out, greedy `evaluate`.
- Compare over several seeds and report spread, steps to a threshold and compute, not just a final mean.
- When all agents hit the ceiling, the benchmark is too easy; move to a harder environment.
