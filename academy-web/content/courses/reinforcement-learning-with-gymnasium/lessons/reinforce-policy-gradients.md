---
title: "Policy gradients and REINFORCE"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Explain why learning a policy directly can be better than learning values"
  - "Derive the policy-gradient estimator with the log-derivative trick"
  - "Implement REINFORCE with discounted returns-to-go and a normalised baseline"
  - "Train it on CartPole and compare its sample cost with DQN"
resources:
  - title: "Spinning Up in Deep RL"
    url: "https://spinningup.openai.com/en/latest/"
    type: documentation
    source: "OpenAI"
    note: "Part 3, Intro to Policy Optimization, derives the same estimator and explains reward-to-go and baselines."
videos:
  - youtubeId: "KHZVXao4qXs"
    title: "RL Course by David Silver - Lecture 7: Policy Gradient Methods"
    channel: "Google DeepMind"
    note: "The policy-gradient theorem, REINFORCE and the move to actor-critic."
  - youtubeId: "5P7I-xPq8u8"
    title: "An introduction to Policy Gradient methods - Deep Reinforcement Learning"
    channel: "Arxiv Insights"
    note: "A shorter, visual introduction to the same ideas, ending with PPO."
exercises:
  - title: "Remove the baseline"
    prompt: |
      Change `learn()` so it uses the raw returns instead of the normalised ones (advantages =
      returns). Train on CartPole with seed 0 for 150,000 steps and compare the logged training
      returns and the final evaluation with the lesson's run. Then explain what normalising the
      returns does to the gradient.
    hint: "Keep everything else the same, including the learning rate, so only one thing changes."
    solution: |
      ```python
      class NoBaselineReinforce(ReinforceAgent):
          def learn(self):
              obs = torch.as_tensor(np.array(self.batch["obs"]), dtype=torch.float32)
              actions = torch.as_tensor(self.batch["actions"])
              returns = torch.as_tensor(np.array(self.batch["returns"]))
              loss = -(self.dist(obs).log_prob(actions) * returns).mean()
              self.optimizer.zero_grad()
              loss.backward()
              self.optimizer.step()
              self.batch = {"obs": [], "actions": [], "returns": []}
      ```

      Without the baseline every return in CartPole is positive, so every action taken is pushed
      up, and good and bad actions are separated only by how much they are pushed. Returns also
      grow from about 20 to about 100 as the agent improves (the discounted return is capped near
      100), so the effective step size changes during training. Normalising subtracts the batch
      mean, so below-average actions are pushed down, and divides by the standard deviation, so
      the step size stays roughly constant.

      Now the honest part. In our seed-0 run the version without the baseline did not do worse:
      its training return was about 450 at 150,000 steps and its greedy evaluation 498, against
      456 and 487 with the baseline. CartPole is easy and both runs are noisy, so one seed cannot
      show the difference. Run three or more seeds of each and compare the spread as well as the
      mean; the variance reduction shows up as runs that agree more with each other, and it matters
      far more on tasks where returns can be negative or vary widely.
quiz:
  - question: "What does the policy-gradient estimator multiply the gradient of log pi(a|s) by?"
    options:
      - "The immediate reward only"
      - "A measure of how good the action turned out, such as the return that followed it, minus a baseline"
      - "The Q value of the best action"
    answer: 1
    explanation: "grad J = E[grad log pi(a|s) * (G - b)]. Actions followed by above-baseline returns become more likely and the rest less likely."
  - question: "Why does subtracting a baseline not bias the gradient?"
    options:
      - "Because the expected value of grad log pi(a|s) under the policy is zero, so any term that does not depend on the action averages out"
      - "Because the baseline is always zero"
      - "It does bias it, but only a little"
    answer: 0
    explanation: "The probabilities sum to 1 for every state, so their gradients sum to 0. A baseline only changes the variance, which is why it helps so much."
  - question: "REINFORCE needed about three times as many environment steps as DQN to reach a similar score on CartPole. Why?"
    options:
      - "It is on-policy: each batch of episodes is used for one gradient step and then thrown away"
      - "Its network is larger"
      - "It uses a smaller discount"
    answer: 0
    explanation: "DQN reuses every transition many times from its replay buffer. REINFORCE can only learn from data collected by its current policy, and its Monte Carlo returns are noisy."
---

DQN learns values and acts greedily on them. **Policy-gradient** methods take a different route: they
parameterise the policy itself, π(a | s; θ), and adjust θ directly in the direction that increases
expected return. This is the family behind PPO, the algorithm used to fine-tune language models, so it
is worth understanding from the ground up. In this lesson you derive the simplest member, REINFORCE,
and write `rl_lab/reinforce.py`.

## Why learn the policy directly?

- **Stochastic policies.** Sometimes the best policy is random: rock-paper-scissors, or partially
  observed tasks where two different states look the same. Greedy policies from Q values cannot express that.
- **Smoothness.** A small change in θ changes action probabilities a little. A small change in Q values
  can flip the argmax and change behaviour abruptly.
- **Continuous and large action spaces.** A policy network can output the mean of a Gaussian over
  joint torques, or a probability for each of 50,000 tokens. Taking a max over Q values in those
  spaces is hard or impossible.
- **Exploration is built in.** Sampling from the policy explores; no ε schedule is needed.

## The policy-gradient estimator

We want to maximise J(θ) = E[G], the expected return when actions are sampled from π_θ. The trouble is
that the expectation is over trajectories, which depend on θ through the actions, and we cannot
differentiate through the environment. The **log-derivative trick** gets around it. For any
distribution, ∇ p(x) = p(x) ∇ log p(x), so

∇_θ J = E[ Σ_t ∇_θ log π_θ(a_t | s_t) · G_t ]

The environment's transition probabilities do not depend on θ, so their gradient vanishes; only the
policy's log-probabilities remain. That is something we can estimate by sampling: run the policy,
record what happened, and average. Two refinements make it practical:

- **Reward-to-go.** An action cannot affect rewards that came before it, so weight each log-probability
  by the return from that step onwards, G_t, not by the whole episode's return.
- **A baseline.** Replace G_t with G_t − b(s_t). Because E[∇ log π(a | s)] = 0 (probabilities always
  sum to one), subtracting anything that does not depend on the action leaves the gradient unbiased,
  and a good baseline reduces its variance enormously. Here the baseline is simply the batch mean of
  the returns, and we also divide by their standard deviation.

The intuition: make actions that were followed by better-than-usual returns more likely, and the
others less likely, in proportion to how much better or worse they were.

## The code

```python title="rl_lab/reinforce.py"
"""REINFORCE: Monte Carlo policy gradient with a normalised-return baseline."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from rl_lab.dqn import mlp


def discounted_returns(rewards, gamma):
    """G_t = r_t + gamma * r_{t+1} + ... for every step of one episode."""
    returns = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


class ReinforceAgent:
    def __init__(self, obs_dim, n_actions, lr=1e-3, gamma=0.99, episodes_per_update=4, hidden=64, seed=0):
        torch.manual_seed(seed)
        self.policy = mlp(obs_dim, n_actions, hidden)  # outputs logits, one per action
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.gamma, self.episodes_per_update = gamma, episodes_per_update
        self.episode = {"obs": [], "actions": [], "rewards": []}
        self.batch = {"obs": [], "actions": [], "returns": []}
        self.finished = 0

    def dist(self, obs):
        return Categorical(logits=self.policy(torch.as_tensor(obs, dtype=torch.float32)))

    def act(self, obs, explore=True):
        with torch.no_grad():
            d = self.dist(obs)
        return int(d.sample().item()) if explore else int(d.probs.argmax().item())

    def observe(self, obs, action, reward, next_obs, terminated, truncated):
        self.episode["obs"].append(obs)
        self.episode["actions"].append(action)
        self.episode["rewards"].append(reward)
        if terminated or truncated:
            self.batch["obs"] += self.episode["obs"]
            self.batch["actions"] += self.episode["actions"]
            self.batch["returns"] += list(discounted_returns(self.episode["rewards"], self.gamma))
            self.episode = {"obs": [], "actions": [], "rewards": []}
            self.finished += 1
            if self.finished % self.episodes_per_update == 0:
                self.learn()

    def learn(self):
        obs = torch.as_tensor(np.array(self.batch["obs"]), dtype=torch.float32)
        actions = torch.as_tensor(self.batch["actions"])
        returns = torch.as_tensor(np.array(self.batch["returns"]))
        advantages = (returns - returns.mean()) / (returns.std() + 1e-8)  # a simple baseline
        log_probs = self.dist(obs).log_prob(actions)
        loss = -(log_probs * advantages).mean()  # gradient ascent on expected return
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.batch = {"obs": [], "actions": [], "returns": []}
        return loss.item()
```

How it fits the shared interface:

- `act` samples from the categorical distribution while training and takes the most probable action
  when `explore=False`.
- `observe` only records observations, actions and rewards. When an episode ends it computes the
  discounted returns-to-go with `discounted_returns`, the same backwards loop as in the first lesson,
  and adds the episode to the batch. Every 4 episodes it calls `learn`.
- `learn` recomputes the log-probabilities of the stored actions in one batched forward pass, with
  gradients this time. The loss is the negative of the objective, because optimisers minimise.

Note that REINFORCE does not bootstrap at all, so the terminated/truncated distinction does not enter
the update. That is not because truncation is harmless. A Monte Carlo return simply stops at the time
limit, so returns of episodes that hit 500 steps are slightly underestimated. With γ = 0.99 the rewards
beyond step 500 would be discounted almost to zero anyway, so the error is small here.

## Training

```python title="run_reinforce.py"
"""REINFORCE on CartPole-v1 through the shared loop."""
import gymnasium as gym
import torch

from rl_lab.loop import evaluate, train
from rl_lab.reinforce import ReinforceAgent

torch.set_num_threads(1)
env = gym.make("CartPole-v1")
agent = ReinforceAgent(env.observation_space.shape[0], env.action_space.n, seed=0)
returns, _ = train(agent, env, total_steps=150_000, seed=0, log_every=25_000)
mean, std = evaluate(agent, "CartPole-v1", n_episodes=20)
print(f"REINFORCE greedy evaluation over 20 episodes: {mean:.1f} +/- {std:.1f}")
```

```bash title="terminal"
python run_reinforce.py   # about a minute
```

```text title="output"
step  25,000  episodes   401  mean return (last 20)   159.35
step  50,000  episodes   520  mean return (last 20)   254.35
step  75,000  episodes   602  mean return (last 20)   282.70
step 100,000  episodes   690  mean return (last 20)   288.35
step 125,000  episodes   758  mean return (last 20)   391.70
step 150,000  episodes   815  mean return (last 20)   456.50
REINFORCE greedy evaluation over 20 episodes: 487.0 +/- 31.1
```

REINFORCE learns steadily but slowly. It needs about 150,000 steps to reach training returns near 456
and a greedy evaluation of 487, where DQN needed 50,000. Two reasons:

- **On-policy data.** The gradient is only valid for actions sampled from the current policy. After one
  update the batch is stale, so it is thrown away. DQN reuses each transition many times.
- **High variance.** G_t sums up to 500 random rewards. Even with a baseline, the gradient estimate from
  four episodes is noisy, so the learning rate must stay small.

The evaluation has a standard deviation of 31: most greedy episodes reach 500, a few end earlier.

## Pitfalls to avoid

- **Forgetting the minus sign.** `loss = -(log_probs * advantages).mean()`. Without it you minimise
  return, and the agent learns to drop the pole immediately.
- **Detaching the wrong thing.** The log-probabilities need gradients; the returns and advantages must
  not have any. Here returns are plain NumPy values turned into tensors, so they never carry gradients.
- **Learning from a single short episode.** Early episodes last about 20 steps. A batch of several
  episodes gives a less noisy gradient for little cost.
- **Too large a learning rate.** A single bad update can make the policy almost deterministic and
  stop exploration. Policy collapse is hard to recover from, which is what PPO's clipping prevents.

### Key takeaways

- Policy gradients adjust action probabilities directly: ∇J = E[∇ log π(a|s) · (G − b)].
- A baseline does not bias the gradient and makes it far less noisy.
- REINFORCE is simple and fits the shared loop, but it is on-policy and high-variance, so it is sample-hungry.
- Replacing the Monte Carlo return with a learned critic, and limiting each update, leads to actor-critic and PPO.
