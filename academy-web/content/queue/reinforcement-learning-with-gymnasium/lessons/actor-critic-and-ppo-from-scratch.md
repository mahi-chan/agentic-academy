---
title: "Actor-critic, GAE and PPO from scratch"
type: handsOn
estimatedMinutes: 70
objectives:
  - "Replace Monte Carlo returns with a learned critic and explain the bias-variance trade-off"
  - "Compute generalised advantage estimates for a rollout"
  - "Implement PPO's clipped surrogate objective with a shared rollout, minibatches and several epochs"
  - "Train PPO on CartPole through the shared loop and read its diagnostics"
resources:
  - title: "Proximal Policy Optimization Algorithms"
    url: "https://arxiv.org/abs/1707.06347"
    type: paper
    source: "Schulman et al., 2017"
    note: "The PPO paper. Section 3 defines the clipped objective implemented here."
  - title: "The 37 Implementation Details of Proximal Policy Optimization"
    url: "https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details"
    type: article
    source: "ICLR Blog Track, Huang et al., 2022"
    note: "Why orthogonal initialisation, Adam epsilon 1e-5, advantage normalisation and GAE are in the code."
videos:
  - youtubeId: "HrapVFNBN64"
    title: "Proximal Policy Optimization Explained"
    channel: "Edan Meyer"
    note: "The intuition behind the ratio and the clip, before you read the code."
  - youtubeId: "MEt6rrxH8W4"
    title: "Part 1 of 3 — Proximal Policy Optimization Implementation: 11 Core Implementation Details"
    channel: "Weights & Biases"
    note: "A line-by-line PPO implementation that matches the choices in this lesson."
exercises:
  - title: "What does the clip do?"
    prompt: |
      Train `PPOAgent` on CartPole with seed 0 for 100,000 steps three times: with clip_range 0.2
      (the lesson), 0.05 and 10.0 (effectively no clipping). Also try n_epochs=30 with clip_range
      10.0. Record the evaluation and the last `clip_fraction` for each run. What happens when the
      clip is removed and the same batch is reused many times?
    hint: "Pass the arguments to PPOAgent; nothing else needs to change."
    solution: |
      ```python
      import gymnasium as gym
      import torch
      from rl_lab.loop import evaluate, train
      from rl_lab.ppo import PPOAgent

      torch.set_num_threads(1)
      for clip, epochs in ((0.2, 10), (0.05, 10), (10.0, 10), (10.0, 30)):
          env = gym.make("CartPole-v1")
          agent = PPOAgent(4, 2, clip_range=clip, n_epochs=epochs, seed=0)
          train(agent, env, total_steps=100_000, seed=0)
          mean, _ = evaluate(agent, "CartPole-v1", n_episodes=20)
          print(clip, epochs, round(mean, 1), round(agent.clip_fraction, 3))
      ```

      In our seed-0 runs all four settings still evaluated at 500, so CartPole is too forgiving to
      punish a missing clip on one seed; that is itself a lesson. The clip fractions tell the
      story instead: 0.038 with the default clip, 0.064 with clip 0.05 (a tighter band, so more
      samples hit it and each update is smaller), and almost zero with clip 10, where the band is
      so wide that nothing is ever clipped and the objective is plain importance-weighted policy
      gradient. With 30 unclipped epochs the policy can move far from the one that collected the
      data; on harder tasks and larger models that is when training becomes unstable or collapses.
      The clip is cheap insurance against exactly that.
quiz:
  - question: "What does the ratio r = pi_new(a|s) / pi_old(a|s) measure in PPO?"
    options:
      - "How much more or less likely the updated policy makes an action that was taken by the policy that collected the data"
      - "The reward per step"
      - "The value of the state"
    answer: 0
    explanation: "Weighting the advantage by this ratio lets PPO reuse a batch for several epochs. The clip stops the ratio from moving more than about 20% for any action."
  - question: "Why does PPO take the minimum of the clipped and unclipped terms?"
    options:
      - "To speed up training"
      - "So that the objective is a pessimistic bound: the policy gets no extra credit for moving the ratio beyond the clip range in the direction the advantage favours"
      - "To make the loss positive"
    answer: 1
    explanation: "If an action was good (A > 0), increasing its probability helps only up to ratio 1 + epsilon. If it was bad, decreasing it helps only down to 1 - epsilon. Beyond that the gradient is zero."
  - question: "In GAE, what do lambda = 0 and lambda = 1 correspond to?"
    options:
      - "lambda = 0 is the one-step TD error (low variance, more bias); lambda = 1 is the Monte Carlo return minus the value (no bias from the critic, high variance)"
      - "They are learning rates"
      - "lambda = 0 disables the critic"
    answer: 0
    explanation: "GAE blends n-step advantages with weights that decay by gamma * lambda. The usual 0.95 sits near the Monte Carlo end while still cutting variance."
---

REINFORCE works but wastes data: every batch is used for a single gradient step, and its Monte Carlo
returns are noisy. This lesson fixes both problems in two moves. First, an **actor-critic** learns a
value function, the critic, to judge actions with less noise. Second, **Proximal Policy Optimization**
(PPO) reuses each batch for several epochs, with a clipped objective that stops the policy from moving
too far from the one that collected the data. You will write PPO from scratch in just over 100 lines, as
`rl_lab/ppo.py`, and train it through the same loop as everything else.

## From returns to advantages

REINFORCE weights ∇ log π(a | s) by G_t minus a baseline. The best baseline is the state value V(s),
and G_t − V(s) estimates the **advantage** A(s, a): how much better this action was than the policy's
average in that state. If we learn V with a second network, the critic, we can also replace the noisy
G_t with a bootstrapped estimate. The one-step version uses the TD error:

δ_t = r_t + γ V(s_{t+1}) − V(s_t)

This is low-variance, because it involves one random reward, but biased when V is wrong. The Monte Carlo
version, G_t − V(s_t), is unbiased but noisy. **Generalised advantage estimation** (GAE) blends all the
n-step versions in between, with weights that decay by γλ:

A_t = δ_t + (γλ) δ_{t+1} + (γλ)² δ_{t+2} + ...

λ = 0 gives the one-step TD error; λ = 1 gives the Monte Carlo advantage. λ = 0.95 is the usual choice.
Like discounted returns, it is computed backwards in one pass, and it resets at the end of each
episode. The critic is trained to predict A_t + V(s_t), which is the λ-return.

## PPO's clipped objective

On-policy gradients are only valid for data from the current policy. To use a batch more than once, PPO
weights each advantage by the probability ratio between the new and the old policy,
r_t(θ) = π_θ(a_t | s_t) / π_old(a_t | s_t), and then limits it:

L(θ) = E[ min( r_t A_t, clip(r_t, 1 − ε, 1 + ε) A_t ) ]

With ε = 0.2, once an action's probability has grown by 20% (for a good action) or shrunk by 20% (for a
bad one), the clipped term takes over and its gradient is zero. Taking the minimum means the objective
never rewards moving further than that. The policy therefore changes in small, safe steps even though
we run 10 epochs of minibatch updates on every rollout. This is a simple stand-in for the trust region
of the earlier TRPO algorithm, and its simplicity is why PPO became the default policy-gradient method.

The full loss adds two terms: the critic's squared error, weighted by 0.5, and an optional entropy bonus
that rewards keeping the policy random. CartPole needs no entropy bonus, so `ent_coef` is 0.

## The code

```python title="rl_lab/ppo.py"
"""PPO from scratch: an actor-critic with GAE and the clipped surrogate objective."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


def layer(in_dim, out_dim, std=np.sqrt(2)):
    """Orthogonal init, as in the PPO paper's reference code."""
    lin = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(lin.weight, std)
    nn.init.constant_(lin.bias, 0.0)
    return lin


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.actor = nn.Sequential(layer(obs_dim, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(),
                                   layer(hidden, n_actions, std=0.01))
        self.critic = nn.Sequential(layer(obs_dim, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(),
                                    layer(hidden, 1, std=1.0))

    def dist(self, obs):
        return Categorical(logits=self.actor(obs))

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


def compute_gae(rewards, values, terminated, last_value, gamma, lam):
    """Generalised advantage estimates and the critic's targets for one rollout."""
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(n)):
        next_value = last_value if t == n - 1 else values[t + 1]
        not_done = 1.0 - terminated[t]
        delta = rewards[t] + gamma * next_value * not_done - values[t]   # one-step TD error
        gae = delta + gamma * lam * not_done * gae
        advantages[t] = gae
    return advantages, advantages + values


class PPOAgent:
    def __init__(self, obs_dim, n_actions, lr=3e-4, gamma=0.99, gae_lambda=0.95, n_steps=1024,
                 n_epochs=10, batch_size=64, clip_range=0.2, ent_coef=0.0, vf_coef=0.5,
                 max_grad_norm=0.5, seed=0):
        torch.manual_seed(seed)
        self.net = ActorCritic(obs_dim, n_actions)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)
        self.gamma, self.lam, self.n_steps, self.n_epochs = gamma, gae_lambda, n_steps, n_epochs
        self.batch_size, self.clip_range, self.ent_coef = batch_size, clip_range, ent_coef
        self.vf_coef, self.max_grad_norm = vf_coef, max_grad_norm
        self.rng = np.random.default_rng(seed)
        self.rollout = {k: [] for k in ("obs", "actions", "log_probs", "values", "rewards", "terminated")}
        self._last = None  # log-prob and value of the action act() just chose

    def act(self, obs, explore=True):
        obs_t = torch.as_tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            d = self.net.dist(obs_t)
            if not explore:
                return int(d.probs.argmax().item())
            action = d.sample()
            self._last = (d.log_prob(action).item(), self.net.value(obs_t).item())
        return int(action.item())

    def observe(self, obs, action, reward, next_obs, terminated, truncated):
        log_prob, value = self._last
        if truncated and not terminated:
            # Time limit, not failure: fold the value of where we stopped into the reward.
            with torch.no_grad():
                reward += self.gamma * self.net.value(torch.as_tensor(next_obs, dtype=torch.float32)).item()
        r = self.rollout
        r["obs"].append(obs); r["actions"].append(action); r["log_probs"].append(log_prob)
        r["values"].append(value); r["rewards"].append(reward)
        r["terminated"].append(float(terminated or truncated))  # the episode ends either way
        if len(r["obs"]) == self.n_steps:
            with torch.no_grad():
                last_value = self.net.value(torch.as_tensor(next_obs, dtype=torch.float32)).item()
            self.learn(last_value)
            self.rollout = {k: [] for k in self.rollout}

    def learn(self, last_value):
        r = self.rollout
        values = np.array(r["values"], dtype=np.float32)
        advantages, returns = compute_gae(np.array(r["rewards"], dtype=np.float32), values,
                                          np.array(r["terminated"], dtype=np.float32),
                                          last_value, self.gamma, self.lam)
        obs = torch.as_tensor(np.array(r["obs"]), dtype=torch.float32)
        actions = torch.as_tensor(r["actions"])
        old_log_probs = torch.as_tensor(r["log_probs"], dtype=torch.float32)
        advantages, returns = torch.as_tensor(advantages), torch.as_tensor(returns)
        stats = []
        for _ in range(self.n_epochs):
            for idx in np.array_split(self.rng.permutation(self.n_steps), self.n_steps // self.batch_size):
                d = self.net.dist(obs[idx])
                ratio = torch.exp(d.log_prob(actions[idx]) - old_log_probs[idx])
                adv = advantages[idx]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                policy_loss = -torch.min(ratio * adv,
                                         torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range) * adv).mean()
                value_loss = (self.net.value(obs[idx]) - returns[idx]).pow(2).mean()
                entropy = d.entropy().mean()
                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optimizer.step()
                stats.append(((ratio - 1).abs() > self.clip_range).float().mean().item())
        self.clip_fraction = float(np.mean(stats))
```

Walking through the parts:

- **`ActorCritic`** has two separate 64-unit tanh networks, one for action logits and one for the value.
  Orthogonal initialisation with a small scale (0.01) on the policy's last layer makes the initial policy
  close to uniform, so early exploration is even. These are the defaults of the reference implementation
  and of Stable-Baselines3, which you compare against in the next module.
- **`act`** samples an action and remembers its log-probability and the critic's value. PPO needs both
  for the update, and they must come from the policy that took the action.
- **`observe`** appends to a rollout buffer of 1,024 steps. It handles truncation the way
  Stable-Baselines3 does: when the time limit cuts an episode, it adds γ·V(next_obs) to the last reward,
  then marks the episode as ended. The bootstrap for that cut-off future is folded into the reward,
  so GAE can treat every episode end the same way.
- **`compute_gae`** runs backwards over the rollout. At the last step it bootstraps from `last_value`,
  the critic's value of the observation after the rollout, unless that step ended an episode.
- **`learn`** runs 10 epochs over shuffled minibatches of 64. Advantages are normalised per minibatch,
  gradients are clipped to a norm of 0.5, and Adam uses ε = 1e-5. It records the **clip fraction**:
  the share of samples whose ratio left [0.8, 1.2]. A value of a few percent means updates are
  meaningful but controlled; near zero means the policy barely moved, and above about 0.3 means the
  learning rate or epochs are too aggressive.

## Training

```python title="run_ppo.py"
"""PPO from scratch on CartPole-v1 through the shared loop."""
import gymnasium as gym
import torch

from rl_lab.loop import evaluate, train
from rl_lab.ppo import PPOAgent

torch.set_num_threads(1)
env = gym.make("CartPole-v1")
agent = PPOAgent(env.observation_space.shape[0], env.action_space.n, seed=0)
returns, _ = train(agent, env, total_steps=100_000, seed=0, log_every=20_000)
mean, std = evaluate(agent, "CartPole-v1", n_episodes=20)
print(f"PPO greedy evaluation over 20 episodes: {mean:.1f} +/- {std:.1f}  (last clip fraction {agent.clip_fraction:.3f})")
```

```bash title="terminal"
python run_ppo.py   # about two minutes on a laptop CPU
```

```text title="output"
step  20,000  episodes   211  mean return (last 20)   295.60
step  40,000  episodes   263  mean return (last 20)   405.10
step  60,000  episodes   303  mean return (last 20)   500.00
step  80,000  episodes   343  mean return (last 20)   500.00
step 100,000  episodes   383  mean return (last 20)   500.00
PPO greedy evaluation over 20 episodes: 500.0 +/- 0.0  (last clip fraction 0.038)
```

PPO reaches a training mean of 500 by 60,000 steps and stays there. Compare the two earlier methods on
the same loop: DQN reached a greedy 500 after 50,000 steps along a bumpy curve; REINFORCE needed
150,000 steps to get close. PPO's curve is smoother than both. The final clip fraction of about 4% says
the last updates were small and controlled.

The cost is compute: 10 epochs over every rollout mean about 160 gradient steps per 1,024 environment
steps, so PPO is slower per step than REINFORCE in wall-clock time. In real applications the environment
is usually the expensive part, and PPO is run with many environments in parallel.

## Pitfalls to avoid

- **Recomputing old log-probabilities after the update starts.** `old_log_probs` must be the values from
  `act`, frozen for the whole update. If you recompute them with the current network, every ratio is 1
  and the clip never acts.
- **Ignoring truncation.** Without the bootstrap at the time limit, the critic learns that good states
  near step 500 are worth little, and the advantages it produces are wrong.
- **Normalising advantages over the wrong set.** Normalise advantages, not returns, and never normalise
  the critic's targets with the same statistics.
- **Mixing up `explore`.** Evaluation uses the most probable action. Training must sample, or PPO's
  ratios and entropy are meaningless.

### Key takeaways

- An actor-critic replaces noisy returns with a learned value baseline and bootstrapped advantages.
- GAE blends TD and Monte Carlo advantages with λ; 0.95 is a strong default.
- PPO reuses each rollout for several epochs, and its clipped ratio keeps every update small.
- In the shared loop PPO is the most stable of the three deep agents on CartPole, at a higher compute cost per step.
