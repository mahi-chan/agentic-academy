---
title: "Deep Q-networks in PyTorch on CartPole"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Implement a replay buffer, a Q-network and a target network in PyTorch"
  - "Write the DQN update with the Huber loss and correct handling of terminated and truncated steps"
  - "Train DQN on CartPole-v1 through the shared loop and read its unstable learning curve"
resources:
  - title: "Reinforcement Learning (DQN) Tutorial"
    url: "https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html"
    type: documentation
    source: "PyTorch"
    note: "The official PyTorch DQN on CartPole-v1, which uses a soft target update instead of the hard copy used here."
  - title: "Playing Atari with Deep Reinforcement Learning"
    url: "https://arxiv.org/abs/1312.5602"
    type: paper
    source: "Mnih et al., 2013"
    note: "Algorithm 1 in the paper is the loop you implement in this lesson."
videos:
  - youtubeId: "t3fbETsIBCY"
    title: "Deep Q Learning w/ DQN - Reinforcement Learning p.5"
    channel: "sentdex"
    note: "A code-first walk-through of replay memory and the target model."
exercises:
  - title: "Double DQN"
    prompt: |
      Plain DQN takes the max over its own target network's estimates, which tends to overestimate
      Q values. Double DQN picks the next action with the online network and scores it with the
      target network. Change `learn()` to compute the Double DQN target, train on CartPole with seed
      0 for 50,000 steps, and compare the evaluation and the average predicted Q value at the end
      with plain DQN.
    hint: "next_actions = self.q(next_obs).argmax(dim=1, keepdim=True); next_q = self.target_q(next_obs).gather(1, next_actions).squeeze(1)."
    solution: |
      ```python
      class DoubleDQNAgent(DQNAgent):
          def learn(self):
              obs, actions, rewards, next_obs, terminated = self.buffer.sample(self.batch_size)
              with torch.no_grad():
                  next_actions = self.q(next_obs).argmax(dim=1, keepdim=True)        # choose with online net
                  next_q = self.target_q(next_obs).gather(1, next_actions).squeeze(1)  # score with target net
                  target = rewards + self.gamma * next_q * (1.0 - terminated)
              q_taken = self.q(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
              loss = F.smooth_l1_loss(q_taken, target)
              self.optimizer.zero_grad()
              loss.backward()
              nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
              self.optimizer.step()
              return loss.item()
      ```

      Measure the average Q by running the online network on a batch from the buffer:
      `agent.q(agent.buffer.sample(1000)[0]).max(dim=1).values.mean()`. The discounted value of a
      CartPole state is at most 1 / (1 - 0.99) = 100, because each step pays 1. In our seed-0 run
      both agents evaluated at 500, and the average max Q was 82.8 for plain DQN and 79.2 for
      Double DQN: lower, as the method intends, but on one seed of an easy task the gap is small.
      Overestimation matters more with many actions and noisy rewards, as in Atari. Run three
      seeds before you claim that either variant learns faster here.
quiz:
  - question: "In learn(), why is the target multiplied by (1 - terminated) and not by (1 - done)?"
    options:
      - "They are the same thing"
      - "Only a real termination has zero future value; a step truncated by the 500-step limit must still bootstrap"
      - "To make training faster"
    answer: 1
    explanation: "CartPole truncates at 500 steps while the pole is still up. Treating that as terminal teaches the agent that its best states are worth nothing, which is exactly backwards."
  - question: "What does gather(1, actions.unsqueeze(1)) do in the DQN update?"
    options:
      - "Picks, from the network's output row for each state, the Q value of the action that was actually taken"
      - "Averages Q over actions"
      - "Samples a random action"
    answer: 0
    explanation: "The network outputs one value per action. The loss only concerns the action in the stored transition, so we select that column."
  - question: "The training curve climbs to about 244, drops to about 135 and then reaches about 465. What is the best explanation?"
    options:
      - "A bug in the environment"
      - "DQN learning is unstable: as the buffer fills with good episodes the Q estimates shift, and performance can collapse and recover"
      - "Epsilon increased in the middle"
    answer: 1
    explanation: "Non-monotonic curves are normal for DQN. It is one reason to evaluate the final agent separately and to look at several seeds."
---

You now know why a neural network needs replay and a target network to learn Q values. In this lesson
you write `rl_lab/dqn.py`: a small multilayer perceptron, a replay buffer, and a `DQNAgent` that plugs
into the same `train` loop as the tabular agents. Then you train it on CartPole-v1 until it balances
the pole for the full 500 steps.

## The pieces

**The network.** `mlp(4, 2)` maps CartPole's four observation values to two Q values, one for "push
left" and one for "push right". Two hidden layers of 128 ReLU units are plenty. The same helper will
build the policy network for REINFORCE in module 5.

**The replay buffer.** Five pre-allocated NumPy arrays, written in a circle. When the buffer is full,
new transitions overwrite the oldest. `sample` draws a random batch of indices and returns PyTorch
tensors. Pre-allocating arrays is much faster than a Python list of tuples, and it fixes the memory
cost up front: 50,000 transitions of 4 floats is tiny.

Notice what is stored: `terminated`, not `truncated` and not `done`. The update needs to know whether
the next state has a future, and a time-limit truncation does. The CartPole time limit is 500 steps,
so a good agent ends almost every episode by truncation. If you stored `done`, every successful
episode would teach the agent that its best state is worth zero.

**The agent.** `act` is ε-greedy over the network's outputs; ε decays from 1.0 to 0.02 over the
first 8,000 steps. `observe` stores the transition, trains every 4 steps once the buffer holds 1,000
transitions, and copies the online network into the target network every 250 steps.

## The code

```python title="rl_lab/dqn.py"
"""Deep Q-network: Q-learning with a neural network, a replay buffer and a target network."""
import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rl_lab.tabular import linear_schedule


def mlp(in_dim, out_dim, hidden=128):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, out_dim))


class ReplayBuffer:
    """A fixed-size circular buffer of transitions, sampled uniformly at random."""

    def __init__(self, capacity, obs_dim, seed=0):
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.capacity, self.size, self.pos = capacity, 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.pos
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.terminated[i] = next_obs, terminated
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return (torch.as_tensor(self.obs[idx]), torch.as_tensor(self.actions[idx]),
                torch.as_tensor(self.rewards[idx]), torch.as_tensor(self.next_obs[idx]),
                torch.as_tensor(self.terminated[idx]))


class DQNAgent:
    def __init__(self, obs_dim, n_actions, lr=1e-3, gamma=0.99, buffer_size=50_000,
                 batch_size=64, learning_starts=1_000, train_every=4, gradient_steps=1,
                 target_every=250, hidden=128, eps_start=1.0, eps_end=0.02, eps_steps=8_000, seed=0):
        torch.manual_seed(seed)
        self.q = mlp(obs_dim, n_actions, hidden)
        self.target_q = copy.deepcopy(self.q)  # a frozen copy for the TD target
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size, obs_dim, seed)
        self.n_actions, self.gamma, self.batch_size = n_actions, gamma, batch_size
        self.learning_starts, self.train_every, self.target_every = learning_starts, train_every, target_every
        self.gradient_steps = gradient_steps
        self.eps_start, self.eps_end, self.eps_steps = eps_start, eps_end, eps_steps
        self.rng = np.random.default_rng(seed)
        self.steps = 0

    @property
    def epsilon(self):
        return linear_schedule(self.eps_start, self.eps_end, self.eps_steps, self.steps)

    def act(self, obs, explore=True):
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        with torch.no_grad():
            q_values = self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(q_values.argmax(dim=1).item())

    def observe(self, obs, action, reward, next_obs, terminated, truncated):
        self.buffer.add(obs, action, reward, next_obs, terminated)  # truncated is not stored: we bootstrap
        self.steps += 1
        if self.steps >= self.learning_starts and self.steps % self.train_every == 0:
            for _ in range(self.gradient_steps):
                self.learn()
        if self.steps % self.target_every == 0:
            self.target_q.load_state_dict(self.q.state_dict())

    def learn(self):
        obs, actions, rewards, next_obs, terminated = self.buffer.sample(self.batch_size)
        with torch.no_grad():
            next_q = self.target_q(next_obs).max(dim=1).values
            target = rewards + self.gamma * next_q * (1.0 - terminated)
        q_taken = self.q(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q_taken, target)  # Huber loss: robust to large TD errors
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.optimizer.step()
        return loss.item()
```

The update in `learn` line by line:

1. Sample 64 transitions.
2. Under `torch.no_grad()`, compute the target with the **target** network:
   r + γ · max Q_target(s') · (1 − terminated). No gradient flows into the target.
3. Run the online network on the states and `gather` the Q value of the action actually taken.
4. Huber loss between the two, backpropagate, clip the gradient norm to 10, step Adam.

`gradient_steps` lets you do several updates per training call; it stays 1 here, but it is how
libraries such as Stable-Baselines3 trade wall-clock time against sample efficiency.

## Training

```python title="run_dqn.py"
"""DQN on CartPole-v1 through the shared loop."""
import gymnasium as gym
import torch

from rl_lab.dqn import DQNAgent
from rl_lab.loop import evaluate, train

torch.set_num_threads(1)  # small networks run faster on one CPU thread
env = gym.make("CartPole-v1")
agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, seed=0)
returns, _ = train(agent, env, total_steps=50_000, seed=0, log_every=10_000)
mean, std = evaluate(agent, "CartPole-v1", n_episodes=20)
print(f"DQN greedy evaluation over 20 episodes: {mean:.1f} +/- {std:.1f}")
```

```bash title="terminal"
python run_dqn.py   # under a minute on a laptop CPU
```

```text title="output"
step  10,000  episodes   171  mean return (last 20)   244.00
step  20,000  episodes   241  mean return (last 20)   134.65
step  30,000  episodes   315  mean return (last 20)   161.30
step  40,000  episodes   343  mean return (last 20)   344.75
step  50,000  episodes   365  mean return (last 20)   465.35
DQN greedy evaluation over 20 episodes: 500.0 +/- 0.0
```

`torch.set_num_threads(1)` is worth knowing. For networks this small, PyTorch's thread pool costs more
than it saves; one thread is usually faster on a CPU.

## Reading the learning curve

The curve is not a smooth climb. After 10,000 steps the agent already averages about 244, then falls
to about 135 by 20,000 steps, wanders, and finishes near 465. This is typical of DQN and it is worth
understanding why:

- Early on the buffer is full of short, random episodes. Once the agent improves, new transitions
  come from long episodes in states it rarely saw before, and the Q estimates for those states are
  still poor. Performance can drop while the network catches up.
- The target network jumps every 250 steps. Each jump changes the regression problem a little.
- ε reaches its final 0.02 at step 8,000; a 2% chance of a random push is enough to end some episodes
  early, so training returns sit below what the greedy policy achieves.

The greedy evaluation over 20 fresh episodes is 500.0 with no spread: every episode lasted the full
500 steps. That is the maximum CartPole allows.

## Things that break DQN

When DQN does not learn, check these before touching the architecture:

- **`done` instead of `terminated`** in the target. The symptom is an agent that improves and then
  gets worse as it starts reaching the time limit.
- **Missing `torch.no_grad()`** around the target, which turns the update into a different, and
  unstable, objective.
- **Learning rate and target interval.** The tuning for this lesson was done by trying a handful of
  settings. Training on every step with a learning rate of 5e-4 and a 500-step target interval stayed
  well below 500 after 50,000 steps on seed 0. Training every 4 steps with 1e-3 and a 250-step interval,
  as above, reached it. Small changes matter.
- **Seeds.** With the settings above, seeds 0, 1 and 2 evaluate at 500, 500 and 489, but seed 3
  reached only about 290 in 50,000 steps. A single good run is not evidence that a configuration
  works. Module 6 builds the habit of training several seeds.
- **Observation scale.** CartPole's values are small and centred, so no normalisation is needed.
  For environments with large or very different scales, normalise observations first.

### Key takeaways

- DQN is Q-learning with a network, a replay buffer and a periodically copied target network.
- Store `terminated`, not `done`: truncated steps must still bootstrap.
- The `DQNAgent` fits the same `act`/`observe` interface, so the shared loop trains it unchanged.
- On CartPole it reaches 500 within 50,000 steps on most seeds, along a bumpy learning curve.
