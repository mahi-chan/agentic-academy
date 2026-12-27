---
title: "From tables to function approximation"
type: concept
estimatedMinutes: 45
objectives:
  - "Explain why tabular methods fail on continuous states like CartPole's"
  - "Describe semi-gradient TD learning with a parametric Q function"
  - "Explain the deadly triad and why bootstrapping with a network chases a moving target"
  - "Show how experience replay and a target network address these problems"
resources:
  - title: "Playing Atari with Deep Reinforcement Learning"
    url: "https://arxiv.org/abs/1312.5602"
    type: paper
    source: "Mnih et al., 2013"
    note: "The paper that introduced DQN, experience replay with a convolutional Q-network, and learning from pixels."
  - title: "Spinning Up in Deep RL"
    url: "https://spinningup.openai.com/en/latest/"
    type: documentation
    source: "OpenAI"
    note: "Its key-concepts and algorithm pages explain Q-learning with function approximation in the same notation."
videos:
  - youtubeId: "UoPei5o4fps"
    title: "RL Course by David Silver - Lecture 6: Value Function Approximation"
    channel: "Google DeepMind"
    note: "Linear and neural value functions, semi-gradient TD, and why DQN needed replay and fixed targets."
exercises:
  - title: "How big would the table be?"
    prompt: |
      Suppose you discretise CartPole's four observation values into bins: cart position and pole
      angle into 20 bins each, and the two velocities into 20 bins each. How many states does the
      table have, and how many Q values with two actions? If an agent sees 50,000 transitions, what
      fraction of the table can it have visited at most? Then explain in two sentences why a neural
      network can do better with the same 50,000 transitions.
    hint: "Multiply the bin counts. A transition visits one state-action pair."
    solution: |
      20^4 = 160,000 states and 320,000 Q values. With 50,000 transitions the agent touches at most
      50,000 pairs, under 16% of the table, and in practice far fewer because it revisits the same
      region again and again; most entries are never updated even once.

      A network shares parameters across states, so a lesson learned in one state changes the
      values of similar states too. It generalises from the states it has seen to the
      neighbouring states it has not, which a table cannot do.

      ```python
      states = 20 ** 4
      print(states, 2 * states, f"{50_000 / (2 * states):.1%}")
      ```
quiz:
  - question: "What are the three ingredients of the deadly triad?"
    options:
      - "Function approximation, bootstrapping and off-policy learning"
      - "Large networks, small batches and high learning rates"
      - "Exploration, discounting and rewards"
    answer: 0
    explanation: "Any two are usually fine. Together, as in Q-learning with a neural network, value estimates can diverge. DQN's replay buffer and target network are practical defences."
  - question: "In the demo, why does Q(s, a) climb to about 140 without a target network?"
    options:
      - "The reward is 140"
      - "Each update that raises Q(s) also raises Q(s') for the similar next state, which raises the target, so the estimate chases itself"
      - "The learning rate is negative"
    answer: 1
    explanation: "With shared parameters, s and s' are coupled. A target computed from the network that is being trained moves every time the network moves."
  - question: "Why does DQN sample random minibatches from a replay buffer instead of learning from each step in order?"
    options:
      - "It needs less memory"
      - "Consecutive steps are highly correlated; random samples from many past episodes look more like the independent data gradient descent expects, and each transition is reused"
      - "It makes the agent explore more"
    answer: 1
    explanation: "Training on a stream of almost identical, consecutive states makes the network overfit to the current part of the state space and forget the rest."
---

Your tabular agents solved FrozenLake and Taxi because every state had its own row in a table. CartPole
breaks that. Its state is four real numbers, so the number of distinct states is infinite and the
agent almost never sees exactly the same one twice. This lesson explains how to replace the table with
a function, why doing so naively is unstable, and the two tricks that made deep Q-learning work. The
next lesson turns them into code.

## Why tables fail

You could discretise: chop each of CartPole's four values into bins and treat each combination of bins
as a state. With 20 bins per value that is 160,000 states and 320,000 Q values. Two problems appear.

- **Most of the table is never visited.** 50,000 steps of experience touch a small fraction of it,
  and the unvisited entries stay at their initial value.
- **Nothing is shared.** Two states one bin apart are completely unrelated in a table. Learning that
  a pole leaning 10 degrees left is bad tells the table nothing about 9 degrees.

What we want is **generalisation**: a lesson learned in one state should change the values of similar
states. That is exactly what a parametric function does.

## Q functions with parameters

Replace the table with a function Q(s, a; θ) with parameters θ. It could be linear in hand-made
features, but in practice it is a neural network that takes the observation and outputs one Q value per
action. Two actions in CartPole means two outputs, so one forward pass scores every action.

Learning becomes regression. For a transition (s, a, r, s'), form the same target as Q-learning:

y = r + γ (1 − terminated) · max_{a'} Q(s', a'; θ)

and take a gradient step on the squared error (Q(s, a; θ) − y)². The target depends on θ too, but we
treat it as a constant and do not differentiate through it. This is **semi-gradient** TD learning. It
is not true gradient descent on any fixed loss, which is part of why it can misbehave.

## The deadly triad

Sutton and Barto name three ingredients that, combined, can make value estimates diverge:

1. **Function approximation**: updating one state changes others.
2. **Bootstrapping**: targets are built from the agent's own estimates.
3. **Off-policy learning**: the data come from a different policy than the one being evaluated.

Q-learning with a neural network has all three. Here is the problem in miniature. One transition,
reward 1, from a state s to a very similar state s'. We train the network to match its own target and
watch both.

```python title="demo_moving_target.py"
"""Why DQN needs a target network: a semi-gradient TD update moves its own target."""
import copy

import torch

from rl_lab.dqn import mlp

torch.manual_seed(0)
s = torch.tensor([[0.00, 0.00, 0.02, 0.00]])       # a CartPole-like state
s_next = torch.tensor([[0.00, 0.05, 0.02, -0.05]])  # the very similar state one step later
reward, gamma = 1.0, 0.99

for use_target_net in (False, True):
    q = mlp(4, 2)
    frozen = copy.deepcopy(q)  # a snapshot that does not change while we train q
    optimizer = torch.optim.SGD(q.parameters(), lr=0.05)
    print(f"target network: {use_target_net}")
    for step in range(1, 31):
        with torch.no_grad():  # semi-gradient: no gradient flows through the target
            bootstrap_net = frozen if use_target_net else q
            target = reward + gamma * bootstrap_net(s_next).max()
        loss = (q(s)[0, 0] - target) ** 2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 10 == 0:
            print(f"  update {step:>2}: Q(s, a) = {q(s)[0, 0].item():6.3f}   target = {target.item():6.3f}")
```

```text title="output"
target network: False
  update 10: Q(s, a) = 36.587   target = 20.346
  update 20: Q(s, a) = 139.690   target = 140.991
  update 30: Q(s, a) = 140.216   target = 140.242
target network: True
  update 10: Q(s, a) =  0.990   target =  1.001
  update 20: Q(s, a) =  1.001   target =  1.001
  update 30: Q(s, a) =  1.001   target =  1.001
```

Without a target network, every step that raises Q(s, a) also raises Q(s', ·), because s and s' are
almost the same input to the network. The target rises, the next step chases it, and the estimate
races from about 0 to 140 before it settles. Here it stops because a single repeated transition has a
fixed point; with real data, the same feedback can blow up or oscillate. With a frozen copy computing
the target, the target stays at 1.001 and the estimate converges to it in a few updates. A real
agent then refreshes the copy every few hundred steps, so the target still improves, but in
controlled jumps instead of a continuous chase.

## The two DQN tricks

DeepMind's DQN, which learned dozens of Atari games from pixels in 2013 to 2015, added two components
to Q-learning with a network. Both target the instabilities above.

**Experience replay.** Store every transition in a large buffer and train on random minibatches drawn
from it. Consecutive steps of an episode are nearly identical; training on them in order is like
fitting a regression on one cluster of points at a time, and the network forgets what it learned
elsewhere. Random samples from many past episodes are far less correlated. Replay also reuses each
transition many times, which makes learning more sample-efficient. Because Q-learning is off-policy,
learning from old transitions collected by an older, more exploratory policy is valid.

**A target network.** Keep a second copy of the network, θ⁻, and compute targets with it:
y = r + γ (1 − terminated) · max_{a'} Q(s', a'; θ⁻). Copy θ into θ⁻ every N steps (a hard update),
or blend a small fraction of θ into θ⁻ every step (a soft update; the PyTorch DQN tutorial uses this
with τ = 0.005). Between copies, the regression problem holds still.

Two smaller choices complete the recipe. The **Huber loss** (`smooth_l1_loss` in PyTorch) is quadratic
for small errors and linear for large ones, so a single surprising transition cannot produce a huge
gradient. And **gradient clipping** caps the size of each update for the same reason.

## What function approximation costs you

Tabular Q-learning provably converges. DQN does not come with that guarantee, and in practice its
learning curves are bumpy: performance can rise, collapse and recover. You will see that in the next
lesson. Results also vary between random seeds much more than in the tabular case, which is why
module 6 trains every agent with several seeds before comparing anything. Later improvements, such as
Double DQN (using the online network to choose the next action and the target network to score it,
which reduces overestimation), prioritised replay and dueling networks, each fix part of the
instability. Many research codebases include some of them; this course keeps the original recipe so every line is visible.

### Key takeaways

- Continuous states need a function that generalises; a neural network maps an observation to one Q value per action.
- Semi-gradient TD treats the bootstrapped target as fixed, but with a shared network the target moves anyway.
- Function approximation, bootstrapping and off-policy learning together form the deadly triad.
- Experience replay decorrelates and reuses data; a target network holds the regression target still between updates.
