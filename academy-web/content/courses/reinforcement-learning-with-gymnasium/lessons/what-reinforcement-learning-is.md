---
title: "What reinforcement learning is: agents, MDPs and returns"
type: concept
estimatedMinutes: 40
objectives:
  - "Describe the agent-environment loop and how reinforcement learning differs from supervised learning"
  - "Write down a Markov decision process: states, actions, transitions, rewards and a discount"
  - "Compute discounted returns by hand and explain why the discount matters"
  - "Tell a terminated episode from a truncated one"
resources:
  - title: "Spinning Up in Deep RL: Part 1, key concepts"
    url: "https://spinningup.openai.com/en/latest/"
    type: documentation
    source: "OpenAI"
    note: "A compact reference for the vocabulary used in this lesson: policies, trajectories, returns and value functions."
  - title: "Handling Time Limits"
    url: "https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/"
    type: documentation
    source: "Gymnasium"
    note: "Why terminated and truncated are separate flags, and what each means for learning."
videos:
  - youtubeId: "2pWv7GOvuf0"
    title: "RL Course by David Silver - Lecture 1: Introduction to Reinforcement Learning"
    channel: "Google DeepMind"
    note: "The classic first lecture. Watch the parts on the reward hypothesis, agent state and the Markov property."
exercises:
  - title: "Returns by hand"
    prompt: |
      An episode gives rewards [0, 0, 0, 1] and then terminates. Compute the return from the first
      step for gamma = 1.0, 0.9 and 0.5. Then imagine a second route to the same goal that takes
      eight steps instead of four. Which discount values make the agent prefer the short route, and why?
    hint: "G_0 = r_0 + gamma * r_1 + gamma^2 * r_2 + gamma^3 * r_3."
    solution: |
      With the reward only at the last of four steps, G_0 = gamma^3: 1.0, 0.729 and 0.125.
      The eight-step route gives gamma^7: 1.0, 0.478 and 0.0078. With gamma = 1 both routes are
      worth exactly 1, so the agent has no reason to hurry. Any gamma below 1 makes the short
      route worth more, and the smaller gamma is, the stronger the preference.

      ```python
      def discounted_return(rewards, gamma):
          return sum(gamma ** t * r for t, r in enumerate(rewards))

      for gamma in (1.0, 0.9, 0.5):
          print(gamma, discounted_return([0, 0, 0, 1], gamma), discounted_return([0] * 7 + [1], gamma))
      ```
quiz:
  - question: "What makes reinforcement learning different from supervised learning?"
    options:
      - "It uses neural networks"
      - "The learner is never told the correct action; it gets a reward signal and its own actions decide what data it sees next"
      - "It only works on games"
    answer: 1
    explanation: "In supervised learning every example comes with a label. An RL agent only sees rewards, often delayed, and the data it collects depends on how it behaves, which is why exploration matters."
  - question: "CartPole stops an episode after 500 steps even if the pole is still up. What should the agent learn from that last step?"
    options:
      - "That the state is terminal, so its value is zero"
      - "Nothing; drop the step"
      - "That the episode was truncated by a time limit, so the state still has future value and the target should bootstrap from it"
    answer: 2
    explanation: "A time limit is not part of the task. Treating it as a terminal state teaches the agent that balancing well leads to zero future reward. Gymnasium reports it as truncated=True for exactly this reason."
  - question: "With gamma = 0.99, roughly how far ahead does the agent care about rewards?"
    options:
      - "About 1 step"
      - "About 100 steps, since 1 / (1 - gamma) = 100"
      - "Forever, equally"
    answer: 1
    explanation: "1 / (1 - gamma) is the effective horizon. Rewards much further away than that are discounted towards zero."
---

Reinforcement learning (RL) is learning by doing. An agent takes an action, the world responds,
and a number called the reward says how good that moment was. Nobody tells the agent which action
was right. It has to work that out from rewards that may arrive many steps later. This one idea
covers a robot learning to walk, a program learning Go, a system choosing which notification to
send, and the last stage of training many chat models.

This lesson gives you the vocabulary and the maths you need for the rest of the course. Every
algorithm you build later, from a lookup table to PPO, is an answer to the same problem set up here.

## The agent-environment loop

Everything in RL happens in a loop:

1. The environment is in some **state** and shows the agent an **observation** of it.
2. The agent picks an **action**.
3. The environment moves to a new state and returns a **reward** and the next observation.
4. Repeat until the episode ends.

The agent's behaviour is its **policy**, written π(a | s): the probability of choosing action a in
state s. A deterministic policy simply maps each state to one action. The agent's goal is to find a
policy that collects as much reward as possible over time, not just on the next step.

Compare that with supervised learning. A classifier sees an image and is told the label. An RL
agent sees a state and is told nothing about which action was best; it only gets a reward for the
action it actually took. Worse, its choices decide which states it visits next, so the data it learns
from depends on how it behaves. Two problems follow from this, and they shape every algorithm in
the course:

- **Credit assignment.** If a game is lost at move 80, which of the 80 moves were to blame?
- **Exploration.** If the agent always repeats what has worked so far, it may never discover
  something better.

## Markov decision processes

To reason about the loop we model it as a **Markov decision process** (MDP), made of five parts:

| Part | Symbol | FrozenLake example |
|---|---|---|
| States | S | the 16 tiles of a 4x4 frozen lake |
| Actions | A | left, down, right, up |
| Transitions | P(s' \| s, a) | ice is slippery: you move the way you meant only a third of the time |
| Rewards | R(s, a, s') | 1 for reaching the goal tile, 0 otherwise |
| Discount | γ | 0.99 |

The word **Markov** means the next state depends only on the current state and action, not on the
history of how you got there. That is what lets an agent decide well by looking only at where it is
now. When the observation does not contain everything that matters, the problem is partially
observed. A single CartPole frame without the velocities would be one example; real CartPole gives
you positions and velocities, so it is Markov.

Episodes either **terminate**, because the task reached a natural end (the agent fell in a hole,
reached the goal, dropped the pole), or are **truncated**, because something outside the task cut
them short, usually a time limit. The difference looks small and matters a lot. A terminated state
has no future, so its value is zero. A truncated state still has a future; we just stopped watching.
Gymnasium, the library used in this course, returns the two as separate flags, and you will use
both correctly in every agent you write.

## Returns and discounting

The quantity the agent maximises is the **return**, the sum of rewards from time t onward,
discounted by γ (gamma) between 0 and 1:

G_t = r_t + γ r_{t+1} + γ² r_{t+2} + ... = r_t + γ G_{t+1}

The last form, a reward plus the discounted return of the next step, is the most important equation
in RL. Almost every method you will meet is a way of estimating it.

A worked example: an episode gives rewards [0, 0, 0, 1] and ends. With γ = 0.9, the return from
the first step is 0 + 0.9·0 + 0.81·0 + 0.729·1 = 0.729. From the last step it is 1. Computing
returns backwards, one step at a time, is how you will code it:

```python
def discounted_returns(rewards, gamma):
    returns, running = [], 0.0
    for r in reversed(rewards):
        running = r + gamma * running
        returns.append(running)
    return returns[::-1]

print(discounted_returns([0, 0, 0, 1], 0.9))  # about [0.729, 0.81, 0.9, 1.0]
```

Why discount at all? Three reasons. Mathematically, it keeps the sum finite in tasks that never
end. Practically, it makes the agent prefer reaching a goal sooner: a reward four steps away is
worth more than the same reward eight steps away. And it reflects uncertainty: the far future is
harder to predict. A useful rule of thumb is that γ looks about 1 / (1 − γ) steps ahead, so
γ = 0.99 is roughly a 100-step horizon and γ = 0.9 roughly 10 steps. Pick γ to match how far apart
an action and its consequences are in your task.

## Values: how good is a state?

If you knew how much return to expect from each state, choosing actions would be easy. That is
what **value functions** give you:

- The **state value** V^π(s) is the expected return starting in s and following policy π.
- The **action value** Q^π(s, a) is the expected return after taking action a in s, then following π.

The best possible values are written V* and Q*. If you have Q*, the optimal policy is simply "in
each state, take the action with the largest Q*". Module 2 computes V* exactly for FrozenLake, and
modules 3 and 4 learn Q from experience. Modules 5 and 6 take a different route and learn the
policy directly, using values only to reduce noise.

## Where RL fits, and where it does not

RL is the right tool when decisions affect what happens next and you can try things many times,
usually in a simulator: games, robot control, resource scheduling, chip placement, and tuning
language models against a reward model. It is often the wrong tool when you have labelled data and
each decision stands alone; then supervised learning is simpler and more sample-efficient. Even
CartPole, the easiest control task in this course, needs tens of thousands of steps of practice.

## What you will build

Across the course you build one package, `rl_lab`, and a handful of scripts that use it. Every agent
in it has the same two methods:

- `act(obs, explore=True)` returns an action,
- `observe(obs, action, reward, next_obs, terminated, truncated)` hands the agent one step of
  experience.

One shared `train` loop and one shared `evaluate` function run every agent, from a random baseline
to PPO, so the comparison in the last module is fair. The next lesson installs Gymnasium and writes
that loop.

### Key takeaways

- An RL agent learns a policy from rewards for its own actions; it is never shown the right answer.
- An MDP is states, actions, transitions, rewards and a discount; Markov means the present state is enough.
- The return G_t = r_t + γ G_{t+1} is what agents maximise; γ sets how far ahead they look.
- Terminated means no future; truncated means a future you stopped watching. Learning must treat them differently.
