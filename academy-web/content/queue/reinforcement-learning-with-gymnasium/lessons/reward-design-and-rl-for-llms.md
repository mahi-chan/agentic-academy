---
title: "Reward design, reward hacking and RL for language models"
type: concept
estimatedMinutes: 55
objectives:
  - "Explain sparse rewards, reward shaping and why potential-based shaping keeps the optimal policy"
  - "Recognise reward hacking and specification gaming, and how to catch them in evaluation"
  - "Describe how RLHF uses a reward model, PPO and a KL penalty to fine-tune a language model"
  - "Explain GRPO's group-relative advantages and why it needs no critic"
resources:
  - title: "Specification gaming: the flip side of AI ingenuity"
    url: "https://deepmind.google/blog/specification-gaming-the-flip-side-of-ai-ingenuity/"
    type: article
    source: "Google DeepMind, Krakovna et al., 2020"
    note: "Examples of agents satisfying the letter of a reward and missing its intent, and why it happens."
  - title: "Training language models to follow instructions with human feedback"
    url: "https://arxiv.org/abs/2203.02155"
    type: paper
    source: "Ouyang et al., 2022"
    note: "The InstructGPT paper: supervised fine-tuning, a reward model from human rankings, then PPO."
  - title: "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models"
    url: "https://arxiv.org/abs/2402.03300"
    type: paper
    source: "Shao et al., 2024"
    note: "Introduces GRPO, the PPO variant without a value network used for many reasoning models since."
videos:
  - youtubeId: "2MBJOuVq380"
    title: "Reinforcement Learning from Human Feedback: From Zero to chatGPT"
    channel: "Hugging Face"
    note: "The RLHF pipeline end to end: preference data, reward model and PPO fine-tuning."
  - youtubeId: "XeUB4h1OO1g"
    title: "GRPO - Group Relative Policy Optimization  - How DeepSeek trains reasoning models"
    channel: "Luis Serrano Academy"
    note: "A clear walk-through of group-relative advantages and how GRPO differs from PPO."
exercises:
  - title: "Shaping gone wrong"
    prompt: |
      Write a wrapper that pays a bonus for speed on every step, reward + 100 * |velocity|, which
      is not potential-based. Train `DQNAgent` on MountainCar-v0 with it for 100,000 steps
      (eps_steps=30,000, seed 0), using a 1,000-step time limit so the agent has room to exploit
      the bonus. Evaluate on the unshaped environment with the same limit. What did the agent
      learn, and why?
    hint: "gym.make(\"MountainCar-v0\", max_episode_steps=1_000) sets the limit; pass max_episode_steps=1_000 to evaluate() as well."
    solution: |
      ```python title="naive_shaping.py"
      import gymnasium as gym
      import torch

      from rl_lab.dqn import DQNAgent
      from rl_lab.loop import evaluate, train

      torch.set_num_threads(1)


      class SpeedBonus(gym.Wrapper):
          """A naive shaping: pay for speed on every step. Not potential-based."""

          def step(self, action):
              obs, reward, terminated, truncated, info = self.env.step(action)
              return obs, reward + 100.0 * abs(obs[1]), terminated, truncated, info


      env = SpeedBonus(gym.make("MountainCar-v0", max_episode_steps=1_000))
      agent = DQNAgent(2, 3, eps_steps=30_000, seed=0)
      returns, ends = train(agent, env, total_steps=100_000, seed=0)
      print(f"training episodes: {len(returns)}  (an episode that never reaches the flag lasts 1,000 steps)")
      mean, std = evaluate(agent, "MountainCar-v0", n_episodes=20, max_episode_steps=1_000)
      print(f"true greedy return with a 1,000-step limit: {mean:.1f} +/- {std:.1f}")
      ```

      ```text title="output"
      training episodes: 274  (an episode that never reaches the flag lasts 1,000 steps)
      true greedy return with a 1,000-step limit: -1000.0 +/- 0.0
      ```

      The agent learned to swing back and forth forever. Every step at speed pays up to about 7,
      while reaching the flag ends the episode and with it the stream of bonuses. So the best
      policy for the shaped reward is to never finish, and the true return is -1,000, worse than
      the unshaped agent's -200 with a 200-step limit. This is reward hacking in miniature: the
      agent did exactly what the reward said. A potential-based bonus cannot do this: whatever path
      the agent takes, its discounted bonuses add up to about -phi(start), a fixed amount, so
      circling to collect them earns nothing extra.
quiz:
  - question: "Why does potential-based shaping, F = gamma * phi(s') - phi(s), not change the optimal policy?"
    options:
      - "Because the bonuses telescope: over any trajectory they sum to a term that depends only on the start state, so every policy's return shifts by the same amount from that state"
      - "Because phi is always zero"
      - "Because it is only applied during evaluation"
    answer: 0
    explanation: "Summing gamma^t (gamma phi(s_{t+1}) - phi(s_t)) leaves -phi(s_0) (plus a vanishing end term). Rankings between policies are unchanged, so the optimum is too, while learning gets a denser signal."
  - question: "In RLHF, what is the KL penalty against the reference model for?"
    options:
      - "It speeds up generation"
      - "It keeps the fine-tuned model close to the original so it cannot drift into text that exploits weaknesses of the reward model"
      - "It replaces the reward model"
    answer: 1
    explanation: "The reward model is an imperfect learned proxy. Without the penalty, PPO finds outputs that score highly but read badly, which is reward hacking against the reward model."
  - question: "How does GRPO estimate advantages without a value network?"
    options:
      - "It samples several answers to the same prompt and scores each one against the group's mean and standard deviation"
      - "It uses the reward of the best answer"
      - "It uses Monte Carlo returns from previous prompts"
    answer: 0
    explanation: "The group acts as the baseline. Answers better than their siblings are pushed up, worse ones down, and a prompt where all answers score the same gives no signal."
---

Every agent in this course maximised exactly the reward it was given. That sounds like a feature, and
it is also the main way RL goes wrong in practice. This lesson is about the reward itself: how to make
a sparse reward learnable without changing what the agent should do, how agents exploit badly designed
rewards, and how the same ideas, at a much larger scale, are used to fine-tune language models.

## Sparse rewards and shaping

MountainCar-v0 is a car in a valley whose engine is too weak to drive straight up the hill. It must rock
back and forth to build momentum. Every step costs -1 and the episode ends at the flag or after 200
steps. Until the agent happens to reach the flag, every episode returns exactly -200, so there is
nothing to learn from: all actions look equally bad. A random agent almost never reaches the flag, so
DQN with ε-greedy exploration never gets a useful signal.

**Reward shaping** adds an extra reward to guide learning. The danger is that the extra reward changes
which behaviour is optimal. Ng, Harada and Russell (1999) showed a safe form: pick any **potential**
function φ(s) and add

F(s, s') = γ φ(s') − φ(s)

to every reward. Along a trajectory these bonuses telescope: their discounted sum is −φ(s₀) plus a term
that vanishes at the end of the episode. Every policy's return from a given start state shifts by the
same amount, so the ranking of policies, and therefore the optimal policy, is unchanged. Only the
learning signal gets denser. For a terminal state the potential must be 0, which the wrapper handles.

```python title="rl_lab/wrappers.py"
"""Reward shaping as a Gymnasium wrapper, so the agent code never changes."""
import gymnasium as gym


class PotentialShaping(gym.Wrapper):
    """Adds F = gamma * phi(s') - phi(s) to every reward (Ng, Harada and Russell, 1999).

    Shaping of this form changes how fast an agent learns, not which policy is optimal.
    The info dict keeps the original reward, so evaluation can report the true return.
    """

    def __init__(self, env, potential, gamma=0.99):
        super().__init__(env)
        self.potential, self.gamma = potential, gamma
        self._phi = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._phi = self.potential(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        phi_next = 0.0 if terminated else self.potential(obs)  # a terminal state has potential 0
        info["true_reward"] = reward
        shaped = reward + self.gamma * phi_next - self._phi
        self._phi = phi_next
        return obs, shaped, terminated, truncated, info


def mountain_car_energy(obs):
    """Potential for MountainCar: grows with height and speed, both of which lead to the flag."""
    position, velocity = obs
    return 10.0 * (abs(velocity) * 10 + (position + 0.5))
```

As a wrapper, shaping needs no change to any agent. The potential here grows with speed and with
height, both of which lead towards the flag. The wrapper also records the original reward in `info`, and
the evaluation runs on the plain environment, so the number reported is the true task score.

```python title="run_shaping.py"
"""DQN on MountainCar-v0 with and without potential-based shaping, scored on the true reward."""
import gymnasium as gym
import torch

from rl_lab.dqn import DQNAgent
from rl_lab.loop import evaluate, train
from rl_lab.wrappers import PotentialShaping, mountain_car_energy

torch.set_num_threads(1)
for shaped in (False, True):
    env = gym.make("MountainCar-v0")
    if shaped:
        env = PotentialShaping(env, mountain_car_energy, gamma=0.99)
    agent = DQNAgent(2, 3, eps_steps=30_000, seed=0)
    train(agent, env, total_steps=100_000, seed=0)
    mean, std = evaluate(agent, "MountainCar-v0", n_episodes=20)  # unshaped env: the true task
    print(f"shaping={shaped!s:<5}  true greedy return {mean:7.1f} +/- {std:.1f}")
```

```bash title="terminal"
python run_shaping.py   # about two minutes
```

```text title="output"
shaping=False  true greedy return  -200.0 +/- 0.0
shaping=True   true greedy return  -164.6 +/- 1.0
```

Without shaping, DQN never reaches the flag in 100,000 steps: its greedy policy scores -200, the
minimum. With the potential-based bonus it learns to rock the car and reach the flag in about 165 steps.
The shaped agent was scored on the *unshaped* environment, so this is a real improvement on the real task.

## Reward hacking

If the shaping term is not potential-based, the agent may find that the bonus is worth more than the
task. The exercise for this lesson pays a bonus for speed on every step. The agent learns to swing back
and forth forever, collecting speed bonuses, and never reaches the flag, because reaching it would end
the stream of bonuses. It did exactly what the reward said.

This is **specification gaming**, or reward hacking, and it is not limited to toy problems. DeepMind's
list of examples includes a boat-racing agent that circled to hit the same reward targets instead of
finishing the race, and a robot arm rewarded for the height of a block's bottom face that flipped the
block over instead of stacking it. The defences are practical:

- **Evaluate on the true objective.** Keep shaped rewards and bonuses out of the reported metric.
- **Watch the agent.** Render episodes, or read samples. Many hacks are obvious to a person and
  invisible in a return curve.
- **Prefer potential-based shaping**, or no shaping and better exploration.
- **Constrain the policy.** Limit how far it can move from known-good behaviour, as the KL penalty
  below does for language models.

## RL for language models: RLHF

A chat model is a policy: the state is the prompt plus the text so far, an action is the next token,
and an episode is one response. Pre-training on web text and supervised fine-tuning on example answers
teach the model to imitate. **Reinforcement learning from human feedback** (RLHF) then optimises for
what people prefer, which is hard to write down as a rule.

The pipeline described in the InstructGPT paper has three stages:

1. **Supervised fine-tuning** on human-written example responses.
2. **A reward model**: people rank several responses to the same prompt, and a model is trained to give
   preferred responses a higher score. It turns a whole response into one number.
3. **PPO** fine-tunes the language model to maximise the reward model's score, with a penalty on the KL
   divergence between the new model and the supervised model. Per response, the reward becomes
   roughly r_RM − β · log(π_θ / π_ref).

Everything from module 5 applies: a policy, sampled actions, advantages, the clipped ratio, a critic.
The KL term exists because the reward model is a learned and imperfect proxy. Without it, PPO finds
responses that score highly and read badly, which is reward hacking against the reward model. The scale
is very different: the policy has billions of parameters, an episode is hundreds of tokens, and the
critic is often another large model. Methods such as DPO skip the explicit RL loop and optimise
directly on preference pairs, but PPO-style RL remains in wide use, particularly where the reward can
be checked automatically.

## GRPO: a critic-free PPO

Training a value network as large as the policy is expensive. **Group Relative Policy Optimization**
(GRPO), introduced with DeepSeekMath in 2024 and used to train several reasoning models since, drops the
critic. For each prompt it samples a group of answers, scores each one, and uses the group as the
baseline: an answer's advantage is its reward minus the group mean, divided by the group's standard
deviation. The rest is PPO's clipped objective with a KL penalty to a reference model.

```python title="demo_grpo.py"
"""GRPO's group-relative advantage: score several answers to one prompt against each other."""
import numpy as np

# Eight sampled answers to the same maths prompt, graded 1 if the final answer is right.
rewards = np.array([1, 0, 0, 1, 0, 0, 0, 1], dtype=float)
advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
print("rewards:   ", rewards)
print("advantages:", np.round(advantages, 2))

# If every answer is right (or every answer is wrong), there is nothing to learn from this prompt.
same = np.ones(8)
print("all right: ", np.round((same - same.mean()) / (same.std() + 1e-8), 2))
```

```text title="output"
rewards:    [1. 0. 0. 1. 0. 0. 0. 1.]
advantages: [ 1.29 -0.77 -0.77  1.29 -0.77 -0.77 -0.77  1.29]
all right:  [0. 0. 0. 0. 0. 0. 0. 0.]
```

The three correct answers get a positive advantage and the five wrong ones a negative advantage; every
token of an answer shares its answer's advantage. If every answer is right, or every answer is wrong, all
advantages are zero and the prompt teaches nothing, which is why training sets for GRPO are filtered for
problems the model solves sometimes but not always. Where the reward is a checker, such as a unit test
or a known numeric answer, this is often called RL with verifiable rewards. Reward hacking still applies:
a weak checker invites answers that pass the checker without being right.

You now have every piece of that recipe in your own code: a policy with log-probabilities, advantages
with a baseline, a ratio and a clip. The capstone uses them on a harder environment.

### Key takeaways

- Sparse rewards can stall learning; potential-based shaping adds signal without changing the optimal policy.
- Any other bonus can be exploited. Agents maximise the reward you wrote, not the one you meant.
- Report the true objective, and look at what the agent actually does.
- RLHF is PPO on a language model against a learned reward, with a KL penalty to stay close to a reference.
- GRPO replaces PPO's critic with a group-relative baseline over several answers to the same prompt.
