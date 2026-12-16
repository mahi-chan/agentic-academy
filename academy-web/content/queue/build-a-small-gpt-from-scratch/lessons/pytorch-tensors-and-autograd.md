---
title: "PyTorch tensors, autograd and gradient descent"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Create and combine tensors, and predict the shape of matrix products and broadcasts"
  - "Use autograd to compute gradients and explain why they must be reset"
  - "Write a gradient-descent loop by hand, then with nn.Module and an optimizer"
resources:
  - title: "Learn the Basics (PyTorch tutorials)"
    url: "https://docs.pytorch.org/tutorials/beginner/basics/intro.html"
    type: documentation
    source: "PyTorch"
    note: "Tensors, autograd, nn.Module and optimisation, the four pieces used in this lesson."
  - title: "A Gentle Introduction to torch.autograd"
    url: "https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html"
    type: documentation
    source: "PyTorch"
    note: "How the computation graph is recorded and what backward() does."
videos:
  - youtubeId: "VMj-3S1tku0"
    title: "The spelled-out intro to neural networks and backpropagation: building micrograd"
    channel: "Andrej Karpathy"
quiz:
  - question: "What happens if you call loss.backward() twice without resetting the gradients?"
    options:
      - "PyTorch raises an error every time"
      - "The new gradients are added to the old ones in .grad"
      - "The second call replaces the first"
    answer: 1
    explanation: "PyTorch accumulates gradients. That is why training loops call optimizer.zero_grad() or set .grad to None before each backward pass."
  - question: "Why is the parameter update wrapped in torch.no_grad()?"
    options:
      - "To make the update itself not part of the graph that autograd differentiates"
      - "To turn off the GPU"
      - "To stop the loss from changing"
    answer: 0
    explanation: "The update is bookkeeping, not part of the model's computation. Recording it would make later gradients wrong and waste memory."
exercises:
  - title: "Too fast, too slow"
    prompt: |
      In part 3 of `autograd_demo.py`, try learning rates of 0.01, 0.1, 0.9 and 1.1. For each,
      note the loss after 200 steps. What happens at 1.1, and why?
    hint: "Each step moves the parameters by lr times the gradient. What if that step overshoots the minimum by more than it started away from it?"
    solution: |
      At 0.01 the loss is still 0.0995 after 200 steps and w has only reached about 1.49; at
      0.1 and at 0.9 it converges to w ≈ 2.00, b ≈ 1.00 and a loss of 0.0105, and 0.9 gets
      there in far fewer steps. At 1.1 the slope overshoots further on every step, so the loss
      grows without limit (about 10^31 after 200 steps) and soon becomes inf or nan. The learning rate is the most important setting in training, and
      in module 5 you schedule it instead of keeping it fixed.
---

A GPT is a big function with many adjustable numbers, its **parameters**. Training means
nudging those numbers so the loss goes down. PyTorch gives you the two tools that make
this practical: **tensors**, which hold the numbers and do fast maths on them, and
**autograd**, which works out how the loss changes when each parameter changes. This
lesson covers just enough of both to train every model in the course.

## Tensors

A tensor is an n-dimensional array, like a NumPy array, that can also live on a GPU and
remember how it was computed. The three things you do with tensors most are:

- **Reshape** them with `.view()` or `.reshape()`. The data stays the same; only the
  shape changes.
- **Multiply matrices** with `@`. A `(2, 3)` tensor times a `(3, 4)` tensor gives `(2, 4)`.
  With more dimensions, `@` multiplies the last two and treats the rest as a batch, which
  is how attention processes every sequence and every head at once.
- **Broadcast**: when you add a `(3,)` tensor to a `(2, 3)` tensor, PyTorch repeats the
  smaller one along the missing dimension. Broadcasting is convenient and also the source
  of many silent bugs, so print shapes whenever you are unsure.

## Autograd

Mark a tensor with `requires_grad=True` and PyTorch records every operation that uses it.
When you call `.backward()` on a single number computed from it, PyTorch walks that record
backwards, applying the chain rule, and stores the derivative in `.grad`.

The video for this lesson builds this machinery from scratch in plain Python, a library
called micrograd, in about 100 lines. You do not need to build it, but watching the first
hour removes any mystery about what `.backward()` does. Everything in a GPT, however
large, is differentiated by the same chain rule.

## Gradient descent by hand

The demo below fits a straight line to noisy points, first with raw tensors, then with
PyTorch's building blocks. Read part 3 closely, because the GPT training loop in module 5
has exactly the same five steps: predict, compute the loss, backward, update, reset.

```python title="autograd_demo.py"
"""Tensors, autograd and one hand-made gradient-descent loop."""
import torch

# 1. Tensors: shapes, broadcasting and matrix multiplication
a = torch.arange(6.0).view(2, 3)          # [[0, 1, 2], [3, 4, 5]]
b = torch.ones(3, 4)
print("a @ b has shape", tuple((a @ b).shape))
print("a + row vector:\n", a + torch.tensor([10.0, 20.0, 30.0]))

# 2. Autograd: PyTorch records the operations and computes derivatives for you
w = torch.tensor(3.0, requires_grad=True)
loss = (2 * w - 4) ** 2                    # d(loss)/dw = 4 * (2w - 4) = 8 at w = 3
loss.backward()
print("gradient at w=3:", w.grad.item())

# 3. Gradient descent: fit y = 2x + 1 from noisy points
torch.manual_seed(0)
x = torch.linspace(-1, 1, 100)
y = 2 * x + 1 + 0.1 * torch.randn(100)
w = torch.zeros(1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)
lr = 0.1
for step in range(201):
    pred = w * x + b
    loss = ((pred - y) ** 2).mean()
    loss.backward()                        # fills w.grad and b.grad
    with torch.no_grad():                  # update without recording the update itself
        w -= lr * w.grad
        b -= lr * b.grad
    w.grad = None                          # gradients add up unless you reset them
    b.grad = None
    if step % 50 == 0:
        print(f"step {step:3d}  loss {loss.item():.4f}  w {w.item():.3f}  b {b.item():.3f}")

# 4. The same loop with nn.Module and an optimizer, the pattern used for the GPT
model = torch.nn.Linear(1, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.1)
for step in range(200):
    loss = ((model(x[:, None]).squeeze(1) - y) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
print(f"nn.Linear learned w {model.weight.item():.3f}  b {model.bias.item():.3f}")
```

```bash title="terminal"
uv run autograd_demo.py
```

```text title="output"
a @ b has shape (2, 4)
a + row vector:
 tensor([[10., 21., 32.],
        [13., 24., 35.]])
gradient at w=3: 8.0
step   0  loss 2.3780  w 0.136  b 0.201
step  50  loss 0.0117  w 1.945  b 1.004
step 100  loss 0.0105  w 1.998  b 1.004
step 150  loss 0.0105  w 2.000  b 1.004
step 200  loss 0.0105  w 2.000  b 1.004
nn.Linear learned w 2.000  b 1.004
```

The loop recovers the true slope 2 and intercept 1 from noisy data. The loss never
reaches zero, because the points have noise with variance 0.01, and no straight line can
explain noise.

Three details matter:

1. **The gradient at w = 3 is 8.** The loss is `(2w − 4)²`, whose derivative is
   `4(2w − 4)`, which is 8 at w = 3. Autograd got it right without being told the
   formula.
2. **Gradients accumulate.** Each `.backward()` adds to `.grad`. If you forget to reset,
   every step uses the sum of all past gradients and training goes wrong quickly.
3. **Updates happen under `torch.no_grad()`.** The update is not part of the model, so
   it must not be recorded.

## The same loop with nn.Module and an optimizer

Writing `w -= lr * w.grad` for every parameter does not scale to a model with 800,000
parameters in dozens of tensors. PyTorch packages the pieces:

- `nn.Module` holds parameters and defines `forward()`. `nn.Linear(1, 1)` is the line
  `y = wx + b` as a module. You can nest modules inside modules, and `.parameters()`
  finds every parameter at any depth.
- An optimizer such as `torch.optim.SGD` or `torch.optim.AdamW` does the update for every
  parameter it was given. `opt.zero_grad()` resets, and `opt.step()` updates.

Part 4 of the demo uses both and reaches the same answer. From now on, every model you
write is an `nn.Module`, and every loop calls `zero_grad`, `backward` and `step`.

## Where the GPT differs

The line has two parameters and a loss you could minimise with pencil and paper. The GPT
has hundreds of thousands, a loss that depends on them through many layers, and data too
large to use all at once. Three changes follow, and you meet each in the coming modules:

- The loss is cross-entropy on next-token predictions, not squared error.
- Each step uses a random batch, so the gradient is a noisy estimate. This is
  **stochastic** gradient descent.
- The optimizer is AdamW, which keeps a running average of each parameter's gradient and
  its size, and so copes with parameters that need very different step sizes.

In the next lesson you put these together for the first time and train a bigram model on
Shakespeare.
