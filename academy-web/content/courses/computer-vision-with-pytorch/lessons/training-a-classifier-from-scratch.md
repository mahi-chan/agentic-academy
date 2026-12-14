---
title: "Training a classifier from scratch"
type: handsOn
estimatedMinutes: 80
objectives:
  - "Build a small residual CNN and write a clean training and evaluation loop"
  - "Use mixed precision, a learning-rate schedule and checkpointing correctly"
  - "Read training curves to tell underfitting from overfitting"
resources:
  - title: "Automatic Mixed Precision examples"
    url: "https://docs.pytorch.org/docs/2.15/notes/amp_examples.html"
    type: documentation
    source: "PyTorch"
    note: "The official pattern for autocast and GradScaler."
  - title: "A Recipe for Training Neural Networks"
    url: "https://karpathy.github.io/2019/04/25/recipe/"
    type: article
    source: "Andrej Karpathy"
    note: "Practical habits for getting a network to train: overfit one batch first, then regularise."
exercises:
  - title: "Overfit one batch"
    prompt: |
      Before a full run, prove the model and loop can learn. Take a single batch of 32
      training images, and train on only that batch for 200 steps with augmentation
      turned off. Report the final loss and accuracy on that batch. What would it mean
      if the loss did not fall close to zero?
    hint: "Grab one batch with next(iter(loader)) and reuse it in a loop. Build the loader with eval_tf so the batch is not augmented."
    solution: |
      ```python
      x, y = next(iter(val_loader))  # deterministic transforms
      x, y = x[:32].to(device), y[:32].to(device)
      model = SmallResNet(num_classes=37).to(device)
      opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
      for step in range(200):
          loss = F.cross_entropy(model(x), y)
          opt.zero_grad(); loss.backward(); opt.step()
      print(loss.item(), (model(x).argmax(1) == y).float().mean().item())
      ```
      The loss should fall below 0.05 and accuracy reach 1.0. If it does not, there is a
      bug: labels misaligned with images, a missing `zero_grad`, a learning rate far off,
      or a broken model. No amount of tuning fixes a model that cannot memorise 32 images.
quiz:
  - question: "Why does the loop call model.train() before training and model.eval() before validation?"
    options:
      - "It switches the model between CPU and GPU"
      - "It changes how batch norm and dropout behave"
      - "It turns gradient computation on and off"
    answer: 1
    explanation: "train() and eval() set the mode of layers like batch norm and dropout. Gradient tracking is controlled separately by torch.no_grad() or torch.inference_mode()."
  - question: "Training accuracy is 99% and validation accuracy is 45% and falling. What is happening?"
    options:
      - "Underfitting: the model is too small"
      - "Overfitting: the model memorises training images and stops generalising"
      - "The learning rate is too low"
    answer: 1
    explanation: "A widening gap with falling validation accuracy is the signature of overfitting. The next lesson's remedy is transfer learning plus augmentation."
---

You now have a data pipeline and a mental model of convolutional networks. In this
lesson you build a small residual network, train it from random initialisation on
Oxford-IIIT Pet, and write the training loop you will reuse for the rest of the course.
The goal is not a great score: 37 breeds from 3,000 images is hard without
pretraining, and you should expect roughly 30 to 50% validation accuracy. The goal is a
loop you trust, and a baseline that makes module 3's jump obvious.

## The model

```python title="model.py"
import torch.nn as nn

class Block(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out),
        )
        self.skip = nn.Identity() if stride == 1 and c_in == c_out else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))

class SmallResNet(nn.Module):
    def __init__(self, num_classes=37, widths=(32, 64, 128, 256)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, 2, 1, bias=False),
                                  nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        layers, c = [], widths[0]
        for w in widths:
            layers += [Block(c, w, stride=2), Block(w, w, stride=1)]
            c = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.2), nn.Linear(c, num_classes))

    def forward(self, x):
        return self.head(self.features(self.stem(x)))
```

Each stage halves the resolution and widens the channels, so a 224-pixel input ends
as a 7 x 7 x 256 feature map before global pooling. Convolutions followed by batch
norm drop their bias, because batch norm's shift does the same job. The model has
about 2.8 million parameters.

## The training loop

```python title="train.py"
import torch, torch.nn.functional as F
from data import make_loaders
from model import SmallResNet

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
train_loader, val_loader, _, classes = make_loaders(batch_size=64)
model = SmallResNet(num_classes=len(classes)).to(device).to(memory_format=torch.channels_last)

epochs = 30
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * len(train_loader))
use_amp = device == "cuda"

def run_epoch(loader, train):
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=0.1 if train else 0.0)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            loss_sum += loss.item() * y.numel()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()
    return loss_sum / total, correct / total

best = 0.0
for epoch in range(epochs):
    tr_loss, tr_acc = run_epoch(train_loader, train=True)
    va_loss, va_acc = run_epoch(val_loader, train=False)
    print(f"{epoch:02d} train {tr_loss:.3f}/{tr_acc:.3f}  val {va_loss:.3f}/{va_acc:.3f}")
    if va_acc > best:
        best = va_acc
        torch.save({"model": model.state_dict(), "epoch": epoch, "val_acc": va_acc,
                    "classes": classes}, "scratch_best.pt")
print("best val acc", best)
```

What each choice is doing:

- **AdamW with weight decay** is a robust default optimiser. Weight decay of 0.05
  regularises the weights without the coupling problems of L2 inside Adam.
- **OneCycleLR** warms the learning rate up, then anneals it to almost zero. It is
  stepped once per batch, which is why `total_steps` is epochs times batches.
- **bfloat16 autocast** runs matrix multiplications and convolutions in half
  precision on GPUs that support it (Ampere and newer), roughly doubling speed and
  halving activation memory. Unlike float16, bfloat16 has the same exponent range as
  float32, so it needs no `GradScaler`. On an older GPU, use `dtype=torch.float16`
  together with `torch.amp.GradScaler("cuda")` as shown in the AMP examples page.
- **`channels_last`** memory format lets cuDNN pick faster convolution kernels on
  tensor-core GPUs. It changes layout, not results.
- **Label smoothing 0.1** on training loss stops the model becoming overconfident.
  Validation loss is computed without it so numbers are comparable across runs.
- **Checkpoint on best validation accuracy**, and save the class names with the
  weights. A checkpoint you cannot map back to labels is useless six weeks later.

## Reading the curves

Plot training and validation loss and accuracy per epoch. Three patterns cover most
runs:

- **Both losses high and flat:** underfitting or a bug. Run the overfit-one-batch
  exercise first, then try a higher learning rate or longer training.
- **Training loss falls, validation loss falls then rises:** overfitting. The best
  checkpoint is before the turn. Remedies are more data, stronger augmentation,
  regularisation, or, most effectively, starting from a pretrained network.
- **Validation loss noisy and jumping:** the validation set may be tiny, the learning
  rate too high, or batch norm misbehaving because `model.eval()` was skipped.

From scratch on this dataset you will see the second pattern. That is the honest
baseline: write the best validation accuracy in your experiment log. In module 3 the
same loop, with a pretrained backbone swapped in, will roughly double it.

## Logging that saves you later

Print less, record more. Write each epoch's metrics, the learning rate and the elapsed
time to a CSV or an experiment tracker, so curves can be redrawn and compared across
runs without retraining.

## Reproducibility habits

Seed `torch`, keep the validation split fixed, log the exact command and git commit
with each run, and record the library versions. Full determinism on GPUs costs speed
(`torch.use_deterministic_algorithms(True)`), so most teams accept small run-to-run
noise and compare runs by the mean of two or three seeds when a decision is close.

### Key takeaways

- Prove the loop can overfit one batch before you train for real.
- Use AdamW, a one-cycle or cosine schedule, bfloat16 autocast and channels-last.
- Checkpoint on validation accuracy, and save class names with the weights.
- Training from scratch on 3,000 images overfits; that is the baseline to beat.
