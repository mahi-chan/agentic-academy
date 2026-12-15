---
title: "Fine-tuning pretrained backbones"
type: handsOn
estimatedMinutes: 75
objectives:
  - "Load a pretrained torchvision model with the matching preprocessing"
  - "Replace the classification head and fine-tune in two phases"
  - "Use per-layer learning rates and compare against the scratch baseline"
resources:
  - title: "torchvision models and pre-trained weights"
    url: "https://docs.pytorch.org/vision/stable/models.html"
    type: documentation
    source: "PyTorch"
    note: "Lists every architecture, its weights enums, accuracy and the preprocessing each expects."
  - title: "How transferable are features in deep neural networks?"
    url: "https://arxiv.org/abs/1411.1792"
    type: paper
    source: "Yosinski et al., 2014"
    note: "Shows that early layers learn general features and later layers task-specific ones."
exercises:
  - title: "Linear probe versus full fine-tune"
    prompt: |
      Train two versions of the ResNet-50 pet classifier for the same number of epochs:
      (a) a linear probe, where only the new head trains, and (b) the two-phase full
      fine-tune from this lesson. Record validation accuracy and time per epoch for both.
      Which would you choose if you had to retrain every night on a laptop GPU?
    hint: "For the linear probe, keep requires_grad False on the backbone for the whole run and pass only model.fc.parameters() to the optimiser."
    solution: |
      A linear probe on ImageNet ResNet-50 features typically reaches the high 80s on
      Oxford-IIIT Pet within a few epochs, and each epoch is fast because no backbone
      gradients are computed. The full fine-tune usually gains a few more points but
      costs roughly two to three times the time per epoch and more memory. For a nightly
      retrain on a small GPU, the linear probe is often the better trade, and you can
      cache the backbone features once to make it faster still.
quiz:
  - question: "Why should you use weights.transforms() (or the same resize, crop and normalisation) with a pretrained model?"
    options:
      - "It downloads the weights faster"
      - "The network learned on inputs prepared that way; different statistics shift every activation"
      - "It is required by the DataLoader"
    answer: 1
    explanation: "Pretrained filters expect the same scale and normalisation as during pretraining. A mismatch silently costs accuracy."
  - question: "Why train the new head alone for an epoch or two before unfreezing the backbone?"
    options:
      - "A randomly initialised head sends large, noisy gradients that can damage good pretrained features"
      - "PyTorch does not allow training all layers at once"
      - "It makes the model smaller"
    answer: 0
    explanation: "Warming up the head first means the backbone, once unfrozen, receives sensible gradients and its features are adjusted rather than scrambled."
  - question: "Why does the backbone get a smaller learning rate than the head?"
    options:
      - "The backbone has fewer parameters"
      - "Pretrained weights are already good and need small adjustments; the head is learning from zero"
      - "Large learning rates are not allowed for convolutions"
    answer: 1
    explanation: "Discriminative learning rates preserve general features while letting the task-specific head move quickly."
videos:
  - youtubeId: "WUazOtlti0g"
    title: "Lecture 11: Training Neural Networks II"
    channel: "Michigan Online"
---

Training from scratch gave you an honest but weak baseline. Now you will start from a
network that has already learned to see, using weights trained on ImageNet's 1.28
million images, and adapt it to pet breeds. This is how most real computer-vision
projects begin, and on this dataset it turns a 40% model into a 90% model in a
fraction of the time.

## Why transfer works

A network trained on ImageNet learns edge and colour detectors in its first layers,
textures and parts in the middle, and object-level features at the end. The early
features are useful for almost any photograph. The late ones are tuned to ImageNet's
1,000 classes, but still describe "furry, pointed ears, long snout" in ways that
transfer to breeds. You keep all of that and replace only the final classifier.

The further your images are from everyday photographs (X-rays, satellite tiles,
microscopy), the more of the network you will need to retrain, and the more data
you need. Pets are close to ImageNet, so transfer is easy here.

## Choosing a backbone

torchvision exposes each architecture with a weights enum. `ResNet50_Weights.DEFAULT`
currently points at `IMAGENET1K_V2`, trained with a modern recipe, and the enum also
carries the preprocessing it expects: resize to 232, centre-crop 224, ImageNet mean and
standard deviation. Good defaults for a single GPU:

- **ResNet-50**: 25 million parameters, well understood, fast. The course default.
- **ConvNeXt-Tiny**: similar cost, usually a few points more accurate.
- **EfficientNet / MobileNetV3**: smaller and faster, for edge devices.
- **ViT-B/16**: strong with enough data and compute; heavier at 224 pixels.

## Swapping the head

```python title="finetune.py"
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights
from data import make_loaders

device = "cuda" if torch.cuda.is_available() else "cpu"
weights = ResNet50_Weights.DEFAULT
print(weights.transforms())  # resize 232, crop 224, ImageNet mean/std

train_loader, val_loader, _, classes = make_loaders(batch_size=64)
model = resnet50(weights=weights)
model.fc = nn.Linear(model.fc.in_features, len(classes))  # 2048 -> 37
model = model.to(device).to(memory_format=torch.channels_last)

def set_backbone_trainable(flag):
    for name, p in model.named_parameters():
        if not name.startswith("fc."):
            p.requires_grad = flag

def evaluate():
    model.eval(); correct = total = 0
    with torch.inference_mode():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                correct += (model(x).argmax(1) == y).sum().item()
            total += y.numel()
    return correct / total

def train(epochs, opt, sched):
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = F.cross_entropy(model(x), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        print(epoch, "val acc", round(evaluate(), 4))

# Phase 1: head only
set_backbone_trainable(False)
opt = torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=2 * len(train_loader))
train(2, opt, sched)

# Phase 2: everything, with smaller learning rates for earlier layers
set_backbone_trainable(True)
groups = [
    {"params": [p for n, p in model.named_parameters() if n.startswith(("conv1", "bn1", "layer1", "layer2"))], "lr": 1e-5},
    {"params": [p for n, p in model.named_parameters() if n.startswith(("layer3", "layer4"))], "lr": 1e-4},
    {"params": model.fc.parameters(), "lr": 1e-3},
]
opt = torch.optim.AdamW(groups, weight_decay=0.05)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-5, 1e-4, 1e-3], total_steps=8 * len(train_loader))
train(8, opt, sched)
torch.save({"model": model.state_dict(), "classes": classes, "arch": "resnet50"}, "pets_resnet50.pt")
```

The preprocessing in `data.py` (resize 256, crop 224, ImageNet statistics) is close
enough to the weights' own recipe that you can keep it; print `weights.transforms()`
and match it exactly if you want every last fraction of a point.

## Why two phases and three learning rates

The new `fc` layer starts random. If you unfreeze everything immediately, its large
early gradients flow back into the backbone and scramble features that took ImageNet
to learn. Training the head alone for two epochs settles it. Then everything trains,
but with **discriminative learning rates**: early layers, which hold the most general
features, move at 1e-5; late layers at 1e-4; the head at 1e-3. `OneCycleLR` accepts a
list of maximum rates, one per parameter group.

## Batch norm during fine-tuning

With batch sizes of 32 or more, letting batch norm update its statistics on the new
data is fine and usually helps. With small batches (common in detection), keep the
pretrained statistics by putting the batch norm layers in eval mode, or use the
frozen batch norm that torchvision's detection models apply by default.

## What to expect and record

On Oxford-IIIT Pet, phase 1 alone typically reaches around 85 to 90% validation
accuracy, and phase 2 adds a few points beyond that. Write the number next to your
scratch baseline in the experiment log, with the time per epoch. The capstone asks
for at least 85% top-1 on the official test split, measured once, at the end, with
the checkpoint chosen on validation.

## Common mistakes

- Forgetting to replace `fc`, so the model predicts 1,000 ImageNet classes.
- Passing all parameters to phase 1's optimiser while they are frozen: harmless, but
  weight decay will still not apply to frozen weights, so be explicit.
- Calling `set_backbone_trainable(True)` but reusing the phase 1 optimiser, which
  only knows about the head.
- Evaluating with training transforms, which understates accuracy.

### Key takeaways

- Start from pretrained weights and match their preprocessing.
- Replace the head, train it alone briefly, then unfreeze with lower rates for earlier layers.
- A linear probe is a cheap, strong baseline; full fine-tuning adds a few points.
- Expect a large jump over the scratch model, and record both in your log.
