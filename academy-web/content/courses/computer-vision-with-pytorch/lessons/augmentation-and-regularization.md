---
title: "Augmentation and regularization that pay off"
type: handsOn
estimatedMinutes: 65
objectives:
  - "Add automatic augmentation, MixUp, CutMix and random erasing with transforms v2"
  - "Combine weight decay, label smoothing and early stopping without over-regularizing"
  - "Run a controlled ablation and decide which changes to keep"
resources:
  - title: "How to use CutMix and MixUp"
    url: "https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_cutmix_mixup.html"
    type: documentation
    source: "PyTorch"
    note: "Shows the batch-level and collate-function patterns used in this lesson."
  - title: "TrivialAugment: Tuning-free Yet State-of-the-Art Data Augmentation"
    url: "https://arxiv.org/abs/2103.10158"
    type: paper
    source: "Muller and Hutter, 2021"
    note: "Why one random op at a random strength works as well as searched policies."
exercises:
  - title: "Ablate one change at a time"
    prompt: |
      Starting from the two-phase ResNet-50 fine-tune, run four experiments with the same
      seed and epochs: (1) baseline, (2) plus TrivialAugmentWide, (3) plus CutMix/MixUp,
      (4) both. Put validation accuracy and final training loss in a table. Which
      changes would you keep, and how would you check that a 0.5-point difference is real?
    hint: "Change one flag per run. Training loss with MixUp is not comparable to training loss without it, because the targets are soft."
    solution: |
      Typical outcome on a short fine-tune: TrivialAugment helps a little or not at all,
      CutMix/MixUp helps when training for more epochs and can hurt in a very short run,
      and both together need the longest schedule. A 0.5-point gap on about 550
      validation images is within noise (one image is about 0.18 points). Re-run the
      leading configurations with two more seeds and compare the means before deciding.
quiz:
  - question: "After CutMix or MixUp, what do the labels look like?"
    options:
      - "Integer class indices, unchanged"
      - "Soft probability vectors that mix the two source images' classes"
      - "Bounding boxes"
    answer: 1
    explanation: "Both transforms blend two images and blend their one-hot labels in the same proportion. cross_entropy accepts these probability targets directly."
  - question: "Why can heavy augmentation make a short fine-tuning run worse?"
    options:
      - "The model needs more epochs to fit a harder, more varied training distribution"
      - "Augmentation changes the validation set"
      - "Augmentation removes the pretrained weights"
    answer: 0
    explanation: "Regularization trades fit for generalization. With few epochs the model may not have time to fit the harder task, so it underfits."
  - question: "Which signal should early stopping watch?"
    options:
      - "Training loss"
      - "Validation accuracy or validation loss"
      - "Test accuracy"
    answer: 1
    explanation: "Training loss always falls. The test split is held out until the end; using it to stop would leak it into model selection."
---

Your fine-tuned ResNet-50 already does well. This lesson is about the last few
points, and more importantly about robustness: a model that has only seen tidy,
centred pets will stumble on a dark, cropped, half-hidden one. Augmentation and
regularization teach invariances the dataset does not show often enough. The catch is
that each technique costs training time and can hurt if misapplied, so you will add
them one at a time and measure.

## Three levels of augmentation

**Geometric and photometric basics** are already in `train_tf`: random resized crop,
horizontal flip and colour jitter. They are cheap and almost always help. Be careful
with transforms that change meaning: vertical flips are wrong for pets (and for street
scenes), and heavy colour changes are wrong if colour is the signal (ripe versus unripe
fruit).

**Automatic augmentation policies** apply random operations from a fixed menu
(rotate, shear, posterize, equalize, and so on). `v2.RandAugment` takes a number of
operations and a magnitude to tune. `v2.TrivialAugmentWide` picks one random operation
at a random strength per image and needs no tuning, which makes it the easiest to try.

**Batch-level mixing** combines images. MixUp blends two whole images pixel by pixel.
CutMix pastes a rectangle from one image into another. Both mix the labels in the same
proportion. They are strong regularizers for classifiers trained for many epochs, and
they reduce overconfidence.

**Random erasing** blanks a random rectangle after normalization, simulating
occlusion. It works on tensors, so it goes after `Normalize`.

## The augmented pipeline

```python title="augment.py"
import torch
from torch.utils.data import DataLoader, default_collate
from torchvision.transforms import v2

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
NUM_CLASSES = 37

strong_train_tf = v2.Compose([
    v2.ToImage(),
    v2.RandomResizedCrop(224, scale=(0.35, 1.0), antialias=True),
    v2.RandomHorizontalFlip(),
    v2.TrivialAugmentWide(),                # works on uint8 images, so before ToDtype
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
    v2.RandomErasing(p=0.25),               # on normalized tensors
])

mix = v2.RandomChoice([v2.CutMix(num_classes=NUM_CLASSES),
                       v2.MixUp(num_classes=NUM_CLASSES, alpha=0.2)])

def mixing_collate(batch):
    return mix(*default_collate(batch))

def make_mixing_loader(train_set, batch_size=64, workers=4):
    return DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True,
                      num_workers=workers, pin_memory=True, persistent_workers=workers > 0,
                      collate_fn=mixing_collate)
```

Two details matter. `TrivialAugmentWide` sits before `ToDtype` because several of its
operations (posterize, equalize) are defined for integer images. And mixing happens in
the collate function, inside worker processes, because it needs a whole batch.

With mixing on, labels arrive as tensors of shape `(batch, 37)` that sum to 1.
`F.cross_entropy(logits, y)` accepts these probability targets as they are, so the
training loop does not change. Your accuracy line does: `logits.argmax(1) == y` no
longer works on soft labels, so compute training accuracy against `y.argmax(1)` or
simply skip it for mixed batches and rely on validation accuracy.

## Regularization knobs and how they interact

- **Weight decay** (0.01 to 0.1 with AdamW) keeps weights small. Exclude biases and
  normalization parameters if you want to be precise; the gain is usually small.
- **Label smoothing** (0.1) is partly redundant with MixUp and CutMix, which already
  produce soft targets. When mixing is on, try smoothing at 0 and 0.1 and keep the
  better.
- **Dropout** before the final layer (0.1 to 0.3) helps small heads; pretrained
  backbones rarely need more.
- **Early stopping**: keep the best checkpoint by validation accuracy and stop after,
  say, five epochs without improvement. It costs nothing and prevents the most common
  overfitting failure.

Stack too many of these and the model underfits: training accuracy stalls well below
validation-level performance you saw before. Regularization should be added until
validation stops improving, not until every option is on.

## Running a fair ablation

Change one thing per run, keep the seed, split, epochs and learning rates fixed, and
log a table. Read the results with the size of your validation set in mind: with about
550 validation images, one image is 0.18 percentage points, so differences below about
one point need repeated seeds before you believe them. Prefer the simpler setup when
two are tied; every augmentation is something you have to maintain.

## Test-time augmentation

At inference you can average predictions over the original image and its horizontal
flip. It often buys a fraction of a point for twice the compute. Report it separately
from the single-pass number, and remember the capstone's latency budget: on CPU, two
passes may not fit.

### Key takeaways

- Add augmentation in layers: basics, an automatic policy, then batch mixing.
- Mind ordering: integer-image ops before ToDtype, random erasing after Normalize.
- MixUp and CutMix produce soft labels that cross_entropy accepts directly.
- Ablate one change at a time and respect the noise floor of your validation set.
