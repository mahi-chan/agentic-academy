---
title: "Datasets, splits and transforms v2"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Load Oxford-IIIT Pet and create leak-free train, validation and test splits"
  - "Write separate training and evaluation pipelines with transforms v2"
  - "Tune DataLoader settings and visualise an augmented batch"
resources:
  - title: "torchvision: Transforming images, videos, boxes and more"
    url: "https://docs.pytorch.org/vision/stable/transforms.html"
    type: documentation
    source: "PyTorch"
    note: "Explains why v2 is recommended and how it handles boxes and masks."
exercises:
  - title: "Measure the input pipeline"
    prompt: |
      Time one full pass over the training loader with num_workers set to 0, 2, 4 and 8.
      Plot images per second against workers. Where does it stop improving on your
      machine, and why might it get slower again?
    hint: "Use time.perf_counter() around a loop that only iterates the loader, with no model."
    solution: |
      ```python
      import time
      for w in [0, 2, 4, 8]:
          loader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=w)
          t = time.perf_counter(); n = sum(x.shape[0] for x, _ in loader)
          print(w, round(n / (time.perf_counter() - t)), "img/s")
      ```
      Throughput rises until the CPU cores are busy, then flattens. Past the number of
      cores, extra workers compete for CPU and memory and can slow things down.
quiz:
  - question: "Why build two dataset objects (one with training transforms, one with evaluation transforms) instead of applying random_split to one?"
    options:
      - "random_split cannot handle images"
      - "Subsets of one dataset share its transform, so validation images would be randomly augmented too"
      - "It uses less memory"
    answer: 1
    explanation: "Validation must be deterministic. Sharing one dataset object means sharing one transform pipeline."
  - question: "Which transform should not appear in the evaluation pipeline?"
    options:
      - "Normalize"
      - "CenterCrop"
      - "RandomResizedCrop"
    answer: 2
    explanation: "Random augmentation belongs to training. Evaluation should be repeatable, so it resizes and centre-crops deterministically."
---

A model can only be as good as the data loader feeding it. In this lesson you build
`data.py` for the course project: Oxford-IIIT Pet, 37 cat and dog breeds, about 3,700
training and validation images and 3,700 test images. You will split it correctly,
write training and evaluation pipelines with torchvision's v2 transforms, and check
the result with your own eyes.

## The dataset

torchvision ships a loader for Oxford-IIIT Pet. It downloads the images and
annotations on first use and offers two official splits, `trainval` and `test`.
Each sample can carry a breed label (`category`), a cat-or-dog label
(`binary-category`) or a segmentation trimap (`segmentation`); module 5 uses the
trimaps.

The official test split is for final numbers only. You need a validation split for
choosing hyperparameters and checkpoints, and you carve it out of `trainval` with a
fixed seed so it never changes between runs.

## Why v2 transforms

torchvision has two transform APIs. The documentation recommends the newer
`torchvision.transforms.v2`. It works on plain tensors and on typed wrappers called
`tv_tensors` (`Image`, `BoundingBoxes`, `Mask`), and it transforms them together. That
matters later: when you flip an image for detection, its boxes must flip too, and when
you crop for segmentation, the mask must be cropped identically. With v2 this happens
automatically.

## data.py

```python title="data.py"
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import v2

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

train_tf = v2.Compose([
    v2.ToImage(),
    v2.RandomResizedCrop(224, scale=(0.5, 1.0), antialias=True),
    v2.RandomHorizontalFlip(),
    v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
])
eval_tf = v2.Compose([
    v2.ToImage(),
    v2.Resize(256, antialias=True),
    v2.CenterCrop(224),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
])

def make_loaders(root="data", batch_size=64, val_fraction=0.15, workers=4, seed=42):
    full_train = datasets.OxfordIIITPet(root, split="trainval", transform=train_tf, download=True)
    full_eval = datasets.OxfordIIITPet(root, split="trainval", transform=eval_tf)
    test_set = datasets.OxfordIIITPet(root, split="test", transform=eval_tf, download=True)

    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(full_train), generator=g).tolist()
    n_val = int(len(order) * val_fraction)
    train_set = Subset(full_train, order[n_val:])
    val_set = Subset(full_eval, order[:n_val])

    common = dict(batch_size=batch_size, num_workers=workers, pin_memory=True,
                  persistent_workers=workers > 0)
    return (DataLoader(train_set, shuffle=True, drop_last=True, **common),
            DataLoader(val_set, shuffle=False, **common),
            DataLoader(test_set, shuffle=False, **common),
            full_train.classes)

if __name__ == "__main__":
    from torchvision.utils import save_image
    train_loader, val_loader, test_loader, classes = make_loaders()
    x, y = next(iter(train_loader))
    print(x.shape, y[:8].tolist(), [classes[i] for i in y[:8]])
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    save_image((x[:32] * std + mean).clamp(0, 1), "batch_grid.png", nrow=8)
```

Key decisions:

- **Two dataset objects over the same files.** A `Subset` uses its parent's
  transform. If train and validation came from one object, validation images would be
  randomly cropped and flipped, and your validation score would be noisy and
  pessimistic. Building `full_train` and `full_eval` with different transforms and
  indexing both with one shuffled order solves it.
- **A seeded permutation** gives the same split every run, so validation scores are
  comparable across experiments.
- **`ToImage()` first.** The dataset returns Pillow images; `ToImage` turns them into
  `tv_tensors.Image` tensors so the rest of the pipeline runs on tensors.
- **`RandomResizedCrop(scale=(0.5, 1.0))`** picks a random region covering 50 to 100% of
  the image and resizes it to 224. The default lower bound is 0.08, which is very
  aggressive for a dataset where the animal is the whole point of the photo.
- **`drop_last=True`** on training avoids a tiny final batch, which can upset batch
  normalisation statistics.

## DataLoader settings that matter

- **`num_workers`** runs decoding and augmentation in background processes. With 0,
  the GPU waits for the CPU on every batch. Start at the number of CPU cores divided
  by the number of GPUs, then measure (see the exercise).
- **`pin_memory=True`** puts batches in page-locked memory so copies to the GPU are
  faster, especially with `non_blocking=True` in `.to(device)`.
- **`persistent_workers=True`** keeps workers alive between epochs, saving start-up
  time each epoch.

On Windows and macOS, code that starts worker processes must sit under
`if __name__ == "__main__":`, as above, or workers will re-run the script.

## Check the batch

Run `python data.py` and open `batch_grid.png`. Ask three questions: are the images
upright with natural colours, does each crop still contain the animal, and do the
printed breed names match the first images? If any answer is no, fix it now. A
pipeline bug found after a 40-minute training run costs 40 minutes; found here, it
costs a minute.

## Class balance and split hygiene

Oxford-IIIT Pet has roughly 100 training images per breed, so plain random splitting
is fine. On imbalanced datasets, split per class (stratify) so every class appears in
validation, and record the class counts of each split in your experiment log. If one
photographer or one pet appears many times, split by that group instead of by image,
or near-identical photos will leak between training and validation.

### Key takeaways

- Keep the official test split for final results; carve validation from trainval with a seed.
- Use separate dataset objects so validation gets deterministic transforms.
- Prefer `transforms.v2`; it transforms images, boxes and masks together.
- Tune `num_workers`, pin memory, and always look at an augmented batch.
