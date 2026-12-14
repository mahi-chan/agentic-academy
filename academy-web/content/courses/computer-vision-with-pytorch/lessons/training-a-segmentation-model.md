---
title: "Training a pet segmentation model"
type: handsOn
estimatedMinutes: 85
objectives:
  - "Build joint image and mask transforms with tv_tensors.Mask"
  - "Fine-tune LRASPP MobileNetV3 for foreground segmentation with an ignore index"
  - "Measure foreground IoU and inspect the worst predictions"
resources:
  - title: "torchvision semantic segmentation models"
    url: "https://docs.pytorch.org/vision/stable/models.html#semantic-segmentation"
    type: documentation
    source: "PyTorch"
    note: "DeepLabV3, FCN and LRASPP builders, weights and reported mIoU."
  - title: "Searching for MobileNetV3"
    url: "https://arxiv.org/abs/1905.02244"
    type: paper
    source: "Howard et al., 2019"
    note: "Introduces MobileNetV3 and the LR-ASPP segmentation head used here."
exercises:
  - title: "Find where the model fails"
    prompt: |
      After training, compute foreground IoU for every image in the validation split
      separately. Save the ten worst images side by side with their ground truth and
      prediction. Write three sentences describing what the failures have in common, and
      propose one data or training change for each pattern.
    hint: "Compute intersection and union per image with the ignore pixels masked out, then sort."
    solution: |
      ```python
      scores = []
      model.eval()
      with torch.inference_mode():
          for idx in range(len(val_set)):
              x, y = val_set[idx]
              pred = model(x[None].to(device))["out"].argmax(1)[0].cpu()
              valid = y != 255
              inter = ((pred == 1) & (y == 1) & valid).sum().item()
              union = (((pred == 1) | (y == 1)) & valid).sum().item()
              scores.append((inter / max(union, 1), idx))
      worst = sorted(scores)[:10]
      ```
      Typical patterns: thin parts such as tails and legs are missed (try a higher input
      resolution or a heavier model), animals partly covered by blankets or people are
      split (add occlusion augmentation such as random erasing on the image only),
      and dark fur on dark backgrounds is under-segmented (add brightness and contrast
      augmentation).
quiz:
  - question: "Why must the image and the mask pass through the same transform call?"
    options:
      - "To save memory"
      - "So random crops, flips and resizes are applied identically to both"
      - "Because masks must be normalised like images"
    answer: 1
    explanation: "Calling the v2 pipeline on (image, Mask) samples one set of random parameters and applies it to both, keeping pixels and labels aligned."
  - question: "How does a v2 Resize treat a tv_tensors.Mask?"
    options:
      - "It uses nearest-neighbour interpolation so labels stay valid integers"
      - "It uses bilinear interpolation like images"
      - "It skips masks"
    answer: 0
    explanation: "Interpolating labels would create meaningless in-between classes, so masks are resized with nearest-neighbour."
  - question: "What does the 'out' key of a torchvision segmentation model's output contain?"
    options:
      - "A single class per image"
      - "Per-pixel class scores of shape (batch, classes, height, width) at input resolution"
      - "Bounding boxes"
    answer: 1
    explanation: "The models upsample their logits back to the input size; argmax over dimension 1 gives the predicted label map."
---

This lesson builds the second half of the capstone's pet photo analyser: a model that
outlines the animal. You will use the Oxford-IIIT Pet trimaps, fine-tune a lightweight
LRASPP model with a MobileNetV3 backbone, and measure foreground IoU. LRASPP is chosen
deliberately: the capstone runs on CPU under a latency budget, and this model is built
for that. The capstone target is foreground IoU of at least 0.80 on the test split.

## Turning trimaps into training targets

Each trimap pixel is 1 (pet), 2 (background) or 3 (the uncertain border). You will map
them to 1, 0 and 255, and tell the loss and the metric to ignore 255.

torchvision's dataset wrapper for v2 makes the trimap a `tv_tensors.Mask`, so every v2
transform treats it correctly: geometric transforms apply to it in lockstep with the
image, photometric ones such as colour jitter and normalisation skip it, and resizing
uses nearest-neighbour.

```python title="seg_data.py"
import torch
from torchvision import datasets, tv_tensors
from torchvision.transforms import v2

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
SIZE = 320

class TrimapToTarget(v2.Transform):
    def transform(self, inpt, params):
        if isinstance(inpt, tv_tensors.Mask):
            m = inpt.squeeze(0).long()
            out = torch.full_like(m, 255)          # 3 = border -> ignore
            out[m == 1] = 1                        # pet
            out[m == 2] = 0                        # background
            return tv_tensors.Mask(out)
        return inpt

def seg_transforms(train):
    t = [v2.ToImage()]
    if train:
        t += [v2.RandomResizedCrop(SIZE, scale=(0.5, 1.0), antialias=True),
              v2.RandomHorizontalFlip(),
              v2.ColorJitter(0.3, 0.3, 0.3)]
    else:
        t += [v2.Resize((SIZE, SIZE), antialias=True)]
    t += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD), TrimapToTarget()]
    return v2.Compose(t)

def pet_seg(root, split, train):
    ds = datasets.OxfordIIITPet(root, split=split, target_types="segmentation",
                                transforms=seg_transforms(train), download=True)
    return datasets.wrap_dataset_for_transforms_v2(ds)
```

`ToDtype(..., scale=True)` only rescales images, not masks, so the labels stay 1, 2
and 3 until the final transform remaps them. Evaluation resizes to a fixed square so
batches stack; for final test numbers you can also predict at the original size.

## Training

```python title="train_seg.py"
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.models import MobileNet_V3_Large_Weights
from torchvision.models.segmentation import lraspp_mobilenet_v3_large
from torchmetrics.classification import MulticlassJaccardIndex
from seg_data import pet_seg

device = "cuda" if torch.cuda.is_available() else "cpu"
g = torch.Generator().manual_seed(42)
train_full, eval_full = pet_seg("data", "trainval", True), pet_seg("data", "trainval", False)
order = torch.randperm(len(train_full), generator=g).tolist()
n_val = int(0.15 * len(order))
train_set, val_set = Subset(train_full, order[n_val:]), Subset(eval_full, order[:n_val])
train_loader = DataLoader(train_set, batch_size=16, shuffle=True, drop_last=True, num_workers=4)
val_loader = DataLoader(val_set, batch_size=16, num_workers=4)

model = lraspp_mobilenet_v3_large(weights_backbone=MobileNet_V3_Large_Weights.IMAGENET1K_V1,
                                  num_classes=2).to(device)
epochs = 20
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * len(train_loader))

def evaluate():
    model.eval()
    iou = MulticlassJaccardIndex(num_classes=2, ignore_index=255, average=None).to(device)
    with torch.inference_mode():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            iou.update(model(x)["out"].argmax(1), y)
    return iou.compute()[1].item()          # foreground IoU

best = 0.0
for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)["out"]                       # (B, 2, H, W)
        loss = F.cross_entropy(logits, y, ignore_index=255)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    fg_iou = evaluate()
    print(f"epoch {epoch} loss {loss.item():.3f} foreground IoU {fg_iou:.3f}")
    if fg_iou > best:
        best = fg_iou
        torch.save(model.state_dict(), "pet_seg_lraspp.pt")
```

The loss and the metric both ignore 255, so the uncertain border never counts for or
against the model. The metric accumulates intersections and unions over the whole
validation split before dividing, which is the standard definition.

## What to expect

With an ImageNet-pretrained backbone, foreground IoU climbs quickly into the 0.80s
and typically settles in the mid to high 0.80s with this setup. If you are below 0.80
after 20 epochs, check three things in order: the target mapping (print
`y.unique()` for a batch; you should see only 0, 1 and 255), that validation uses
deterministic transforms, and the learning rate. If you have the latency headroom,
`deeplabv3_resnet50` with its pretrained segmentation weights and a replaced final
layer is the heavier, more accurate alternative.

## Input size and speed

Segmentation cost grows with the number of pixels, so input size is the main speed
knob. At 320 x 320 the model sees enough detail for whole animals; thin structures
such as whiskers and tails benefit from 384 or 448, at roughly 1.4 or 2 times the
compute. Choose the size on the validation set with latency measured on the target CPU,
not the training GPU, and keep training and inference sizes the same.

Two inexpensive improvements are worth trying before a bigger model. First, horizontal
flip test-time augmentation: predict on the image and its mirror, flip the second
prediction back, and average the logits. Second, a small amount of post-processing:
keep only the largest connected foreground region, which removes stray blobs in the
background. Both are easy to measure, and both should be kept only if foreground IoU
improves on validation.

## Mixed precision and batch size

The training loop above runs in float32 for clarity. On a recent GPU, wrap the forward
pass in `torch.autocast("cuda", dtype=torch.bfloat16)` exactly as in module 2 to train
faster with larger batches. Segmentation benefits from batches of at least 8 so batch
normalisation statistics stay stable; if memory is tight, lower the input size rather
than the batch size.

## Look at the masks

Numbers hide the failures that users notice. Overlay predicted masks on validation
images with `torchvision.utils.draw_segmentation_masks` and look at twenty of them,
including the worst ones from the exercise. Thin tails, whiskers and animals in
shadow are the classic misses. Add the worst examples to your failure gallery for the
capstone.

### Key takeaways

- Wrap targets as tv_tensors.Mask so v2 transforms keep image and mask aligned.
- Map ambiguous border pixels to an ignore index in both loss and metric.
- A pretrained MobileNetV3 LRASPP is a strong, CPU-friendly segmentation baseline.
- Measure dataset-level foreground IoU, then study the worst images.
