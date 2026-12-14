---
title: "Fine-tuning Faster R-CNN on your own boxes"
type: handsOn
estimatedMinutes: 90
objectives:
  - "Write a detection dataset that returns images with tv_tensors boxes and labels"
  - "Fine-tune torchvision's Faster R-CNN by swapping its box predictor"
  - "Evaluate with COCO mAP and inspect predictions at a chosen score threshold"
resources:
  - title: "TorchVision Object Detection Finetuning Tutorial"
    url: "https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html"
    type: documentation
    source: "PyTorch"
    note: "The official Penn-Fudan walkthrough this lesson adapts to Faster R-CNN and TorchMetrics."
  - title: "TorchMetrics MeanAveragePrecision"
    url: "https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision.html"
    type: documentation
    source: "Lightning AI"
    note: "Input format and every value the metric returns."
exercises:
  - title: "Pick an operating threshold"
    prompt: |
      Your pedestrian detector will drive a people counter. Using the validation set,
      compute precision and recall at score thresholds 0.3, 0.5, 0.7 and 0.9 (a
      prediction counts as correct at IoU 0.5 or more). Which threshold would you ship for
      counting, and how would your answer change for a safety system that must not miss
      anyone?
    hint: "For each image, keep predictions above the threshold, match them greedily to ground truth with box_iou, and count true positives, false positives and missed boxes."
    solution: |
      ```python
      from torchvision.ops import box_iou
      def pr_at(th, preds, targets):
          tp = fp = fn = 0
          for p, t in zip(preds, targets):
              b = p["boxes"][p["scores"] >= th]
              used = set()
              if len(b) and len(t["boxes"]):
                  iou = box_iou(b, t["boxes"])
                  for i in range(len(b)):
                      j = int(iou[i].argmax())
                      if iou[i, j] >= 0.5 and j not in used:
                          used.add(j); tp += 1
                      else:
                          fp += 1
              else:
                  fp += len(b)
              fn += len(t["boxes"]) - len(used)
          return tp / max(tp + fp, 1), tp / max(tp + fn, 1)
      ```
      Precision rises and recall falls as the threshold goes up. For counting you want
      both errors balanced, so pick the threshold where precision and recall are closest
      (often around 0.5 to 0.7). A safety system weights misses far more heavily, so it
      runs at a low threshold and accepts more false alarms.
quiz:
  - question: "When fine-tuning Faster R-CNN for one object class, how many classes does the new predictor need?"
    options:
      - "1"
      - "2, because class 0 is reserved for background"
      - "91, the COCO count"
    answer: 1
    explanation: "torchvision detection models treat label 0 as background, so one real class means num_classes=2."
  - question: "Why use tv_tensors.BoundingBoxes instead of a plain tensor for boxes?"
    options:
      - "It is faster on GPU"
      - "v2 transforms recognise it and flip, crop and resize the boxes along with the image"
      - "The model refuses plain tensors"
    answer: 1
    explanation: "Wrapping boxes in BoundingBoxes with a format and canvas size tells transforms how to update them, so a horizontal flip moves the boxes too."
  - question: "In training mode, what does a torchvision detection model return?"
    options:
      - "A dictionary of losses"
      - "A list of predicted boxes"
      - "Class probabilities"
    answer: 0
    explanation: "In train mode the model takes images and targets and returns its four losses; in eval mode it takes images only and returns predictions."
---

Now you fine-tune a real detector. The Penn-Fudan pedestrian dataset has 170 images
with 345 people, each outlined by an instance mask. You will turn the masks into
boxes, adapt torchvision's COCO-pretrained Faster R-CNN to one class, and evaluate it
with COCO metrics. The target for this lesson: mAP@50 of at least 0.85 on a held-out
split, which a short fine-tune comfortably reaches.

Download the dataset from the University of Pennsylvania (`PennFudanPed.zip`, linked
from the PyTorch tutorial) and unzip it so you have `PennFudanPed/PNGImages` and
`PennFudanPed/PedMasks`.

## The dataset

Each mask PNG stores 0 for background and 1, 2, 3 and so on for each person. That gives
you instance boxes for free with `masks_to_boxes`.

```python title="pennfudan.py"
import os, torch
from torchvision.io import read_image
from torchvision.ops import masks_to_boxes
from torchvision import tv_tensors
from torchvision.transforms import v2

class PennFudan(torch.utils.data.Dataset):
    def __init__(self, root, transforms):
        self.root, self.transforms = root, transforms
        self.imgs = sorted(os.listdir(os.path.join(root, "PNGImages")))
        self.masks = sorted(os.listdir(os.path.join(root, "PedMasks")))

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        img = read_image(os.path.join(self.root, "PNGImages", self.imgs[i]))[:3]
        mask = read_image(os.path.join(self.root, "PedMasks", self.masks[i]))[0]
        ids = mask.unique()[1:]                       # drop background 0
        masks = (mask == ids[:, None, None]).to(torch.uint8)
        boxes = masks_to_boxes(masks)
        target = {
            "boxes": tv_tensors.BoundingBoxes(boxes, format="XYXY", canvas_size=img.shape[-2:]),
            "labels": torch.ones(len(ids), dtype=torch.int64),   # 1 = person
        }
        img = tv_tensors.Image(img)
        if self.transforms:
            img, target = self.transforms(img, target)
        return img, target

def get_transforms(train):
    t = [v2.ToDtype(torch.float32, scale=True)]
    if train:
        t += [v2.RandomHorizontalFlip(0.5), v2.RandomPhotometricDistort(p=0.5)]
    t += [v2.SanitizeBoundingBoxes()]               # drop boxes that became empty
    return v2.Compose(t)

def collate(batch):
    return tuple(zip(*batch))                        # images vary in size
```

Notice there is no resize and no normalisation. torchvision detection models include a
`GeneralizedRCNNTransform` that normalises with ImageNet statistics and resizes so the
short side is about 800 pixels, and it scales the boxes back on output. The collate
function returns tuples because images in a batch have different sizes.

## The model

```python title="train_det.py"
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchmetrics.detection import MeanAveragePrecision
from pennfudan import PennFudan, get_transforms, collate

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
train_full = PennFudan("PennFudanPed", get_transforms(train=True))
eval_full = PennFudan("PennFudanPed", get_transforms(train=False))
order = torch.randperm(len(train_full)).tolist()
train_set = torch.utils.data.Subset(train_full, order[:-50])
val_set = torch.utils.data.Subset(eval_full, order[-50:])
train_loader = torch.utils.data.DataLoader(train_set, batch_size=2, shuffle=True, num_workers=4, collate_fn=collate)
val_loader = torch.utils.data.DataLoader(val_set, batch_size=4, num_workers=4, collate_fn=collate)

model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=2)  # background + person
model.to(device)

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=5e-4)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=4, gamma=0.1)

def evaluate():
    model.eval()
    metric = MeanAveragePrecision(iou_type="bbox")
    with torch.inference_mode():
        for imgs, targets in val_loader:
            preds = model([im.to(device) for im in imgs])
            metric.update([{k: v.cpu() for k, v in p.items()} for p in preds],
                          [{"boxes": t["boxes"], "labels": t["labels"]} for t in targets])
    r = metric.compute()
    return r["map"].item(), r["map_50"].item()

for epoch in range(8):
    model.train()
    for step, (imgs, targets) in enumerate(train_loader):
        imgs = [im.to(device) for im in imgs]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        losses = model(imgs, targets)        # dict of four losses
        loss = sum(losses.values())
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 20 == 0:
            print(epoch, step, {k: round(v.item(), 3) for k, v in losses.items()})
    sched.step()
    print("epoch", epoch, "mAP %.3f  mAP@50 %.3f" % evaluate())
torch.save(model.state_dict(), "pedestrian_frcnn.pt")
```

Only the final predictor is replaced: its classifier and box regressor are sized for
91 COCO categories. The backbone, FPN and region proposal network keep their
COCO-trained weights, which already know what a person looks like.

## Reading the losses

In training mode the model returns four losses. `loss_objectness` and
`loss_rpn_box_reg` belong to the region proposal network; `loss_classifier` and
`loss_box_reg` belong to the second stage. All four should fall within the first epoch.
If `loss_box_reg` stays flat while the classifier improves, suspect box format or
coordinates; draw a few targets on their images with
`torchvision.utils.draw_bounding_boxes` to check.

## Looking at predictions

The model returns every box above a low internal threshold (0.05), sorted by score.
mAP uses all of them, because it sweeps every threshold. For a product, pick one
operating threshold on the validation set (see the exercise), then draw the kept boxes
on validation images and look. Failure gallery habits start here: save the images with
the most false positives and the most missed people, and write down what they have in
common (crowds, occlusion, small figures far away).

## Annotation quality beats model choice

Detection is unusually sensitive to label quality. Boxes drawn loosely in some images
and tightly in others teach the model that both are correct, which caps COCO mAP no
matter how long you train. Missing boxes are worse: an unlabelled person is a
"background" example that punishes the model for finding them. Before you change
architecture or schedule, spend an hour reviewing a random sample of fifty training
images with their boxes drawn. Fix inconsistent conventions (does a box include a
bicycle the person is riding? a partially visible person at the image edge?), write the
convention down, and apply it everywhere. Tools such as CVAT or Label Studio make review
and correction quick, and they export COCO-format files that load with a few lines of
code. On a small dataset, a cleaned label set often adds more mAP than any model
change you could make.

## When your own dataset differs

- **More classes:** set `num_classes` to classes plus one, and keep label IDs from 1.
- **Small objects:** larger input size (`min_size` in the model constructor) or
  smaller anchors help.
- **Little GPU memory:** batch size 1 or 2 is normal for detection; freeze more of
  the backbone with `trainable_backbone_layers` if needed.
- **Images with no objects:** keep them, with empty box tensors of shape (0, 4); they
  teach the model what background looks like.

### Key takeaways

- Return boxes as tv_tensors.BoundingBoxes so v2 transforms keep them aligned.
- Replace only the box predictor; num_classes includes background.
- Train mode returns four losses; eval mode returns boxes, labels and scores.
- Evaluate with COCO mAP, then choose and inspect an operating threshold.
