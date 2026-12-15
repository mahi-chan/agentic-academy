---
title: "How object detectors work"
type: concept
estimatedMinutes: 55
objectives:
  - "Explain boxes, IoU, anchors and non-maximum suppression"
  - "Compare two-stage, one-stage and transformer-based detectors"
  - "Read COCO-style mAP numbers and know what each variant measures"
resources:
  - title: "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks"
    url: "https://arxiv.org/abs/1506.01497"
    type: paper
    source: "Ren et al., 2015"
    note: "The two-stage design that torchvision's detection models follow."
  - title: "torchvision.ops"
    url: "https://docs.pytorch.org/vision/stable/ops.html"
    type: documentation
    source: "PyTorch"
    note: "box_iou, nms, batched_nms and box format conversions."
exercises:
  - title: "IoU and NMS by hand"
    prompt: |
      Three predicted boxes for the same person, in (x1, y1, x2, y2) format, with scores:
      A = (10, 10, 110, 210) score 0.9, B = (20, 15, 115, 215) score 0.8,
      C = (200, 20, 280, 200) score 0.7.
      Compute IoU(A, B) and IoU(A, C) by hand. Which boxes survive NMS at an IoU
      threshold of 0.5? Check your answer with torchvision.ops.box_iou and nms.
    hint: "Intersection is the overlap rectangle; union is area A plus area B minus the intersection."
    solution: |
      A and B overlap on (20, 15, 110, 210): 90 x 195 = 17,550. Area A = 100 x 200 =
      20,000; area B = 95 x 200 = 19,000. IoU = 17,550 / (20,000 + 19,000 - 17,550) =
      about 0.82. A and C do not overlap, so IoU is 0. NMS keeps A (highest score),
      removes B (IoU 0.82 > 0.5) and keeps C.
      ```python
      import torch
      from torchvision.ops import box_iou, nms
      boxes = torch.tensor([[10, 10, 110, 210], [20, 15, 115, 215], [200, 20, 280, 200]], dtype=torch.float)
      print(box_iou(boxes[:1], boxes), nms(boxes, torch.tensor([0.9, 0.8, 0.7]), 0.5))
      ```
quiz:
  - question: "What does non-maximum suppression do?"
    options:
      - "Removes lower-scoring boxes that overlap a higher-scoring box of the same class too much"
      - "Removes the background class"
      - "Resizes all boxes to the same size"
    answer: 0
    explanation: "Detectors fire many overlapping boxes per object. NMS keeps the best-scoring one and suppresses near-duplicates above an IoU threshold."
  - question: "COCO mAP (often written mAP@[.5:.95]) is lower than mAP@50 for the same model. Why?"
    options:
      - "It averages precision over IoU thresholds from 0.5 to 0.95, rewarding tighter boxes"
      - "It uses a different dataset"
      - "It only counts small objects"
    answer: 0
    explanation: "At IoU 0.5 a loose box counts as correct; at 0.9 it does not. Averaging across thresholds measures localisation quality as well as detection."
  - question: "What is the main role of the region proposal network in Faster R-CNN?"
    options:
      - "Classify the final objects into categories"
      - "Propose a few hundred candidate boxes likely to contain objects, for the second stage to refine"
      - "Compute the loss"
    answer: 1
    explanation: "The RPN scores anchors as object or background and refines them into proposals. The second stage classifies each proposal and refines its box."
videos:
  - youtubeId: "TB-fdISzpHQ"
    title: "Lecture 15: Object Detection"
    channel: "Michigan Online"
---

Classification answers "what is in this image". Detection answers "what is where": a
list of boxes, each with a class and a confidence score. It powers counting, tracking,
cropping for downstream models and most robotics and retail vision. Before you
fine-tune a detector in the next lesson, you need the vocabulary that its code, logs and
metrics use.

## Boxes and their formats

A box is four numbers. torchvision uses `(x1, y1, x2, y2)`, the top-left and
bottom-right corners in pixels, called XYXY. COCO annotation files use
`(x, y, width, height)`, called XYWH, and YOLO-style files use normalised centre,
width and height. Mixing formats is the most common detection bug: boxes look plausible
in numbers and land in the wrong place. `torchvision.ops.box_convert` converts between
them, and `tv_tensors.BoundingBoxes` records the format so transforms handle it.

## Intersection over union

IoU measures how much two boxes agree: the area of their overlap divided by the area
of their union. It is 1 for identical boxes and 0 for disjoint ones. IoU decides
which predictions count as correct (usually IoU at least 0.5 with a ground-truth box),
which anchors are positive during training and which duplicates NMS removes.

## Anchors and proposals

Most detectors do not regress boxes from nothing. They place **anchors**, reference
boxes at several sizes and aspect ratios, at every position of a feature map, and learn
to score and adjust them. An anchor that overlaps a ground-truth object well is a
positive training example; one that overlaps nothing is background.

**Two-stage detectors** such as Faster R-CNN first run a region proposal network over
the feature map. It keeps a few hundred anchors most likely to contain something and
refines them into proposals. The second stage pools features from each proposal (RoI
Align) and predicts the class and a refined box. Two stages make it accurate and easy
to fine-tune, at some cost in speed.

**One-stage detectors** such as RetinaNet, FCOS and the YOLO family predict classes and
boxes directly at every location in one pass. They are faster and dominate real-time
use. RetinaNet introduced focal loss to cope with the huge imbalance between background
and object locations.

**Transformer detectors** such as DETR and its successors treat detection as predicting
a set of boxes with attention, matched one-to-one to ground truth, which removes the
need for anchors and NMS. They are strong on large datasets and increasingly fast.

## Feature pyramids

Objects come in many sizes. A **feature pyramid network** (FPN) combines deep,
semantically strong, low-resolution features with shallow, high-resolution ones, so
small objects are detected on fine maps and large ones on coarse maps. The `_fpn` in
torchvision model names means this neck is included.

## Non-maximum suppression

A detector typically fires several overlapping boxes per object. NMS sorts boxes by
score, keeps the best, removes others of the same class that overlap it above a
threshold (often 0.5), and repeats. `torchvision.ops.batched_nms` does this per class in
one call. The threshold is a real trade-off: too low and two people standing close
together merge into one detection; too high and duplicates survive.

## Measuring detectors: mAP

For each class, sort all predictions by score and walk down the list. A prediction is a
true positive if it matches an unmatched ground-truth box with IoU above the threshold,
otherwise a false positive. This traces a precision-recall curve; its area is the
**average precision** (AP). Averaging over classes gives **mAP**.

- **mAP@50** uses IoU 0.5. It asks "did you find the object?".
- **COCO mAP** averages over IoU thresholds 0.5, 0.55, up to 0.95, so it also rewards
  tight boxes. It is the headline number on COCO.
- **Size breakdowns** (small, medium, large) and **mAR** (recall) show where a model
  struggles.

TorchMetrics' `MeanAveragePrecision` computes all of these from lists of prediction and
target dictionaries, using the same COCO definition, so your numbers are comparable to
published ones.

## Choosing a detector for a project

For learning and for small, custom datasets, a fine-tuned Faster R-CNN with a ResNet-50
FPN backbone is reliable and well supported in torchvision. For real-time edge use,
reach for a one-stage family. Whatever you pick, the work that decides the outcome is
the same: clean box annotations, a validation set that looks like production, and
honest mAP numbers.

### Key takeaways

- Know your box format; XYXY versus XYWH confusion is the top detection bug.
- IoU drives matching, training targets and NMS.
- Two-stage detectors propose then refine; one-stage detectors predict densely in one pass.
- mAP@50 measures finding objects; COCO mAP also measures how tightly you box them.
