---
title: "Semantic, instance and promptable segmentation"
type: concept
estimatedMinutes: 50
objectives:
  - "Distinguish semantic, instance and panoptic segmentation and when each is needed"
  - "Explain encoder-decoder designs such as U-Net, DeepLab and Mask R-CNN"
  - "Choose and compute segmentation metrics: IoU, Dice and boundary-aware checks"
resources:
  - title: "U-Net: Convolutional Networks for Biomedical Image Segmentation"
    url: "https://arxiv.org/abs/1505.04597"
    type: paper
    source: "Ronneberger et al., 2015"
    note: "The skip-connected encoder-decoder that most segmentation models still resemble."
  - title: "Segment Anything"
    url: "https://arxiv.org/abs/2304.02643"
    type: paper
    source: "Kirillov et al., 2023"
    note: "Promptable segmentation: masks from points or boxes, without task-specific training."
exercises:
  - title: "IoU versus Dice on the same masks"
    prompt: |
      A ground-truth mask has 1,000 foreground pixels. A prediction has 900 foreground
      pixels, of which 800 overlap the ground truth. Compute IoU and Dice. Then show
      algebraically that Dice = 2 x IoU / (1 + IoU), and explain why Dice numbers always
      look higher than IoU numbers for the same prediction.
    hint: "IoU = overlap / union. Dice = 2 x overlap / (size A + size B)."
    solution: |
      Overlap 800, union 1,000 + 900 - 800 = 1,100, so IoU = 800 / 1,100 = 0.727.
      Dice = 2 x 800 / (1,000 + 900) = 0.842. With overlap I, sizes A and B, union
      U = A + B - I, so A + B = U + I. Dice = 2I / (U + I); divide top and bottom by U to
      get 2 x IoU / (1 + IoU). For any IoU between 0 and 1 this is larger than IoU, so
      always report which metric you used.
quiz:
  - question: "You need to count individual cells in a microscope image where cells touch. Which kind of segmentation do you need?"
    options:
      - "Semantic segmentation"
      - "Instance segmentation"
      - "Image classification"
    answer: 1
    explanation: "Semantic segmentation labels every cell pixel as 'cell' and merges touching cells. Instance segmentation gives each cell its own mask."
  - question: "Why does U-Net add skip connections from encoder to decoder?"
    options:
      - "To reduce the number of parameters"
      - "To restore fine spatial detail lost during downsampling, giving sharp boundaries"
      - "To make training deterministic"
    answer: 1
    explanation: "The decoder upsamples coarse but semantic features; the skips bring back high-resolution encoder features so edges are precise."
  - question: "The Oxford-IIIT Pet trimaps label a thin band around each animal as 'not classified'. How should training treat it?"
    options:
      - "As foreground"
      - "As background"
      - "As an ignore label excluded from the loss and the metric"
    answer: 2
    explanation: "Boundary pixels are ambiguous. Mapping them to an ignore index (for example 255) stops the model being penalised for reasonable answers there."
videos:
  - youtubeId: "nDPWywWRIRo"
    title: "Lecture 11 | Detection and Segmentation"
    channel: "Stanford University School of Engineering"
---

Detection draws a box around each object. Segmentation goes further and labels
pixels. That precision matters when shape or area is the point: measuring a tumour,
cutting a product out of its background, planning a robot grasp or blurring people in
street imagery. This lesson sets out the kinds of segmentation, the model designs behind
them, and how to measure them honestly, ready for training your own model next.

## Three kinds of segmentation

- **Semantic segmentation** assigns a class to every pixel: road, sky, pet,
  background. It does not separate two objects of the same class; two touching dogs
  become one dog-shaped region.
- **Instance segmentation** finds each object and gives it its own mask, like a
  detector that outputs masks instead of boxes. Usually only "things" (countable
  objects) get masks, not "stuff" like sky.
- **Panoptic segmentation** combines both: every pixel gets a class, and pixels of
  countable classes also get an instance ID.

Pick the simplest one that answers your question. Removing backgrounds needs semantic
foreground masks. Counting or tracking needs instances.

## Encoder-decoder models

A classifier downsamples a 224-pixel image to a 7 x 7 feature map. Segmentation needs a
prediction for every pixel, so it adds a decoder that upsamples back.

- **FCN** (fully convolutional network) replaced a classifier's final layers with
  convolutions and upsampled the coarse output. Boundaries came out blurry.
- **U-Net** mirrors the encoder with a decoder and connects each encoder stage to the
  decoder stage of the same resolution. The skips restore detail, which is why U-Net
  works well even on small medical datasets.
- **DeepLab** uses atrous (dilated) convolutions to keep feature maps larger without
  losing receptive field, plus a module that pools context at several rates. torchvision
  ships DeepLabV3 and the lightweight LRASPP, which is designed for mobile CPUs.
- **Mask R-CNN** adds a small mask head to Faster R-CNN: for each detected box it
  predicts a 28 x 28 mask, then pastes it back into the image. This is the standard
  instance segmentation baseline, and torchvision ships it pretrained on COCO.

Segmentation models almost always start from a pretrained classification backbone,
for the same reasons as in module 3.

## Promptable segmentation

Segment Anything (SAM) and its successors were trained on over a billion masks to
produce a mask for whatever you point at, given a click, a box or (with companion
models) a text phrase. They are excellent for annotation tools and for zero-shot cut-outs,
and you can feed detector boxes to SAM to get instance masks without training a mask
head. For a fixed task with your own labels, a small fine-tuned model is usually
faster and more accurate, but SAM is the fastest way to create those labels.

## Losses

Per-pixel **cross-entropy** is the default. When the foreground is a small fraction of
the image (a lesion in a scan), the background dominates the loss, and **Dice loss**,
which directly optimises overlap, is often added. Both support an **ignore index**:
pixels with that label contribute nothing. Use it for unlabelled regions and ambiguous
boundaries, like the "not classified" band in the pet trimaps.

## Metrics

- **IoU** (Jaccard index) per class is overlap divided by union. **mIoU** averages it
  over classes and is the standard semantic segmentation number.
- **Dice** (F1 over pixels) is 2 x overlap divided by the sum of the two areas. It is
  common in medical imaging and always reads higher than IoU for the same prediction.
- **Pixel accuracy** is misleading when one class dominates: predicting all background
  on an image that is 90% background scores 90%.
- **Boundary quality** matters for cut-outs. Look at predictions zoomed in on edges, or
  compute IoU on a band around the boundary only.
- **Instance metrics** reuse COCO mAP with mask IoU instead of box IoU.

Accumulate intersections and unions over the whole validation set before dividing,
rather than averaging per-image IoU, unless you specifically want each image to count
equally. TorchMetrics' `MulticlassJaccardIndex` does the dataset-level version and
handles the ignore index.

### Key takeaways

- Semantic labels pixels by class; instance separates objects; panoptic does both.
- Encoder-decoder models with skips or atrous convolutions recover pixel-level detail.
- Use an ignore index for ambiguous or unlabelled pixels.
- Report per-class IoU and say whether you mean IoU or Dice.
