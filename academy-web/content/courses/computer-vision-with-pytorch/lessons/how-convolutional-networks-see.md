---
title: "How convolutional networks see"
type: concept
estimatedMinutes: 55
objectives:
  - "Compute the output shape and parameter count of a convolution layer"
  - "Explain receptive fields, pooling and why depth builds features"
  - "Describe how residual connections and batch normalisation enable deep networks"
resources:
  - title: "CS231n: Convolutional Neural Networks"
    url: "https://cs231n.github.io/convolutional-networks/"
    type: course
    source: "Stanford"
    note: "Worked shape calculations and diagrams of every layer type."
  - title: "Deep Residual Learning for Image Recognition"
    url: "https://arxiv.org/abs/1512.03385"
    type: paper
    source: "He et al., 2015"
    note: "Figure 2 shows the residual block in one picture."
exercises:
  - title: "Shapes by hand, then by code"
    prompt: |
      An input of shape (1, 3, 224, 224) passes through:
      Conv2d(3, 32, kernel_size=3, stride=2, padding=1) -> ReLU ->
      Conv2d(32, 64, kernel_size=3, stride=1, padding=1) -> MaxPool2d(2).
      Compute the output shape and the number of parameters by hand. Then check with
      PyTorch by building the layers and printing the output shape and parameter count.
    hint: "Output size = floor((input + 2 * padding - kernel) / stride) + 1. A Conv2d has out x in x k x k weights plus out biases."
    solution: |
      After conv1: floor((224 + 2 - 3) / 2) + 1 = 112, so (1, 32, 112, 112).
      After conv2 (stride 1, padding 1): (1, 64, 112, 112). After pooling: (1, 64, 56, 56).
      Parameters: 32*3*3*3 + 32 = 896, plus 64*32*3*3 + 64 = 18,496; total 19,392.
      ```python
      import torch, torch.nn as nn
      net = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 1, 1), nn.MaxPool2d(2))
      print(net(torch.randn(1, 3, 224, 224)).shape, sum(p.numel() for p in net.parameters()))
      ```
quiz:
  - question: "Why does a convolution layer have far fewer parameters than a fully connected layer on the same image?"
    options:
      - "It shares one small set of weights across every position in the image"
      - "It ignores the colour channels"
      - "It only looks at the centre of the image"
    answer: 0
    explanation: "Weight sharing means a 3x3 filter has the same 27 weights (for RGB) wherever it is applied, instead of one weight per pixel pair."
  - question: "What problem did residual connections solve?"
    options:
      - "Images were too large to fit in memory"
      - "Very deep plain networks trained worse than shallower ones because they were hard to optimise"
      - "Networks could not process colour"
    answer: 1
    explanation: "ResNet's skip connections let each block learn a correction to its input, which made networks with 50 to 150 layers trainable."
videos:
  - youtubeId: "KuXjwB4LzSA"
    title: "But what is a convolution?"
    channel: "3Blue1Brown"
  - youtubeId: "aircAruvnKk"
    title: "But what is a neural network? | Deep learning chapter 1"
    channel: "3Blue1Brown"
---

Before you rely on pretrained networks in module 3, it pays to understand what is
inside them. This lesson explains the handful of ideas that every modern
convolutional network is built from: convolutions, nonlinearity, downsampling,
normalisation and residual connections. With them, you can read an architecture
diagram, predict tensor shapes and reason about why a model fails.

## Why not a plain fully connected network

A 224 x 224 RGB image has about 150,000 input values. A single fully connected layer
with 1,000 outputs would need 150 million weights, and it would treat a cat in the top
left corner as unrelated to the same cat in the bottom right. Images have two
properties a better layer can exploit:

- **Locality.** Nearby pixels are related. Edges, textures and parts are local
  patterns.
- **Translation equivariance.** A pattern means the same thing wherever it appears.

## The convolution layer

A convolution slides a small filter, for example 3 x 3 pixels across all input
channels, over the image. At each position it computes a weighted sum of the pixels
under it, producing one number. Sliding it everywhere produces a **feature map**. A
layer learns many filters at once; `nn.Conv2d(3, 32, kernel_size=3)` learns 32 filters,
each with 3 x 3 x 3 weights plus a bias, and outputs 32 feature maps.

Because the same filter is reused at every position (weight sharing), the layer has
only 896 parameters, whatever the image size. And because it is applied everywhere, a
filter that detects a vertical edge finds it anywhere.

Two settings control the output size:

- **Stride** is the step between positions. Stride 2 halves height and width.
- **Padding** adds a border of zeros so the filter can be centred on edge pixels.
  With a 3 x 3 kernel, padding 1 and stride 1, the output keeps the input size.

The formula you will use constantly: output = floor((input + 2 x padding - kernel) /
stride) + 1.

## Nonlinearity, pooling and depth

A convolution is linear. Stacking linear layers gives another linear layer, so each
convolution is followed by a nonlinearity, usually ReLU (which zeroes negative values)
or its smooth cousins GELU and SiLU.

Networks then downsample, with stride-2 convolutions or pooling layers such as
`MaxPool2d(2)`, which keeps the largest value in each 2 x 2 window. Downsampling has
two effects. It cuts compute for later layers, and it enlarges the **receptive field**:
the region of the original image that influences one output value. A unit after three
3 x 3 convolutions sees a 7 x 7 patch; after several downsampling stages, units see
most of the image.

This is how features become hierarchical. Early layers respond to edges and colours,
middle layers to textures and parts (fur, eyes, wheels), and late layers to whole
objects. Visualisations of trained networks show this progression clearly.

At the end, **global average pooling** averages each feature map to a single number,
and a final linear layer maps those numbers to class scores. That design works for any
input resolution, which is why you can fine-tune a 224-pixel model at 320 pixels.

## Batch normalisation

`nn.BatchNorm2d` normalises each channel's activations using the mean and variance of
the current batch, then applies a learned scale and shift. It makes training faster
and less sensitive to the learning rate. Two consequences matter in practice:

- In training mode it uses batch statistics; in evaluation mode it uses running
  averages collected during training. Forgetting `model.eval()` before validation is a
  classic bug that produces erratic scores.
- Very small batches (2 or 4 images) give noisy statistics. Detection and segmentation
  models, which use small batches, often freeze batch norm layers or replace them.

## Residual connections

Until 2015, making plain networks deeper eventually made them worse, even on training
data. The problem was optimisation, not overfitting. ResNet's fix was simple: let each
block compute `x + F(x)` instead of `F(x)`. The block only has to learn a correction to
its input, and gradients flow straight through the identity path. Networks of 50, 101
and 152 layers became easy to train, and the skip connection is now in almost every
architecture, including transformers.

## Where vision transformers fit

Vision transformers (ViT) split the image into patches and process them with
self-attention instead of convolutions. They match or beat CNNs when pretrained on very
large datasets. Hybrid and modernised CNNs such as ConvNeXt borrow transformer design
ideas and remain strong, efficient choices. For the dataset sizes in this course, a
pretrained ResNet or ConvNeXt is an excellent default, and everything you learn about
data, fine-tuning and evaluation transfers unchanged to transformers.

### Key takeaways

- Convolutions share small filters across positions: few parameters, translation-aware.
- Stride and padding set output size; downsampling grows the receptive field.
- Batch norm behaves differently in train and eval mode; always call `model.eval()`.
- Residual connections made deep networks trainable and are everywhere today.
