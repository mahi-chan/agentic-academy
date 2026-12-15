---
title: "Images as tensors"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Describe an image as a tensor of shape channels x height x width"
  - "Convert between uint8 pixels, float tensors and normalised inputs"
  - "Undo normalisation to display what the model actually sees"
resources:
  - title: "torchvision: Transforming images, videos, boxes and more"
    url: "https://docs.pytorch.org/vision/stable/transforms.html"
    type: documentation
    source: "PyTorch"
    note: "Reference for ToImage, ToDtype and Normalize."
exercises:
  - title: "Spot the channel-order bug"
    prompt: |
      Load a photo with OpenCV (cv2.imread) instead of torchvision, convert it to a
      tensor with torch.from_numpy(...).permute(2, 0, 1), and display it with the
      show() helper. What is wrong with the colours, and how do you fix it?
    hint: "OpenCV stores channels in a different order from torchvision."
    solution: |
      OpenCV loads images as BGR, so red and blue are swapped (skin looks blue).
      Reverse the channel axis before using the tensor:
      ```python
      bgr = cv2.imread("cat.jpg")
      rgb = torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1)
      ```
      A model pretrained on RGB images will lose accuracy on BGR input without any error.
quiz:
  - question: "A batch of 32 RGB images at 224 x 224 pixels in PyTorch has which shape?"
    options:
      - "(224, 224, 3, 32)"
      - "(32, 3, 224, 224)"
      - "(32, 224, 224, 3)"
    answer: 1
    explanation: "PyTorch uses N x C x H x W: batch, channels, height, width."
  - question: "Why do pretrained torchvision models expect inputs normalised with the ImageNet mean and standard deviation?"
    options:
      - "Because the weights were learned on inputs normalised that way, so other inputs shift every activation"
      - "Because normalisation compresses the image"
      - "Because PyTorch requires values between -1 and 1"
    answer: 0
    explanation: "A network is tuned to the input statistics it was trained on. Feeding a different scale changes every layer's activations and usually hurts accuracy."
videos:
  - youtubeId: "V_xro1bcAuA"
    title: "PyTorch for Deep Learning & Machine Learning – Full Course"
    channel: "freeCodeCamp.org"
---

Every vision model, however sophisticated, starts with a grid of numbers. Getting that
grid right is unglamorous and essential: a swapped channel order, a forgotten
normalisation or an image read in the wrong orientation can cost ten points of
accuracy without raising a single error. This lesson makes you fluent in how images
become tensors, and gives you the tools to check what your model really sees.

## Pixels, channels and shapes

A colour image is three grids of the same size, one each for red, green and blue.
Each cell holds an intensity, usually stored as an unsigned 8-bit integer from 0 to
255. Image libraries such as Pillow and OpenCV return arrays shaped height x width x
channels. PyTorch convolution layers expect channels first: `C x H x W` for one image
and `N x C x H x W` for a batch of `N` images.

Grayscale images have one channel. Some formats add a fourth alpha (transparency)
channel, which most models do not expect; convert such images to RGB when you load
them.

## From file to tensor with torchvision

`torchvision.io.decode_image` reads a file straight into a `uint8` tensor in `C x H x W`
order. The v2 transforms then convert it to floats and normalise it:

```python title="tensors_demo.py"
import torch
from torchvision.io import decode_image
from torchvision.transforms import v2
from torchvision.utils import save_image

img = decode_image("cat.jpg", mode="RGB")          # uint8, shape (3, H, W)
print(img.dtype, img.shape, img.min().item(), img.max().item())

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
to_model = v2.Compose([
    v2.Resize(256),
    v2.CenterCrop(224),
    v2.ToDtype(torch.float32, scale=True),           # 0..255 -> 0.0..1.0
    v2.Normalize(mean=MEAN, std=STD),
])
x = to_model(img)
print(x.dtype, x.shape, round(x.mean().item(), 3), round(x.std().item(), 3))

def denormalise(t: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return (t * std + mean).clamp(0, 1)

save_image(denormalise(x), "what_the_model_sees.png")
batch = x.unsqueeze(0)                              # add the batch dimension
print(batch.shape)                                  # torch.Size([1, 3, 224, 224])
```

Walk through what happens:

- **`decode_image(..., mode="RGB")`** guarantees three channels, converting grayscale
  or RGBA files.
- **`Resize(256)`** scales the shorter side to 256 pixels, keeping the aspect ratio.
- **`CenterCrop(224)`** cuts the central square. This resize-then-crop pattern is how
  most ImageNet models were evaluated.
- **`ToDtype(torch.float32, scale=True)`** converts to float and divides by 255, so
  values lie between 0 and 1. Without `scale=True` you would get floats from 0 to 255.
- **`Normalize`** subtracts a per-channel mean and divides by a per-channel standard
  deviation. The numbers above are the ImageNet statistics used by torchvision's
  pretrained models.

After normalisation the values are roughly centred on zero with unit spread, which
keeps early activations in a range where training behaves well.

## Why normalisation matters

A network's first layer multiplies inputs by learned weights. If it was trained on
normalised inputs and you feed it raw 0 to 255 values, every activation is hundreds of
times larger than anything it saw during training, and predictions become nonsense.
When you train from scratch you can compute your own dataset's mean and standard
deviation; when you use a pretrained model, use the statistics it was trained with.
Each torchvision weight enum exposes its own preprocessing, which you will use in
module 3:

```python
from torchvision.models import ResNet50_Weights
print(ResNet50_Weights.DEFAULT.transforms())
```

## Look before you train

The most useful habit in computer vision is to look at your inputs. The
`denormalise` function above reverses normalisation so that `save_image` writes a
viewable picture of exactly the tensor the model receives. Do this for a whole batch
(next lesson) every time you change the pipeline. You will catch rotated images,
crops that cut off the object, wrong colours and mismatched labels long before they
become mysterious accuracy problems.

## Memory and resolution

Resolution has a big effect on cost. A 224 x 224 RGB image in float32 is about 0.6 MB;
at 512 x 512 it is about 3.1 MB, and activations inside the network grow in the same
proportion. Higher resolution helps when objects are small or details matter, as in
defect inspection or camouflaged object detection, but it multiplies memory and
compute. Start at the resolution the pretrained model used, and increase only when the
task demands it.

## Common pitfalls

- **Channel order.** OpenCV returns BGR; torchvision and Pillow use RGB.
- **EXIF orientation.** Phone photos often store rotation as metadata. Pillow's
  `ImageOps.exif_transpose` applies it; check a few phone images visually.
- **Integer arithmetic.** Adding or averaging `uint8` tensors overflows at 255.
  Convert to float before doing maths on pixels.
- **Forgotten batch dimension.** Models expect `N x C x H x W`; use `unsqueeze(0)` for a
  single image.

### Key takeaways

- PyTorch images are `C x H x W` tensors; batches are `N x C x H x W`.
- Convert `uint8` to float with scaling, then normalise with the right statistics.
- Pretrained models need their own preprocessing; read it from the weights enum.
- De-normalise and look at what the model sees, every time the pipeline changes.
