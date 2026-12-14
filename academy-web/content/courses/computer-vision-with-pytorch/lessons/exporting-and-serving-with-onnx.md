---
title: "Exporting to ONNX and serving on CPU"
type: handsOn
estimatedMinutes: 80
objectives:
  - "Export the classifier and segmenter to ONNX with a dynamic batch dimension"
  - "Verify ONNX Runtime outputs match PyTorch and measure CPU latency"
  - "Write a dependency-light inference function that reproduces training preprocessing"
resources:
  - title: "torch.onnx"
    url: "https://docs.pytorch.org/docs/2.15/onnx.html"
    type: documentation
    source: "PyTorch"
    note: "The torch.export-based exporter, dynamic shapes and external data options."
  - title: "ONNX Runtime Python API"
    url: "https://onnxruntime.ai/docs/api/python/api_summary.html"
    type: documentation
    source: "ONNX Runtime"
    note: "InferenceSession, providers and session options such as thread counts."
exercises:
  - title: "Hit the latency budget"
    prompt: |
      Measure median and 95th-percentile latency of the full analyser (classifier plus
      segmenter, including preprocessing) on CPU for a single 500 x 375 photo, over 50
      runs after 5 warm-up runs. If the median is above 300 ms, try two of these and
      report the effect of each: reducing intra_op_num_threads contention, lowering the
      segmentation input size from 320 to 256, or exporting a smaller classifier.
    hint: "Use time.perf_counter around analyse(), and numpy.percentile for p50 and p95."
    solution: |
      ```python
      import time, numpy as np
      img = Image.open("example.jpg")
      for _ in range(5): analyse(img)
      times = []
      for _ in range(50):
          t = time.perf_counter(); analyse(img); times.append((time.perf_counter() - t) * 1000)
      print("p50 %.0f ms  p95 %.0f ms" % (np.percentile(times, 50), np.percentile(times, 95)))
      ```
      On a modern laptop CPU, ResNet-50 at 224 pixels plus LRASPP at 320 pixels usually
      lands well under 300 ms. Lowering the segmentation size cuts its cost roughly with
      the pixel count; check that foreground IoU stays above 0.80 before keeping the
      change. Setting intra_op_num_threads to the number of physical cores avoids
      oversubscription when other processes share the machine.
quiz:
  - question: "Why compare ONNX Runtime outputs with PyTorch outputs on the same input after export?"
    options:
      - "To confirm the exported graph computes the same function, within floating-point tolerance"
      - "ONNX files are always slightly wrong"
      - "To make the file smaller"
    answer: 0
    explanation: "Export can silently change behaviour, for example by baking in a training-mode layer or a fixed shape. A numeric comparison catches it."
  - question: "Why must the model be in eval mode before export?"
    options:
      - "Export fails in train mode"
      - "Dropout and batch norm would be exported with their training behaviour"
      - "It makes export faster"
    answer: 1
    explanation: "The exported graph reflects the mode at export time. In train mode batch norm uses batch statistics and dropout zeroes activations."
  - question: "What does declaring a dynamic batch dimension allow?"
    options:
      - "Running the same ONNX file with batches of different sizes"
      - "Running images of any number of channels"
      - "Training the model in ONNX Runtime"
    answer: 0
    explanation: "Without it, the batch size used during export is fixed into the graph."
---

The final step of the course turns your two PyTorch models into a small, fast service.
ONNX is an open format for model graphs; ONNX Runtime executes it efficiently on CPUs,
GPUs and mobile devices, without PyTorch installed. You will export both models,
prove the exports are faithful, measure latency and write the inference function the
capstone uses.

## Export

The current exporter traces the model with `torch.export` and writes an ONNX graph.
Since recent PyTorch releases it is the default (`dynamo=True`), and it stores weights
in a separate `.onnx.data` file next to the graph by default, so ship both files
together.

```python title="export.py"
import torch
from torchvision.models import resnet50
from torchvision.models.segmentation import lraspp_mobilenet_v3_large

class SegOut(torch.nn.Module):
    """Return only the logits tensor, not the dict torchvision models produce."""
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, x):
        return self.m(x)["out"]

ckpt = torch.load("pets_resnet50.pt", map_location="cpu")
clf = resnet50(num_classes=len(ckpt["classes"]))
clf.load_state_dict(ckpt["model"]); clf.eval()

seg = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=2)
seg.load_state_dict(torch.load("pet_seg_lraspp.pt", map_location="cpu"))
seg = SegOut(seg).eval()

batch = torch.export.Dim("batch", min=1, max=64)
torch.onnx.export(clf, (torch.randn(2, 3, 224, 224),), "pet_classifier.onnx",
                  input_names=["x"], output_names=["logits"],
                  dynamic_shapes={"x": {0: batch}})
torch.onnx.export(seg, (torch.randn(2, 3, 320, 320),), "pet_segmenter.onnx",
                  input_names=["x"], output_names=["logits"],
                  dynamic_shapes={"x": {0: batch}})
with open("classes.txt", "w") as f:
    f.write("\n".join(ckpt["classes"]))
```

The keys of `dynamic_shapes` are the names of the `forward` arguments, here `x`. The
segmentation wrapper exists because exporters work best with tensor outputs; a
dictionary output becomes awkward to consume. The fine-tuned classifier's `fc` layer is
already 37-way, so building `resnet50(num_classes=37)` gives matching shapes for the
state dict.

## Verify

```python title="verify.py"
import numpy as np, onnx, onnxruntime as ort, torch
from export import clf, seg

for path, model, size in [("pet_classifier.onnx", clf, 224), ("pet_segmenter.onnx", seg, 320)]:
    onnx.checker.check_model(path)                    # structural validity
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for bs in (1, 5):                                 # dynamic batch really works
        x = torch.randn(bs, 3, size, size)
        with torch.inference_mode():
            ref = model(x).numpy()
        out = sess.run(None, {"x": x.numpy()})[0]
        print(path, bs, out.shape, "max abs diff %.2e" % np.abs(out - ref).max())
```

Differences around 1e-7 to 1e-4 are normal floating-point noise. The capstone requires
agreement within 1e-3. Anything larger usually means the model was in train mode at
export, or an operator was exported differently; investigate before going further.

## Inference without PyTorch

The deployed function must reproduce evaluation preprocessing exactly: RGB, resize the
short side, centre-crop, scale to 0 to 1, normalise with ImageNet statistics, and
channels first. Writing it with Pillow and NumPy keeps the service small.

```python title="analyser.py"
import numpy as np, onnxruntime as ort
from PIL import Image, ImageOps

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
opts = ort.SessionOptions(); opts.intra_op_num_threads = 4
clf = ort.InferenceSession("pet_classifier.onnx", opts, providers=["CPUExecutionProvider"])
seg = ort.InferenceSession("pet_segmenter.onnx", opts, providers=["CPUExecutionProvider"])
classes = open("classes.txt").read().splitlines()

def to_input(img):
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((arr - MEAN) / STD)[None]

def classify_input(img):
    w, h = img.size; s = 256 / min(w, h)
    img = img.resize((round(w * s), round(h * s)), Image.BILINEAR)
    w, h = img.size; l, t = (w - 224) // 2, (h - 224) // 2
    return to_input(img.crop((l, t, l + 224, t + 224)))

def analyse(img, top_k=3):
    img = ImageOps.exif_transpose(img).convert("RGB")
    logits = clf.run(None, {"x": classify_input(img)})[0][0]
    p = np.exp(logits - logits.max()); p /= p.sum()
    top = p.argsort()[::-1][:top_k]
    seg_logits = seg.run(None, {"x": to_input(img.resize((320, 320), Image.BILINEAR))})[0][0]
    mask = Image.fromarray((seg_logits.argmax(0) * 255).astype(np.uint8)).resize(img.size, Image.NEAREST)
    return [(classes[i], float(p[i])) for i in top], mask
```

`ImageOps.exif_transpose` applies the phone's orientation tag; without it, many phone
photos arrive sideways. The mask is predicted at 320 x 320 and resized back to the
photo's size with nearest-neighbour so it stays binary. Pillow's bilinear resize and
torchvision's antialiased tensor resize differ slightly, so check that top-1 accuracy
on the test split through `analyse` matches the PyTorch evaluation to within a fraction
of a point.

## Why not just ship PyTorch?

You can. `torch.export` is the successor to TorchScript, and serving the
PyTorch model directly is reasonable when the service already has PyTorch and a GPU.
ONNX earns its place when the environment is constrained: a container where a 1 GB
PyTorch install is unwelcome, a mobile or browser runtime, or a CPU fleet where ONNX
Runtime's graph optimisations give a measurable speed-up. It also freezes the model as
an artefact that cannot drift with your training code, which makes rollbacks and audits
simpler.

## Version the artefacts together

A deployed model is more than its weights. Keep the two ONNX files, their `.onnx.data`
files, `classes.txt`, the preprocessing constants and a short model card (training
data, validation and test metrics, known failure modes, export date and library
versions) in one versioned folder or release. When a user reports a strange prediction
months later, you will be able to reproduce exactly what produced it. A good habit is a
small regression test in CI: run `analyse` on a handful of fixed images and fail if the
top-1 labels or mask areas change unexpectedly.

## Serving options

For the capstone, a command-line script or a small FastAPI endpoint that accepts an
upload and returns the breeds plus a PNG mask is enough. In production you would add
request batching, input size limits, logging of inputs that score low confidence (they
feed your next round of labelling), and versioned model files so you can roll back.
For more speed on CPU, ONNX Runtime supports dynamic quantisation to int8; measure
accuracy again afterwards, because quantisation is not free.

### Key takeaways

- Export in eval mode, declare dynamic dimensions, and ship the .onnx.data file too.
- Prove the export with onnx.checker and a numeric comparison at several batch sizes.
- Reimplement preprocessing exactly, including EXIF orientation.
- Measure p50 and p95 latency on the target hardware, not your training GPU.
