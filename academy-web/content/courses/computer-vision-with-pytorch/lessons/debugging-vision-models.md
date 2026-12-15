---
title: "Debugging vision models: errors, attention and shift"
type: handsOn
estimatedMinutes: 70
objectives:
  - "Run a pipeline checklist that catches the most common silent bugs"
  - "Use a confusion matrix and Grad-CAM to see what the classifier confuses and why"
  - "Test robustness to realistic shifts and check confidence calibration"
resources:
  - title: "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization"
    url: "https://arxiv.org/abs/1610.02391"
    type: paper
    source: "Selvaraju et al., 2016"
    note: "The method implemented in this lesson."
  - title: "On Calibration of Modern Neural Networks"
    url: "https://arxiv.org/abs/1706.04599"
    type: paper
    source: "Guo et al., 2017"
    note: "Why deep networks are overconfident, expected calibration error and temperature scaling."
exercises:
  - title: "Temperature scaling"
    prompt: |
      Collect validation logits and labels for your fine-tuned ResNet-50. Fit a single
      temperature T > 0 that minimises the cross-entropy of logits / T on validation.
      Report expected calibration error (15 bins) before and after, and confirm that
      accuracy does not change.
    hint: "Optimise log T with LBFGS so T stays positive. Dividing all logits by the same T never changes the argmax."
    solution: |
      ```python
      import torch, torch.nn.functional as F
      from torchmetrics.classification import MulticlassCalibrationError
      log_t = torch.zeros(1, requires_grad=True)
      opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)
      def closure():
          opt.zero_grad()
          loss = F.cross_entropy(logits / log_t.exp(), labels)
          loss.backward()
          return loss
      opt.step(closure)
      T = log_t.exp().item()
      ece = MulticlassCalibrationError(num_classes=37, n_bins=15)
      print("T", T, "ECE before", ece(logits.softmax(1), labels).item(),
            "after", ece((logits / T).softmax(1), labels).item())
      ```
      A fine-tuned network is usually overconfident, so T comes out above 1 and ECE
      drops, often by half or more. Accuracy is identical because the ranking of classes
      does not change.
quiz:
  - question: "Grad-CAM shows that a 'husky' prediction focuses on snow in the background. What does that suggest?"
    options:
      - "The model is working perfectly"
      - "The model may have learned a shortcut from the training data, so it can fail on huskies indoors"
      - "Grad-CAM is broken"
    answer: 1
    explanation: "If most training huskies were photographed in snow, background becomes a predictive shortcut. Test on counter-examples and rebalance the data."
  - question: "Validation accuracy is excellent but the model performs badly on photos from users' phones. What is the most likely cause?"
    options:
      - "Distribution shift between the curated dataset and real inputs"
      - "Too few epochs"
      - "The test split was too small"
    answer: 0
    explanation: "Lighting, blur, framing, compression and rotation differ between datasets and real users. Build a small evaluation set from real inputs."
  - question: "What does a well-calibrated classifier guarantee?"
    options:
      - "It is always correct"
      - "Among predictions made with about 80% confidence, about 80% are correct"
      - "Its accuracy is above 80%"
    answer: 1
    explanation: "Calibration is about confidence matching frequency, which matters when downstream logic uses thresholds on scores."
videos:
  - youtubeId: "G1hGwHVykDU"
    title: "Lecture 14: Visualizing and Understanding"
    channel: "Michigan Online"
---

Your models train and the numbers look good. This lesson is about the bugs and
blind spots that numbers do not show: preprocessing mismatches, classes the model
quietly confuses, shortcuts it has learned, inputs that differ from your dataset, and
confidence scores that cannot be trusted. Each check is quick, and together they form
the analysis section of the capstone report.

## The silent-bug checklist

Run through this before trusting any vision metric:

1. **Look at a batch after transforms**, denormalised. Wrong channel order (BGR versus
   RGB), images rotated by EXIF orientation, or crops that cut off the object all show
   up immediately.
2. **Check labels against images.** Print class names for a grid of training images.
   Shuffling images and labels separately is a classic error.
3. **Compare train and eval preprocessing.** Resize, crop, normalisation and colour
   order must match between training, evaluation and the deployed service.
4. **Confirm `model.eval()` and `torch.inference_mode()`** around every evaluation.
5. **Check for leakage.** Near-duplicate photos (the same pet shot twice) split across
   train and test inflate scores. Hash or embed images and look for close pairs.
6. **Overfit one batch** after any change to the model or loss.

## Which classes get confused

Overall accuracy hides per-class failures. A confusion matrix shows which breeds are
mistaken for which.

```python title="analyse.py"
import torch
from torchmetrics.classification import MulticlassConfusionMatrix

@torch.inference_mode()
def collect(model, loader, device):
    model.eval(); logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).float().cpu()); labels.append(y)
    return torch.cat(logits), torch.cat(labels)

def top_confusions(logits, labels, classes, k=10):
    cm = MulticlassConfusionMatrix(num_classes=len(classes))(logits.argmax(1), labels)
    cm.fill_diagonal_(0)
    vals, idx = cm.flatten().topk(k)
    n = len(classes)
    return [(classes[i // n], classes[i % n], int(v)) for v, i in zip(vals, idx)]
```

On pets you will typically see look-alike pairs: Staffordshire Bull Terrier versus
American Pit Bull Terrier, British Shorthair versus Russian Blue. Some confusions are
reasonable (the breeds genuinely look alike, and labels may be noisy); others point to
missing variety in the training data.

## Where the model looks: Grad-CAM

Grad-CAM weights the last convolutional feature maps by the gradient of the target
class score, giving a coarse heat map of the regions that drove the prediction.

```python title="gradcam.py"
import torch, torch.nn.functional as F

class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))

    def __call__(self, x, class_idx=None):
        self.model.eval()
        logits = self.model(x)
        class_idx = logits.argmax(1) if class_idx is None else class_idx
        self.model.zero_grad()
        logits.gather(1, class_idx.view(-1, 1)).sum().backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)           # (B, C, 1, 1)
        cam = F.relu((weights * self.acts).sum(1, keepdim=True))      # (B, 1, h, w)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam / cam.amax(dim=(2, 3), keepdim=True).clamp_min(1e-8)
        return cam.squeeze(1).detach(), class_idx

# usage with the fine-tuned ResNet-50: cam, pred = GradCAM(model, model.layer4)(images)
```

Overlay the map on the image (for example with matplotlib's `imshow` and an `alpha` of
0.4). Healthy maps cover the animal's face and body. Maps that light up the background,
a collar, a watermark or a cushion reveal **shortcut learning**: the model has found a
cue that happens to correlate with the label in your data. Grad-CAM is a coarse,
imperfect tool, so treat it as a prompt for investigation, then confirm by testing
images where the cue is absent.

## Robustness to realistic shift

Your test split was photographed and curated like the training data. Real inputs are
not. Re-evaluate the test set under transforms that imitate production: JPEG
compression (`v2.JPEG(quality=30)`), blur (`v2.GaussianBlur`), darker images
(`v2.ColorJitter(brightness=(0.3, 0.5))`), small rotations and off-centre crops. Report
accuracy under each. A drop of a few points is normal; a collapse under one transform
tells you which augmentation to add. Best of all, collect fifty real photos from the
intended users and label them; that small set is often more informative than the whole
benchmark.

## Calibration

Modern networks are overconfident: a 95% score might be right 85% of the time. If
anything downstream thresholds on confidence (for example, "ask a human when confidence
is below 0.6"), measure **expected calibration error** with TorchMetrics'
`MulticlassCalibrationError` and fix it with temperature scaling, as in the exercise.
It is one parameter, fitted on validation, and it never changes accuracy.

## Write it down

Collect the outputs of these checks in one place: the top confusions, a page of
Grad-CAM overlays, the shift table and the calibration numbers. That page is the
analysis section of the capstone report, and it tells the next person exactly where the
model can and cannot be trusted.

### Key takeaways

- Run the silent-bug checklist before trusting a metric.
- Use a confusion matrix to find which classes fail, and Grad-CAM to see why.
- Evaluate under realistic shifts and on a small set of real user inputs.
- Measure calibration and fix it with temperature scaling when scores drive decisions.
