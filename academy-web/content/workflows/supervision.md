---
name: roboflow/supervision
kind: repo
url: 'https://github.com/roboflow/supervision'
area: AI
addedOn: '2026-12-30'
description: "We write your reusable computer vision tools. \U0001F49C"
tags:
  - classification
  - coco
  - computer-vision
  - deep-learning
  - hacktoberfest
whyUseful: |
  **52k stars** on GitHub, written mostly in Python, MIT license, last updated 2026-12-30.

  Topics: `classification`, `coco`, `computer-vision`, `deep-learning`, `hacktoberfest`, `image-processing`, `instance-segmentation`, `low-code`.

  Picked from the most-starred, recently active repositories in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  Pip install the supervision package in a [**Python>=3.10**](https://www.python.org/) environment.

  ```bash
  pip install supervision
  ```

  Exporting metric results to pandas needs the `metrics` extra: `pip install "supervision[metrics]"`. For conda, uv, and installing from source, see the [install guide](https://supervision.roboflow.com/latest/#install).

  Full and current steps are in the [README](https://github.com/roboflow/supervision#readme).
usage: "**Detect and annotate**\n[RF-DETR](https://github.com/roboflow/rf-detr) returns `sv.Detections` directly, with no conversion step. Install it with `pip install rfdetr`.\n\n```python\nimport supervision as sv\nfrom PIL import Image\nfrom rfdetr import RFDETRMedium\n\nimage = Image.open(\"path/to/image.jpg\").convert(\"RGB\")\nmodel = RFDETRMedium()\ndetections = model.predict(image, threshold=0.5)\n\nannotated_image = sv.BoxAnnotator().annotate(scene=image.copy(), detections=detections)\nannotated_image = sv.LabelAnnotator().annotate(\n    scene=annotated_image, detections=detections\n)\n```\n\n\U0001F449 using another framework\n\nSupervision is model agnostic. [Connectors](https://supervision.roboflow.com/latest/detection/core/) turn the output of Roboflow Inference, Ultralytics, Transformers, SAM, Detectron2, MMDetection, YOLO-NAS, PaddleDet, NCNN, Azure AI Vision, and VLMs into the same `sv.Detections` object. Key point, depth, and classification models fit alongside detection and segmentation, as `sv.KeyPoints`, `sv.DepthMap`, and `sv.Classifications`.\n\n```python\nimport supervision as sv\nfrom PIL import Image\nfrom ultralytics import YOLO\n\nimage = Image.open(\"path/to/image.jpg\")\nmodel = YOLO(\"yolov8n.pt\")\ndetections = sv.Detections.from_ultralytics(model(image)[0])\n```\n\nRunning with [Inference](https://github.com/roboflow/inference) requires a [Roboflow API KEY](https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key), read here from the `ROBOFLOW_API_KEY` environment variable.\n"
---
