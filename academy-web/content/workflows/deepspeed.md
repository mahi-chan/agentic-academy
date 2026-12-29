---
name: deepspeedai/DeepSpeed
kind: repo
url: 'https://github.com/deepspeedai/DeepSpeed'
area: AI
addedOn: '2026-12-28'
description: 'DeepSpeed is a deep learning optimization library that makes distributed training and inference easy, efficient, and effective.'
tags:
  - billion-parameters
  - compression
  - data-parallelism
  - deep-learning
  - gpu
whyUseful: |
  **44k stars** on GitHub, written mostly in Python, Apache-2.0 license, last updated 2026-12-28.

  Topics: `billion-parameters`, `compression`, `data-parallelism`, `deep-learning`, `gpu`, `inference`, `machine-learning`, `mixture-of-experts`.

  Picked from the most-starred, recently active repositories in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  The quickest way to get started with DeepSpeed is via pip, this will install
  the latest release of DeepSpeed which is not tied to specific PyTorch or CUDA
  versions. DeepSpeed includes several C++/CUDA extensions that we commonly refer
  to as our 'ops'.  By default, all of these extensions/ops will be built
  just-in-time (JIT) using [torch's JIT C++ extension loader that relies on
  ninja](https://pytorch.org/docs/stable/cpp_extension.html) to build and
  dynamically link them at runtime.

  **Requirements**
  * [PyTorch](https://pytorch.org/) must be installed _before_ installing DeepSpeed.
  * For full feature support we recommend a version of PyTorch that is >= 2.0 and ideally the latest PyTorch stable release.
  * A CUDA or ROCm compiler such as [nvcc](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/#introduction) or [hipcc](https://github.com/ROCm-Developer-Tools/HIPCC) used to compile C++/CUDA/HIP extensions.
  * Specific GPUs we develop and test against are listed below, this doesn't mean your GPU will not work if it doesn't fall into this category it's just DeepSpeed is most well tested on the following:
    * NVIDIA: Pascal, Volta, Ampere, and Hopper architectures
    * AMD: MI100 and MI200

  **Contributed HW support**
  * DeepSpeed now support various HW accelerators.

  | Contributor | Hardware                            | Accelerator Name | Contributor validated | Upstream validated |
  |-------------|-------------------------------------|------------------| --------------------- |--------------------|
  | Huawei      | Huawei Ascend NPU                   | npu              | Yes | No                 |
  | Intel       | Intel(R) Gaudi(R) 2 AI accelerator  | hpu              | Yes | Yes                |
  | Intel       | Intel(R) Xeon(R) Processors         | cpu              | Yes | Yes                |
  | Intel       | Intel(R) Data Center GPU Max series | xpu              | Yes | Yes                |
  | Tecorigin   | Scalable Data Analytics Accelerator | sdaa             | Yes | No                 |
  | KUNLUNXIN   | KUNLUNXIN XPU                      | klxpu            | Yes | No                 |

  **PyPI**
  We regularly push releases to [PyPI](https://pypi.org/project/deepspeed/) and encourage users to install from there in most cases.

  ```bash
  pip install deepspeed
  ```

  After installation, you can validate your install and see which extensions/ops
  your machine is compatible with via the DeepSpeed environment report.

  ```bash
  ds_report
  ```

  Full and current steps are in the [README](https://github.com/deepspeedai/DeepSpeed#readme).
usage: |
  If you are looking for examples using DeepSpeed please see the following resources:

  1. [DeepSpeedExamples](https://github.com/deepspeedai/DeepSpeedExamples)
  2. [Megatron-DeepSpeed](https://github.com/deepspeedai/Megatron-DeepSpeed)
  3. [DeepSpeed + AzureML](https://github.com/Azure/azureml-examples/tree/main/cli/jobs/deepspeed)
  4. [Getting Started with DeepSpeed on Azure](https://www.deepspeed.ai/tutorials/azure/)
  5. [DeepSpeed + Hugging Face Transformers Integration](https://huggingface.co/docs/transformers/deepspeed)
  6. [DeepSpeed + PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.utilities.deepspeed.html)
---
