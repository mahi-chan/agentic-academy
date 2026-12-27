---
name: Covex-Code/covex-neuron
kind: repo
url: 'https://github.com/Covex-Code/covex-neuron'
area: AI
addedOn: '2026-12-27'
description: 'Performance-engineered production LLM inference engine and NKI kernel stack for AWS Trainium, built on vLLM.'
tags:
  - aws-trainium
  - llm-inference
  - mixture-of-experts
  - neuron-sdk
  - nki
whyUseful: |
  **3.4k stars** on GitHub, written mostly in Python, Apache-2.0 license, last updated 2026-12-27.

  Topics: `aws-trainium`, `llm-inference`, `mixture-of-experts`, `neuron-sdk`, `nki`, `pytorch`, `vllm`.

  Picked as repo of the day: it is one of the most-starred new repositories on GitHub this month. Read its README before you install it, and check what it needs access to.
setup: |
  **1. Install**
  Run on an AWS Neuron DLAMI environment (see the [Trainium Setup Guide](https://github.com/Covex-Code/covex-neuron/blob/main/docs/getting-started/setup-guide.md) for SDK prerequisites and instance setup):

  ```bash
  git clone https://github.com/Covex-Code/covex-neuron.git
  cd covex-neuron
  pip install --extra-index-url=https://pip.repos.neuron.amazonaws.com -e .
  pip install -e contrib/models/ergo
  ```

  **2. Serve Amazon Ergo on `trn2.48xlarge`**
  Download the [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo) checkpoint to local NVMe and prepare the fast tokenizer folder once as shown in the [Amazon Ergo Serving Guide](https://github.com/Covex-Code/covex-neuron/blob/main/contrib/models/ergo/README.md#usage). First startup takes ~47 minutes on an empty compile cache (~29 minutes warm when caching converted weights via `VLLM_NEURON_ERGO_SHARD_CACHE`):

  ```bash
  export NEURON_SKIP_EFA_AFFINITY=1
  export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=14400
  export VLLM_NEURON_ERGO_SHARD_CACHE=/path/to/ergo-shards

  vllm serve /path/to/Ergo --tokenizer /path/to/ergo-tok --served-model-name ergo \
      --tensor-parallel-size 64 --decode-context-parallel-size 8 \
      --max-model-len 524288 --max-num-batched-tokens 2048 --max-num-seqs 32 \
      --enable-chunked-prefill --enable-prefix-caching \
      --kv-cache-dtype auto --gpu-memory-utilization 0.86 \
      --additional-config '{"neuron_config": {
          "on_device_sampling_config": {},
          "num_batched_tokens_buckets": [2048], "kv_segment_size_buckets": [2048],
          "num_seqs_buckets": [1, 2, 4, 8, 16, 32],
          "decode_context_length_buckets": [65536, 262144],
          "kv_cache_overcommit": true}}' \
      --port 8000
  ```

  **3. Send a Request**
  Pass `"enable_thinking": false` and a `max_tokens` cap for a quick non-reasoning check:

  ```bash
  curl http://localhost:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{
          "model": "ergo",
          "messages": [{"role": "user", "content": "Explain prefix caching in one sentence."}],
          "max_tokens": 64,
          "chat_template_kwargs": {"enable_thinking": false}
      }'
  ```

  Full and current steps are in the [README](https://github.com/Covex-Code/covex-neuron#readme).
usage: |
  The [README](https://github.com/Covex-Code/covex-neuron#readme) shows how to use it, with examples.
---
