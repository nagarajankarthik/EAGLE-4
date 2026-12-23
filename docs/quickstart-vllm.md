---
type: tutorial
owner: eagle-harness
last_verified: 2026-10-21
---

# vLLM guide

Serve Qwen3.8-27B and its EAGLE-4 draft with vLLM. The first server uses a fixed tree and
needs no preparation. The measured recipe adds cost tables you calibrate once and a packaged schedule that
narrows the tree at high load.

## Start a server

Install vLLM and EAGLE-4 with the [vLLM install commands](install.md#vllm-cuda), then start the server. The model
and the draft download from Hugging Face on the first start:

```bash
vllm serve Qwen/Qwen3.8-27B --attention-backend CUSTOM \
  --speculative-config '{"method": "eagle_harness", "model": "EAGLE-Corp/Qwen3.8-27B-EAGLE4", "speculator_options": {"mode": "static", "node_top_k": 4, "tree_depth": 14, "max_verify_width": 16}}'
```

The command serves on one GPU. Add `--tensor-parallel-size 4` to serve on four, as the measured recipe below does.
On Blackwell GPUs the measured recipe also passes `--linear-backend flashinfer_cutedsl`. That backend needs SM100,
so leave it out on H200 and other Hopper GPUs.

The tree drafts 14 steps with 4 candidates per step and verifies 16 tokens. Tree verification needs the `CUSTOM`
attention backend, an unquantized KV cache and a CUDA GPU. [Compatibility](compatibility.md#settings-vllm-refuses)
lists the settings the method refuses at startup.

## Send a request

When the server logs `Application startup complete`, send a request from another terminal:

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3.8-27B", "messages": [{"role": "user", "content": "Explain how a hash table works."}], "max_tokens": 256}'
```

The response holds the generated message. Before timing, run one untimed pass of your workload at each concurrency
to compile kernels and fill any live cost caches
([benchmark warm-up](faq.md#what-should-i-warm-up-before-timing-a-benchmark)).

## The measured recipe

The TP4 vLLM rows of the [support matrix](support-matrix.md#011-speed-by-engine-and-concurrency) stop the tree early when another
draft step costs more than it gains, from cost tables measured on your GPUs. At 20 or more running requests the
packaged rounds file narrows the verified tokens from 16 to 4
([high-load rows](support-matrix.md#010-high-load)). Both live in one directory. Those rows and the rounds file were
measured on the eagle 0.1.0 vLLM engine and have not been repeated on vLLM 0.36.0rc1.

Stop any server on these GPUs, then calibrate once and add the rounds file:

```bash
eagle-harness calibrate --engine vllm --model Qwen/Qwen3.8-27B --draft EAGLE-Corp/Qwen3.8-27B-EAGLE4 --tp 4 \
  --engine-args '{"linear_backend":"flashinfer_cutedsl"}' --output calibration-vllm-tp4
mkdir -p calibration-vllm-tp4/rounds
python -c 'import shutil; from importlib.resources import files; shutil.copy(files("eagle_harness.core") / "profiles/vllm-qwen38-tp4/rounds/tree.json", "calibration-vllm-tp4/rounds/")'
```

On H200, leave out `--engine-args` here and `--linear-backend flashinfer_cutedsl` in the serve command below.
Calibration refuses an existing output directory. It measures batch-one costs, not full high-concurrency serving,
and new measurements are not the exact table bytes of the release benchmark. The rounds file is measured for this
model pair on B300 at TP4 only ([profile notes](../eagle_harness/core/profiles/vllm-qwen38-tp4/README.md)).
The tables are keyed on the vLLM release (`vllm 0.36.0rc1`), not the build, so calibrate again after you update vLLM
([which tables load](calibration.md#which-tables-a-server-loads)).

Then serve with the measured settings, from the directory that holds `calibration-vllm-tp4`:

```bash
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
vllm serve Qwen/Qwen3.8-27B --tensor-parallel-size 4 \
  --max-model-len 32768 --gpu-memory-utilization 0.85 --max-num-seqs 64 \
  --seed 721 --no-enable-prefix-caching \
  --linear-backend flashinfer_cutedsl --reasoning-parser qwen3 --attention-backend CUSTOM \
  --speculative-config '{"method": "eagle_harness", "model": "EAGLE-Corp/Qwen3.8-27B-EAGLE4", "speculator_options": {"mode": "static", "node_top_k": 4, "tree_depth": 14, "max_verify_width": 16, "data_path": "calibration-vllm-tp4"}}'
```

With INFO logging the server prints `eagle_harness: tree verify width per batch size from <path>` when it loads the
rounds file. Without `rounds/tree.json` the verify width stays 16 at every batch size. Do not point `data_path` at
the packaged rounds-only directory, because it has no cost tables. Sampling, logprobs and structured output have
their own limits in the [known limits](known-limits.md#requests).
