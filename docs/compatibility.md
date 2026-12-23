---
type: reference
owner: eagle-harness
last_verified: 2026-10-20
---

# Compatibility and versioning

An engine must provide every hook the plugin uses. A version number alone does not prove compatibility.
Use the exact release pins in [release settings](release.env), then run the checks in
[installation](install.md). Hook ranges below describe admission, not a promise that stock upstream
packages include the hooks or that every configuration in the range has been measured.

## Engine and runtime selection

| Component | Hook admission range or requirement | Release setting or recipe |
|---|---|---|
| SGLang CUDA | `>=0.5.23.dev0,<0.6` with hooks | `EAGLE_SGLANG_VERSION` in release settings |
| SGLang ROCm | SGLang hooks plus the ROCm verification integration | `EAGLE_ROCM_VERSION`, [AMD recipe](quickstart-amd.md) |
| vLLM | `>=0.36.0rc1.dev0` with the eagle-harness verify hooks | built from source, [vLLM install](install.md#vllm-cuda) |
| TokenSpeed | `>=0.1.1,<0.2` with hooks and matching native packages | `EAGLE_TOKENSPEED_VERSION` and `EAGLE_TOKENSPEED_AUX_REQUIREMENTS` |
| FlashInfer, CUDA SGLang | `>=0.7.2` | CUDA installation, not ROCm |
| Python | Package metadata allows 3.10 and newer | CUDA recipes use 3.12, the ROCm wheel requires 3.10 |
| PyTorch and GPU runtime | Match the engine's dependency closure | [CUDA and ROCm requirements](install.md#requirements) |
| GPU and model pair | Configuration-specific qualification | [Support matrix](support-matrix.md) |

The release index carries patched engines with local version labels. Install those exact versions rather
than assuming that the extras resolve to a compatible stock engine. TokenSpeed's scheduler, kernel and control-plane
packages must come from the same release source as its runtime package.

### vLLM 0.36.0rc1

On vLLM, eagle-harness needs vLLM 0.36.0rc1 with the eagle-harness verify hooks: the speculator hooks
`BaseSpeculator.custom_sampler` and `BaseSpeculator.prepare_verify_inputs`, the linear-attention verify extension
(`LinearAttnVerifyExtension` with the GDN and Mamba2 spec rows, and a `verify_extension` slot on
`QwenGatedDeltaNetAttention` and `MambaMixer2`), and `SharedExperts.disable_aux_stream()`. `HOOK_MAP` in
`eagle_harness/vllm/adapter.py` lists every name the plugin checks. No published wheel carries these hooks yet.

The eagle 0.1.0 vLLM engine (`0.32.0rc1.dev283+eagle.N`, the `+eagle.N` wheels and the `eagle-4-vllm` images) is
no longer supported. Its registry, configuration key and hook names differ, so the plugin registers nothing there and
`eagle-harness-check` lists the missing hooks. Serve that engine with eagle-harness 0.1.5 or earlier.

Native target decoding (a chain schedule with width 0) is not available on vLLM 0.36.0rc1. Cost tables are keyed
on the release, `vllm 0.36.0rc1`, so calibrate again after a vLLM update
([calibration](calibration.md#calibrate-again-after-a-vllm-update)). `--linear-backend flashinfer_cutedsl`
needs a Blackwell (SM100) GPU; on H200 leave it out.

The same ranges are in two places that a test keeps equal: the `sglang`, `vllm` and `tokenspeed` extras in
`pyproject.toml` and `HOSTS` in `eagle_harness/compat.py`.

## What happens at load time

Each engine process loads the plugin and checks the hooks:

| situation | result |
|---|---|
| every hook matches, version in range | the method registers |
| every hook matches, version outside the range | the method registers, and a warning says the pair is untested |
| a hook is missing or its parameters changed | nothing registers, one error names each mismatch and the fix, the engine runs without the method |
| hardware outside the kernel tiers | the server refuses `EAGLE_HARNESS` at startup with the reason |

The plugin never raises during loading, so installing eagle-harness cannot break an engine install. Run
`eagle-harness-check` to see the same verdict without starting a server ([Troubleshooting](troubleshooting.md)).

TokenSpeed admits two plugin contracts. A TokenSpeed that publishes `PLUGIN_CAPABILITIES` must list
every capability in `REQUIRED_CAPABILITIES` (`eagle_harness/tokenspeed/hooks.py`) and keep the plugin
API version the adapter was written for. On that line the version changes only for a breaking change. The
release engine (`0.1.1+eagle.N`) publishes no capabilities and must report plugin API version 4 or
later. In both cases the adapter then checks the names and parameters of the hooks it calls. The two lines
name the tree-policy methods the adapter overrides differently, and the adapter overrides both sets.

## Structured output on vLLM

A tree-mode batch containing a JSON, regex, or forced-tool grammar request is verified as chains: each request's
drafted tokens are checked in their tree order as one linear sequence. vLLM supplies grammar masks for a linear
draft sequence, which are not valid for the different ancestry of a tree node, so the batch is staged as chains
under those masks. Output stays exact, but fewer tokens are accepted per round, also for the unconstrained requests
sharing that batch. Chain mode continues to use vLLM's own rejection sampler.

This is a correctness fallback, not accelerated tree-constrained decoding. Tree acceleration for these requests
requires the host to supply grammar masks for each node's actual ancestry. A token limit can still truncate a valid
JSON prefix; clients must check the finish reason and validate the completed response against their schema.

## Model-specific hooks

In tree mode the speculator sets the `verify_extension` of the target's GDN (`QwenGatedDeltaNetAttention`) and
Mamba2 / NemotronH (`MambaMixer2`) layers when the target loads, so their spec-decode rows run the tree kernels.
Chain mode leaves them to vLLM's own kernels.

Nemotron latent-MoE drafts call `SharedExperts.disable_aux_stream()`. The draft disables its shared expert's
auxiliary stream before graph capture because conditional graph bodies cannot join that stream. Other layers retain
their stream settings. Both hooks are part of the plugin's load-time check.

## Settings vLLM refuses

The method refuses these settings at startup with the reason, rather than serving them unverified or slower than
priced. In both modes:

- adaptive verification, a `rejection_sample_method` other than `standard`, and trace replay;
- Qwen4Exp targets (also when loaded through an alias such as `Qwen4MoeForConditionalGeneration`);
- a batch-size schedule that vLLM drops: on a MoE target with `data_parallel_size` above 1, or with
  `prefill_skip_draft_verification`;
- a latent-MoE draft where its MoE would use all-to-all kernels: expert parallelism together with data or prefill
  context parallelism. Tensor parallelism, with or without expert parallelism, is allowed;
- a latent-MoE draft with `data_parallel_size` above 1 together with `prefill_skip_draft_verification`. Its MoE
  exchanges tokens across data-parallel ranks, and vLLM builds whose idle ranks draft a full round in their dummy
  steps, while busy ranks draft none, leave those exchanges out of step;
- a chain schedule that selects native target decode (width 0).

Tree mode (`node_top_k` above 1) also refuses:

- pipeline or decode context parallelism, microbatching, batch-sharded sampling, probabilistic drafts and
  `prefill_skip_draft_verification`;
- a latent-MoE draft with `data_parallel_size` above 1, with or without expert parallelism: its MoE exchanges tokens
  across data-parallel ranks, whose tree drafters do not run in step;
- KV connectors or KV offloading, auxiliary outputs, ReplaySSM, a quantized KV cache and platforms other than CUDA;
- a target that takes its samplers from its own model state, so the tree rejection sampler would not run;
- target layers the tree verify does not cover: attention not on `--attention-backend CUSTOM`, or with a sliding
  window, logits soft cap, sinks or ALiBi; GDN and Mamba2 layers with a conv width other than 4, a conv state that
  is not 16-bit, or an unsupported state dtype; GDN layers with a key head dim that is not a power of 2 or a beta
  scale other than 1; and every other KV cache layer type;
- KV cache groups with strided kernel blocks (`kernel_block_stride` above 0), as packed sliding-window pages on a
  hybrid target have. The error names the group, its kernel block size and its stride.

Chain mode (`node_top_k` 1) drafts with vLLM's own EAGLE loop, so the tree-mode list does not apply to it.

## Versioning

eagle-harness versions follow `MAJOR.MINOR.PATCH`. Releases are cut from Conventional Commits: before 1.0, a `feat`
commit or a breaking change raises the minor version and a `fix` or `perf` commit the patch version. Each release's
`CHANGELOG.md` entry lists them.

Pin the exact engine build in [release settings](release.env). The patched wheels use the release index,
not the upstream PyPI projects. Unpinned resolution can select a different build without the required hooks.
