# EAGLE-4, next release (unreleased)

These notes collect the changes since 0.1.5 until the next release is cut.

## vLLM: eagle 0.1.0 engines are no longer supported

`eagle-harness` now runs on vLLM 0.36.0rc1 with the eagle-harness verify hooks
([compatibility](../compatibility.md#vllm-0360rc1)), built from source ([install](../install.md#vllm-cuda)). The eagle
0.1.0 vLLM engine (`vllm==0.32.0rc1.dev283+eagle.N`, the `+eagle.N` wheels on the EAGLE-4 index and the `eagle-4-vllm`
images) is no longer supported: the plugin registers nothing there and `eagle-harness-check` lists the missing
hooks. Keep eagle-harness 0.1.5 or earlier with that engine. SGLang and TokenSpeed are unchanged.

What changes for vLLM users ([migration](../migration.md#from-the-eagle-010-vllm-engine-to-vllm-0360rc1)):

- **Configuration key.** The method's JSON config goes in `"speculator_options"` of `--speculative-config`, in place
  of `"method_config"`. The keys inside are unchanged. `VLLM_USE_V2_MODEL_RUNNER=1` is no longer needed.
- **Cost tables.** Tables are keyed on the vLLM release, `vllm 0.36.0rc1`, so a rebuild of the same release keeps
  them. Tables calibrated on the eagle 0.1.0 engine are refused. Calibrate again, and again after every vLLM update
  ([calibration](../calibration.md#calibrate-again-after-a-vllm-update)).
- **No native target decode.** A chain schedule that selects width 0 refuses startup.
- **Refused settings.** Both modes refuse adaptive verification, non-standard rejection sampling, trace replay,
  Qwen4Exp targets, batch-size schedules that vLLM drops, latent-MoE drafts on all-to-all expert parallelism, and
  latent-MoE drafts with data parallelism and `prefill_skip_draft_verification`.
  Tree mode also refuses latent-MoE drafts with data parallelism, and the settings and target layers its verify does
  not cover, including KV cache groups with strided kernel blocks ([list](../compatibility.md#settings-vllm-refuses)).
- **Linear backend.** `--linear-backend flashinfer_cutedsl` needs a Blackwell GPU; leave it out on H200.

The vLLM speed and correctness measurements in the [support matrix](../support-matrix.md) were taken on the eagle
0.1.0 engine and have not been repeated on vLLM 0.36.0rc1.
