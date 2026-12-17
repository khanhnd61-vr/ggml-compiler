# Changelog

## Unreleased

- Lowerings: depthwise convolution (`conv_2d_dw`, 1-D and 2-D, batch norm folded into it),
  `aten.constant_pad_nd` (`pad`, `ggml_pad_ext`; any value, negative widths crop, symbolic widths),
  and `sum` / `mean` over any dims.
- Fixed: comparisons with a constant tensor of more than one element raised `ValueError`;
  `cat` and strided slices over symbolic sizes raised `TypeError`; a view of a transposed or
  permuted value aborted the process when the GGUF loaded (the layout pass now inserts a `cont`).
- docs/EXPORT.md: the token recipe and every caller-side step in the metadata, each input's value
  range, a host-side check against deployment's whole pipeline on raw observations, evidence only
  against references the porter did not write, and everything kept in the work directory.
  docs/OPS.md: splitting fused projections to stay within 4 dims.
- `verify --ref` skips reference keys that are not program outputs, and lists them. It fails if the
  file holds none of them.
- The generated `NAME-check` loads the runtime's model and the compiled builders one after the
  other, not together, so a model above half of the device's memory can be checked.
- docs/EXPORT.md: language instructions as run-time inputs, discrete inputs checked on deployment's
  own values, the token-id construction in the I/O contract, evidence for every checklist item.
- `ggml_compiler.vla`: a serving manifest, stored in the GGUF's metadata under `vla`, that names a
  policy's inputs and outputs by role with the preprocessing of each (image size and
  normalization, token padding, state and action statistics), so a host such as vla.cpp's
  `vla-server` runs a compiled policy without model-specific code. `compile` checks a manifest
  against the program; the ACT example fills one from the checkpoint. [docs/SERVING.md](docs/SERVING.md).
- Runtime: `ggml_compiler_load_on` loads a model onto a `ggml_backend_t` the application initialized
  (any ggml backend) and owns it from then on. `GGML_COMPILER_EXTERNAL_GGML=ON` builds the runtime
  against an enclosing project's `ggml` target instead of fetching llama.cpp, with the tag checked.
- `Program.single` takes `metadata`.
- `examples/corp`: CoRP (LIBERO), compiled from its own checkout with a manifest and served by
  vla.cpp with no code added to either project; CPU 7.1e-7 and CUDA 6.1e-4 against its PyTorch.
  [docs/VLA_CPP.md](docs/VLA_CPP.md) walks through it as the recipe for the next model.
- ggml from llama.cpp v1.0.0 (was b11223), the tag vla.cpp builds on. `ggml_compiler_version()` names
  the ggml actually linked, the host's tag under `GGML_COMPILER_EXTERNAL_GGML`.
- Under `GGML_COMPILER_EXTERNAL_GGML` the runtime is a static library linked into the host, so hosts
  ship no separate `libggml_compiler_rt` and keep one ggml per process
  (`GGML_COMPILER_RT_LIBRARY_TYPE=SHARED` for the old behavior).

## 0.1.0

First release.

- Compiles a PyTorch model (through `torch.export`) or an ONNX model into a GGUF that holds the
  weights and the compiled op graph, run by one prebuilt runtime (`libggml_compiler_rt`, a C API
  with Python bindings) on the CPU and CUDA backends of ggml. Optionally emits readable C++ that
  builds the same ggml graphs and matches the runtime bit for bit.
- Multi-stage programs with a driver: calls, fixed-count loops with per-step scalars and slices,
  entry points, persistent state, symbolic dims bound at run time, and loop-invariant hoisting.
- `ggml_compiler.causal_lm` turns a Hugging Face causal LM or VLM into prefill, decode and
  on-device greedy generation over an in-place KV cache. `ggml_compiler.Generator` drives it.
- Optimization levels `O0` to `O3` with named flags; per-tensor weight types (ggml's float and
  quantized types) through a dtype policy; `llama_cpp_policy` to run the same weight bytes as a
  llama.cpp GGUF; import of NVIDIA ModelOpt fake-quantized models.
- Tested on Qwen3 0.6B and 1.7B, SmolLM2 1.7B, DeepSeek-R1-Distill-Qwen 1.5B, Gemma 4 E2B (language
  model), SmolVLM2 500M, Qwen3-VL 2B, and the LeRobot policies ACT, SmolVLA, pi0, pi0.5, GR00T
  N1.7 and Diffusion Policy: see [docs/MODELS.md](docs/MODELS.md).
- Linux x86-64 wheel with the CPU runtime; CUDA through a source build.
