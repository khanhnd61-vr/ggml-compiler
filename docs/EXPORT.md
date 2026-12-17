# Writing an export script

This guide is for a coding agent that has a PyTorch implementation of a model and must compile it
into ggml C++ source with ggml-compiler. It covers how to write the export script and how to show
that the compiled program computes what the PyTorch model computes.

Read these pages in this order before you write any code:

1. [USAGE.md](USAGE.md), the API reference: `Program`, `Stage`, `Driver`, `compile`, `Session` and
   the CLI.
2. This page, in full.
3. [OPS.md](OPS.md), the operations that compile, with workarounds for those that do not.

Then follow the [workflow](#workflow) below, step by step, under the [rules](#rules). You are done
when every item of the [checklist](#checklist) holds. The scripts in `examples/*/export.py` are
worked examples:

| Example | Shows |
|---|---|
| `act` | One forward pass, wrapped so that inputs and outputs are plain tensors |
| `smolvla`, `pi` | A prefix stage that fills a KV cache, then a 10-step flow-matching loop; the instruction as run-time token ids and a mask |
| `groot` | Three stages; a prompt layout fixed at compile time; a patched forward that removes `.tolist()` |
| `diffusion` | Scheduler coefficients as loop scalars; per-step noise as a sliced input |

- [What to deliver](#what-to-deliver)
- [Rules](#rules)
- [Environment](#environment)
- [Workflow](#workflow)
  1. [Read the inference path](#1-read-the-inference-path)
  2. [Draw the boundary](#2-draw-the-boundary)
  3. [Split the model into stages](#3-split-the-model-into-stages)
  4. [Write the stage functions](#4-write-the-stage-functions)
  5. [Choose example inputs](#5-choose-example-inputs)
  6. [Check the stages against the model](#6-check-the-stages-against-the-model)
  7. [Compile a cut-down model first](#7-compile-a-cut-down-model-first)
  8. [Compile the full model](#8-compile-the-full-model)
  9. [Verify](#9-verify)
- [When the compile fails](#when-the-compile-fails)
- [Template](#template)
- [Checklist](#checklist)

## What to deliver

1. **An `export.py`** that defines `program()`. The function takes no required arguments (it reads
   its configuration from keyword defaults or environment variables) and returns a
   `ggml_compiler.Program`. Then this command, run in your work directory,

   ```bash
   ggml-compiler compile export.py:program --out out/NAME --emit gguf,cpp --name NAME
   ```

   writes, inside the work directory:

   ```
   out/NAME/
     model.gguf                 weights + the compiled program
     cpp/NAME.cpp, cpp/NAME.h   one ggml graph builder per stage
     cpp/main.cpp               NAME-check: the builders against the runtime
     cpp/CMakeLists.txt
     report.json                ops per stage, each weight's stored type, inputs and outputs
     example_inputs.npz, example_inputs.bin, reference_outputs.npz
   ```

   `NAME.cpp` is the ggml source code. Each line names the PyTorch module and source line it
   came from.

2. **Evidence that the program is correct**:
   - the stage functions reproduce the model's own inference in PyTorch ([step 6](#6-check-the-stages-against-the-model));
   - `ggml-compiler verify` passes on CPU and on CUDA ([step 9](#9-verify));
   - a host that follows the I/O contract gets the original's deployed output ([step 9](#9-verify));
   - `NAME-check` reports `bit-identical` on both backends.

3. **The I/O contract**, in the artifact's metadata ([step 2](#compile-time-and-run-time-records)):
   each input's and output's name, shape, dtype, value range and units; every step the caller
   does before and after the program, so that a host without the model's Python code can follow
   it; and everything fixed at compile time.

4. **A `REPORT.md`** next to `export.py`, with:
   - the commands that reproduce every result, from a fresh environment to `NAME-check`, with
     real paths, not placeholders, each run as written after the last compile;
   - the measured errors of each check, on the final artifact, each with its reference: step 6,
     `verify` on CPU and CUDA, against the stages and against the original model;
   - the I/O contract (item 3);
   - the values each discrete input was checked with, verbatim (every instruction, task, camera
     and embodiment), and where you took them from;
   - every deviation from the original code and every decision you made on your own, with the
     reason;
   - the problems you met and how you solved them, and anything left undone.

## Rules

- **Work in one directory of your own**, for example `work/NAME/` in the ggml-compiler checkout.
  `export.py`, `REPORT.md`, check scripts, lowerings, outputs, logs and copies of upstream files
  all go there, not in `/tmp` or at the root of the checkout. Only the runtime build and the
  virtual environment may stay where the installation puts them.
- **Don't modify ggml-compiler** (`ggml_compiler/`, `runtime/`, `examples/`), not even
  temporarily. For a missing op or a wrong lowering,
  [register a lowering](OPS.md#adding-a-lowering-for-a-missing-op) in a file in your directory and
  import it from `export.py`. If you believe the compiler itself is wrong, reduce the problem to a
  minimal script, work around it in your own code, and describe it in `REPORT.md`.
- **Don't modify the upstream model source** or its installed package. Patch on the instance in
  your script ([step 4](#4-write-the-stage-functions)).
- **Don't loosen a tolerance** to make a check pass, and don't compare against your own stages
  only: the original model is the reference.
- **Work without asking questions.** Nobody is there to answer. When this guide does not settle
  something, choose the option closest to the original model's deployment, and record the choice
  in `REPORT.md`.
- **Show evidence, not arguments.** Every checklist item is met by a command you ran and its
  output, recorded in `REPORT.md`. If you believe an item does not apply, show the upstream code
  that proves it. A claim about deployment ("this checkpoint has one task") needs the line of
  deployment code that makes it true. A check is evidence only against a reference you did not
  write: your function against a copy of itself, or the original fed your own input
  construction, proves nothing about the contract. Say against what each number was measured.

## Environment

Run the export in the environment where the original model runs: its library versions define
the reference outputs. ggml-compiler needs `torch>=2.11`, `numpy`, `gguf`, `pyyaml` and `sympy`.
Install it with `pip install ggml-compiler`, which includes a CPU runtime. Alternatively, install
from a checkout whose runtime is built (`build/` or `build-cuda/`), which you need for CUDA. The
CUDA checks need only that runtime, not a CUDA build of PyTorch:
`python -c "from ggml_compiler.runtime import has_backend; print(has_backend('cuda'))"` says
whether they can run. A warning from the model's code that CUDA is unavailable is about PyTorch.

Use the revision of the model code that deployment uses, and record it. If the checkpoint was
written by another revision than the one you install (config keys the code rejects, processor
steps it no longer registers), record both revisions and what you changed to load it, and check
that your reference still runs deployment's inference path.

Check `torch.__version__` before installing. If the environment pins other packages, install with
`--no-deps` and add the missing dependencies by hand; don't let pip silently replace the model's
torch. Don't modify an environment that other people or jobs share without asking.

## Workflow

### 1. Read the inference path

Find the function that produces the model's output in deployment, for example `select_action`,
`predict_action_chunk`, `generate`, or `forward` in eval mode. Read it, and everything it calls,
from top to bottom; read large files section by section. Keep your notes, with file and line, in
a file in your work directory. Write down:

- **Preprocessing** before the network (resize, crop, scaling, normalization, tokenization,
  padding), and **post-processing** after it (de-normalization, slicing, clipping), including the
  steps the environment or evaluation script runs around the policy. Copy each formula and
  convention (value range and dtype at each step, component order, sign choices) as the code
  writes it, with its line; don't derive it again.
- **Loops**: denoising or flow-matching steps, autoregressive decoding, recurrent unrolls. Note
  each loop's trip count and its per-step values (timesteps, scheduler coefficients).
- **Randomness**: `torch.randn`, `torch.rand`, sampling.
- **Values that come from the data but are fixed in deployment**: the image size, the number of
  cameras, an embodiment id, attention masks that do not depend on the instruction.
- **Values that change in deployment**, from one episode or call to the next: the language
  instruction above all. Find where deployment sets each input, not where a default is declared,
  and follow it down to the function that produces the value.
  For a LeRobot policy evaluated in simulation, `lerobot_eval.py` reads the task text from the
  environment for every episode, and the policy reads it from `batch["task"]`; a config value
  such as `default_task` is only a fallback. Such a value is a run-time input of the program,
  never fixed at compile time ([step 2](#language-instructions)).
- **Python code that reads tensor values**: `.item()`, `.tolist()`, `if tensor...`,
  `.nonzero()`, boolean indexing. torch.export cannot trace these.
- **How the weights are loaded**, and the dtype inference runs in. The reference must use the
  numerics of deployment (usually f32, even for a bf16 checkpoint).

Run the original once on a fixed input and keep its output. Everything after this is compared
against it.

### 2. Draw the boundary

A program takes tensors in and gives tensors out. Decide what is compiled and what stays with the
caller:

| The caller keeps | The program computes |
|---|---|
| Decoding images and resizing them to the compiled size; tokenizers and chat templates | Pixel scaling, normalization and patch extraction (`x / 255`, `(x - mean) / std`) |
| Generating random numbers, passed in as an input | The flow-matching or diffusion updates that use that noise |
| Choosing a task, prompt or embodiment by name | Lookups by index in a table (`F.embedding`) |
| Anything whose shape depends on the data | State assembly, normalization and padding; action de-normalization and decoding |

Put as much as you can in the program, because what the program computes the caller cannot get
wrong. This includes steps the original runs outside the policy, in the environment or the
evaluation script, when they are tensor ops. Example inputs fix the shapes and the batch size;
[symbolic dims](USAGE.md#symbolic-dims) give a range where one is needed.

#### Language instructions

A policy that follows a language instruction takes it at run time. The caller applies the chat
template and the tokenizer; the program takes the token ids (`[1, L]`, int) and a mask, and
computes everything after them: embeddings, the positions of image tokens and placeholders,
attention masks. Pad the ids to a fixed maximum with a mask (`examples/smolvla`), or give `L` a
[symbolic dim](USAGE.md#symbolic-dims). Padding is simpler; check on the original that a padded
prompt gives the output of the same instruction at its own length. Use a symbolic dim when it
does not, after reading [OPS.md](OPS.md#known-issues) on what fails over a symbolic length. One
artifact must serve every instruction deployment uses; one artifact per instruction is not a
deployment. Fix the instruction at compile time only if deployment's code passes one fixed text,
and quote that code in `REPORT.md`.

A host must be able to build the ids from the artifact's metadata and a tokenizer alone. The
metadata names the tokenizer (repository and revision) and gives the template's exact text, each
special or placeholder token with its id and how it is added to the tokenizer, the number of
image tokens per camera, the maximum length, and the padding id and side. Write the construction
as a function in `export.py` (for example `build_tokens(instruction, tokenizer)`) that imports the
tokenizer library but never the model's package, and use it in your checks.

#### Compile-time and run-time records

Record what you fixed at compile time in `Program(specialized={...})`. Record what the caller
needs at run time in `Program(metadata={...})`: for each input its dtype, layout and value range
(`float32 RGB in [0, 1], NCHW`) and each step that produces it, with the dtype the step works in;
for each output its units and each step that decodes it; task names in index order. Each record
must describe what the program actually does. Metadata is stored in the GGUF and read back with
`Session.metadata` or `ggml_compiler_metadata`. A robot policy records its preprocessing as a
`vla` serving manifest (`ggml_compiler.vla`, [SERVING.md](SERVING.md)), which a host such as
vla.cpp's `vla-server` reads to run the program with no model-specific code. What the manifest
cannot express (the token recipe, camera flips, state assembly, action decoding) goes under
another key of the same metadata.

### 3. Split the model into stages

| Model | Program | Example |
|---|---|---|
| One forward pass | `Program.single(module, example_inputs, input_names, output_names)` | `act` |
| Encoder plus an iterative head (flow matching, DDIM) | An `encode` stage, a `step` stage in `loop(n, body, carry={"x": "noise"}, scalars={"t": [...]})`, and an optional `finish` stage | `smolvla`, `pi`, `groot` |
| Fresh noise at every step (DDPM) | `loop(..., slices={"z": "step_noise"})` over an input whose leading dim is n | `diffusion` |
| Decoder language model or VLM with a KV cache | `ggml_compiler.causal_lm`, not a hand-written driver | [USAGE.md](USAGE.md#llms-and-vlms) |

Each stage becomes one ggml graph, built once at load. Split the model where it loops, and where
one part runs a different number of times from another. Don't unroll a loop into one stage. Work
inside the loop that does not depend on the loop's values is moved out automatically, into a
`<stage>.invariant` stage. Stages pass tensors, or pytrees of tensors, to each other, and these
stay on the device.

### 4. Write the stage functions

Write a class with one method per stage. The simplest form is an `nn.Module` that holds every
module the stages call, passed as `Program(root=...)`.

- **Reuse the original modules and the original loader.** Call the upstream submodules
  (`self.head.action_encoder(...)`) instead of reimplementing them. Take them from the object the
  upstream code builds, so the weights and preprocessing are the deployed ones. If the loader
  returns a closure or a decorated function, reach the module through `inspect.unwrap(fn)` and
  `fn.__closure__` (match names in `fn.__code__.co_freevars`). Assert anything you rely on, such
  as the scaling constants a closure captured.
- **Don't edit the upstream source.** If a forward must change (to remove `.tolist()`, say),
  replace the method on the instance in the export script, as `examples/groot/export.py` does.
  The patch changes that instance everywhere: run the reference on an unpatched instance.
- **Follow the original line by line**: the same ops in the same order, the same constants, the
  same dtype. Give each deviation a comment saying why it is equivalent. Deviations include a
  rewrite for a missing op, and a step dropped because it is the identity at the compiled shape.
  Step 6 checks every one.
- **Parameters versus buffers.** `nn.Parameter`s become weights named after their path on the
  root, such as `head.model.blocks.0.attn.to_q.weight`. Those names appear in the C++ and are what
  a dtype policy matches. Buffers and plain tensor attributes become anonymous f32 constants
  (`c.0`, `c.1`, ...), and work on them is done at compile time. Store normalization statistics
  as buffers. Store a large table that you may want in f16 or quantized as a frozen
  `nn.Parameter`.
- **Fixed values are computed in `__init__`**, as Python numbers or constant tensors: embodiment
  ids, masks with a fixed layout, timestep tables, image-token ranges.
- **Stages return tensors**, or tuples, lists or dicts of them. An integer result must stay inside
  its stage ([OPS.md](OPS.md#rules-for-every-op)).
- **Batch identical work.** Two cameras through one encoder can be concatenated along the batch
  dim and run in a single pass.
- **The step stage includes the update**: `return x + dt * v`.
- **Timesteps.** If the original passes an integer timestep that every use converts to float,
  pass it as a float loop scalar. Check every use before doing this.

### 5. Choose example inputs

Example inputs fix every shape, and the reference outputs are computed on them. Use real data
when you have it: a recorded frame, a real prompt, a real robot state. Otherwise use
deterministic synthetic data in the real value range. Don't use zeros, which hide errors. Make
noise with a seed. The shapes must be the deployment shapes.

### 6. Check the stages against the model

Before compiling, run the stage functions in PyTorch the way the driver will (stage, loop of
steps, stage). Compare the result with the original inference function on the same inputs. To
make the original draw the same noise as your input, seed just before calling it:

```python
torch.manual_seed(seed)
noise = torch.randn(1, horizon, action_dim)   # the program's noise input
...
torch.manual_seed(seed)                        # the original's first draw is the same noise
want = policy.predict_action_chunk(obs)
```

This works only if nothing uses the random generator between the seed and that draw inside the
original call. Dropout in eval mode does not. Read the code to confirm.

Expect the outputs to be bit-identical. Otherwise they should differ only by float rounding
(about 1e-6 relative) for a reason you can name, such as an op you rewrote or a batched
convolution. A larger difference is a bug in the stages, so fix it before compiling. A rewrite
that is equivalent (explicit attention for SDPA, a patched forward) never moves the result by more
than rounding: if the difference grew after a rewrite, the rewrite is wrong. Save the
original's outputs under the program's output names, for example
`np.savez("upstream_outputs.npz", actions=want.numpy())`, for step 9. `verify --ref` compares the
keys that are program outputs and lists the others as skipped.

### 7. Compile a cut-down model first

Loading and exporting a full model can take many minutes. First compile a version with only a
few layers; random weights are fine. It runs every op type, so export and lowering errors show up
in seconds:

```python
art = ggml_compiler.compile(program_from_policy(load(n_layers=2)), out_dir="out/NAME-shallow",
                            emit=("gguf", "cpp"), backends=["cpu", "cuda"])
```

Most upstream configs have a layer count, and `examples/pi` and `examples/groot` take `n_layers`.
`backends=` loads the result on each backend, so a node a backend cannot run fails at compile
time. Use the [table below](#when-the-compile-fails) to fix errors, and repeat until the compile
succeeds and `verify` passes.

### 8. Compile the full model

- **Disk.** An f32 GGUF takes about 4 bytes per parameter. Write `--out` to a disk with room.
- **Memory.** The compiler writes weights one at a time, but the PyTorch model stays in memory in
  f32 for the export and the reference run. Plan for about 1.5 times the model's f32 size in RAM.
  For a model close to the machine's RAM, don't pass `backends=` in the compiling process. Load
  the GGUF in a separate process (`ggml-compiler verify`).
- **Precision.** Keep the default `opt="O1"`, whose arithmetic is f32, until parity is
  established. Speed options come after: `O2`, and f16 or quantized weights through a dtype
  policy ([USAGE.md](USAGE.md#optimization-levels-and-flags)). Policy rules match parameter names.
  A weight transformed at compile time keeps its name with a `:suffix`, so match both `**.weight`
  and `**.weight:*` (`examples/groot/policy-f16.yaml`).

Check the stage summary that `compile` prints, or `ggml-compiler inspect`. Loops should appear as
stages called n times, not as unrolled graphs.

### 9. Verify

```bash
ggml-compiler verify out/NAME/model.gguf --backend cpu     # against the PyTorch stages; tolerance 1e-4
ggml-compiler verify out/NAME/model.gguf --backend cuda    # tolerance 1e-2
ggml-compiler verify out/NAME/model.gguf --backend cpu --ref upstream_outputs.npz
```

The last command compares against the original model, not your stages. The reported error is
scaled: `max|d| / max(1, max|ref|)`. Expect about 1e-7 to 1e-6 on CPU; a larger CPU error is a
bug, often in a rewrite or a constant. Expect about 1e-4 to 1e-3 on CUDA, whose f32 matmuls run
as TF32, so the error grows with the number of chained matmuls. Don't loosen a tolerance.

One example input tests neither every path nor the contract around the program. Write more
`(inputs, upstream outputs)` pairs, so that every value a discrete input takes in deployment is
covered: every task index, every camera, every embodiment, and every instruction of the benchmark
the checkpoint was trained for. Produce each value with the function deployment calls, not from
strings you reconstruct, and print each one into `REPORT.md`. Build each pair as deployment and a
host would:

- **The reference** is the original's whole deployment path on raw observations, with its own
  pre- and post-processing and the environment's steps, never your input construction. The
  instruction goes in as deployment gives it: at its own length, unless deployment pads it.
- **The program's inputs** come from a host script that reads only raw observations, the
  artifact's metadata and a tokenizer, in a process where the model's package cannot be
  imported. It also runs the steps the contract leaves to the caller after the program, and
  compares their result with the reference's final output.
- **Every case has fresh data**: its own camera frames, state and noise, in the value range and
  dtype deployment passes.

Check each pair on CPU and CUDA:

```bash
ggml-compiler verify out/NAME/model.gguf --inputs case1_inputs.npz --ref case1_upstream.npz
```

Finally, build the generated C++ and check it against the runtime:

```bash
cmake -S out/NAME/cpp -B out/NAME/build -DCMAKE_BUILD_TYPE=Release \
      -DGGML_COMPILER_RUNTIME_LIB=/path/to/ggml-compiler/build-cuda/libggml_compiler_rt.so
cmake --build out/NAME/build -j
out/NAME/build/NAME-check out/NAME/model.gguf out/NAME/example_inputs.bin cpu    # bit-identical  max|d| 0
out/NAME/build/NAME-check out/NAME/model.gguf out/NAME/example_inputs.bin cuda
```

Without `GGML_COMPILER_RUNTIME_LIB`, the project builds the runtime and ggml from the checkout
that generated it. `NAME-check` loads the model twice, one copy after the other, so it needs the
device memory of one copy.

## When the compile fails

| Symptom | Cause | Fix |
|---|---|---|
| `GuardOnDataDependentSymNode: Could not guard on data-dependent expression`, raised at an `if` | Python branches on a tensor's value. torchvision's `Normalize`, for example, checks `(std == 0).any()` | Write the op out (`(x - mean) / std` with constant tensors), or decide the branch in `__init__` |
| The same error at `.tolist()`, `.item()` or `.nonzero()` | A size computed from tensor values, such as Qwen-VL's `cu_seqlens` | Compute the sizes in `__init__` from the example layout, as Python ints, and patch the forward (`_static_vision_attention` in `examples/groot/export.py`) |
| `stage 'X': N op(s) have no ggml lowering`, listing ATen ops and source lines | The op has no lowering | Look the op up in [OPS.md](OPS.md). It gives a workaround for many of them. Otherwise rewrite with ops that compile, or [register a lowering](OPS.md#adding-a-lowering-for-a-missing-op) |
| An intermediate with more than 4 dims above size 1 | ggml tensors have 4 dims | Reshape so that at most 4 dims are larger than 1 ([OPS.md](OPS.md#rules-for-every-op)) |
| `ValueError: tuple.index(x): x not in tuple` while reading a closure variable | The function is wrapped by a decorator such as `@torch.no_grad()` | Call `inspect.unwrap(fn)` first |
| A Python exception from inside `ggml_compiler/lower/`; a `GGML_ASSERT` abort or "program JSON does not parse" when the GGUF loads | A known gap in the compiler | [OPS.md, known issues](OPS.md#known-issues), each with a workaround. Otherwise reduce it to a minimal script ([rules](#rules)) |
| Step 6 passes but CPU `verify` fails | ggml computes something differently from PyTorch | Add intermediate values as extra stage outputs for the moment, compile, and compare stage by stage to find the first one that differs |

## Template

A flow-matching policy with an encoder, a step loop and a de-normalization stage. `MyPolicy`,
its attributes and the shapes are placeholders: replace them with the upstream names, and copy
each formula from the upstream code.

```python
"""<Model> as a ggml-compiler program:
`ggml-compiler compile path/to/export.py:program --out out/NAME --emit gguf,cpp --name NAME`.

encode: camera image and robot state -> conditioning tokens.
step:   one Euler step of the flow-matching head (the driver runs it `n` times).
finish: the action chunk, de-normalized.

The caller resizes the image to 224x224 (RGB, [0, 255]) and supplies standard-normal noise.
"""

import os

import numpy as np
import torch

import ggml_compiler as gc

CHECKPOINT = os.environ.get("MYMODEL_CHECKPOINT", "/path/to/checkpoint")


def load(checkpoint: str = CHECKPOINT, n_layers: int | None = None):
    """The original model, loaded by its own code, in f32 and eval mode. `n_layers` cuts the
    head for quick tests."""
    from mymodel import MyPolicy

    policy = MyPolicy.from_pretrained(checkpoint)
    if n_layers is not None:
        policy.model.head.blocks = policy.model.head.blocks[:n_layers]
    return policy.float().eval().requires_grad_(False)


class Stages(torch.nn.Module):
    """MyPolicy.predict_action_chunk, one method per stage."""

    def __init__(self, policy):
        super().__init__()
        self.model = policy.model  # holds every parameter the stages read
        f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)  # noqa: E731
        self.register_buffer("action_mean", f32(policy.stats["action_mean"]))
        self.register_buffer("action_std", f32(policy.stats["action_std"]))
        self.n = policy.config.num_steps
        self.horizon = policy.config.n_action_steps

    def encode(self, image, state):
        x = (image / 255.0 - self.model.pixel_mean) / self.model.pixel_std  # MyPolicy.preprocess
        return self.model.encoder(x, state)

    def step(self, x, t, cond):
        v = self.model.head(x, t, cond)  # MyPolicy.sample, one iteration
        return x + (1.0 / self.n) * v

    def finish(self, x):
        return x[:, : self.horizon] * self.action_std + self.action_mean

    def timesteps(self) -> list[float]:
        return [i / self.n for i in range(self.n)]  # as MyPolicy.sample computes them


def example_inputs(seed: int = 0):
    frame = np.load(os.environ.get("MYMODEL_FRAME", "recorded_frame.npz"))  # real data
    image = torch.from_numpy(frame["image"]).float().permute(2, 0, 1)[None]  # [1, 3, 224, 224]
    state = torch.from_numpy(frame["state"]).float()[None]
    torch.manual_seed(seed)
    noise = torch.randn(1, 50, 7)  # [1, chunk, action_dim], as MyPolicy.sample draws it
    return image, state, noise


def program_from_policy(policy, seed: int = 0) -> gc.Program:
    s = Stages(policy).eval()
    image, state, noise = example_inputs(seed)
    with torch.no_grad():
        cond = s.encode(image, state)
    return gc.Program(
        root=s,
        stages={
            "encode": gc.Stage(s.encode, (image, state)),
            "step": gc.Stage(s.step, (noise, torch.zeros(1), cond)),
            "finish": gc.Stage(s.finish, (noise,)),
        },
        driver=gc.Driver(
            inputs=["image", "state", "noise"],
            body=[
                gc.call("encode", ["image", "state"], ["cond"]),
                gc.loop(s.n, carry={"x": "noise"}, scalars={"t": s.timesteps()},
                        body=[gc.call("step", ["x", "t", "cond"], ["x"])]),
                gc.call("finish", ["x"], ["actions"]),
            ],
            outputs=["actions"],
        ),
        specialized={"image_size": "224x224"},
        metadata={"image": "RGB, NCHW, float32 in [0, 255]", "units": "..."},
    )


def program(checkpoint: str = CHECKPOINT) -> gc.Program:
    return program_from_policy(load(checkpoint))


def check_stages(checkpoint: str = CHECKPOINT, seed: int = 0) -> None:
    """Step 6: the stages, run as the driver runs them, against the original inference."""
    policy = load(checkpoint)
    s = Stages(policy).eval()
    image, state, noise = example_inputs(seed)
    with torch.no_grad():
        cond = s.encode(image, state)
        x = noise
        for t in s.timesteps():
            x = s.step(x, torch.tensor([t]), cond)
        got = s.finish(x)
        torch.manual_seed(seed)  # the original's first draw is the same noise
        want = policy.predict_action_chunk(image, state)
    print("max|d|", (got - want).abs().max().item(), "bit-identical", torch.equal(got, want))
    np.savez("upstream_outputs.npz", actions=want.numpy())
```

## Checklist

- [ ] `ggml-compiler compile export.py:program --emit gguf,cpp` runs with `program()` called
      without arguments.
- [ ] In PyTorch, the stages match the original inference bit for bit, or differ only by rounding
      you can explain.
- [ ] With f32 weights and the default `opt="O1"`, `verify` passes on CPU (1e-4) and CUDA (1e-2)
      against the stages, and `verify --ref upstream_outputs.npz` passes on CPU and CUDA against
      the original model's saved outputs.
- [ ] Inputs that change between episodes in deployment, such as the language instruction, are
      run-time inputs: one artifact serves all of them.
- [ ] Every value a discrete input takes in deployment (every instruction of the benchmark, task,
      camera, embodiment), produced by deployment's code and listed in `REPORT.md`, is checked on
      CPU and CUDA as [step 9](#9-verify) says: a host script, the metadata only, fresh data.
- [ ] `NAME-check` reports `bit-identical` on CPU and CUDA.
- [ ] `specialized` lists everything fixed at compile time, and `metadata` holds what the caller
      needs.
- [ ] The I/O contract is in the metadata: names, shapes, dtypes, value ranges, units, and every
      step the caller does, including the exact construction of token ids from a tokenizer
      alone; for a policy, a `vla` manifest plus a key for what the manifest cannot express.
- [ ] The upstream code and ggml-compiler are unmodified, and every deviation in the stages has a
      comment.
- [ ] Everything you produced, logs and copies included, is in your work directory.
- [ ] `REPORT.md` holds the reproduction commands, the measured errors, the I/O contract, the
      values each discrete input was checked with, the deviations and decisions, and the problems
      met. Each claim in it is backed by a command's output on the final artifact, and each
      command runs as written.
