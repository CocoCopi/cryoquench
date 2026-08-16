# CryoQuench 🔥❄️

**A from-scratch machine-learning framework written in Corros** — tensors, autograd,
layers, optimizers, and a training loop — with a fast native C tensor core behind a
dynamic FFI. Built entirely from scratch, no TensorFlow/PyTorch code, no Python.

CryoQuench is the forge sibling of [Crucible](https://github.com/CocoCopi/crucible)
and is written in [Corros](https://github.com/CocoCopi/corros), the self-hosted
programming language forged from scratch. The framework logic (models, layers,
training, autotuning) is **100% Corros**; only the raw number crunching lives in
plain C — the same bootstrap boundary as Crucible's engine shim.

```
quench = train · spark = predict · mold = model · ingot = tensor
pour = load data · smelt = save · recast = load · autotune = auto learning rate
```

## One-line install

```bash
curl -fsSL https://raw.githubusercontent.com/CocoCopi/cryoquench/main/install.sh | sh
```

Needs `corros` (installed automatically if missing) and a C compiler (`cc`).
The installer builds the tensor core and drops `quench.cro` where `corros` can
`adopt` it.

## Quickstart

```corros
adopt "quench.cro"            // the framework (one file)

forge X = qu_pour(xflat, 256, 784)      // data: 256 images of 784 pixels
forge Y = qu_pour(yflat, 256, 1)        // labels

forge m = qu_mold([                     // a model
  qu_dense(784, 128, 1), qu_relu_layer(),
  qu_dense(128, 10, 2),
])

forge lr = qu_autotune(m, X, Y, [0.001, 0.01, 0.05], "ce")  // pick the best lr
qu_quench(m, X, Y, { "epochs": 30, "lr": lr, "batch": 32, "loss": "ce", "opt": "adam" })

forge out = qu_spark(m, X)              // predict
speak("accuracy:", qu_acc(out, Y))
qu_smelt(m, "/tmp/my_model")            // save
```

`corros examples/xor.cro` trains XOR to a perfect truth table in ~0.1 s;
`examples/cnn.cro` trains a real conv→pool→dense CNN to 100% accuracy.

## What it has (TensorFlow's feature set, from scratch)

| area | CryoQuench |
|---|---|
| tensors | `qu_ingot` (zeros/ones/uniform/normal), reshape, slice, concat, transpose, flatten |
| ops | add/sub/mul/div, scal, pow, matmul, relu, sigmoid, tanh, exp, log, sqrt, abs, neg, sum, mean, softmax |
| autograd | reverse-mode over a recorded graph; `qu_backward`, `qu_grad`, `qu_zero_grad` — verified against finite differences |
| layers | `qu_dense`, `qu_conv` (2D, stride/pad), `qu_pool` (max), `qu_embed`, layernorm, dropout, activations |
| losses | fused softmax cross-entropy (numerically stable), MSE |
| optimizers | Adam, SGD with momentum — in the C core |
| training | `qu_quench`: batching, epochs, printing, return loss |
| data | `qu_pour` from lists/CSV, `qu_save`/`qu_load` per tensor, `qu_smelt`/`qu_recast` whole models |
| accuracy | `qu_acc`, `qu_report`, `qu_show` |
| device | `qu_device()` abstraction (CPU today; CUDA build guarded by `QUENCH_CUDA`) |

## The special features (what beats TensorFlow)

1. **`qu_autotune`** — instead of guessing a learning rate, CryoQuench *tries*
   your candidates on a real batch using throwaway cloned weights and returns the
   one that actually lowers the loss. TF/PyTorch leave this to third-party
   libraries; here it's one call.
2. **Threaded, vectorized matmul** — the core uses 4-way pthread parallelism and
   transpose-specialized inner loops. On the test device (a throttled MediaTek
   phone SoC) it reaches **8.6 GFLOPS at 512³ — 34× faster than naive C** on the
   same chip, because `-O3` alone can't do this.
3. **`qu_bench`** — measure raw matmul GFLOPS and training throughput live.
4. **The whole API in one file** — `quench.cro` is ~400 lines of Corros you can
   read top to bottom. No 100 MB dependency tree, no wheel cache, no CUDA
   toolkit required to *start*.
5. **Forged from scratch** — the language, the compiler, the VM, the framework,
   the core: every layer is its own project. Nothing is borrowed.

## Benchmarks (on-device, MediaTek MT6833, 4 threads)

```
-- raw matmul (threaded C core) --
  128x128x128: 1.9 ms/op   (2.2 GFLOPS)
  256x256x256: 7.6 ms/op   (4.4 GFLOPS)
  512x512x512: 31  ms/op   (8.6 GFLOPS)   <- 34x naive C on the same chip

-- MLP training (784 -> 128 -> 10, CE, batch 32) --
  7680 samples in ~5 s  = ~1550 samples/s
```

Run them yourself: `corros examples/bench.cro`.

## Architecture

```
corros (the language)          <- CocoCopi/corros, self-hosted
  └─ quench.cro  (framework)   <- models, layers, training, autotune (Corros)
       └─ quench_core.c (core) <- tensors, kernels, autograd, optimizers (C)
            └─ libquench_core.so loaded via load_lib/lib_call (dynamic FFI)
```

Floats cross the FFI as exact f32 bit patterns (`f32_bits` / `f32_from_bits`,
new Corros builtins added for this project). The core owns all numeric memory;
Corros owns all structure.

## GPU

`qu_device()` reports the active backend. Today that's `cpu`. A CUDA build is
compiled in with `-DQUENCH_CUDA` (the kernel surface is already isolated behind
`q_*` calls, so a device backend replaces `mm`/`conv` and everything else works
unchanged) — but real GPU training needs a machine with a GPU, which this
project doesn't have. The device abstraction is real; the hardware is the only
missing piece.

## Honest limitations

- **This is a real, working framework, not TensorFlow's scale.** No distributed
  training, no TFX ecosystem, no TPUs, no 100-layer transformer zoo. It trains
  real models on a phone in seconds.
- The core keeps graph memory until the process exits (deliberate; sessions are
  short-lived). `qu_free` exists for the big buffers.
- Everything is float32 (TF's default dtype, but no fp64/fp16 yet).

## Project layout

```
core/quench_core.c      the C tensor engine (tensors, kernels, autograd, optimizers)
src/quench.cro          the Corros framework API (adopt this file)
examples/xor.cro        XOR — the classic non-linearity test (perfect in ~0.1 s)
examples/mlp.cro        multi-class MLP + autotune + save/load round-trip
examples/cnn.cro        conv -> pool -> dense CNN (100% on synthetic images)
examples/bench.cro      matmul GFLOPS + training throughput
tests/gradcheck.cro     finite-difference gradient verification (dense path)
tests/gradcheck2.cro    finite-difference verification (embed/layernorm/CE)
install.sh              one-line installer
```

## License

MIT — see [LICENSE](LICENSE). Built with Corros, by [cococopi](https://github.com/CocoCopi).
