# CryptoFace GPU submission

## Run the benchmark

Follow the [benchmark prerequisites](../README.md#prerequisites) to install
the harness dependencies with uv and prepare the indexed dataset. Run the
following commands from the repository root with the indicated GPUs visible.

| Workload | Pairs per run | H200 GPUs | Harness command |
| --- | ---: | ---: | --- |
| [Single](../measurements/single/results-1.json) | 1 | 2 | `uv run --no-project --python .venv/bin/python -- python harness/run_submission.py 0 --seed 42` |
| [Small](../measurements/small/) | 128 | 4 | `uv run --no-project --python .venv/bin/python -- python harness/run_submission.py 1 --num_runs 3 --seed 42` |

The first submission stage provisions a private build environment, prepares
the model and builds the GPU runtime. Internet access is required for initial
setup. Concurrent launches share a setup lock. Subsequent stages reuse the cache.

## Model checkpoint

As in the reference submission, [common.py](common.py) first checks
`submission/checkpoints/backbone-64x64.ckpt`. If absent, it downloads
`backbone-64x64.ckpt` from [halmsu/cryptoface-v1](https://huggingface.co/halmsu/cryptoface-v1)
using `hf_hub_download`. [config.yml](config.yml) specifies the local path,
repository, filename and SHA-256 digest. The download uses the private setup
cache by default and honors `HF_HOME`.

[convert_checkpoint.py](convert_checkpoint.py) verifies the source through
the checkpoint loader, folds batch normalization and HerPN coefficients into
the four patch networks, and writes `model_parameters.h5` in the build cache.
Setup isolates the HDF5 writer from the runtime and checks the converted file
against `model_parameters_sha256` before building. Stage 3 packs these parameters
for encrypted inference. The harness downloads the benchmark dataset separately.

## Hardware and setup

Setup discovers CUDA 12.9 through `CUDACXX`, `CUDA_HOME`, `CUDA_PATH`, `PATH`, and
standard installation directories. If unavailable, it installs the matching
user-space toolkit automatically. It never installs or changes the NVIDIA driver
and requires no administrator privileges. Downloads require internet access on
the first run. Setup progress identifies the detailed build log.

The supported platform is Linux x86-64 (glibc 2.28 or newer) with an NVIDIA H200, compute
capability 9.0, and at least 140,000 MiB free device memory. The driver must support
CUDA 12.9. GPUs are discovered automatically; only eligible idle GPUs are used.
Single uses the first two eligible GPUs, or one if only one is available.
The scorer shares the first GPU. Batched workloads use all selected GPUs.
For a four-GPU run, recommended host resources are 64 CPU cores and 640 GiB RAM.
Allow ample disk space for the encrypted evaluation context and the benchmark's
normal `io/` outputs. Other GPU architectures are not validated.

The automatic cache is private to the current user beneath the system temporary
directory. `TMPDIR` is honored; `CRYPTOFACE_CACHE_DIR` is an optional override,
not a prerequisite. Core dumps are disabled and native processes run from the
cache. Benchmark inputs, outputs, and measurements retain the harness's paths.
The first Stage 2 invocation includes setup time in the harness's stage timing.

## Encrypted evaluation

The [circuit manifest](circuit_manifest.json) describes the CKKS modulus
sizes, input and output shapes, input level, bootstrap slots and rotations.
Stages 2, 3 and 7 check it against the native task configuration and graph.
The exact moduli are in [ckks_parameter.json](latti/model/server/ckks_parameter.json).

Stage 2 records the client input level in `public_keys/input_level.txt`.
Stages 3 and 6 require all four input branches to match that level. Stage 6
uses public-key encryption with the evaluation context. Only Stage 8 reads
the saved secret context.

Stage 3 stores the encoded CKKS weights, embedding graph, matching graph,
task signatures and metadata in `io/server_data/`. Stage 7 reads both
tasks from that measured directory. Allow 11 GiB for the model and space
for a second copy during replacement. Use a clean server data directory
when switching submissions.

Client preprocessing detects and aligns faces and extracts patches before
encryption. The server evaluates the embedding network and pairwise dot product
on CKKS ciphertexts; only the client decrypts the similarity score. The harness's
ArcFace reference remains separate from encrypted inference.

Each embedding worker uses four CUDA submission streams. The GPU scorer
uses one. The client requires finite similarity scores with magnitude at
most two and preserves their values without clipping.

## Source and security

The [build configuration](bootstrap.json) pins the source recipe,
including the backend build scripts and patches. The builder uses
the following base revisions.

| Dependency | Revision |
| --- | --- |
| Latti-AI | [88b4bac](https://github.com/human-analysis/latti-ai/tree/88b4bac84b938f74e6936b19580181f97542e175) |
| LattiSense | [809b358](https://github.com/human-analysis/lattisense/tree/809b35830550370b4570c9d45ae9e33c78a97156) |

The CKKS configuration uses ring dimension 65,536, 32 Q limbs, 3 P limbs
and a sparse ternary secret of Hamming weight 640. The
[security analysis](latti/validation/SECURITY.md) documents the assumptions
and the estimate of 128.32 bits of classical security.

## Measurements

Single reports one score and label. Small reports the mean of all three
repetitions. For per-pair latency, divide the elapsed time for each Small
repetition by 128 before averaging. The `Timing` section measures Stage 7
wall time including worker setup and shutdown. The `Server Reported`
section also gives the time spent on encrypted embedding and matching.
These intervals overlap and should be reported separately.
