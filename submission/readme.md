# CryptoFace GPU submission

This submission runs [CryptoFace (CVPR 2025)](https://openaccess.thecvf.com/content/CVPR2025/html/Ao_CryptoFace_End-to-End_Encrypted_Face_Recognition_CVPR_2025_paper.html)
with Latti-AI and LattiSense on NVIDIA GPUs. The client encrypts face patches
under RNS-CKKS. The server computes both embeddings and their inner product
on ciphertexts. The client decrypts one similarity score per pair.

## Model architecture

The [network graph](latti/model/server/nn_layers_ct_0.json) assigns a separate
branch to each quadrant of a face. Both images use the same network.

```text
64 × 64 RGB face
    ↓ split into four non-overlapping 32 × 32 RGB patches
┌───────────────────────────────────────────────────┐
│ Each of four branches                             │
│ 3 × 3 convolution → 16 channels                   │
│ 5 residual blocks → 16, 32, 32, 64, 64 channels   │
│ HerPN and 4 × 4 average pooling → 64 × 2 × 2      │
│ Flatten and project 256 → 256                     │
└───────────────────────────────────────────────────┘
    ↓ sum the four projections
256-dimensional embedding
    ↓ polynomial L2 normalization
Encrypted embedding for one face

Two encrypted embeddings → encrypted dot product → encrypted score
```

Each residual block uses two 3 × 3 convolutions with quadratic Hermite
polynomial normalization (HerPN) and a shortcut. Blocks 2 and 4 halve
the spatial dimensions. The graph refreshes the ciphertext after each of
those blocks, for two bootstraps per branch and eight per image.

The [checkpoint converter](convert_checkpoint.py) factors each HerPN quadratic
into a monic polynomial and a channel scale. It folds the scale into subsequent
weights and folds batch normalization into the shortcut and projection layers.
The server evaluates the activations with additions and multiplications.

For the summed embedding `e`, the final layer computes `y = e · e` and multiplies
`e` by `a y² + b y + c` to approximate division by its L2 norm. The graph's
`_L2NormPoly` layer uses `a = 3.497142e-7`, `b = -3.070292e-4` and
`c = 1.182291e-1`. The resulting dot product approximates cosine similarity.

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

## Encrypted inference pipeline

The harness invokes the following submission stages. Paths in the table
are relative to `io/<size>/` unless they start with `io/`.

| Stage | Entry point | Work and artifacts |
| --- | --- | --- |
| 2 | [Client key generation](client_key_generation.py) | Generate `client_secret/secret_context.bin` and `public_keys/eval_context.bin`. Record the input level in `public_keys/input_level.txt`. |
| 3 | [Server model preprocessing](server_preprocess_model.py) | Encode the weights as CKKS plaintexts, stage both tasks in `io/server_data/`, and write `server_model.json` and `provenance.json`. |
| 5 | [Client preprocessing](client_preprocess_input.py) | Align faces with InsightFace, resize to 64 × 64, normalize RGB values to [−1, 1] and write four patches per image to `intermediate/preprocessed_patches.h5`. Use a center crop if detection fails. |
| 6 | [Client encryption](client_encode_encrypt_input.py) | Encode each branch input at the declared level and encrypt with the public key. Write ciphertexts to `ciphertexts_upload/`. |
| 7 | [Server evaluation](server_encrypted_compute.py) | Compute encrypted embeddings and match each pair. Write encrypted scores to `ciphertexts_download/` and timing data to `server_reported.json`. |
| 8 | [Client decryption](client_decrypt_decode.py) | Decrypt one score per pair and write `encrypted_model_predictions.txt` in dataset order. Reject nonfinite scores and magnitudes above two without clipping. |
| 9 | [Client postprocessing](client_postprocess.py) | Stage 8 already writes the required score format, so this stage leaves the predictions unchanged. |

### Key separation and model storage

Only Stage 8 reads the saved secret context. Server stages use public
evaluation material and do not read face images, plaintext features or
decrypted scores. The harness evaluates its ArcFace reference separately.
Stages 3 and 6 check the input level for all four branches against Stage 2.

Stage 3 places `server/packed.bin`, the embedding and matching graphs, task
signatures and integrity metadata under `io/server_data/`. It removes the raw
HDF5 copy from the staged task after encoding. Stage 7 loads the packed model
from this directory, whose full size the harness reports as **Packed model
weights**. Allow 11 GiB for the model and space for a second copy during
replacement. Use a clean server data directory when switching submissions.

### GPU scheduling

Stage 7 starts one persistent embedding worker per selected GPU. Each worker
processes a complete image with four CUDA submission streams. A separate
single-stream scorer shares the first GPU. As soon as both embeddings of a
pair are ready, the scorer can compute their encrypted inner product while
workers process later images. Stage 8 uses pair indices to preserve input order.

## CKKS parameters

The [circuit manifest](circuit_manifest.json) describes the CKKS modulus
sizes, input and output shapes, input level, bootstrap slots and rotations.
Stages 2, 3 and 7 check it against the native task configuration and graph.
The exact moduli are in [ckks_parameter.json](latti/model/server/ckks_parameter.json).

| Parameter | Latti-AI GPU configuration |
| --- | --- |
| Ring | Standard CKKS, degree 65,536 (`2^16`) |
| Slots per bootstrap | 32,768 |
| Input level and default scale | 16 and `2^44` |
| Ciphertext modulus Q | 32 primes with nominal sizes of 19 × 44, 9 × 55 and 4 × 56 bits |
| Auxiliary modulus P | 3 × 61-bit primes |
| Combined modulus | `log₂(QP) ≈ 1,738` |
| Secret distribution | Sparse ternary, Hamming weight 640 |
| Bootstrap ephemeral secret weight | 32 |
| Error distribution | Discrete Gaussian, σ = 3.2 |

The [security analysis](latti/validation/SECURITY.md) reports an estimated
128.32 bits of classical security under its stated assumptions. It includes
both Q and P because the evaluation and bootstrap keys use the combined modulus.

## Backend sources

The [build configuration](bootstrap.json) pins the source recipe,
including the backend build scripts and patches. The builder uses
the following base revisions.

| Dependency | Revision |
| --- | --- |
| Latti-AI | [88b4bac](https://github.com/human-analysis/latti-ai/tree/88b4bac84b938f74e6936b19580181f97542e175) |
| LattiSense | [809b358](https://github.com/human-analysis/lattisense/tree/809b35830550370b4570c9d45ae9e33c78a97156) |

## Measurements

Single reports one score and label. Small reports the mean of all three
repetitions. For per-pair latency, divide the elapsed time for each Small
repetition by 128 before averaging. The `Timing` section measures Stage 7
wall time including worker setup and shutdown. The `Server Reported`
section also gives the time spent on encrypted embedding and matching.
These intervals overlap and should be reported separately.
