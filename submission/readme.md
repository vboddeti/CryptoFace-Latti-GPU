# CryptoFace GPU submission

This directory contains the GPU submission for the face-recognition benchmark.
With the benchmark's own Python requirements installed, run the harness from
the repository root:

```bash
uv run --no-project -- python harness/run_submission.py 0 --seed 42
```

No submission-specific setup command, virtual-environment activation, scratch
directory selection, or environment variables are required. The first submission
stage automatically installs its private Python/build environment, downloads the
checksum-pinned trained weights and source recipe, clones the pinned public
Latti-AI/LattiSense revisions, and compiles the GPU runtime. Later stages and runs
reuse the completed cache. Concurrent launches share a setup lock.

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

The build recipe and source revisions are pinned in `bootstrap.json`. See
`latti/validation/SECURITY.md` for the CKKS parameters and security estimate.
Single-pair runs check functionality; use the benchmark's small and medium
workloads for dataset-level quality assessment.
