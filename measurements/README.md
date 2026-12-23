# CryptoFace GPU measurements

The face-recognition harness uses seed 42. The embedding workers use four
CUDA submission streams per GPU and the matching worker uses one.

| Workload | Pairs per run | NVIDIA H200 GPUs | Measurements |
| --- | ---: | ---: | --- |
| Single | 1 | 2 | [Smoke test](single/results-1.json) |
| Small | 128 | 4 | [Run 1](small/results-1.json), [Run 2](small/results-2.json), [Run 3](small/results-3.json) |

The Small result is the arithmetic mean of all three repetitions from one
harness invocation. See the [measurement guide](../docs/quality-and-latency-results.md).
