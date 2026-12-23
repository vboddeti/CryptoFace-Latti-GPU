# Interpreting CryptoFace measurements

Each [measurement file](../measurements/README.md) contains the output of
the face-recognition harness for one repetition.

## Latency

The `Timing` section reports elapsed time by stage. Its `Encrypted computation`
field covers Stage 7, including worker startup, encrypted evaluation and
shutdown. The corresponding field under `Server Reported` measures the
overlapping embedding and matching work inside the server process.
Do not add the two fields together.

For Small, divide each elapsed time by 128 to obtain seconds per pair,
then take the arithmetic mean across the three repetitions.

## Bandwidth

The harness measures the public evaluation context, uploaded ciphertexts,
downloaded ciphertexts and packed model on disk. The model directory
contains encoded CKKS plaintexts, the embedding and matching graphs,
their task signatures and supporting metadata.

## Quality

Single reports a similarity score and its ground-truth label. Small reports
equal error rate and true accept rates at false accept rates of 1% and 0.1%.
The harness compares encrypted CryptoFace scores with ArcFace scores for
the same pairs. The acceptance criterion is an encrypted equal error rate
at most 0.15 above the ArcFace rate.
