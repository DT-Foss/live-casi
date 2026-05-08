# Nano-CASI IEEE NANO 2026 Artifact

This artifact is bundled with `live-casi` v1.0.0 and accompanies the IEEE NANO 2026 camera-ready paper:

> Compression-Based Trust Verification of Lightweight Ciphers Deployed in Nano-IoT Communication Standards

It contains the result matrix and raw sweep data used for the Nano-IoT cipher characterization in the paper. The artifact is intentionally data-first: the public `live-casi` package provides the CASI engine, while this directory preserves the paper-specific Nano-CASI experiment outputs.

## Contents

- `tables/full_coverage_matrix.csv` - full 41-cipher result matrix.
- `tables/representative_table.csv` - representative family table matching the paper's main result table.
- `results/master_results.json` - merged CASI and F8 result summary.
- `results/aging_simulation.json` - random bit-flip robustness experiment.
- `results/sample_sensitivity.json` - sample-size sensitivity experiment.
- `results/reduced_round_detection.json` - high-sample reduced-round verification.
- `raw_data/` - per-cipher standard CASI and F8 sweep JSON files.
- `figures/` - PNG figures used by the camera-ready paper.

## Method Notes

- Standard CASI uses final ciphertext only and is intended for black-box deployment verification.
- F8 is a separate cross-round mutual-information test requiring consecutive round-output samples.
- The reported F8 statistics use 20,000 input blocks per seed across 10 independent seeds.
- Speck verdicts are reported as `F8-DIST`: a full-round statistical distinguisher, not key recovery or full practical compromise.

## Citation

David Tom Foss, "Compression-Based Trust Verification of Lightweight Ciphers Deployed in Nano-IoT Communication Standards," IEEE NANO 2026, camera-ready artifact, 2026.
