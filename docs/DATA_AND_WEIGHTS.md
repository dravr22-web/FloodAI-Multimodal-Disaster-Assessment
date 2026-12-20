# Dataset and checkpoint setup

The repository intentionally **does not distribute** copyrighted/third-party datasets, annotations, any user images, trained weights, or user-specific filesystem assets.

## Windows project root

Original script defaults assume `E:\Flood_AI`, with outputs under `E:\Flood_AI\results` and datasets under `E:\Flood_AI\datasets`. Some scripts accept `--root`; inspect each `--help` before running.

## CrisisMMD

Bring your legitimately obtained QCRI/CrisisMMD original data into `datasets/CrisisMMD_v2/hf_snapshot/` matching the original recovered layout. Recreate the locked Step 73 event-separated manifest before subsequent steps. Scripts Steps 70-73 document acquisition and matching. Do **not** edit the hardcoded hashes to force mismatched files through an experiment.

For a reproduction from **frozen original artifacts**, provide these exact files from the original run:

- `results/step73_crisismmd_event_lock/humanitarian_test.csv` (SHA in config)
- `results/step74_crisismmd_text_baseline/best_checkpoint/model.safetensors` (SHA in config)
- `results/step74_crisismmd_text_baseline/best_checkpoint/config.json` and `tokenizer/`
- `results/step75_crisismmd_image_baseline/best_checkpoint.pt` (SHA in config)
- Steps 87, 91, 92 result reports and Step 91 flags for Step 93's original source lock

No trained model weights were available to package in this conversation; independent inference cannot be completed using this ZIP alone.

## SpaceNet8

Provide the original SpaceNet8 raster tiles, source annotation package, prepared tile manifests, and trained checkpoints. The Step 12–66 historical pipeline documents the expected provenance and ordering. Germany Step 64 was a single locked external evaluation; **do not rerun it or retune against Germany and call it untouched external evaluation**. A fresh replication requires a separately documented attempt.

## Important nuance

`data/` and `results/` are ignored by Git. Files in `reference_results/` are report *snapshots*, not sufficient to regenerate models without original datasets and checkpoints. Dataset redistribution/attribution is subject to source licenses.
