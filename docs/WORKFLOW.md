# Execution map

Run commands from the project root; copy or invoke scripts as appropriate. Many scripts expect `E:\Flood_AI` and have stage-specific `--root` flags.

## CrisisMMD

| Stage | Script | Purpose |
|---|---|---|
| 70–73 | `scripts/crisismmd/step70*` to `step73*` | Dataset recovery, identity checks and event-locked splits |
| 74 | `step74_text_baseline.py` | Full-training XLM-R text |
| 75 | `step75_image_baseline.py` | Full-training Swin-T image |
| 76–79 | corresponding step scripts | Paired val audit, alpha selection, reproducibility |
| 80–82 | corresponding step scripts | LOEO protocol, 5-fold text/image OOF training |
| 83–86 | corresponding step scripts | OOF evaluation, event-aware temperature, robustness, frozen decision |
| 87 | `step87_one_time_test_protocol_lock.py` | Checkpoint and preprocessing SHA lock |
| 88–92 | corresponding step scripts | Suspected duplicates, review queues and protocol audit |
| 93 | `step93_frozen_srilanka_evaluation.py` | **Previously completed one-time held-out test**; do not rerun without a clearly separate replication |
| 94 | `step94_publication_results.py` | Read-only publication tables and figures |

To regenerate figures **without touching test images or tuning models** from a frozen Step 93 report:

```bat
conda activate flood_ai
cd /d E:\Flood_AI
python scripts\crisismmd\step94_publication_results.py --self-test
python scripts\crisismmd\step94_publication_results.py --preflight
python scripts\crisismmd\step94_publication_results.py --analyze
python scripts\crisismmd\step94_publication_results.py --verify
```

## Satellite

Stages 12–66 in `scripts/spacenet8/` cover data audits, alignment/rasterization, preparation, model checks, train/validation, frozen external evaluation and reporting. Read each script docstring and stage README (if available in source package) for parameters and prerequisites.

**Warning:** Step 64 Germany test must not be repeatedly run to choose a good result. Use Step 66 read-only reporting for already-frozen results.

## Available vs missing

These are the authentic stage scripts available in the session, with fixed replacements for the known mistakes at Steps 47, 48, 51 and 82. Some earlier setup steps before Step 12 and original binary data/checkpoints are not supplied. See `CODE_INVENTORY.json` and `docs/DATA_AND_WEIGHTS.md`.
