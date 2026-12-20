# Flood AI — Reproducible Research Code

**Research code release candidate** for *event-held-out flood infrastructure segmentation and multimodal humanitarian classification*. Two independent research tracks are provided: SpaceNet8 satellite segmentation and CrisisMMD image–text humanitarian classification.

> **Status:** Source-code packaging and static checks completed. This is **not** proof that the full training + one-time evaluation can be reproduced from the ZIP alone: original data, trained checkpoints and historical outputs are not included. The snapshot hashes and previously reported metrics are available for comparison.

## Directory structure

```
Flood_AI_GitHub_Repository/
├── scripts/
│   ├── spacenet8/       # available satellite stages (12–66)
│   ├── crisismmd/       # available crisis stages (69–94)
│   ├── manuscript/      # document/report-generation scripts
│   └── utilities/       # original dataset downloader
├── archive/superseded/   # versions superseded by corrected scripts
├── config/               # environment and frozen experiment protocol
├── reference_results/    # original uploaded JSON report snapshots
├── tests/                # offline integrity and metric tests
├── docs/                 # workflow, provenance and claim limitations
├── data/                  # intentionally empty, ignored by Git
├── checkpoints/           # intentionally empty, ignored by Git
└── results/               # intentionally empty, ignored by Git
```

## Quick start — Windows 11, NVIDIA Quadro P5200 16GB

```bat
cd /d E:\Flood_AI
conda env create -f config\environment.yml
conda activate flood_ai_repro
python tests\test_repository.py
python scripts\crisismmd\step94_publication_results.py --self-test
```

The environment YAML reproduces documented historical version *intent*, not an exact solver lock. The user's actual original env was named `flood_ai`; if using that environment, avoid reinstalling/upgrading packages without recording changes.

## Reproducible claims and source code

- [Experimental workflow](docs/WORKFLOW.md)
- [Datasets, pretrained models, checkpoints](docs/DATA_AND_WEIGHTS.md)
- [Reproducibility limits and claims](docs/REPRODUCIBILITY_PROTOCOL.md)
- [Exact source-code file inventory](CODE_INVENTORY.json)
- [Frozen 75:25 protocol + SHA256](config/frozen_protocol.json)

The repository **does not** contain dataset images, labels, original user checkpoints, or model predictions. Do not post private or restricted data to GitHub.

## Example: verify existing frozen report (safe, no new GPU inference)

```bat
python scripts\crisismmd\step94_publication_results.py --preflight
python scripts\crisismmd\step94_publication_results.py --analyze
```

The command requires original Step 93 result inputs in `E:\Flood_AI\results` and produces new publication tables and figures. Run `--help` for available arguments. Do not rerun original one-time test Step 93 merely to regenerate figures.

## Usage restrictions

These stage scripts were accumulated over a long research process. They are bundled **as source**, not reimplemented as a newly validated end-to-end application. Several scripts have hardcoded dataset SHA locks, one-time run guards or historical directory assumptions. Do not bypass checksum checks or overwrite old outputs to conceal failed attempts. Satellite and humanitarian tracks are **not jointly trained**. The original proposal's cross-lingual, trainable-attention, and ranking claims were not experimentally established.

## Sharing the repository

Unzip to a folder, inspect `CODE_INVENTORY.json`, then initialize Git and push to a repository you own. Pick an appropriate code license and obtain rights before sharing external datasets, model weights or source annotations. All archived superseded scripts are clearly segregated.
