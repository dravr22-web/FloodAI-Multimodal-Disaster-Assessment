# Reproducibility and scientific claim boundaries

## Two independent workflows

1. **SpaceNet8:** Louisiana development/validation, frozen one-time Germany benchmark evaluation. Report best Louisiana macro IoU and Germany macro IoU separately and avoid claiming that validation transfer has been solved.
2. **CrisisMMD:** event-separated 8-class humanitarian image/text training; XLM-R, Swin-T; fixed 0.75/0.25 late softmax fusion; development OOF evaluation/calibration; one-time Sri Lanka event test with full n=1022.

## CrisisMMD primary results (Step 93)

- Fusion: accuracy **0.7729941292**, macro-F1 **0.4270854280**, ECE(10 bins) **0.0551428236**, NLL **0.6331598597**.
- Text: accuracy **0.7612524462**, macro-F1 **0.4074392538**.
- Image: accuracy **0.7201565558**, macro-F1 **0.3499173343**.
- Predeclared sensitivity: n=1018 (four literal-match flagged rows omitted) and n=1010 (12 any-candidate flagged rows omitted); *descriptive only*. Primary remains n=1022.
- Two rare classes have zero fused F1. Single-event row bootstrap does not estimate across-disaster uncertainty.
- Sri Lanka annotations were historically visible. No claim of strict blind external validation.
- Never interpret an identical image as proof of exploitable training leakage without review; 521 pair candidates remain unadjudicated.

## Restrictions

No proof of end-to-end learned cross-attention, cross-lingual transfer, jointly trained satellite+text model, flood damage severity prediction, or humanitarian-priority ranking exists in these experiments. Older manuscript figures/tables alleging such results must not be presented as verified.

## Stage scripts are historical

Each script is an original stage artifact, not an API-stable component of a new end-to-end package. Some have one-time safeguards. For full reproducibility, record original command, input/output SHA, random seeds, compute hardware, training logs and library package builds. Avoid rerunning completed held-out tests as part of routine smoke-testing.
