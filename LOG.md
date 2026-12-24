# Project log and evidence status

## Original notebook run (recorded in `ioi_activation_patching.ipynb`)

The original notebook records an executed GPT-2 Small experiment on a Tesla T4 using Python 3.13.15, PyTorch 2.11.0+cu128, TransformerLens 4.0.0, and Transformers 5.17.0. Its printed output records D0 (100 prompts, seed 0), D1 (held-out template, seed 1), and D2 (held-out lexical list, seed 2), head patching and ablation sweeps, bootstrapped head intervals, cumulative patching, attention visualisations, and whole-MLP interventions.

The authoritative numerical transcription is now `results/executed_notebook_evidence.json`; it was copied from printed output cells rather than from prose summaries.

## Documentation audit — 13 October 2026

The repository was audited without rerunning GPT-2. The audit found that `README.md`, `LOG.md`, and a notebook-generated prose summary made conflicting D2 claims: one summary said rank correlation 0.781 and 9/10 overlap, whereas the executed output reports 0.912 and 10/10. The latter is used because it appears in the notebook’s direct printed execution output. Earlier documentation also referred to `results/head_sweep.pt`, charts, and a zip file that are absent from the checkout.

Actions completed:

- Replaced unsupported “phase complete” language with an evidence-status statement.
- Created an extraction script and machine-readable CSV/JSON record from stored notebook outputs.
- Extracted the four non-empty embedded notebook figures into `results/figures/`.
- Wrote `RESULTS.md` and `REPORT.md`, explicitly separating stored measurements from future experiments.
- Preserved the notebook’s code cells, execution outputs, and embedded figures as the primary historical evidence. Only stale markdown summary cells were corrected.
- Corrected the public notebook’s stale prose summaries so D2 now consistently reports Spearman 0.912 and 10/10 overlap, and the patch versus zero comparison consistently reports 0.485.
- Corrected the L5H5 attention description: its recorded last-token attention is mainly on BOS, while the induction and duplicate-token roles act at earlier positions.
- Added the published IOI role comparison, negative mover observations, the L0H9 zero-ablation caveat, the MLP layer-order correction, and the limitations around rank uncertainty and circular cumulative patching.
- Added a readable PDF at `output/pdf/gpt2_ioi_research_paper.pdf` generated from `REPORT.md`.

## Independent re-run, 23 December 2026

- Added `scripts/rerun.py`, which repeats the study without TransformerLens, and tests for it.
- Ran it on GitHub Actions (CPU, PyTorch 2.16.0, Transformers 5.27.1). Stored head scores matched to within 0.0005.
- Ran the head-by-MLP factorial test that the paper had listed as future work, and added the results to the paper.
- After that run, changed the script to compute only the last position's output. A check with a randomly initialised model gave identical values. The committed results come from the version before this change.

## Path patching, 24 December 2026

- Added `scripts/path_patch.py` with tests, and ran it on GitHub Actions (CPU, PyTorch 2.16.0, Transformers 5.27.1).
- MLP5 feeds L8H6 directly with about 7% of the gap. L5H5 is the largest input, at 21% to 23%.
- Added the result to the paper as Section 5.9, an explorer page, and a script for trying other sentences.

## Reproducibility status

**Reproduced.** The notebook's raw tensors and original runtime are not in this repository. The re-run is separate, saves every per-prompt result, and does not overwrite the stored notebook evidence.

## Paper status

The paper and its PDF include the re-run, the factorial test and path patching. No new circuit is claimed.
