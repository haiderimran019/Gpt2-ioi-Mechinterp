# Stored execution evidence

Generated from `ioi_activation_patching.ipynb` without rerunning GPT-2. It contains 4 figures embedded in the original notebook, plus checked printed summaries. See `../REPORT.md` for interpretation and limitations.

- `rerun/`: the independent re-run, with every per-prompt logit difference.
- `path_patching/`: direct paths into the 12 strongest heads. `paths.csv` has every path, `mlp_with_head_held.csv` has each MLP's effect while one head is held clean.
