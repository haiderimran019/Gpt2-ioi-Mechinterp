# Result files

Read [RESULTS.md](../RESULTS.md) for the numbers in tables, and [REPORT.md](../REPORT.md) for what they mean.

**From the original notebook.** Written by `scripts/extract_notebook_evidence.py`, which does not run GPT-2.

- `baseline_summary.csv`, `head_patching_summary.csv`, `executed_notebook_evidence.json`: numbers the notebook printed.
- `figures/`: the 4 figures embedded in the notebook.
- `executed_notebook_manifest.json`: the notebook's setup and its known gaps, written by hand.

**From the scripts.** Each folder has a `summary.json` and a `per_prompt_logit_differences.npz` with every per-prompt value.

- `rerun/`: the independent re-run. `heads.csv` and `mlps.csv` have every head and MLP layer, `head_mlp_factorial.csv` every pair.
- `path_patching/`: direct paths into the 12 strongest heads. `paths.csv` has every path, `mlp_with_head_held.csv` has each MLP's effect while one head is held clean.
- `new_prompts/`: eight new sentence types and a control. `wordings.csv` has one row per sentence type, `heads.csv` every head, `prompts.csv` every sentence. `after_the_fact.csv` is a check added after seeing the result.
