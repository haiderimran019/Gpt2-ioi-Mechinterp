# How GPT-2 Small Solves Indirect Object Identification

A mechanistic-interpretability study of **GPT-2 Small** on the Indirect Object Identification (IOI) task — e.g. *"When Mary and John went to the store, John gave a drink to ___"* → **Mary**. Using activation patching and ablation, it measures which attention heads and MLP layers the model actually relies on, and checks whether those findings hold up when the prompts change.

🔎 **[Explore the results](https://haiderimran019.github.io/Gpt2-ioi-Mechinterp/)** · 📄 **[Read the paper (PDF)](output/pdf/gpt2_ioi_research_paper.pdf)** · [Full report](REPORT.md) · [Results audit](RESULTS.md) · [Notebook](ioi_activation_patching.ipynb)

![Per-head activation patching and zero-ablation heatmaps for GPT-2 Small on IOI](results/figures/notebook_figure_01.png)

## Key findings

- **The model solves the task reliably:** on 100 prompts it prefers the correct name with a mean logit difference of **3.60** (−0.32 when corrupted) and **100%** accuracy.
- **One head stands out:** patching **L8H6** alone removes **37.9%** of the clean–corrupted gap (bootstrap 95% CI 0.350–0.409).
- **The ranking is robust:** the same top-10 heads reappear under a reworded template and a new name vocabulary (rank correlations **0.933** and **0.912**).
- **Known circuit roles reappear:** the top heads include S-inhibition, induction-related, duplicate-token and name-mover heads, and L10H7 / L11H10 show the negative scores expected of negative name movers — consistent with Wang et al. (2022).
- **MLPs matter too:** patching whole MLP outputs has large effects, especially at layer 0 (0.973) and layer 5 (0.224).
- **It reproduces:** a separate implementation (Hugging Face and PyTorch hooks instead of TransformerLens) gives the same scores to within **0.0005**.
- **Heads and MLPs are not independent:** in 65 of 144 head and MLP pairs, patching both differs from the sum of patching each, in the same direction on all three prompt sets. Patching **MLP5** already does about a third of what patching L8H6 does.

- **What feeds the strongest head:** path patching shows that L8H6 reads mostly from **L5H5** (21% to 23% of the gap) and **L6H9** (10% to 11%), through its value input. **MLP5** also feeds it directly (about 7%), so part of their overlap is a real route.

![Direct inputs to L8H6, by sender and by query, key and value](results/path_patching/paths_into_L8H6.png)

![Interaction between the 12 strongest heads and all 12 MLP layers, on three prompt sets](results/rerun/head_mlp_interaction.png)

*Blue means the pair overlaps: patching both does less than the two effects added together. The MLP0 column is a ceiling effect. Patching MLP0 alone already removes 97% of the gap, so nothing is left for a head to remove.*

**Stack:** Python · PyTorch · TransformerLens · NumPy/SciPy · Matplotlib

## Evidence status

There are two sets of numbers, and they agree:

- **The original notebook**, run on a Tesla T4. Its printed outputs are stored here, but its raw tensors are not.
- **An independent re-run** ([scripts/rerun.py](scripts/rerun.py)), run on GitHub Actions with a different library on a CPU. Every per-prompt result is saved in [results/rerun/](results/rerun/), so any statistic can be recomputed.

The re-run also shows how firm the ranking is. When prompts are resampled, the top nine heads stay in the top ten at least 94% of the time on every prompt set. The tenth, L5H9, does so 88%, 52% and 97% of the time, so tenth place is close to a tie.

In plain terms: an intervention temporarily swaps or removes an internal signal and checks whether the model's answer changes. A "logit difference" is the model's preference for the correct name over the competing one. D0 is the main prompt set, D1 changes the wording, and D2 changes the vocabulary.

## What this repository does not claim

- No new IOI circuit or novelty is claimed.
- An interaction shows that two components overlap, not the route between them. Path patching tests routes, and it was run only into the 12 strongest heads. It is not a complete circuit.
- The re-run uses the same prompts as the notebook, so it checks the code and the library, not new data.
- Everything here is one model, GPT-2 Small, on short template sentences.

## Files

```text
ioi_activation_patching.ipynb         original executed notebook and embedded figures
configs/executed_notebook_manifest.json exact study record and evidence limits
scripts/extract_notebook_evidence.py   extracts the stored evidence; does not run GPT-2
results/                               evidence tables and figures taken from the notebook
results/rerun/                         independent re-run: every head, MLP, pair and prompt
scripts/rerun.py                       runs the study again and adds the head-by-MLP test
results/path_patching/                 every path tested, with intervals and per-prompt values
scripts/path_patch.py                  path patching into the 12 strongest heads
scripts/try_prompt.py                  runs the head analysis on a sentence you type
scripts/build_site.py                  builds the explorer page from the saved results
tests/                                 checks the patching code on a tiny model
output/pdf/gpt2_ioi_research_paper.pdf  readable PDF of the current paper draft
scripts/build_paper_pdf.py              rebuilds the PDF from REPORT.md
RESULTS.md                             reconciled results and error audit
REPORT.md                              full paper draft with methods, results, limits, and references
LOG.md                                 chronological project and audit record
literature/                            reading notes and literature index
```

## Try your own sentence

```bash
pip install -r requirements-rerun.txt
```
```bash
python scripts/try_prompt.py "When Mary and John went to the store, John gave a drink to" --answer Mary --other John
```

It prints the model's guesses, builds the corrupted sentence for you, and ranks the heads that carry the answer. The first run downloads GPT-2 Small (about 550 MB). No GPU is needed.

## Quick audit

```bash
python3 scripts/extract_notebook_evidence.py
```

This only extracts the notebook's stored outputs. It doesn't download a model.

## Run it again

```bash
pip install -r requirements-rerun.txt
python scripts/rerun.py
python scripts/path_patch.py
python -m pytest tests
```

This downloads GPT-2 Small (about 550 MB) and needs no GPU. `rerun.py` took about 50 minutes on a GitHub Actions runner, before a later change that skips unneeded work. `requirements.txt` lists the packages the original notebook used.

## Paper status

The paper covers the original study, the independent re-run, the head-by-MLP test and path patching. The natural next step is new prompts: every experiment here uses the same three sets of 100 template sentences.
