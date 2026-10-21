# How GPT-2 Small Solves Indirect Object Identification

A mechanistic-interpretability study of **GPT-2 Small** on the Indirect Object Identification (IOI) task — e.g. *"When Mary and John went to the store, John gave a drink to ___"* → **Mary**. Using activation patching and ablation, it measures which attention heads and MLP layers the model actually relies on, and checks whether those findings hold up when the prompts change.

📄 **[Read the paper (PDF)](output/pdf/gpt2_ioi_research_paper.pdf)** · [Full report](REPORT.md) · [Results audit](RESULTS.md) · [Notebook](ioi_activation_patching.ipynb)

![Per-head activation patching and zero-ablation heatmaps for GPT-2 Small on IOI](results/figures/notebook_figure_01.png)

## Key findings

- **The model solves the task reliably:** on 100 prompts it prefers the correct name with a mean logit difference of **3.60** (−0.32 when corrupted) and **100%** accuracy.
- **One head stands out:** patching **L8H6** alone removes **37.9%** of the clean–corrupted gap (bootstrap 95% CI 0.350–0.409).
- **The ranking is robust:** the same top-10 heads reappear under a reworded template and a new name vocabulary (rank correlations **0.933** and **0.912**).
- **Known circuit roles reappear:** the top heads include S-inhibition, induction-related, duplicate-token and name-mover heads, and L10H7 / L11H10 show the negative scores expected of negative name movers — consistent with Wang et al. (2022).
- **MLPs matter too:** patching whole MLP outputs has large effects, especially at layer 0 (0.973) and layer 5 (0.224).

**Stack:** Python · PyTorch · TransformerLens · NumPy/SciPy · Matplotlib

## Evidence status

This is a replication and audit report. The numbers above are the **stored outputs of the executed notebook** (run on a Tesla T4); the raw tensors are not in this repository, so nothing here was independently re-run. The report is explicit about what the evidence does and does not support.

In plain terms: an intervention temporarily swaps or removes an internal signal and checks whether the model's answer changes. A "logit difference" is the model's preference for the correct name over the competing one. D0 is the main prompt set, D1 changes the wording, and D2 changes the vocabulary.

## What this repository does not claim

- No independently repeated execution was performed in this checkout.
- No new IOI circuit, novelty, or head–MLP mechanism is claimed.
- The results are not sufficient to identify a causal edge from a named attention head to an MLP.
- The missing raw outputs prevent recomputation of CIs, p-values, rank uncertainty, or alternative statistics.

## Files

```text
ioi_activation_patching.ipynb         original executed notebook and embedded figures
configs/executed_notebook_manifest.json exact study record and evidence limits
scripts/extract_notebook_evidence.py   extracts the stored evidence; does not run GPT-2
results/                               generated CSV/JSON evidence tables and notebook figures
output/pdf/gpt2_ioi_research_paper.pdf  readable PDF of the current paper draft
scripts/build_paper_pdf.py              rebuilds the PDF from REPORT.md
RESULTS.md                             reconciled results and error audit
REPORT.md                              full paper draft with methods, results, limits, and references
LOG.md                                 chronological project and audit record
literature/                            reading notes and literature index
```

## Quick audit

```bash
python3 scripts/extract_notebook_evidence.py
```

This only materialises existing notebook outputs. It does not download a model, alter the original notebook, or create fresh measurements.

## Paper status

The paper is finalized for this project stage. It is honest about what was measured, what was inferred from prior literature, and what was not run. The strongest claim is a robustness and replication result: the same heads ranked highly across two controlled prompt shifts. A head and MLP interaction claim remains a proposed future experiment, not a result.

The PDF can be shared as a project report. For a formal publication, the next step would be an independent rerun with raw per prompt outputs, rank uncertainty, held out top k evaluation, and the factorial head and MLP experiment described in the paper.

## Re-running later

`requirements.txt` records the package family used by the original notebook. Before treating a rerun as a replication, pin an environment that can actually install the historical CUDA/Tesla-T4 stack, save per-prompt values and activations, and run the registered factorial head-by-MLP design in the paper’s Future Work section.
