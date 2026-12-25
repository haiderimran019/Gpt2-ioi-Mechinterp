"""Does the head ranking survive wording it has never seen? Eight new sentence types, 100 prompts each.

Every earlier experiment used "When A and B went to the store, B gave a drink to" or a close cousin.
The eight wordings here change the structure: two sentences, a passive, a long gap, a question, and
endings other than "to". Names, places and objects are the ones D0 used, so only the wording changes.
A ninth set, C0, keeps D0's wording and draws fresh prompts. It shows how much the ranking moves when
nothing but the sample changes, which is the best any new wording could be expected to do.

For each set, every one of the 144 heads is patched with its value from the corrupted prompt, as in
rerun.py, and the ranking is compared with the one from D0.

Decision rule, written down before the experiment was run:

  * A wording is testable if GPT-2 prefers the right name on at least 90% of its prompts and the
    clean-corrupted gap is at least 1 logit. Otherwise the model is not doing the task there, and a
    ranking of what does the task means nothing. Such a wording is reported as not testable.
  * The ranking holds on a wording if at least 8 of D0's top 10 heads are in its top 10, and the
    Spearman rank correlation with D0 over all 144 heads is at least 0.8.
  * The ranking holds on new wording in general only if at least 6 of the 8 wordings are testable and
    it holds on every testable one. If it holds on at least half of them the answer is "partly".
    Anything less is "no".
  * Whether L8H6 is still first is reported on its own and is not part of the rule.

The thresholds are a judgement, not a standard. D1 and D2 scored 10 of 10, with 0.93 and 0.91.

Every per-prompt logit difference and every prompt is saved, so any statistic here can be recomputed.

Added after the run, once the correlation had failed everywhere: `explore` splits it into the 30 heads
that matter most on D0 and the other 114, to see where the disagreement comes from. It explains the
result and does not change it.

Usage: python scripts/new_prompts.py [--n 100] [--out results/new_prompts]     (CPU is enough)
       python scripts/new_prompts.py --saved      rebuild the tables and figure from the saved values, no model
"""
from __future__ import annotations

import argparse
import json
import platform
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from rerun import A, NAMES, OBJECTS, PLACES, ROOT, Patcher, diff, drop, make_data, resampled_heads

# Each name must follow a space, because GPT-2 gives a name at the very start a different token.
WORDINGS = {
    "C0": (100, "Same wording, fresh prompts", A),
    "W1": (101, "Speech, no place or object", "Then {first} and {second} had a long argument, and afterwards {subj} said to"),
    "W2": (102, "Two sentences", "Yesterday {first} and {second} were working at the {p}. Later {subj} decided to give a {o} to"),
    "W3": (103, "Names in separate clauses", "While {first} was waiting at the {p}, {second} walked in. After a minute {subj} offered a {o} to"),
    "W4": (104, "Passive, object first", "The {o} was found at the {p} by {first} and {second}, so {subj} handed it to"),
    "W5": (105, "Long gap", "Earlier today {first} and {second} met at the {p}. It was cold, the rain had not stopped, and nobody else was there. "
                            "Before leaving, {subj} lent a {o} to"),
    "W6": (106, "First person, ends in \"for\"", "I think {first} and {second} are at the {p} because {subj} wanted to buy a {o} for"),
    "W7": (107, "Question and answer", "Question: {first} and {second} were at the {p} and {subj} gave a {o} to someone. Who was it? Answer:"),
    "W8": (108, "Place first, ends in \"with\"", "The long meeting at the {p} had tired out {first} and {second}, and in the end {subj} left the {o} with"),
}
CONTROL = "C0"
TOP = 10
MIN_ACCURACY, MIN_GAP, MIN_SHARED, MIN_RHO, MIN_TESTABLE = 0.9, 1.0, 8, 0.8, 6


def measure(p: Patcher, d) -> dict[str, np.ndarray]:
    logits, *_ = p.cache(d.clean)
    corrupt, z, _ = p.cache(d.corrupt)
    return {"clean": diff(logits, d), "corrupt": diff(corrupt, d),
            "head_patch": np.stack([[diff(p.run(d.clean, z, heads=[(l, h)]), d) for h in range(p.n_heads)] for l in range(p.n_layers)])}


def ranks(scores: np.ndarray) -> np.ndarray:
    """Rank of every head, 0 for the strongest. The first axis is samples."""
    return (-scores.reshape(len(scores), -1)).argsort(1).argsort(1)


def compare(r, reference: np.ndarray, boots) -> tuple[dict, pd.DataFrame]:
    """One set against the reference ranking. Intervals resample this set's prompts and keep the reference fixed."""
    score, b = drop(r, r["head_patch"]), resampled_heads(r, boots)
    ref = reference.ravel()
    top = np.argsort(-ref)[:TOP]
    rank, brank = ranks(score[None])[0], ranks(b)
    shared = (brank[:, top] < TOP).sum(1)
    order = stats.rankdata(ref)
    rho = np.array([np.corrcoef(order, stats.rankdata(x))[0, 1] for x in b.reshape(len(b), -1)])
    accuracy, gap = float((r["clean"] > 0).mean()), float(r["clean"].mean() - r["corrupt"].mean())
    row = {"accuracy": accuracy, "clean_logit_difference": r["clean"].mean(), "corrupted_logit_difference": r["corrupt"].mean(),
           "top10_shared": int((rank[top] < TOP).sum()), "shared_low": np.quantile(shared, 0.025), "shared_high": np.quantile(shared, 0.975),
           "spearman": stats.spearmanr(ref, score.ravel())[0], "spearman_low": np.quantile(rho, 0.025), "spearman_high": np.quantile(rho, 0.975),
           "best_head_rank": int(rank[top[0]]) + 1, "best_head_first_share": (brank[:, top[0]] == 0).mean()}
    row["testable"] = accuracy >= MIN_ACCURACY and gap >= MIN_GAP
    row["holds"] = bool(row["testable"] and row["top10_shared"] >= MIN_SHARED and row["spearman"] >= MIN_RHO)
    lo, hi = np.quantile(b, [0.025, 0.975], axis=0)
    layers, heads = np.indices(score.shape)
    table = pd.DataFrame({"layer": layers.ravel(), "head": heads.ravel(), "patch": score.ravel(), "ci_low": lo.ravel(), "ci_high": hi.ravel(),
                          "rank": rank + 1, "top10_share": (brank < TOP).mean(0)})
    return row, table


def verdict(table: pd.DataFrame) -> str:
    t = table[(table.dataset != CONTROL) & table.testable]
    if len(t) >= MIN_TESTABLE and t.holds.all():
        return "yes"
    return "partly" if len(t) and t.holds.mean() >= 0.5 else "no"


def analyse(raw, reference: np.ndarray, boots) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, tables = [], []
    for k, r in raw.items():
        row, t = compare(r, reference, boots)
        rows.append({"dataset": k, "wording": WORDINGS[k][1], **row})
        tables.append(t.assign(dataset=k))
    heads = pd.concat(tables, ignore_index=True)
    return pd.DataFrame(rows), heads[["dataset", *heads.columns.drop("dataset")]]


def explore(raw, reference: np.ndarray, strongest: int = 30) -> pd.DataFrame:
    """Rank correlation with D0, separately for the heads with the largest D0 scores and for the rest."""
    ref = reference.ravel()
    order = np.argsort(-np.abs(ref))
    rows = []
    for k, r in raw.items():
        score = drop(r, r["head_patch"]).ravel()
        a, b = (stats.spearmanr(ref[i], score[i])[0] for i in (order[:strongest], order[strongest:]))
        rows.append({"dataset": k, f"spearman_strongest_{strongest}": a, f"spearman_other_{len(ref) - strongest}": b})
    return pd.DataFrame(rows)


def load_saved(folder: Path) -> dict[str, dict[str, np.ndarray]]:
    z = np.load(folder / "per_prompt_logit_differences.npz")
    return {k: {n: z[f"{k}_{n}"].astype(float) for n in ("clean", "corrupt", "head_patch")} for k in WORDINGS}


def load_reference() -> np.ndarray:
    """D0's patch score for every head, from the saved per-prompt values."""
    z = np.load(ROOT / "results" / "rerun" / "per_prompt_logit_differences.npz")
    return drop({"clean": z["D0_clean"].astype(float), "corrupt": z["D0_corrupt"].astype(float)}, z["D0_head_patch"].astype(float))


def figure(table: pd.DataFrame, heads: pd.DataFrame, reference: np.ndarray, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    top = [divmod(int(i), reference.shape[1]) for i in np.argsort(-reference.ravel())[:TOP]]
    t = heads.set_index(["dataset", "layer", "head"])
    sets = table.dataset.tolist()
    m = np.array([[reference[h]] + [t.patch[(s, *h)] for s in sets] for h in top])
    place = np.array([[i + 1] + [t["rank"][(s, *h)] for s in sets] for i, h in enumerate(top)])
    fig, ax = plt.subplots(figsize=(11, 5.6), layout="constrained")
    im = ax.imshow(m, cmap="RdBu", vmin=-0.4, vmax=0.4, aspect="auto")
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, f"{v:.2f}\n#{place[i, j]}", ha="center", va="center", fontsize=8.5, color="white" if abs(v) > 0.26 else "#222",
                fontweight="bold" if place[i, j] <= TOP else "normal")
    labels = ["D0\noriginal"] + [f"{s}\n{textwrap.fill(w, 13)}" + ("" if ok else "\n(not testable)")
                                  for s, w, ok in zip(sets, table.wording, table.testable)]
    ax.set_xticks(range(len(labels)), labels, fontsize=8.5)
    ax.set_yticks(range(TOP), [f"L{l}H{h}" for l, h in top])
    ax.axvline(1.5, c="#191919", lw=1)
    ax.set_title("D0's ten strongest heads on new wording: share of the gap lost, and rank out of 144 (bold: still in the top 10)", fontsize=11)
    fig.colorbar(im, ax=ax, label="Share of the logit gap")
    fig.savefig(path, dpi=150)


def write_tables(raw, out: Path) -> pd.DataFrame:
    reference, n = load_reference(), len(raw[CONTROL]["clean"])
    table, heads = analyse(raw, reference, np.random.default_rng(0).integers(0, n, (2000, n)))
    table.round(4).to_csv(out / "wordings.csv", index=False)
    heads.round(4).to_csv(out / "heads.csv", index=False)
    explore(raw, reference).round(4).to_csv(out / "after_the_fact.csv", index=False)
    figure(table, heads, reference, out / "top_heads.png")
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "new_prompts")
    ap.add_argument("--saved", action="store_true", help="rebuild the tables and figure from the saved values, without the model")
    a = ap.parse_args()
    if a.saved:
        write_tables(load_saved(a.out), a.out)
        return
    import transformers
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
    # Build every set first, so a badly tokenised wording fails before the slow part.
    data = {k: make_data(tok, seed, template, NAMES, PLACES, OBJECTS, a.n) for k, (seed, _, template) in WORDINGS.items()}
    p = Patcher(GPT2LMHeadModel.from_pretrained("openai-community/gpt2", dtype=torch.float32))
    a.out.mkdir(parents=True, exist_ok=True)
    raw = {}
    for k, d in data.items():
        raw[k] = measure(p, d)
        print(f"{k}: done, accuracy {(raw[k]['clean'] > 0).mean():.0%}", flush=True)

    table = write_tables(raw, a.out)
    text = lambda ids: tok.decode(ids[1:])       # drop the start token
    pd.DataFrame([{"dataset": k, "clean": text(d.clean[i]), "corrupted": text(d.corrupt[i]), "answer": tok.decode([d.io[i]]).strip(),
                   "subject": tok.decode([d.s[i]]).strip()} for k, d in data.items() for i in range(a.n)]).to_csv(a.out / "prompts.csv", index=False)
    np.savez_compressed(a.out / "per_prompt_logit_differences.npz", **{f"{k}_{n}": v.astype(np.float32) for k, r in raw.items() for n, v in r.items()})
    new = table[table.dataset != CONTROL]
    summary = {
        "prompts_per_dataset": a.n, "torch": torch.__version__, "transformers": transformers.__version__, "machine": platform.platform(),
        "rule": {"min_accuracy": MIN_ACCURACY, "min_gap": MIN_GAP, "min_top10_shared": MIN_SHARED, "min_spearman": MIN_RHO, "min_testable": MIN_TESTABLE},
        "templates": {k: t for k, (_, _, t) in WORDINGS.items()}, "seeds": {k: s for k, (s, _, _) in WORDINGS.items()},
        "testable": int(new.testable.sum()), "holds": int(new.holds.sum()), "best_head_first": int((new.best_head_rank == 1).sum()),
        "ranking_holds_on_new_wording": verdict(table)}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(table.round(3).to_string(index=False), "\n", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
