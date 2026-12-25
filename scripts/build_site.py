"""Build the explorer page from the saved results. Usage: python scripts/build_site.py  ->  site/index.html"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def nest(t: pd.DataFrame, keys: list[str], vals: list[str]) -> dict:
    """{dataset: {key: [values]}} with rounded numbers."""
    return {ds: {"|".join(str(r[k]) for k in keys): [round(float(r[v]), 4) for v in vals] for _, r in g.iterrows()} for ds, g in t.groupby("dataset")}


def wordings(old: pd.DataFrame) -> list[dict]:
    """The original set, then each new wording: how it did, and where D0's ten strongest heads ended up."""
    folder = RES / "new_prompts"
    d0 = old[old.dataset == "D0"].assign(rank=lambda t: t.patch.rank(ascending=False, method="first").astype(int))
    top = d0.nsmallest(10, "rank")[["layer", "head"]]
    new = pd.read_csv(folder / "heads.csv")
    pick = lambda t: [[f"L{r.layer}H{r.head}", round(r.patch, 4), int(r.rank)] for r in top.merge(t).itertuples()]
    first = pd.read_csv(folder / "prompts.csv").groupby("dataset").first()
    out = [{"id": "D0", "name": "Original wording", "heads": pick(d0)}]
    for r in pd.read_csv(folder / "wordings.csv").itertuples():
        out.append({"id": r.dataset, "name": r.wording, "text": first.clean[r.dataset], "answer": first.answer[r.dataset], "accuracy": r.accuracy,
                    "shared": r.top10_shared, "rho": r.spearman, "testable": r.testable, "holds": r.holds, "heads": pick(new[new.dataset == r.dataset])})
    return out


def collect() -> dict:
    heads = pd.read_csv(RES / "rerun" / "heads.csv")
    pairs = pd.read_csv(RES / "rerun" / "head_mlp_factorial.csv")
    paths = pd.read_csv(RES / "path_patching" / "paths.csv")
    whole = paths[paths.inputs == "qkv"]
    # Keep each receiver's strongest senders; the full table is in the repository.
    rank = whole.assign(a=whole.effect.abs()).groupby(["receiver", "sender"], as_index=False).a.mean().sort_values("a", ascending=False)
    keep = rank.groupby("receiver").head(12)[["receiver", "sender"]]
    whole = whole.merge(keep)
    split = paths[paths.inputs != "qkv"].merge(keep)
    return {"heads": nest(heads, ["layer", "head"], ["patch", "ci_low", "ci_high", "zero"]),
            "pairs": nest(pairs, ["head", "mlp"], ["interaction", "ci_low", "ci_high", "p_holm"]),
            "paths": nest(whole, ["receiver", "sender"], ["effect", "ci_low", "ci_high", "p_holm"]),
            "split": nest(split, ["sender", "inputs"], ["effect"]),
            "wordings": wordings(heads),
            "receivers": list(dict.fromkeys(pairs["head"])),
            "summary": json.loads((RES / "path_patching" / "summary.json").read_text())}


def main() -> None:
    page = (ROOT / "site" / "template.html").read_text().replace("/*DATA*/", json.dumps(collect(), separators=(",", ":")))
    (ROOT / "site" / "index.html").write_text(page)
    print(f"Wrote site/index.html ({len(page) // 1024} KB)")


if __name__ == "__main__":
    main()
