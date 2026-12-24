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
            "receivers": list(dict.fromkeys(pairs["head"])),
            "summary": json.loads((RES / "path_patching" / "summary.json").read_text())}


def main() -> None:
    page = (ROOT / "site" / "template.html").read_text().replace("/*DATA*/", json.dumps(collect(), separators=(",", ":")))
    (ROOT / "site" / "index.html").write_text(page)
    print(f"Wrote site/index.html ({len(page) // 1024} KB)")


if __name__ == "__main__":
    main()
