"""Path patching: does MLP5 feed L8H6 directly, or do they only overlap?

The factorial test in rerun.py showed that patching L8H6 and MLP5 together does less than the sum
of patching each. That says they overlap, not that one feeds the other. Path patching tests the route.

For a sender (a head, an MLP or the embedding) and a receiver head in a later layer:

  1. Run the clean prompt and keep everything.
  2. Change only what the receiver reads: its input minus the sender's clean output plus the
     sender's output on the corrupted prompt. Everything between the two stays clean.
  3. Recompute that one head, put its new output into the clean run, and let later layers respond.

The drop in the logit difference is the effect carried by that single path, as a share of the
clean-corrupted gap. The change can also be limited to the head's query, key or value input.

Two checks that must hold exactly, and are tested: changing every sender at once equals patching the
whole head, and changing none leaves the model alone.

Also measured: how much of each MLP's effect is left when the receiver is held at its clean output.

Usage: python scripts/path_patch.py [--n 100] [--out results/path_patching]     (CPU is enough)
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from rerun import ROOT, SETS, Data, Patcher, diff, holm, make_data

FOCUS = (8, 6)


class Paths:
    """GPT-2 written out by hand from any layer on, so one head's input can be edited alone."""

    def __init__(self, p: Patcher, d: Data):
        self.p, self.d = p, d
        self.clean, self.corrupt = self._cache(d.clean), self._cache(d.corrupt)

    @torch.no_grad()
    def _cache(self, tokens):
        t = self.p.model.transformer
        x = t.wte(tokens) + t.wpe(torch.arange(tokens.shape[1]))
        out = {"resid": [], "z": [], ("embed",): x}
        for l, b in enumerate(self.p.blocks):
            out["resid"].append(x)
            z = self.head_outputs(l, x, x, x)
            out["z"].append(z)
            for h in range(self.p.n_heads):
                out["head", l, h] = self.write(l, h, z)
            x = x + b.attn.c_proj(z.flatten(2))
            out["mlp", l] = b.mlp(b.ln_2(x))
            x = x + out["mlp", l]
        out["logits"] = self.unembed(x)
        return out

    def unembed(self, x):
        return self.p.model.lm_head(self.p.model.transformer.ln_f(x[:, -1]))

    def write(self, layer, head, z):
        """What one head adds to the residual stream. The layer's shared bias cancels in differences."""
        k = self.p.d_head
        return z[:, :, head] @ self.p.blocks[layer].attn.c_proj.weight[head * k:(head + 1) * k]

    @torch.no_grad()
    def head_outputs(self, layer, q_in, k_in, v_in):
        b, n = self.p.blocks[layer], self.p.model.config.n_embd
        def project(x, i):
            y = b.ln_1(x) @ b.attn.c_attn.weight[:, i * n:(i + 1) * n] + b.attn.c_attn.bias[i * n:(i + 1) * n]
            return y.unflatten(-1, (self.p.n_heads, self.p.d_head)).transpose(1, 2)
        q, k, v = project(q_in, 0), project(k_in, 1), project(v_in, 2)
        score = q @ k.transpose(-1, -2) / self.p.d_head ** 0.5
        mask = torch.ones(score.shape[-2:], dtype=torch.bool).triu(1)
        return (score.masked_fill(mask, -torch.inf).softmax(-1) @ v).transpose(1, 2)

    @torch.no_grad()
    def finish(self, layer, z):
        """Run the clean prompt from `layer` on, with that layer's head outputs replaced by z."""
        x = self.clean["resid"][layer]
        for l in range(layer, self.p.n_layers):
            b = self.p.blocks[l]
            if l > layer:
                z = self.head_outputs(l, x, x, x)
            x = x + b.attn.c_proj(z.flatten(2))
            x = x + b.mlp(b.ln_2(x))
        return self.unembed(x)

    def senders(self, layer):
        return [("embed",)] + [("mlp", l) for l in range(layer)] + \
               [("head", l, h) for l in range(layer) for h in range(self.p.n_heads)]

    def path(self, senders, receiver, inputs="qkv") -> np.ndarray:
        layer, head = receiver
        x = self.clean["resid"][layer]
        moved = x + sum((self.corrupt[s] - self.clean[s] for s in senders), torch.zeros_like(x))
        new = self.head_outputs(layer, *(moved if c in inputs else x for c in "qkv"))
        z = self.clean["z"][layer].clone()
        z[:, :, head] = new[:, :, head]
        return diff(self.finish(layer, z), self.d)


def name(s) -> str:
    return {"embed": "embedding", "mlp": f"MLP{s[-1]}", "head": f"L{s[1]}H{s[-1]}" if len(s) == 3 else ""}[s[0]]


def rows_with_intervals(rows, clean, corrupt, boots):
    """Turn per-prompt logit differences into effects, bootstrap intervals and Holm-adjusted p-values."""
    x = np.stack([r.pop("x") for r in rows])
    gap = clean[boots].mean(1) - corrupt[boots].mean(1)
    lost = clean - x
    b = lost[:, boots].mean(-1) / gap
    p = stats.ttest_1samp(lost, 0, axis=1).pvalue
    t = pd.DataFrame(rows)
    t["effect"] = lost.mean(1) / (clean.mean() - corrupt.mean())
    t["ci_low"], t["ci_high"] = np.quantile(b, [0.025, 0.975], axis=1)
    t["p_holm"] = holm(np.nan_to_num(p, nan=1.0))
    return t, x


def figure(paths: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = paths[(paths.receiver == name(("head", *FOCUS)))]
    d0 = f[(f.dataset == "D0") & (f.inputs == "qkv")]
    top = d0.reindex(d0.effect.abs().sort_values(ascending=False).index).sender.head(14).tolist()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), layout="constrained")
    y = np.arange(len(top))[::-1]
    for i, (ds, c) in enumerate(zip(("D0", "D1", "D2"), ("#2a78d6", "#eb6834", "#1baf7a"))):
        t = f[(f.dataset == ds) & (f.inputs == "qkv")].set_index("sender").loc[top]
        axes[0].errorbar(t.effect, y + (1 - i) * 0.22, xerr=[t.effect - t.ci_low, t.ci_high - t.effect], fmt="o", ms=4.5, lw=1.4, c=c, label=ds)
    axes[0].axvline(0, c="#999", lw=0.8)
    axes[0].set(yticks=y, yticklabels=top, xlabel="Share of the logit gap carried by the direct path", title="Strongest direct inputs to L8H6")
    axes[0].legend(frameon=False)
    t = f[(f.dataset == "D0") & f.inputs.isin(list("qkv"))].pivot(index="sender", columns="inputs", values="effect").loc[top, list("qkv")]
    lim = np.abs(t.to_numpy()).max()
    im = axes[1].imshow(t, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for (r, c), v in np.ndenumerate(t.to_numpy()):
        axes[1].text(c, r, f"{v:+.3f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > lim * 0.6 else "#222")
    axes[1].set(xticks=range(3), xticklabels=["query", "key", "value"], yticks=range(len(top)), yticklabels=top, title="Which input the path uses (D0)")
    fig.colorbar(im, ax=axes[1], label="Share of the logit gap")
    fig.savefig(path, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "path_patching")
    a = ap.parse_args()
    import transformers
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
    p = Patcher(GPT2LMHeadModel.from_pretrained("openai-community/gpt2", dtype=torch.float32))
    a.out.mkdir(parents=True, exist_ok=True)

    h = pd.read_csv(ROOT / "results" / "rerun" / "heads.csv").query("dataset == 'D0'").nlargest(12, "patch")
    receivers = [(int(l), int(k)) for l, k in zip(h.layer, h["head"])]
    boots = np.random.default_rng(0).integers(0, a.n, (2000, a.n))
    tables, held, checks, raw = [], [], {}, {}
    for ds, spec in SETS.items():
        d = make_data(tok, *spec, a.n)
        g = Paths(p, d)
        hf, hf_z, _ = p.cache(d.clean)
        _, bad_z, bad_mlp = p.cache(d.corrupt)
        clean, corrupt = diff(hf, d), diff(g.corrupt["logits"], d)
        whole = {r: diff(p.run(d.clean, bad_z, bad_mlp, heads=[r]), d) for r in receivers}
        checks[ds] = {
            "hand_written_forward_vs_library": float(np.abs(diff(g.clean["logits"], d) - clean).max()),
            "all_paths_vs_whole_head": float(max(np.abs(g.path(g.senders(r[0]), r) - whole[r]).max() for r in receivers))}
        print(ds, checks[ds], flush=True)

        rows = []
        for r in receivers:
            for s in g.senders(r[0]):
                rows.append({"dataset": ds, "receiver": name(("head", *r)), "sender": name(s), "inputs": "qkv", "x": g.path([s], r)})
                if r == FOCUS:
                    rows += [{"dataset": ds, "receiver": name(("head", *r)), "sender": name(s), "inputs": c, "x": g.path([s], r, c)} for c in "qkv"]
            print(ds, name(("head", *r)), "done", flush=True)
        t, x = rows_with_intervals(rows, clean, corrupt, boots)
        tables.append(t)

        rows = []
        for m in range(p.n_layers):
            rows.append({"dataset": ds, "mlp": m, "held": "none", "x": diff(p.run(d.clean, hf_z, bad_mlp, mlps=[m]), d)})
            rows += [{"dataset": ds, "mlp": m, "held": name(("head", *r)), "x": diff(p.run(d.clean, hf_z, bad_mlp, heads=[r], mlps=[m]), d)}
                     for r in receivers if r[0] > m]
        t2, x2 = rows_with_intervals(rows, clean, corrupt, boots)
        held.append(t2)
        raw |= {f"{ds}_clean": clean, f"{ds}_corrupt": corrupt, f"{ds}_paths": x, f"{ds}_held": x2}
        raw |= {f"{ds}_whole_{name(('head', *r))}": v for r, v in whole.items()}

    paths, held = pd.concat(tables, ignore_index=True), pd.concat(held, ignore_index=True)
    q = paths[paths.inputs == "qkv"]
    same = q.groupby(["receiver", "sender"]).apply(lambda g: bool((g.p_holm < 0.05).all() and abs(np.sign(g.effect).sum()) == 3), include_groups=False)
    f = lambda t: {k: [round(float(v), 4) for v in g.iloc[0][["effect", "ci_low", "ci_high"]]] for k, g in t.groupby("dataset")}
    m5 = paths[(paths.receiver == "L8H6") & (paths.sender == "MLP5")]
    summary = {
        "prompts_per_dataset": a.n, "torch": torch.__version__, "transformers": transformers.__version__, "machine": platform.platform(),
        "exactness_checks_max_abs_logit_difference": checks,
        "MLP5_to_L8H6_direct_path": {i: f(m5[m5.inputs == i]) for i in ("qkv", "q", "k", "v")},
        "MLP5_total_effect": f(held[(held.mlp == 5) & (held.held == "none")]),
        "MLP5_effect_with_L8H6_held_clean": f(held[(held.mlp == 5) & (held.held == "L8H6")]),
        "paths_tested": int(len(same)), "paths_significant_in_all_with_same_sign": int(same.sum())}
    paths.round(5).to_csv(a.out / "paths.csv", index=False)
    held.round(5).to_csv(a.out / "mlp_with_head_held.csv", index=False)
    np.savez_compressed(a.out / "per_prompt_logit_differences.npz", **{k: v.astype(np.float32) for k, v in raw.items()})
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    figure(paths, a.out / "paths_into_L8H6.png")
    print(json.dumps(summary, indent=2))
    top = paths[(paths.dataset == "D0") & (paths.inputs == "qkv")]
    print(top.reindex(top.effect.abs().sort_values(ascending=False).index).head(30).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
