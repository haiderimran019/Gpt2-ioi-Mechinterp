"""Independent re-run of the study, plus the head-by-MLP experiment the paper left for later.

The notebook used TransformerLens. This uses the Hugging Face GPT-2 with plain PyTorch hooks, so
agreement between the two checks the result and not just the library. Prompts come from the same
seeds and word lists, which makes them the same prompts.

  1. Baseline logit differences for D0, D1 and D2.
  2. Patching and zero-ablation of all 144 heads and all 12 MLPs, on every data set.
  3. Rank uncertainty: how often each head stays in the top 10 when prompts are resampled.
  4. Factorial test: the top 12 heads crossed with all 12 MLPs. Each pair is patched separately and
     together on the same prompts. If the effects simply add up, the two act independently.
     interaction = drop(both) - drop(head) - drop(MLP), as a fraction of the clean-corrupted gap.
     Heads are chosen on D0, so D1 and D2 are the fair test.

Every per-prompt logit difference is saved, so any statistic here can be recomputed.

Usage: python scripts/rerun.py [--n 100] [--out results/rerun]     (no GPU needed; allow up to an hour on a small CPU)
"""
from __future__ import annotations

import argparse
import json
import platform
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
NAMES = "John Mary Tom James Sarah Anna David Emma Mark Lisa Paul Kate Alex Jack Laura Peter Susan Henry Grace Frank".split()
PLACES = "store park school office garden beach market station".split()
OBJECTS = "drink book gift letter ball coin cake note".split()
NEW_NAMES = "Alice Bob Charlie Diana Ethan Fiona George Hannah Ivy Kevin".split()
NEW_PLACES = "library museum cafe gym cinema".split()
NEW_OBJECTS = "sandwich magazine ticket towel camera".split()
A = "When {first} and {second} went to the {p}, {subj} gave a {o} to"
B = "After {first} and {second} arrived at the {p}, {subj} handed a {o} to"
SETS = {"D0": (0, A, NAMES, PLACES, OBJECTS), "D1": (1, B, NAMES, PLACES, OBJECTS),
        "D2": (2, A, NEW_NAMES, NEW_PLACES, NEW_OBJECTS)}
TOP = 12


@dataclass
class Data:
    clean: torch.Tensor
    corrupt: torch.Tensor
    io: torch.Tensor
    s: torch.Tensor


class Patcher:
    """Runs GPT-2 with chosen heads or MLPs replaced. The input of attn.c_proj is every head's output
    side by side, which is what TransformerLens calls hook_z."""

    def __init__(self, model):
        self.model = model.eval()
        self.blocks = model.transformer.h
        self.n_layers, self.n_heads = model.config.n_layer, model.config.n_head
        self.d_head = model.config.n_embd // model.config.n_head

    @torch.no_grad()
    def cache(self, tokens):
        z, mlp, hooks = {}, {}, []
        for i, b in enumerate(self.blocks):
            hooks.append(b.attn.c_proj.register_forward_pre_hook(lambda m, a, i=i: z.__setitem__(i, a[0].clone())))
            hooks.append(b.mlp.register_forward_hook(lambda m, a, out, i=i: mlp.__setitem__(i, out.clone())))
        try:
            logits = self.model(tokens, logits_to_keep=1).logits[:, -1]
        finally:
            for h in hooks:
                h.remove()
        return logits, z, mlp

    def zero_value(self, layer: int, head: int) -> torch.Tensor:
        """What "zero" means after TransformerLens folds value biases away: the head's constant part.

        Attention weights sum to one, so a head's output is a part that depends on the text plus a
        fixed vector. The notebook's zero-ablation removed the first and kept the second."""
        b = self.blocks[layer]
        n = self.model.config.n_embd
        w, bias = b.attn.c_attn.weight[:, 2 * n:], b.attn.c_attn.bias[2 * n:]
        return (b.ln_1.bias @ w + bias)[head * self.d_head:(head + 1) * self.d_head]

    @torch.no_grad()
    def run(self, tokens, z=None, mlp=None, heads=(), mlps=(), mode="patch"):
        by_layer: dict[int, list[int]] = {}
        for layer, head in heads:
            by_layer.setdefault(layer, []).append(head)
        hooks = []
        for layer, hs in by_layer.items():
            def edit(m, a, layer=layer, hs=hs):
                x = a[0].clone()
                for h in hs:
                    cut = slice(h * self.d_head, (h + 1) * self.d_head)
                    x[..., cut] = z[layer][..., cut] if mode == "patch" else self.zero_value(layer, h)
                return (x,)
            hooks.append(self.blocks[layer].attn.c_proj.register_forward_pre_hook(edit))
        for layer in mlps:
            def swap(m, a, out, layer=layer):
                # Zeroing the MLP activations leaves its output bias.
                return mlp[layer] if mode == "patch" else self.blocks[layer].mlp.c_proj.bias.expand_as(out)
            hooks.append(self.blocks[layer].mlp.register_forward_hook(swap))
        try:
            return self.model(tokens, logits_to_keep=1).logits[:, -1]
        finally:
            for h in hooks:
                h.remove()


def make_data(tok, seed, template, names, places, objects, n) -> Data:
    def one(w):
        ids = tok.encode(" " + w)
        return ids[0] if len(ids) == 1 else None
    names, places, objects = ([w for w in ws if one(w) is not None] for ws in (names, places, objects))
    random.seed(seed)
    clean, corrupt, io, s = [], [], [], []
    for _ in range(n):
        a, b, c = random.sample(names, 3)            # a = indirect object, b = subject, c = distractor
        p, o = random.choice(places), random.choice(objects)
        f, sec = (a, b) if random.random() < 0.5 else (b, a)
        clean.append(template.format(first=f, second=sec, p=p, subj=b, o=o))
        corrupt.append(template.format(first=f, second=sec, p=p, subj=c, o=o))
        io.append(one(a)); s.append(one(b))
    enc = [[tok.bos_token_id] + tok.encode(t) for t in clean + corrupt]
    assert len({len(e) for e in enc}) == 1, "prompt lengths differ"
    t = torch.tensor(enc)
    return Data(t[:n], t[n:], torch.tensor(io), torch.tensor(s))


def diff(logits, d: Data) -> np.ndarray:
    i = torch.arange(len(logits))
    return (logits[i, d.io] - logits[i, d.s]).double().numpy()


def sweep(p: Patcher, d: Data) -> dict[str, np.ndarray]:
    logits, *_ = p.cache(d.clean)
    corrupt, z, mlp = p.cache(d.corrupt)
    out = {"clean": diff(logits, d), "corrupt": diff(corrupt, d)}
    for mode in ("patch", "zero"):
        out[f"head_{mode}"] = np.stack([[diff(p.run(d.clean, z, mlp, heads=[(l, h)], mode=mode), d)
                                         for h in range(p.n_heads)] for l in range(p.n_layers)])
        out[f"mlp_{mode}"] = np.stack([diff(p.run(d.clean, z, mlp, mlps=[l], mode=mode), d) for l in range(p.n_layers)])
    return out


def factorial(p: Patcher, d: Data, heads) -> np.ndarray:
    _, z, mlp = p.cache(d.corrupt)
    return np.stack([[diff(p.run(d.clean, z, mlp, heads=[h], mlps=[m]), d) for m in range(p.n_layers)] for h in heads])


def drop(r, edited) -> np.ndarray:
    """Share of the clean-corrupted gap lost. The last axis is prompts."""
    return (r["clean"].mean() - edited.mean(-1)) / (r["clean"].mean() - r["corrupt"].mean())


def resampled_heads(r, boots) -> np.ndarray:
    """Every head's patch score on each bootstrap resample of the prompts."""
    return np.stack([(r["clean"][i].mean() - r["head_patch"][..., i].mean(-1)) / (r["clean"][i].mean() - r["corrupt"][i].mean()) for i in boots])


def holm(p: np.ndarray) -> np.ndarray:
    flat = p.ravel()
    order = np.argsort(flat)
    adj = np.maximum.accumulate(flat[order] * (len(flat) - np.arange(len(flat))))
    out = np.empty_like(flat)
    out[order] = np.minimum(adj, 1)
    return out.reshape(p.shape)


def interactions(r, heads, both, boots):
    """Interaction for each pair with a paired t-test (Holm over all pairs) and a bootstrap interval."""
    gap = r["clean"].mean() - r["corrupt"].mean()
    h = np.stack([r["head_patch"][l, k] for l, k in heads])[:, None]
    per_prompt = (h + r["mlp_patch"][None] - r["clean"] - both)       # drop(both) - drop(h) - drop(m), in logits
    p = stats.ttest_1samp(per_prompt, 0, axis=-1).pvalue
    b = np.stack([per_prompt[..., i].mean(-1) / (r["clean"][i].mean() - r["corrupt"][i].mean()) for i in boots])
    lo, hi = np.quantile(b, [0.025, 0.975], axis=0)
    return per_prompt.mean(-1) / gap, lo, hi, holm(np.nan_to_num(p, nan=1.0))


def figure(table: pd.DataFrame, heads, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True, layout="constrained")
    lim = table.interaction.abs().max()
    for ax, (name, t) in zip(axes, table.groupby("dataset")):
        m = t.pivot(index="head", columns="mlp", values="interaction").loc[[f"L{l}H{h}" for l, h in heads]]
        im = ax.imshow(m, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set(title=name, xlabel="MLP layer", xticks=range(m.shape[1]), yticks=range(len(heads)), yticklabels=m.index)
        sig = t.assign(ok=t.p_holm < 0.05).pivot(index="head", columns="mlp", values="ok").loc[m.index].to_numpy()
        ax.scatter(*np.nonzero(sig)[::-1], s=9, c="#191919")
    fig.colorbar(im, ax=axes, label="Interaction, share of the logit gap")
    fig.suptitle("Head and MLP effects rarely just add up (dot: differs from zero, Holm p < 0.05)")
    fig.savefig(path, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "rerun")
    a = ap.parse_args()
    import transformers
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
    model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", dtype=torch.float32)
    p = Patcher(model)
    a.out.mkdir(parents=True, exist_ok=True)
    raw = {}
    for name, spec in SETS.items():
        d = make_data(tok, *spec, a.n)
        raw[name] = (d, sweep(p, d))
        print(f"{name}: sweeps done", flush=True)

    boots = np.random.default_rng(0).integers(0, a.n, (2000, a.n))
    base = pd.DataFrame([{"dataset": k, "clean_logit_difference": r["clean"].mean(), "corrupted_logit_difference": r["corrupt"].mean(),
                          "io_over_subject_accuracy": (r["clean"] > 0).mean()} for k, (_, r) in raw.items()])
    scores = {k: drop(r, r["head_patch"]) for k, (_, r) in raw.items()}
    order = np.argsort(-scores["D0"].ravel())
    heads = [divmod(int(i), p.n_heads) for i in order[:TOP]]

    rows = []
    for k, (_, r) in raw.items():
        b = resampled_heads(r, boots)
        lo, hi = np.quantile(b, [0.025, 0.975], axis=0)
        ranks = (-b.reshape(len(b), -1)).argsort(1).argsort(1).reshape(b.shape)
        zero = drop(r, r["head_zero"])
        rows += [{"dataset": k, "layer": l, "head": h, "patch": scores[k][l, h], "ci_low": lo[l, h], "ci_high": hi[l, h],
                  "zero": zero[l, h], "top10_share": (ranks[:, l, h] < 10).mean()} for l in range(p.n_layers) for h in range(p.n_heads)]
    head_table = pd.DataFrame(rows)
    mlp_table = pd.DataFrame([{"dataset": k, "layer": l, "patch": drop(r, r["mlp_patch"])[l], "zero": drop(r, r["mlp_zero"])[l]}
                              for k, (_, r) in raw.items() for l in range(p.n_layers)])

    rows, arrays = [], {}
    for k, (d, r) in raw.items():
        both = factorial(p, d, heads)
        est, lo, hi, ph = interactions(r, heads, both, boots)
        arrays |= {f"{k}_{n}": v.astype(np.float32) for n, v in r.items()} | {f"{k}_both": both.astype(np.float32)}
        rows += [{"dataset": k, "head": f"L{l}H{h}", "mlp": m, "head_drop": drop(r, r["head_patch"][l, h]), "mlp_drop": drop(r, r["mlp_patch"][m]),
                  "both_drop": drop(r, both[i, m]), "interaction": est[i, m], "ci_low": lo[i, m], "ci_high": hi[i, m], "p_holm": ph[i, m]}
                 for i, (l, h) in enumerate(heads) for m in range(p.n_layers)]
        print(f"{k}: factorial done", flush=True)
    fact = pd.DataFrame(rows)

    old = pd.read_csv(ROOT / "results" / "head_patching_summary.csv")
    new = head_table[head_table.dataset == "D0"].set_index(["layer", "head"])
    cmp = old.join(new[["patch", "zero"]], on=["layer", "head"])
    summary = {
        "prompts_per_dataset": a.n, "torch": torch.__version__, "transformers": transformers.__version__, "machine": platform.platform(),
        "max_abs_difference_patch_vs_notebook": float((cmp.patch - cmp.d0_patch_score).abs().max()),
        "max_abs_difference_zero_vs_notebook": float((cmp.zero - cmp.d0_zero_score).abs().max()),
        "spearman_D0_D1": float(stats.spearmanr(scores["D0"].ravel(), scores["D1"].ravel())[0]),
        "spearman_D0_D2": float(stats.spearmanr(scores["D0"].ravel(), scores["D2"].ravel())[0]),
        "pairs_significant": {k: int((g.p_holm < 0.05).sum()) for k, g in fact.groupby("dataset")},
        "pairs_significant_in_all_with_same_sign": int(fact.groupby(["head", "mlp"]).apply(
            lambda g: bool((g.p_holm < 0.05).all() and abs(np.sign(g.interaction).sum()) == 3), include_groups=False).sum()),
    }
    base.round(4).to_csv(a.out / "baseline.csv", index=False)
    head_table.round(4).to_csv(a.out / "heads.csv", index=False)
    mlp_table.round(4).to_csv(a.out / "mlps.csv", index=False)
    fact.round(5).to_csv(a.out / "head_mlp_factorial.csv", index=False)
    np.savez_compressed(a.out / "per_prompt_logit_differences.npz", heads=np.array(heads), **arrays)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    figure(fact, heads, a.out / "head_mlp_interaction.png")
    print(base.round(3).to_string(index=False), "\n", json.dumps(summary, indent=2), "\n", cmp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
