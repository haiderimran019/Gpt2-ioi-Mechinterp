"""Check the patching code on a tiny random GPT-2, so no weights are downloaded."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rerun as R  # noqa: E402


@pytest.fixture(scope="module")
def p():
    torch.manual_seed(0)
    m = GPT2LMHeadModel(GPT2Config(vocab_size=50, n_positions=16, n_embd=24, n_layer=3, n_head=4))
    with torch.no_grad():                     # random init has zero biases, which would hide mistakes
        for q in m.parameters():
            q.add_(torch.randn_like(q) * 0.1)
    return R.Patcher(m)


@pytest.fixture(scope="module")
def d():
    torch.manual_seed(1)
    t = torch.randint(0, 50, (12, 6))
    c = t.clone()
    c[:, 3] = (c[:, 3] + 7) % 50
    return R.Data(t, c, torch.arange(12), torch.arange(12) + 20)


ALL = [(l, h) for l in range(3) for h in range(4)]


def test_patching_a_run_with_itself_changes_nothing(p, d):
    logits, z, mlp = p.cache(d.clean)
    torch.testing.assert_close(p.run(d.clean, z, mlp, heads=ALL, mlps=range(3)), logits)


def test_only_the_chosen_head_is_replaced(p, d):
    _, z, mlp = p.cache(d.corrupt)
    _, clean_z, _ = p.cache(d.clean)
    seen = {}
    h1 = p.blocks[1].attn.c_proj.register_forward_hook(lambda m, a, o: seen.update(x=a[0]))
    p.run(d.clean, z, mlp, heads=[(1, 2)])
    h1.remove()
    x, k = seen["x"], p.d_head
    torch.testing.assert_close(x[..., 2 * k:3 * k], z[1][..., 2 * k:3 * k])
    torch.testing.assert_close(x[..., :2 * k], clean_z[1][..., :2 * k])


def test_zero_ablation_keeps_the_constant_part_of_a_head(p, d):
    """A head whose value weights are zero outputs only its constant, so ablating it changes nothing."""
    import copy
    q = R.Patcher(copy.deepcopy(p.model))
    n, k = q.model.config.n_embd, q.d_head
    with torch.no_grad():
        q.blocks[1].attn.c_attn.weight[:, 2 * n + k:2 * n + 2 * k] = 0
    torch.testing.assert_close(q.run(d.clean, heads=[(1, 1)], mode="zero"), q.model(d.clean).logits[:, -1])
    assert not torch.allclose(q.run(d.clean, heads=[(1, 0)], mode="zero"), q.model(d.clean).logits[:, -1])


def test_hooks_are_removed(p, d):
    before = p.model(d.clean).logits
    _, z, mlp = p.cache(d.corrupt)
    p.run(d.clean, z, mlp, heads=ALL, mlps=[0])
    torch.testing.assert_close(p.model(d.clean).logits, before)


def test_interaction_is_zero_for_effects_that_add_up_and_not_otherwise():
    rng = np.random.default_rng(0)
    clean, corrupt = 3 + rng.normal(0, 0.1, 50), rng.normal(0, 0.1, 50)
    h, m = np.full(50, 0.6) + rng.normal(0, 0.05, 50), np.full(50, 0.9) + rng.normal(0, 0.05, 50)
    r = {"clean": clean, "corrupt": corrupt, "head_patch": (clean - h)[None, None], "mlp_patch": (clean - m)[None]}
    boots = rng.integers(0, 50, (200, 50))
    est, *_ = R.interactions(r, [(0, 0)], (clean - h - m)[None, None], boots)
    assert abs(est[0, 0]) < 1e-9
    est, lo, hi, p = R.interactions(r, [(0, 0)], (clean - m + rng.normal(0, 0.01, 50))[None, None], boots)
    assert est[0, 0] == pytest.approx(-0.2, abs=0.02) and lo[0, 0] < est[0, 0] < hi[0, 0] < 0 and p[0, 0] < 1e-6


def test_holm():
    np.testing.assert_allclose(R.holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])


def test_full_sweep_shapes(p, d):
    r = R.sweep(p, d)
    assert r["head_patch"].shape == (3, 4, 12) and r["mlp_zero"].shape == (3, 12)
    assert R.factorial(p, d, [(0, 1), (2, 2)]).shape == (2, 3, 12)


def test_published_head_table_follows_from_the_saved_per_prompt_values():
    import pandas as pd
    saved = np.load(R.ROOT / "results" / "rerun" / "per_prompt_logit_differences.npz")
    table = pd.read_csv(R.ROOT / "results" / "rerun" / "heads.csv")
    boots = np.random.default_rng(0).integers(0, 100, (2000, 100))
    for k, t in table.groupby("dataset"):
        r = {n: saved[f"{k}_{n}"].astype(float) for n in ("clean", "corrupt", "head_patch")}
        lo, hi = np.quantile(R.resampled_heads(r, boots), [0.025, 0.975], axis=0)
        np.testing.assert_allclose(t[["patch", "ci_low", "ci_high"]], np.stack([R.drop(r, r["head_patch"]), lo, hi], -1).reshape(-1, 3), atol=6e-5)
