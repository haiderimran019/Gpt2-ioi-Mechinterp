"""Check path patching on the tiny random GPT-2 from test_rerun.py."""
import numpy as np
import pytest
import torch

from test_rerun import R, d, p  # noqa: F401  (also puts scripts/ on the path)
from path_patch import Paths, name, rows_with_intervals


@pytest.fixture(scope="module")
def g(p, d):  # noqa: F811
    return Paths(p, d)


def test_hand_written_forward_matches_the_library(g, p, d):  # noqa: F811
    torch.testing.assert_close(g.clean["logits"], p.model(d.clean).logits[:, -1])
    torch.testing.assert_close(g.finish(1, g.clean["z"][1]), g.clean["logits"])


def test_no_senders_changes_nothing(g, d):  # noqa: F811
    np.testing.assert_allclose(g.path([], (2, 1)), R.diff(g.clean["logits"], d), atol=1e-5)


@pytest.mark.parametrize("receiver", [(1, 0), (2, 3)])
def test_all_paths_together_equal_patching_the_whole_head(g, p, d, receiver):  # noqa: F811
    _, z, mlp = p.cache(d.corrupt)
    np.testing.assert_allclose(g.path(g.senders(receiver[0]), receiver), R.diff(p.run(d.clean, z, mlp, heads=[receiver]), d), atol=1e-5)


def test_a_sender_only_reaches_the_receiver_directly(g, d):  # noqa: F811
    """If the receiver ignores its input, no path into it can have an effect."""
    import copy
    q = R.Patcher(copy.deepcopy(g.p.model))
    n, k = q.model.config.n_embd, q.d_head
    with torch.no_grad():
        q.blocks[2].attn.c_attn.weight[:, 2 * n + k:2 * n + 2 * k] = 0
    h = Paths(q, d)
    clean = R.diff(h.clean["logits"], d)
    np.testing.assert_allclose(h.path([("mlp", 0)], (2, 1)), clean, atol=1e-5)
    assert np.abs(h.path([("mlp", 0)], (2, 0)) - clean).max() > 1e-3


def test_effect_is_a_share_of_the_gap():
    clean, corrupt = np.full(50, 4.0), np.zeros(50)
    boots = np.random.default_rng(0).integers(0, 50, (100, 50))
    t, _ = rows_with_intervals([{"x": clean - 1 + np.random.default_rng(1).normal(0, 0.01, 50)}], clean, corrupt, boots)
    assert t.effect[0] == pytest.approx(0.25, abs=0.01) and t.p_holm[0] < 1e-6


def test_names():
    assert [name(s) for s in (("embed",), ("mlp", 5), ("head", 8, 6))] == ["embedding", "MLP5", "L8H6"]
