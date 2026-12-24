"""The new-wording experiment, on the tiny random GPT-2 and a stand-in tokenizer. No download."""
import json
import re

import numpy as np
import pandas as pd
import pytest

from test_rerun import R, d, p  # noqa: F401  (puts scripts/ on the path)
from test_try_prompt import Words
import new_prompts as N

NEW = [k for k in N.WORDINGS if k != N.CONTROL]


@pytest.mark.parametrize("key", N.WORDINGS)
def test_every_wording_builds_matched_prompts(key):
    seed, _, template = N.WORDINGS[key]
    data = R.make_data(Words(), seed, template, N.NAMES, N.PLACES, N.OBJECTS, 100)
    assert ((data.clean != data.corrupt).sum(1) == 1).all()              # only the subject's second mention changes
    assert ((data.clean == data.s[:, None]).sum(1) == 2).all()           # the subject is named twice, the answer once
    assert ((data.clean == data.io[:, None]).sum(1) == 1).all()
    assert all(m.start() > 0 and template[m.start() - 1] == " " for m in re.finditer(r"\{(first|second|subj)\}", template))


def test_new_wordings_are_new_and_the_control_is_not():
    old = {R.A, R.B}
    assert len(NEW) >= 6 and N.WORDINGS[N.CONTROL][2] == R.A
    templates = [N.WORDINGS[k][2] for k in NEW]
    assert not old & set(templates) and len(set(templates)) == len(templates)
    assert len({s for s, _, _ in N.WORDINGS.values()} | {s for s, *_ in R.SETS.values()}) == len(N.WORDINGS) + len(R.SETS)


def test_measure_matches_the_full_sweep(p, d):  # noqa: F811
    a, b = N.measure(p, d), R.sweep(p, d)
    for k in ("clean", "corrupt", "head_patch"):
        np.testing.assert_array_equal(a[k], b[k])


def fake(scores, n=100, gap=4.0, noise=0.01, seed=0):
    """Per-prompt values whose patch scores are `scores`."""
    rng = np.random.default_rng(seed)
    clean = gap / 2 + rng.normal(0, noise, n)
    return {"clean": clean, "corrupt": clean - gap, "head_patch": clean - gap * scores[..., None] + rng.normal(0, noise, (*scores.shape, n))}


@pytest.fixture(scope="module")
def reference():
    return np.random.default_rng(1).normal(0, 0.02, (12, 12)) + np.where(np.arange(144).reshape(12, 12) < 10, 0.1 + np.arange(144).reshape(12, 12) * 0.03, 0)


BOOTS = np.random.default_rng(0).integers(0, 100, (200, 100))


def test_the_same_ranking_holds(reference):
    row, t = N.compare(fake(reference), reference, BOOTS)
    assert row["top10_shared"] == 10 and row["spearman"] > 0.95 and row["best_head_rank"] == 1 and row["best_head_first_share"] == 1
    assert row["testable"] and row["holds"]
    assert row["spearman_low"] <= row["spearman"] + 0.01 and (t.ci_low <= t.ci_high).all()
    np.testing.assert_allclose(t.patch, reference.ravel(), atol=0.01)
    assert sorted(t["rank"]) == list(range(1, 145)) and t.loc[t["rank"] == 1, "head"].item() == 9


def test_a_shuffled_ranking_does_not_hold(reference):
    row, _ = N.compare(fake(np.random.default_rng(2).permutation(reference.ravel()).reshape(12, 12)), reference, BOOTS)
    assert row["testable"] and not row["holds"] and row["top10_shared"] < 5 and abs(row["spearman"]) < 0.5


def test_a_wording_the_model_cannot_do_is_not_testable(reference):
    r = fake(reference)
    r["clean"][:20] -= 10
    row, _ = N.compare(r, reference, BOOTS)
    assert row["accuracy"] == pytest.approx(0.8) and not row["testable"] and not row["holds"]


@pytest.mark.parametrize("testable, holds, answer", [(8, 8, "yes"), (6, 6, "yes"), (5, 5, "partly"), (8, 7, "partly"), (8, 4, "partly"), (8, 3, "no"), (0, 0, "no")])
def test_overall_verdict(testable, holds, answer):
    t = pd.DataFrame({"dataset": NEW, "testable": [i < testable for i in range(8)], "holds": [i < holds for i in range(8)]})
    control = pd.DataFrame({"dataset": [N.CONTROL], "testable": [True], "holds": [False]})     # must be ignored
    assert N.verdict(pd.concat([control, t])) == answer


def test_reference_is_the_published_ranking():
    published = pd.read_csv(R.ROOT / "results" / "rerun" / "heads.csv").query("dataset == 'D0'")
    np.testing.assert_allclose(N.load_reference().ravel(), published.patch, atol=6e-5)


def test_explore_separates_strong_heads_from_the_rest(reference):
    strong = np.abs(reference) >= np.sort(np.abs(reference).ravel())[-30]
    shuffled = np.where(strong, reference, 0)
    shuffled[~strong] = np.random.default_rng(3).permutation(reference[~strong])
    t = N.explore({"C0": fake(shuffled, noise=1e-6)}, reference)
    assert t.spearman_strongest_30[0] > 0.99 and abs(t.spearman_other_114[0]) < 0.4


def test_published_results_follow_from_the_saved_values():
    folder = R.ROOT / "results" / "new_prompts"
    raw, reference = N.load_saved(folder), N.load_reference()
    table, heads = N.analyse(raw, reference, np.random.default_rng(0).integers(0, 100, (2000, 100)))
    for made, name in ((table, "wordings"), (heads, "heads"), (N.explore(raw, reference), "after_the_fact")):
        pd.testing.assert_frame_equal(made, pd.read_csv(folder / f"{name}.csv"), atol=6e-5, rtol=0, check_dtype=False)
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["ranking_holds_on_new_wording"] == N.verdict(table)
    assert summary["templates"] == {k: t for k, (_, _, t) in N.WORDINGS.items()}
