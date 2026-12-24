"""The try-your-own-sentence script, on a tiny model and a stand-in tokenizer. No download."""
import pytest

from test_rerun import R, d, p  # noqa: F401  (puts scripts/ on the path)
import try_prompt as T


class Words:
    """One token per word, except names in `rare`, which split in two like GPT-2's do."""
    bos_token_id = 0
    rare = {"Zebulon"}

    def __init__(self):
        self.ids = {}

    def encode(self, text):
        out = []
        for w in text.replace(",", " ,").split():
            out += [self.ids.setdefault(w, len(self.ids) + 1)] * (2 if w in self.rare else 1)
        return out


S = "When Mary and John went to the store, John gave a drink to"


def test_only_the_last_mention_is_swapped():
    data, corrupted = T.build(Words(), S, "Mary", "John")
    assert corrupted == "When Mary and John went to the store, Tom gave a drink to"
    assert (data.clean != data.corrupt).sum() == 1


@pytest.mark.parametrize("answer, other, third, message", [
    ("Anna", "John", None, "does not mention Anna"),
    ("Mary", "John", "Zebulon", "changes the number of tokens"),
    ("Mary", "John", "Mary", "already in the sentence")])
def test_unusable_sentences_are_refused(answer, other, third, message):
    with pytest.raises(SystemExit, match=message):
        T.build(Words(), S, answer, other, third)


def test_split_names_are_refused():
    with pytest.raises(SystemExit, match="several tokens"):
        T.build(Words(), S.replace("Mary", "Zebulon"), "Zebulon", "John")


def test_scores_match_patching_each_head(p, d):  # noqa: F811
    one = R.Data(d.clean[:1], d.corrupt[:1], d.io[:1], d.s[:1])
    clean, _, _, t = T.score_heads(p, one)
    assert len(t) == p.n_layers * p.n_heads
    _, z, _ = p.cache(one.corrupt)
    assert t["drop"].iloc[-1] == pytest.approx(clean - R.diff(p.run(one.clean, z, heads=[(p.n_layers - 1, p.n_heads - 1)]), one)[0])
