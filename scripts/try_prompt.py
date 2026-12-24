"""Try the experiment on your own sentence: which heads does GPT-2 Small rely on for the answer?

    python scripts/try_prompt.py "When Mary and John went to the store, John gave a drink to" --answer Mary --other John

The sentence must mention both names and stop right before the answer. The script swaps the last
mention of the other name for a third one, which removes the clue, then patches each of the 144
heads in turn. It reports how much of the model's preference each head carries.

One sentence is an illustration, not evidence. The study in results/ uses 100 per prompt set.
"""
from __future__ import annotations

import argparse
import re

import pandas as pd
import torch

from rerun import NAMES, Data, Patcher, diff


def build(tok, prompt: str, answer: str, other: str, third: str | None = None) -> tuple[Data, str]:
    """The prompt and its corrupted twin, which differ by one token."""
    def one(name):
        ids = tok.encode(" " + name)
        return ids[0] if len(ids) == 1 else None

    prompt = prompt.rstrip()
    for n in (answer, other):
        if not re.search(rf"\b{re.escape(n)}\b", prompt):
            raise SystemExit(f"The sentence does not mention {n}.")
        if one(n) is None:
            raise SystemExit(f"GPT-2 splits {n} into several tokens. Pick a more common English first name.")
    third = third or next(n for n in NAMES if one(n) is not None and not re.search(rf"\b{n}\b", prompt))
    if re.search(rf"\b{re.escape(third)}\b", prompt):
        raise SystemExit(f"{third} is already in the sentence. The third name must be a new one.")
    last = list(re.finditer(rf"\b{re.escape(other)}\b", prompt))[-1]
    corrupted = prompt[:last.start()] + third + prompt[last.end():]
    a, b = ([tok.bos_token_id] + tok.encode(t) for t in (prompt, corrupted))
    if len(a) != len(b):
        raise SystemExit(f"Replacing {other} with {third} changes the number of tokens. Try --third with another name.")
    return Data(torch.tensor([a]), torch.tensor([b]), torch.tensor([one(answer)]), torch.tensor([one(other)])), corrupted


def score_heads(p: Patcher, d: Data) -> tuple[float, float, torch.Tensor, pd.DataFrame]:
    logits, *_ = p.cache(d.clean)
    bad, z, _ = p.cache(d.corrupt)
    clean, corrupt = diff(logits, d)[0], diff(bad, d)[0]
    rows = [(f"L{l}H{h}", clean - diff(p.run(d.clean, z, heads=[(l, h)]), d)[0]) for l in range(p.n_layers) for h in range(p.n_heads)]
    return clean, corrupt, logits[0], pd.DataFrame(rows, columns=["head", "drop"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("prompt")
    ap.add_argument("--answer", required=True, help="the name that should come next")
    ap.add_argument("--other", required=True, help="the other name")
    ap.add_argument("--third", help="name used in the corrupted sentence (chosen for you by default)")
    ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args()
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
    d, corrupted = build(tok, a.prompt, a.answer, a.other, a.third)
    clean, corrupt, logits, t = score_heads(Patcher(GPT2LMHeadModel.from_pretrained("openai-community/gpt2", dtype=torch.float32)), d)

    prob, ids = logits.softmax(-1).topk(5)
    print("\nMost likely next words: " + ", ".join(f"{tok.decode([i]).strip()} {v:.0%}" for v, i in zip(prob.tolist(), ids.tolist())))
    print(f"Preference for {a.answer} over {a.other} (logit difference): {clean:+.2f}")
    print(f"Corrupted sentence: {corrupted}\nPreference there: {corrupt:+.2f}")
    if clean - corrupt < 0.5:
        raise SystemExit("\nThe swap barely changes the answer, so there is no gap to explain. Try a sentence closer to the example.")
    t["share"] = t["drop"] / (clean - corrupt)
    t = t.sort_values("share", ascending=False)
    print(f"\nHeads that carry the preference (share of the gap lost when patched)\n{t.head(a.top).to_string(index=False, formatters={'drop': '{:+.2f}'.format, 'share': '{:+.0%}'.format})}")
    print(f"\nHeads that work against it\n{t.tail(3)[::-1].to_string(index=False, formatters={'drop': '{:+.2f}'.format, 'share': '{:+.0%}'.format})}")


if __name__ == "__main__":
    main()
