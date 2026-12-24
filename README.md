# How GPT-2 Small picks the right name

Finish this sentence: *"When Mary and John went to the store, John gave a drink to ..."* GPT-2 Small, a small language model, says **Mary**. This study finds which parts of the model make that choice, and checks whether the answer holds when the sentence changes. It is written for anyone curious about what happens inside a language model.

**[Explore the results in your browser](https://haiderimran019.github.io/Gpt2-ioi-Mechinterp/)** or [read the paper (PDF)](output/pdf/gpt2_ioi_research_paper.pdf).

![The explorer page: a map of all 144 attention heads, and how the ten strongest rank on new sentences](docs/screenshot.png)

## What it found

GPT-2 Small has 144 attention heads, small units that move information between words.

- **A few heads do most of the work.** Swapping one head, L8H6, for its value from a sentence without the clue removes 38% of the model's preference for the right name.
- **The strong heads mostly survive new wording. The full ranking does not.** I wrote eight new sentence types and fixed a pass mark before the run. GPT-2 could do the task on seven. Five of those kept at least 8 of the top 10 heads, but none passed the test on the full ranking. On one sentence type, L8H6 fell from 38% to 3%.
- **The strongest head reads from earlier ones.** Its largest direct input is head L5H5, at 21% to 23%.
- **The code checks out.** A second version, written with a different library, matches the first to within 0.0005.

## What you can do

- Click any head on the [explorer page](https://haiderimran019.github.io/Gpt2-ioi-Mechinterp/) and follow its signal back.
- Run the test on a sentence of your own.
- Check the published tables against the saved result for every prompt.

## How it works

1. Give the model a sentence and measure how much it prefers the right name.
2. Change one name so the clue is gone, and save what each head does.
3. Put one saved value back into the original sentence. If the preference drops, that head was carrying it.

## Run it

```bash
pip install -r requirements-rerun.txt
python -m pytest tests
python scripts/new_prompts.py --saved
```

This checks the code and rebuilds the new-wording tables without the model. To test your own sentence (downloads about 550 MB, no GPU needed):

```bash
python scripts/try_prompt.py "When Mary and John went to the store, John gave a drink to" --answer Mary --other John
```

## Limits

This is one small model and short made-up sentences. The heads match roles already described by [Wang et al. (2022)](https://arxiv.org/abs/2211.00593), so no new discovery is claimed.

## More

[Results in tables](RESULTS.md) · [Full paper](REPORT.md) · [How to run everything](docs/reproduce.md) · [Original notebook](ioi_activation_patching.ipynb) · [Project log](LOG.md) · [Reading notes](literature/papers.md)

[MIT licence](LICENSE)
