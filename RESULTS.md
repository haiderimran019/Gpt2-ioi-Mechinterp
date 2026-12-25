# Results in tables

The numbers, and the file each one comes from. [REPORT.md](REPORT.md) explains the methods and the reasoning.

**Logit difference** is how much more the model prefers the right name than the other one. A **patch score** is the share of that preference lost when one part is swapped with its value from a corrupted sentence. D0 is the main prompt set, D1 rewords it slightly, D2 uses new names, places and objects. Each has 100 prompts.

## The task

| Set | Clean logit difference | Corrupted | Right name preferred |
|---|---:|---:|---:|
| D0 | 3.60 | −0.32 | 100% |
| D1 | 3.42 | −0.19 | 100% |
| D2 | 3.88 | −0.23 | 99% |

Notebook: [baseline_summary.csv](results/baseline_summary.csv). Re-run: [rerun/baseline.csv](results/rerun/baseline.csv).

## The ten strongest heads

| Head | Patch score | 95% interval | Removed instead of swapped | D1 patch score | Role in Wang et al. |
|---|---:|---:|---:|---:|---|
| L8H6 | 0.379 | 0.350 to 0.409 | 0.369 | 0.368 | S-inhibition |
| L5H5 | 0.281 | 0.259 to 0.307 | 0.089 | 0.303 | induction |
| L8H10 | 0.279 | 0.255 to 0.306 | 0.329 | 0.290 | S-inhibition |
| L7H9 | 0.239 | 0.224 to 0.256 | 0.220 | 0.270 | S-inhibition |
| L9H9 | 0.218 | 0.192 to 0.247 | 0.126 | 0.170 | name mover |
| L6H9 | 0.171 | 0.145 to 0.195 | 0.122 | 0.150 | induction |
| L3H0 | 0.148 | 0.132 to 0.169 | 0.103 | 0.150 | duplicate token |
| L7H3 | 0.121 | 0.107 to 0.134 | 0.117 | 0.090 | S-inhibition |
| L10H0 | 0.101 | 0.091 to 0.113 | 0.099 | 0.140 | name mover |
| L5H9 | 0.093 | 0.066 to 0.123 | 0.238 | 0.070 | induction |

Notebook: [head_patching_summary.csv](results/head_patching_summary.csv). All 144 heads: [rerun/heads.csv](results/rerun/heads.csv).

- Rank correlation is 0.933 between D0 and D1 and 0.912 between D0 and D2. All ten heads are shared both times.
- Patching and removal agree only moderately (0.485). L0H9 scores 0.935 when removed but is not in the patching top ten.
- L10H7 (−0.483) and L11H10 (−0.251) work against the answer, as negative name movers should.
- Places near the bottom are close. L5H9 and L9H7 have overlapping intervals. When prompts are resampled, the first nine heads stay in the top ten at least 94% of the time on every set. L5H9 does so 88%, 52% and 97% of the time.
- Patching the top 1, 5 and 8 heads together removes 0.38, 0.83 and 1.00 of the gap, against 0.00, 0.10 and 0.09 for random heads. The heads were chosen and scored on the same prompts, so this is not a fair test of them.

## New wording

| Set | Sentence type | Right name preferred | Top 10 kept | Rank correlation with D0 | L8H6 rank | Holds |
|---|---|---:|---:|---:|---:|---|
| C0 | Same wording, fresh prompts | 99% | 10 | 0.97 | 1 | yes |
| W1 | Speech, no place or object | 94% | 9 | 0.73 | 3 | no |
| W2 | Two sentences | 97% | 10 | 0.73 | 2 | no |
| W3 | Names in separate clauses | 91% | 7 | 0.77 | 17 | no |
| W4 | Passive, object first | 98% | 8 | 0.64 | 1 | no |
| W5 | Long gap | 98% | 10 | 0.79 | 1 | no |
| W6 | First person, ends in "for" | 94% | 9 | 0.77 | 1 | no |
| W7 | Question and answer | 61% | 6 | 0.43 | 8 | not testable |
| W8 | Place first, ends in "with" | 94% | 7 | 0.77 | 3 | no |

Files: [new_prompts/wordings.csv](results/new_prompts/wordings.csv) and [the figure](results/new_prompts/top_heads.png).

The rule was fixed before the run: at least 8 of the 10 heads and a correlation of at least 0.8, on sentences where the model is right at least 90% of the time. The ranking held on none of the seven testable wordings.

A check added afterwards shows where it fails. Among the 30 heads with the largest D0 scores the correlation is 0.81 to 0.97. Among the other 114 it is 0.47 to 0.60 ([after_the_fact.csv](results/new_prompts/after_the_fact.csv)).

## MLP layers

| Method | Strongest five layers |
|---|---|
| Swapped | MLP0 0.973, MLP5 0.224, MLP4 0.131, MLP2 0.095, MLP1 0.082 |
| Removed | MLP0 1.253, MLP5 0.321, MLP7 0.246, MLP6 0.214, MLP4 0.209 |

MLP0 comes right after the input, so its score may only mean that it passes the names along. All layers: [rerun/mlps.csv](results/rerun/mlps.csv).

## Heads and MLP layers together

- 65 of 144 pairs overlap or reinforce each other in the same direction on all three sets (88, 90 and 84 on each set alone; Holm-corrected p < 0.05). Eleven of the 65 involve MLP0, where nothing is left for a head to remove.
- The clearest other pair is L8H6 with MLP5, about −0.12 on every set.

File: [rerun/head_mlp_factorial.csv](results/rerun/head_mlp_factorial.csv).

## What feeds L8H6

| Direct input | D0 | D1 | D2 |
|---|---:|---:|---:|
| L5H5 | 0.210 | 0.220 | 0.227 |
| L6H9 | 0.111 | 0.109 | 0.099 |
| MLP5 | 0.073 | 0.066 | 0.066 |
| L3H0 | 0.055 | 0.048 | 0.048 |

File: [path_patching/paths.csv](results/path_patching/paths.csv), which has all 1,013 paths into the 12 strongest heads.

## How far to trust the numbers

- The notebook's numbers are copied from its printed output. It did not save its raw values.
- The re-run uses a different library and matches the notebook's stored head scores to within 0.0005. It saves every per-prompt value.
- Old text in this repository once gave 0.781 and 9 of 10 heads for D2. The printed output says 0.912 and 10 of 10, and that is what is used here.
- Scores are effects of one intervention. They do not add up to 100%, and they are not a complete circuit.
