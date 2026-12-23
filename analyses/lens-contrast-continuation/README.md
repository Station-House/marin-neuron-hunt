# Logit lens against the words that follow the firing token, in matched contrast pairs

Task #39 (`task:f09cf5eb`), Use Existing Lenses. Written with an AI coding agent (Claude); every number comes from the scripts in this folder.

## Question

The logit lens says which tokens a neuron's output direction raises. Do those tokens turn up right after the token where the neuron actually fires, and, more to the point, does the lens tell a context where the neuron fires from one where it stays silent on the same token?

[PR #240](https://github.com/Station-House/marin-neuron-hunt/pull/240) compared lens tokens with next tokens in sparse-tier tail firings, against random neurons. That has no matched negative cases. The merged contrast results do: the same marked token in a prompt where the neuron was predicted to fire (`high`) and one where it was not (`low`), with activations the daily runner measured on Marin 32B. This analysis reads those prompts through the lens.

## What was compared

Four neurons whose `-001` contrast request has a merged result with outcome `confirmed` (the neuron fired far more on `high` than on `low`), and whose written explanation reads the lens: L38-N24400 (negative pole), L42-N8668, L43-N22771 and L49-N23999 (positive pole). 20 pairs each.

**How they were chosen.** This is a deliberately small, hand-chosen set, not a sample of the atlas. An earlier run of the same script covered nine such neurons. The set was cut to four because Station House lets one person hold five neurons at a time and a PR claims the neurons it names, so nine would not fit. The four kept are the three where the lens agreed with the contrast most cleanly and one where it did not name the next word at all (L49-N23999), so the set is not skewed to positives only. That choice was made after seeing the nine-neuron results, so it is a post hoc selection: it shows what the lens can do when it works and one way it fails, and it does not estimate how often it works. The five dropped neurons were not dropped for being uninformative. In that earlier run two of them showed the lens naming the next word in both `high` and `low` prompts (so no separation), one showed a hit only two tokens on, and two showed no hit; those numbers are not re-run here and are not in `results.json`.

For every `high` and `low` prompt in `results/<neuron>-001.yaml`:

1. Tokenize the prompt with the runner's own `encode`, find the marked token, and take the token one place after it (t+1) and two places after it (t+2).
2. Rank those tokens in the neuron's lens, ordered the way the tested pole raises tokens (highest lens values for `+`, lowest for `-`). The lens is recomputed from the Marin 32B weights (`marin-community/marin-32b-base@f19b346`, with the final norm weight, the atlas definition) by `compute_lens_subset.py`, which reuses `../lens-neuron-explanations/compute_lens.py` for just these four neurons.
3. Control: for each t+1 token, the share of 200 random same-layer neurons (seed 39) that have it in their own stored raised top 10 in the atlas `logit_lens` table (`pilot/fineweb-10m-sparse`, dataset revision `6402b9eb747e285b2809d0c51a1b1b8bc2da27a8`).

Rules fixed in `analyze.py` before any number was computed:

- **aligned**: the share of `high` prompts whose t+1 is in the raised lens top 10 exceeds the control share by at least 10 points.
- **discriminating**: the share of prompts with t+1 or t+2 in the raised lens top 10 is at least 25 points higher for `high` than for `low`.

## Results

Percentages of prompts, except the last three columns. Requests and results were read from `main` at f40c4f2.

| neuron | pole | pairs | t+1 top 10, high | t+1 top 10, low | t+2 top 10, high | t+2 top 10, low | either, high | either, low | control (t+1) | aligned | discriminating |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| L38-N24400 | - | 20 | 100 | 0 | 0 | 0 | 100 | 0 | 0.0 | yes | yes |
| L42-N8668 | + | 20 | 100 | 0 | 0 | 0 | 100 | 0 | 0.0 | yes | yes |
| L43-N22771 | + | 20 | 100 | 0 | 0 | 0 | 100 | 0 | 0.0 | yes | yes |
| L49-N23999 | + | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 | no | no |

The control is 0.0% for all four (random same-layer neurons do not raise these tokens in their stored top 10), so a hit is not chance.

- **L38-N24400, L42-N8668, L43-N22771: the lens names the next word and separates the contexts.** On `high` prompts the t+1 token is the lens top-1 or top-2 token (` enough`, ` or`, ` so`); on `low` prompts it is never in the top 10. Median best (t+1 or t+2) rank is 1, 2 and 1 on `high` against 33,453, 42,606 and 101,379 on `low`. In every pair the `high` prompt's follower ranks better than the `low` prompt's.
- **L49-N23999: the lens does not put the next word in its top 10.** The neuron fires before ` up` in "end up", and ` up` is not in the raised top 10 at t+1 (median rank 56 on `high`, 90,197 on `low`; it is in the top 100 on all 20 `high` prompts and none of `low`, which is an exploratory looser cut, not a rule). So under the fixed rules the lens neither aligns nor discriminates here, though a looser reading does separate the two contexts.

Exploratory, no rule attached: the Spearman correlation between signed activation and minus log best rank across all 40 prompts is 0.77 (L38-N24400), 0.81 (L42-N8668), 0.81 (L43-N22771) and 0.80 (L49-N23999). The `high` prompt was written to continue with the lens word, so this is descriptive only. Per-prompt tokens, ranks and activations are in `results.json`. The measured activations overlap between `high` and `low` for L43-N22771 (high 57.5 to 217, low -1.75 to 63.25) and L49-N23999 (high 28.6 to 138, low -14.5 to 41), so the lens separates the prompts more cleanly than the activations themselves do.

## What this does and does not show

- The following text was written by the request authors, not generated by the model, and the authors had the explanation (and for most, the lens) in view. A `high` hit therefore says the prompt is consistent with the lens; it is not a test of the lens against the model's own output. The part that is not authored in is the `low` side and the measured activations.
- The activations are the runner's, from the merged results; nothing was re-run on the model. No steering or ablation, so nothing here is causal.
- Four neurons, chosen after the fact (see above), with pair counts and no significance test. Three of four being clean says nothing about the base rate.
- The lens used is the direct final-layer lens. Where it missed (L49-N23999), a lens fitted to intermediate layers (task #35) would be the thing to try: a direct lens reads the word a neuron raises, and it cannot see context at all.

## Reproduce

```
python compute_lens_subset.py lens.npz        # lens for the four neurons from the weights; needs network, about 5 GB read
python analyze.py lens.npz <atlas dir containing summaries/logit_lens.parquet> ../.. results.json
python -m unittest test_analysis.py
```

`analyze.py` loads the tokenizer for `marin-community/marin-32b-base@f19b346` through `runner/prompts.py`. `<atlas dir>` is a local copy of `pilot/fineweb-10m-sparse` from the dataset revision above.
