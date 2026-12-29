# Custom activation test for L39-N22081+

<!-- Fill in each section before you run anything. Comments like this one are prompts: replace them.
`stationhouse design check <this file>` checks it. -->

## Claim

On the pre-registered prompts, `L39-N22081+` is selectively active when `" far"` is immediately preceded by `" as"`: it fires more on those prompts than on other `" far"` contexts and other words after `" as"`, and its worst-group activation AUROC exceeds the 95th percentile of random layer-39 neurons.

## Unit and metric

One data point is one selected neuron's positive-side activation at one marked token in one prompt: 23 `" as far"` positives, 20 other-`" far"` controls, and 15 prompts targeting `" long"`, `" soon"`, or `" well"` after `" as"`. For each neuron, record whether the activation is strictly above that neuron's atlas positive-side q99. Also compute raw-activation AUROC for positives versus each control group; the neuron's specificity score is the lower of those two AUROCs. Compare the target's score with the 95th percentile of the 100 random-neuron scores. An activation equal to q99 counts as not above threshold. Collect all 58 evaluation activations for the target and each baseline neuron.

## Controls

The same-target `" far"` controls include 15 other uses plus 5 cases where `"as"` is nearby but interrupted before `" far"`. A separate group has 15 prompts (5 each for `" long"`, `" soon"`, and `" well"` immediately after `" as"`), testing whether the neuron responds to any continuation after `"as"` rather than specifically to `"far"`. **Random-neuron baseline:** sample 100 neurons uniformly without replacement from the other layer-39 neurons, using a fixed seed derived from this request ID; run them on the same prompts and compare their worst-group AUROC scores with the target's. Also rerun the rank-0 stored strong-firing exemplar for `L39-N22081+` as an unscored pipeline sanity check. The opposite pole is not part of the score.

## Data

Use 23 newly authored positive prompts with `" far"` immediately preceded by `" as"`, 20 newly authored `" far"` controls in other contexts, and 15 newly authored prompts targeting `" long"`, `" soon"`, or `" well"` immediately after `" as"`. Freeze the prompt set in the PR before viewing offline-screen output; screen results may change the forecast/go/no-go and trigger the preregistered exclusion below, but never prompt wording. For each prompt, compare its full available pre-target token sequence (3–10 tokens) with the matching-length suffix of the pre-target context for this neuron's 32 stored exemplars. If an exact match is found, exclude that prompt without replacement and recalculate the 80% count cutoff as `ceil(0.8 × remaining prompts)`; do not run if any group falls below 10. This exact-context check cannot catch paraphrases, and short contexts may match common phrases; it is the design rule the contributor trusts least. None of the evaluation prompts is sampled from atlas documents; there is no corpus split or filtering. Reject exact duplicates and any marked target that is not exactly one Marin token. Avoid document-start targets. Limit each repeated positive phrasing family to at most three prompts; the current set has two `"as far as I"` continuations, no sentence-start `"As far"`, and at most three of any other repeated frame (`"as far as ... goes"` now appears three times). Read per-neuron positive-side q99 thresholds and the rank-0 target-neuron sanity exemplar from `pilot/fineweb-10m-sparse` at dataset revision `6402b9eb747e285b2809d0c51a1b1b8bc2da27a8`. Use the runner's pinned model `marin-community/marin-32b-base@f19b346615212ff9a6d92c10861a9cdb100cbf97`.

## Noise

Run all 59 prompt rows twice in bf16 with batch size 16: once in the registered order and once in a seeded shuffled order. Report the largest absolute activation change divided by that neuron's positive-side q99; stability passes only if the maximum is at most 5% and no q99 hit/miss classification changes. For statistical uncertainty, run 10,000 bootstrap replicates, resampling each prompt group and the 100 baseline neurons, and report the 80% percentile interval for target worst-group AUROC minus random-neuron p95. Before seeing activations, the contributor predicts 18/23 positives above q99 (80% interval 14–22), 16/20 other-`" far"` controls at or below q99 (interval 12–19), 12/15 other-word-after-`" as"` controls at or below q99 (interval 9–15), and a worst-group AUROC gap of +0.05 (interval −0.20 to +0.30). The H200 go/no-go is whether the honest forecast meets all pass bars: 19/23 positives, 16/20 and 12/15 controls, and an AUROC-gap interval entirely above zero. The current forecast does not, so the next step is an offline atlas screen comparing the target with the same 100 seeded layer-39 neurons; do not run the H200 test unless that screen justifies a revised forecast. The pre-screen forecast is recorded in this design; any revision must be written with the screen evidence and approved by a maintainer before H200. A small pilot may check code/token plumbing only; pilot measurements do not count.

## Readout

Pass only if stability passes; at least 19/23 `" as far"` prompts are above the target neuron's q99; at least 16/20 other-`" far"` controls and 12/15 other-word-after-`" as"` controls are at or below q99; and the target's worst-group AUROC beats random-neuron p95 with the 80% bootstrap interval for that gap entirely above zero. If stability or the known-firing pipeline sanity check fails, report inconclusive. Otherwise, failure of any criterion refutes the combined selectivity claim. If per-group results show a clear narrower cue, revise the explanation to that cue; if not, mark the positive side unclear. Do not rerun this same claim with these prompts.

## How to run

Include `run_custom.py` and `screen_overlap.py` under this request directory. Before any activation run, do a token-only preflight and save a row for every prompt: marked text, actual token string and ID, token position, expected token, and prefix-group check. Require every target to be one expected token with no retokenization; run synthetic scoring tests, not activations on evaluation prompts. After the prompt set is committed in the PR, run the CPU-only exact-context screen; it may exclude matches but may not change prompt wording. Record the overlap report and exclusions. A maintainer reviews the screen report and the unchanged pre-screen forecast; a revised forecast needs their approval before H200. If the screen does not justify the go/no-go, document the no-run decision in the PR, publish no activation result, and close the request. If approved, load the pinned Marin 32B bf16 checkpoint and atlas stats, validate the retained targets, and read activations for `L39-N22081` plus the 100 seeded layer-39 baseline neurons at layer 39's `mlp.down_proj` input. Run all retained evaluation prompts plus the rank-0 sanity exemplar twice (original and seeded shuffled order, batch size 16). Calculate activation drift, group q99 hit rates, and both AUROCs plus their minimum; then run 10,000 deterministic bootstrap replicates offline. Save the screen report, pre-screen forecast, any approved revision, exclusions, token map, stability report, per-prompt activations, q99 thresholds, group rates and AUROCs, bootstrap distributions and interval, outcome, model/atlas revisions, and runtime metadata.

## Deviations

<!-- After the run: anything you changed from the plan above, and why. Leave the sections above as
they were. -->

The exploratory atlas screen is recorded in `atlas-screen.json`; no evaluation activations were measured.
The token preflight and exact-overlap audit are recorded in `overlap-report.json`; all 58 prompts were retained.
