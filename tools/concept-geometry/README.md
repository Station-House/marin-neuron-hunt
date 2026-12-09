# concept-geometry

Measures how a language model lays out a **family** of related concepts. A family is any set of related labels you
have text for: emotions, banking intents, music genres, kinds of misbehaviour. Nothing in the tool is tied to one
family.

It asks three questions and reports every answer next to two baselines: layer 0 of the same model, and
bag-of-words (word counts, no model at all).

| | Question | Needs |
|---|---|---|
| **Shared axis** | Does one direction, fit on some members of the family, detect a member it never saw? | labelled text |
| **Map** | Do related members sit close together? Optionally: does the map match an outside reference graph? | labelled text (plus a reference graph, if you have one) |
| **Magnitude** | Does position on the shared axis track how intense the concept is, within each member? | labelled text with intensity ratings |

> **It does not run on Marin 32B yet.** Recording activations uses MLX, so it needs an Apple-silicon Mac and a model
> in MLX format, and Marin 32B has no MLX build. The analysis needs only numpy and takes any saved activations, so it
> will work on Marin once someone records activations for labelled text with PyTorch.

## The three steps

```
your labelled text (units.jsonl)  ->  scripts/extract.py  ->  scripts/analyze.py  ->  report.md + summary.json
```

### 1. Describe your family in a `units.jsonl`

One JSON object per line, one line per piece of text (a comment, a paragraph, a query):

```json
{"id": "u1", "text": "I can't stop smiling today", "label": "joy", "doc": "thread-42"}
{"id": "u2", "text": "The meeting is at three.", "label": "neutral", "doc": "thread-07"}
```

| Field | Meaning |
|---|---|
| `id` | unique |
| `text` | the text the model reads |
| `label` | a **member** of the family, or a **background** class |
| `doc` | the source the text came from (a thread, an article, an author). Texts from one source must share it: the data is split and resampled by `doc`. Left out, every text counts as its own source. |
| anything else | optional: an intensity rating, or fields to control for (length, source type) |

You need at least one background class: an **in-domain control**, text in the same style as the members with no
member present (neutral comments for emotions, out-of-scope queries for intents). You can add more background
classes, such as plain off-topic text; each is scored separately.

A good family has about 10 to 15 members (3 is the minimum), a hundred or more texts per member, and labels that come
from the source (dataset labels, tags, metadata), not from a keyword search. See
[Rules the method depends on](#rules-the-method-depends-on).

### 2. Record activations

```bash
uv run python scripts/extract.py --model <mlx model> --data <units.jsonl> --out runs/<family>/extract \
    --prefix bos --sink-check 200
```

One forward pass per text. Writes `resid.npy` (texts × layers × width, the average activation of each text at every
layer), `meta.jsonl` and `manifest.json`. Check `capture_max_logit_diff` in the manifest: it should be below 0.001,
which shows that recording did not change the model's outputs. `extract.py` loads the tokenizer with
`trust_remote_code`, so only use models from publishers you trust.

### 3. Analyse

```bash
uv run python scripts/analyze.py --run runs/<family>/extract --units <units.jsonl> \
    --background <control label> [<other background labels>] --out runs/<family>/analysis
```

| Option | What it does |
|---|---|
| `--background` | the labels that are not members; the first is the in-domain control. Required. |
| `--members` | the member labels. Default: every label not in `--background`. |
| `--layer N` | analyse this layer. Default: the middle layer, or, when there are intensity ratings, the layer with the best magnitude on the fitting half. |
| `--sweep` | add a table with every layer. For description only: do not pick a layer from it. |
| `--ref name=graph.json` | compare the map with a reference graph. The file holds `{"members": [...], "sim": [[...]]}`, a member-by-member similarity matrix. Decide on it before you look at results. |
| `--intensity-field F` | a numeric field of the units with the intensity rating; turns on the magnitude rows |
| `--ratings a.jsonl b.jsonl` | ratings in separate files instead, one object per line with the unit id (`--rating-key`, default `key`) and the value (`--rating-field`, default `intensity`). Several raters are averaged. |
| `--covariates` | fields to control for. Default `log:n_words` (text length). `cat:field` for a category, `field` for a number, `none` to turn it off. |
| `--label-field`, `--doc-field` | if your units use other field names |

It writes `report.md` and `summary.json`. Every row of the report has three numbers: the analysed layer, layer 0 and
bag-of-words. The directions are fit on one half of the sources, and the numbers come from the other half.

| Row | Read it as |
|---|---|
| Shared axis: AUROC, held-out member vs *background* | 0.5 is chance. The model adds something when this is clearly above the bag-of-words column. |
| Shared axis: in-distribution ceiling | the most the row above could reach |
| Shared axis: where *other background* sits relative to the control | should not be above 0. If off-topic text scores higher than the control, the axis means "unlike the control", not "in the family". |
| Map: split-half agreement | do two halves of the data give the same map? |
| Map: match with *reference* [95% CI] | the interval should be above 0 and above the bag-of-words column |
| Magnitude rows (only with ratings) | the within-member correlation should beat the random-direction line and both baselines |
| Map communities, edges | which members group together, and which pairs are reliably close |

## Set up

You need an Apple-silicon Mac and [`uv`](https://docs.astral.sh/uv/). Run everything from this folder.

```bash
cd tools/concept-geometry
uv sync --extra mlx
uv run pytest -q          # expect: 16 passed, 2 skipped
CG_TEST_MODEL=<mlx model> uv run pytest tests/test_mlx_capture.py -q     # optional: recording is exact on your model
```

Without `--extra mlx` you get the analysis only (numpy), which runs on any machine.

## A worked example

[examples/emotions](examples/emotions/) runs the three steps on 13 emotions from a public dataset, with two
reference graphs, in about 10 minutes. It includes the finished report of a reference run
([reference-run/report.md](examples/emotions/reference-run/report.md)), so you can see what the tool produces before
you run anything, and check your own run against it. Its comments and recorded activations are in a public Hugging
Face bucket, so you can also try the analysis step on any machine without a Mac or a model.

## What is here

| Path | What |
|---|---|
| `scripts/extract.py` | step 2: record activations for any `units.jsonl` |
| `scripts/analyze.py` | step 3: the analysis and report for any family |
| `examples/emotions/` | a worked example: a finished reference run, the dataset builder, two reference graphs and the commands |
| `src/concept_geometry/shared_axis.py` | leave-one-member-out family axis, scored against each background class, with an in-distribution ceiling |
| `src/concept_geometry/family_map.py` | member map against the family mean, bootstrap intervals by source, community stability, comparison with a reference graph (RSA) |
| `src/concept_geometry/magnitude.py` | intensity within each held-out member; supervised and random-direction references; rater agreement; member-specific magnitude |
| `src/concept_geometry/specialists.py` | is a member-selective neuron a concept unit or a word detector? |
| `src/concept_geometry/directions.py`, `baselines.py`, `stats.py` | directions and nuisance regression; bag-of-words; AUROC, Spearman, splits by source |
| `src/concept_geometry/sink.py` | finds token positions with outsized activation norms and leaves them out of the average |
| `src/concept_geometry/synthetic.py` | made-up families with known geometry, for tests and demos |
| `src/concept_geometry/instrument/` | record and steer activations in mlx-lm models, including mixture-of-experts layers |
| `docs/METHOD.md` | the tests, the controls, and the mistake each control prevents |
| `tests/` | the analysis recovers known geometry, finds nothing where nothing was built in, and catches the shared-control mistake |

## Using the library directly

`analyze.py` is a thin wrapper. For anything it does not cover (single neurons, steering, your own statistics):

```python
import numpy as np
from concept_geometry.stats import doc_half
from concept_geometry.shared_axis import lomo, lomo_ceiling
from concept_geometry.family_map import bootstrap_map
from concept_geometry.magnitude import magnitude_test

# X: (N, d) activations, e.g. np.load("resid.npy")[:, layer]
# label, doc: (N,) arrays; half = np.array([doc_half(d) for d in doc]); intensity: (N,), NaN where unrated
rng = np.random.default_rng(0)
axis = lomo(X, label, members, background, half)                      # .mean -> AUROC per background class
ceiling = lomo_ceiling(X, label, members, background, half, rng)
fmap = bootstrap_map(X, label, members, doc, half, rng)               # .cos, .split_half, .communities
fit = fmap.rsa_ref(members, ref_sim, ref_members)                     # {"rsa", "ci_low", "ci_high", "n_members"}
mag = magnitude_test(X, label, members, background, half, intensity)  # .mean_axis_rho, .random_abs_rho_p95
```

## Rules the method depends on

[docs/METHOD.md](docs/METHOD.md) gives the reason for each. In short:

- Never compare every member with one shared control set. Member directions are taken against the family mean; the
  family axis is fit against all background classes and scored against each one.
- Split by source, never by text. Fit on one half and report on the other.
- Pick the layer in advance or on the fitting half.
- Report layer 0 and bag-of-words next to every number.
- Labels must not come from the same word list your readout returns.
- Choose the reference graph before running.
- Before calling a neuron a specialist, check that it is not a word detector.

`analyze.py` applies the first four for you. The last three are yours to keep.

## Limits

- Recording runs on MLX only. There is no PyTorch version, so it cannot record Marin 32B, or run on Linux or Modal.
- Magnitude needs intensity ratings, which you bring. Nothing here generates graded text or rates it.
- Steering is a hook (`Capture.steer`), with no script that runs a sweep.

## Where this came from

The library, `scripts/extract.py`, `docs/METHOD.md`, the original tests and the two data files in
`examples/emotions/` are copied unchanged from Stationhouse's concept-geometry research repository at commit
`0dfcbc7`, so they still mention that project's experiment protocols by name (M1, M2, "the pilot"). The protocols and
results stay in the research repository until the paper is out. `scripts/analyze.py` and its test were written for
this repository: they replace the research repository's emotion-only analysis script, and give the same numbers as
that script on the emotion data.
