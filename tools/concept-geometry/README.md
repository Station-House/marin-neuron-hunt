# concept-geometry

Measures how a language model lays out a **family** of related concepts, such as emotions (joy, fear, shame, ...).
It asks three questions and reports every answer next to two baselines: layer 0 of the same model, and
bag-of-words (word counts, no model at all).

| | Question | Function |
|---|---|---|
| **Shared axis** | Does one direction, fit on some members of the family, detect a member it never saw? | `shared_axis.lomo` |
| **Map** | Do related members sit close together, as judged by an outside reference graph? | `family_map.bootstrap_map`, `MapResult.rsa_ref` |
| **Magnitude** | Does position on the shared axis track how intense the concept is, within each member? | `magnitude.magnitude_test` |

It also has a check for whether a member-selective neuron is a concept unit or only a word detector
(`specialists`), and hooks for recording and steering activations in MLX models (`instrument`).

> **It does not run on Marin 32B yet.** The recording code uses MLX, so it needs an Apple-silicon Mac and a model in
> MLX format, and Marin 32B has no MLX build. The analysis modules need only numpy and take any `(N, d)` array of
> activations, so they will work on Marin once someone records activations for labelled text with PyTorch.

## What is here

| Path | What |
|---|---|
| `src/concept_geometry/shared_axis.py` | leave-one-member-out family axis, scored against each background class separately, with an in-distribution ceiling |
| `src/concept_geometry/family_map.py` | member map against the family mean, document-level bootstrap intervals, community stability, comparison with a reference graph (RSA) |
| `src/concept_geometry/magnitude.py` | intensity within each held-out member; a supervised intensity direction and a random-direction reference; rater agreement; member-specific magnitude and paired margins |
| `src/concept_geometry/specialists.py` | word unit or concept unit: held-out token-identity R², de-lexicalized AUROC, best single-word baseline |
| `src/concept_geometry/directions.py` | difference-of-means directions (stratified), nuisance regression |
| `src/concept_geometry/baselines.py` | the bag-of-words baseline |
| `src/concept_geometry/stats.py` | AUROC, Spearman and partial Spearman, document-level splits |
| `src/concept_geometry/sink.py` | finds token positions with outsized activation norms and leaves them out of the average |
| `src/concept_geometry/synthetic.py` | made-up families with known geometry, for tests and demos |
| `src/concept_geometry/instrument/mlx_capture.py` | record the residual stream and MLP neurons, and steer, in mlx-lm models; checks that recording changes no outputs |
| `src/concept_geometry/instrument/mlx_moe.py` | the same for mixture-of-experts layers: router choices, routed and shared experts |
| `scripts/build_d2_goemotions.py` | builds the emotion dataset (5,218 Reddit comments) and its reference graph from GoEmotions |
| `scripts/extract.py` | runs a model over a dataset and saves the average activation at every layer |
| `scripts/analyze_m1.py` | the emotion analysis: shared axis, map and magnitude with baselines; writes `report.md` and `summary.json` |
| `data/m1/r1_warriner.json` | reference graph for 14 emotions from published valence and arousal ratings (Warriner et al., 2013) |
| `docs/METHOD.md` | the tests, the controls, and the mistake each control prevents |
| `tests/` | recovers known geometry on synthetic data, finds nothing where nothing was built in, and catches the shared-control mistake |

## Set up

You need an Apple-silicon Mac and [`uv`](https://docs.astral.sh/uv/). Run everything from this folder.

```bash
cd tools/concept-geometry
uv sync --extra mlx
uv run pytest -q          # expect: 14 passed, 2 skipped
```

Without `--extra mlx` you get the analysis modules only (numpy), which work on any machine.

## Worked example: the emotion map in a small model

About 10 minutes on a 17 GB Mac, most of it downloads. The example model is `mlx-community/Qwen3.5-0.8B-MLX-bf16`;
any [mlx-lm](https://huggingface.co/mlx-community) model that fits in memory works. `extract.py` loads the tokenizer
with `trust_remote_code`, so only use models from publishers you trust.

1. **Check that recording does not change the model.**

   ```bash
   CG_TEST_MODEL=mlx-community/Qwen3.5-0.8B-MLX-bf16 uv run pytest tests/test_mlx_capture.py -q   # expect: 1 passed, 1 skipped
   ```

2. **Build the dataset.** GoEmotions (Apache-2.0): 13 emotions, plus neutral comments as the control.

   ```bash
   uv run --with huggingface_hub hf download google-research-datasets/go_emotions --repo-type dataset \
       --revision add492243ff905527e67aeb8b80c082af02207c3 --local-dir runs/d2/go_emotions
   uv run --with pyarrow python scripts/build_d2_goemotions.py --src runs/d2/go_emotions --out runs/m1/d2
   ```

3. **Record activations.** One forward pass per comment.

   ```bash
   uv run python scripts/extract.py --model mlx-community/Qwen3.5-0.8B-MLX-bf16 --data runs/m1/d2/units.jsonl \
       --out runs/m1/extract/qwen35-0.8b --prefix bos --sink-check 200
   ```

   This writes `resid.npy` (comments × layers × width), `meta.jsonl` and `manifest.json`. In the manifest, `n_units`
   should be 5218, `capture_max_logit_diff` should be below 0.001, and `data_sha256` should be
   `0df82e8d866b526b4533e87ea54a63353fc2180ce8be0893bc8fa889cb0f6b74`.

4. **Analyse at the middle layer** (`n_layers // 2` from the manifest; 12 for this model). Fix the layer before you
   look at any result. `--layer` is required for this dataset: it has no intensity ratings, and without the flag
   the script stops with `KeyError: 'P1_A'`.

   ```bash
   uv run python scripts/analyze_m1.py --run runs/m1/extract/qwen35-0.8b --units runs/m1/d2/units.jsonl \
       --layer 12 --ref R1=data/m1/r1_warriner.json R2=runs/m1/d2/r2_cooccurrence.json \
       --out runs/m1/analysis/qwen35-0.8b
   ```

5. **Read `runs/m1/analysis/qwen35-0.8b/report.md`.** Numbers are from the half of the data the directions were not
   fit on.

   | Row in the report | What it asks | Layer 12 | Layer 0 | Bag-of-words |
   |---|---|---|---|---|
   | P2 LOMO AUROC vs neutral | Does a direction fit on 12 emotions detect the 13th? | 0.776 | 0.759 | 0.645 |
   | P3 RSA with R1 [95% CI] | Does the map match people's ratings of emotion words? | 0.522 [0.47, 0.56] | 0.352 | 0.057 |
   | P3 RSA with R2 [95% CI] | Does the map match which labels annotators give to the same comment? | 0.691 [0.66, 0.71] | 0.579 | 0.389 |

   The P1 (magnitude) rows say `nan`, because this dataset has no intensity ratings.

`runs/` and `.npy` files are ignored by git. Commit summaries, not activations.

## Using the library on your own family

```python
import numpy as np
from concept_geometry.stats import doc_half
from concept_geometry.shared_axis import lomo, lomo_ceiling
from concept_geometry.family_map import bootstrap_map
from concept_geometry.magnitude import magnitude_test

# X: (N, d) activations, e.g. resid.npy[:, layer]
# label: (N,) the member, or a background class, of each text
# doc: (N,) the source document of each text; half = np.array([doc_half(d) for d in doc])
# intensity: (N,) ratings, NaN where unrated
rng = np.random.default_rng(0)
background = ["in_domain_control", "off_domain"]     # the first is the in-domain control
axis = lomo(X, label, members, background, half)                      # .mean -> AUROC per background class
ceiling = lomo_ceiling(X, label, members, background, half, rng)
fmap = bootstrap_map(X, label, members, doc, half, rng)               # .cos, .split_half, .communities
fit = fmap.rsa_ref(members, ref_sim, ref_members)                     # {"rsa", "ci_low", "ci_high", "n_members"}
mag = magnitude_test(X, label, members, background, half, intensity)  # .mean_axis_rho, .random_abs_rho_p95
```

`analyze_m1.py` is written for the emotion family (its class names and valence groups are fixed in the script). For
another family, call the library as above and run the same analysis on `baselines.bag_of_words(texts)` and on
layer 0, so every number has its baselines.

## Rules the method depends on

[docs/METHOD.md](docs/METHOD.md) gives the reason for each. In short:

- Never compare every member with one shared control set. Take member directions against the family mean, and fit
  the family axis against a broad background, scored per background class.
- Split by source document, never by text. Fit on one half and report on the other.
- Pick the layer in advance or on held-out data.
- Report layer 0 and bag-of-words next to every number.
- Labels must not come from the same word list your readout returns.
- Bootstrap by document for every edge and community of the map.
- Before calling a neuron a specialist, check that it is not a word detector.

## Limits

- Recording runs on MLX only. There is no PyTorch version, so it cannot record Marin 32B, or run on Linux or Modal.
- Magnitude needs intensity ratings. The scripts that generate graded text and rate it are not included.
- Steering is a hook (`Capture.steer`), with no script that runs a sweep.
- `analyze_m1.py` handles the emotion family only.

## Where this came from

Copied from Stationhouse's concept-geometry research repository at commit `0dfcbc7`. The library, tests, scripts,
`docs/METHOD.md` and `data/m1/r1_warriner.json` are unchanged, so they still mention experiment protocols by name
(M1, M2, "the pilot"). Those protocols, and the experiments' results, stay in the research repository until the
paper is out.
