# Worked example: the emotion family

The three steps of the [tool README](../../README.md) on 13 emotions, with two reference graphs.

The family: affection, amusement, anger, anxiety, awe, disgust, fear, gratitude, joy, pride, sadness, shame, surprise.
The in-domain control: neutral comments. The text: 5,218 Reddit comments from GoEmotions (Apache-2.0), labelled by
human annotators. The source (`doc`) of a comment is its Reddit thread.

## What is in this folder

| File | What |
|---|---|
| `reference-run/report.md` | the finished report of one run (Qwen3.5-0.8B), including a table of every layer. **Read this first to see what the tool produces.** |
| `reference-run/summary.json` | every number behind that report: per member, per layer, the map's similarity matrix |
| `reference-run/manifest.json` | how the activations were recorded: model, number of texts, the data's hash, the exactness check |
| `build_d2_goemotions.py` | builds `units.jsonl` and the R2 graph from GoEmotions |
| `r1_warriner.json` | reference graph R1 |
| `r2_cooccurrence.json` | reference graph R2 |

| `*.bucket.json` | pointers to the large files, which are not in git: path, size, sha256 and download URL |

The comments themselves (1.2 MB) and the recorded activations (256 MB) are in the public Hugging Face bucket
[Station-house/concept-geometry](https://huggingface.co/buckets/Station-house/concept-geometry). You can download
them ([Analyse the reference run on any machine](#analyse-the-reference-run-on-any-machine)) or recreate them on a Mac
([Run it yourself](#run-it-yourself)).

## Analyse the reference run on any machine

No Mac and no model needed: this downloads the comments and the recorded activations (258 MB) and runs the analysis
step. Run the commands from `tools/concept-geometry`.

```bash
B=https://huggingface.co/buckets/Station-house/concept-geometry/resolve/examples/emotions
curl -L --create-dirs -o runs/emotions/units.jsonl $B/units.jsonl
curl -L --create-dirs -o runs/emotions/extract/resid.npy $B/qwen35-0.8b/resid.npy
curl -L -o runs/emotions/extract/meta.jsonl $B/qwen35-0.8b/meta.jsonl
uv sync
uv run python scripts/analyze.py --run runs/emotions/extract --units runs/emotions/units.jsonl \
    --background neutral --layer 12 --sweep \
    --ref R1=examples/emotions/r1_warriner.json R2=examples/emotions/r2_cooccurrence.json \
    --out runs/emotions/analysis
```

`runs/emotions/analysis/report.md` should match `reference-run/report.md`. From here you can change the options: another
layer, a subset of emotions with `--members`, or your own reference graph.

## The reference run

| | layer 12 | layer 0 | bag-of-words |
|---|---|---|---|
| Shared axis: AUROC, held-out member vs neutral | 0.776 | 0.759 | 0.645 |
| Shared axis: in-distribution ceiling vs neutral | 0.799 | | |
| Map: split-half agreement | 0.956 | 0.905 | 0.791 |
| Map: match with R1 [95% CI] | 0.522 [0.47, 0.56] | 0.352 | 0.057 |
| Map: match with R2 [95% CI] | 0.691 [0.66, 0.71] | 0.579 | 0.389 |

Map communities: {affection, awe, joy, pride}; {amusement, surprise}; {anger, anxiety, disgust, fear, sadness,
shame}; {gratitude}.

In words: a direction fit on 12 emotions detects the 13th well above word counts, though layer 0 already does nearly
as well. The map is where the model adds most: it matches both reference graphs far better than word counts do.

There are no magnitude rows, because this dataset has no intensity ratings.

## Run it yourself

About 10 minutes on a 17 GB Apple-silicon Mac, most of it downloads. Run the commands from `tools/concept-geometry`.
With the model below you should get the reference run's numbers exactly. With another model, the reference run is
what to compare with.

### 1. Build `units.jsonl`

```bash
uv run --with huggingface_hub hf download google-research-datasets/go_emotions --repo-type dataset \
    --revision add492243ff905527e67aeb8b80c082af02207c3 --local-dir runs/emotions/go_emotions
uv run --with pyarrow python examples/emotions/build_d2_goemotions.py --src runs/emotions/go_emotions --out runs/emotions
```

### 2. Record activations

```bash
uv run python scripts/extract.py --model mlx-community/Qwen3.5-0.8B-MLX-bf16 --data runs/emotions/units.jsonl \
    --out runs/emotions/extract --prefix bos --sink-check 200
```

In `runs/emotions/extract/manifest.json`, `n_units` should be 5218 and `data_sha256` should be
`0df82e8d866b526b4533e87ea54a63353fc2180ce8be0893bc8fa889cb0f6b74`, as in `reference-run/manifest.json`.

### 3. Analyse

The model has 24 layers, so the middle layer is 12. `--sweep` adds the table of every layer.

```bash
uv run python scripts/analyze.py --run runs/emotions/extract --units runs/emotions/units.jsonl \
    --background neutral --layer 12 --sweep \
    --ref R1=examples/emotions/r1_warriner.json R2=examples/emotions/r2_cooccurrence.json \
    --out runs/emotions/analysis
```

Compare `runs/emotions/analysis/report.md` with `reference-run/report.md`.

## The reference graphs

- **R1** (`r1_warriner.json`): how similar two emotions are in people's ratings of the emotion words for pleasantness
  and arousal (Warriner, Kuperman & Brysbaert, 2013). It covers 14 emotions; the 13 in this dataset are used.
- **R2** (`r2_cooccurrence.json`): how often annotators gave two emotion labels to the same comment, counted on
  comments that are not analysis units. Step 1 rebuilds it.
