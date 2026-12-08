# Worked example: the emotion family

The three steps of the [tool README](../../README.md) on 13 emotions, with two reference graphs. About 10 minutes on a
17 GB Apple-silicon Mac, most of it downloads. Run the commands from `tools/concept-geometry`.

The family: affection, amusement, anger, anxiety, awe, disgust, fear, gratitude, joy, pride, sadness, shame, surprise.
The in-domain control: neutral comments.

## 1. Build `units.jsonl`

5,218 Reddit comments from GoEmotions (Apache-2.0), labelled by human annotators. The source (`doc`) of a comment is
its Reddit thread.

```bash
uv run --with huggingface_hub hf download google-research-datasets/go_emotions --repo-type dataset \
    --revision add492243ff905527e67aeb8b80c082af02207c3 --local-dir runs/emotions/go_emotions
uv run --with pyarrow python examples/emotions/build_d2_goemotions.py --src runs/emotions/go_emotions --out runs/emotions
```

This also writes the second reference graph, `runs/emotions/r2_cooccurrence.json`.

## 2. Record activations

```bash
uv run python scripts/extract.py --model mlx-community/Qwen3.5-0.8B-MLX-bf16 --data runs/emotions/units.jsonl \
    --out runs/emotions/extract --prefix bos --sink-check 200
```

In `runs/emotions/extract/manifest.json`, `n_units` should be 5218 and `data_sha256` should be
`0df82e8d866b526b4533e87ea54a63353fc2180ce8be0893bc8fa889cb0f6b74`.

## 3. Analyse

The model has 24 layers, so the middle layer is 12.

```bash
uv run python scripts/analyze.py --run runs/emotions/extract --units runs/emotions/units.jsonl \
    --background neutral --layer 12 \
    --ref R1=examples/emotions/r1_warriner.json R2=runs/emotions/r2_cooccurrence.json \
    --out runs/emotions/analysis
```

## What you should see

`runs/emotions/analysis/report.md`:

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

## The reference graphs

- **R1** (`r1_warriner.json`): how similar two emotions are in people's ratings of the emotion words for pleasantness
  and arousal (Warriner, Kuperman & Brysbaert, 2013). It covers 14 emotions; the 13 in this dataset are used.
- **R2** (built in step 1): how often annotators gave two emotion labels to the same comment, counted on comments that
  are not analysis units.
