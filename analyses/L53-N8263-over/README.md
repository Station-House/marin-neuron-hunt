# L53-N8263: reproducible counts

`analyze.mjs` produces every count in [the explanation](../../explanations/L53/L53-N8263.yaml). Its word rules and thresholds are fixed constants, and it uses every token with no sampling or randomness, so each run on the same atlas files gives the same `results.json`.

```bash
npm install hyparquet@1.17.1 hyparquet-compressors@1.1.1
node analyze.mjs > results.json
```

It reads about 0.5 GB from Hugging Face. The committed `results.json` came from running this file's `analyze()` in a browser; the Node command above hasn't been run against the atlas.

## Results

A case passes at +18.1 or above (positive side) or -11.14 or below (negative side). These are the neuron's 99.9th percentiles in `fineweb-10m-sparse`, and both samples use them.

| Word | Followed by | 10M: passed / cases | 1M: passed / cases | 1M: proven below |
|---|---|---:|---:|---:|
| just, a little, well | a comparison and an amount | 140 / 159 (88.1%) | 20 / 23 (87.0%) | 3 |
| just, a little, well | an amount directly | 259 / 685 (37.8%) | 23 / 60 (38.3%) | 34 |
| just, a little, well | anything else | 623 / 21,609 (2.9%) | 68 / 2,138 (3.2%) | 2,031 |
| over | an amount | 572 / 1,598 (35.8%) | 61 / 167 (36.5%) | 37 |
| over | a time span | 349 / 1,186 (29.4%) | 39 / 137 (28.5%) | 60 |
| over | anything else | 143 / 7,013 (2.0%) | 8 / 725 (1.1%) | 397 |
| than | an amount | 315 / 2,097 (15.0%) | 22 / 179 (12.3%) | 88 |
| than | anything else | 17 / 7,993 (0.2%) | 1 / 760 (0.1%) | 605 |

## How "proven below" works

The sparse tier keeps only each token's 64 strongest neurons, ranked by `|act| / scale`, so a missing neuron isn't necessarily quiet. Its `|act| / scale` can't be higher than the weakest one kept, though. If that ceiling is under the threshold, the token can't have passed. The script does this for `fineweb-1m`, where it reads the whole layer.

- **Positive side:** 2,031 of the 2,138 "anything else" cases are proven below the threshold and 39 are undecided, so at most 5.0% could pass.
- **Negative side:** 320 of the 725 "over, anything else" cases are undecided, so its low rate isn't proven.

## Limits

- The rules are simple word lists, written after looking at the top exemplars. They miss some phrases, such as "over many years".
- The 1M sample has different documents, but it was also used to pick this neuron, so it isn't a fully blind test.
- Counts show where the neuron fires, not what it causes. That needs an experiment.
