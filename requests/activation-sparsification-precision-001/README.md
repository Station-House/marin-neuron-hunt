# Marin 32B activation sparsification: precision study

Station House Marin Neuron Atlas, task #54 (`task:18c7b14c`).
Design-Session: ds_lmZhrW8MSmaaPvZ4bi9GPk

This study evaluates the effect of retaining the largest MLP activations on next-token prediction loss and compares magnitude-based retention with uniform random retention at the same budget. The evaluation uses 1,024 previously unused FineWeb documents.

## Files

- `DESIGN.md`: registered experimental design.
- `prepare_precision_study.py`: fixed sample selection and screening.
- `historical_reference.py`: historical input reproduction and reference verification.
- `precision_analysis.py`: paired bootstrap, cluster and influence sensitivity analyses, and decision criteria.
- `run_experiment.py`: model inference, sparsification, execution gates and per-document measurements.
- `test_precision_analysis.py`, `test_runner.py`: statistical and execution-control tests.
- `test_output.txt`: recorded CPU test output.
- `../activation-sparsification-precision-001.yaml`: custom experiment request.

## Sample reproduction

The generated manifest contains 8 pilot and 1,024 evaluation documents. It is kept outside version control and can be reproduced from the pinned atlas summaries.

From this directory, run:

```sh
python prepare_precision_study.py --output precision_study_manifest_proposed.json
```

Manifest preparation requires DuckDB and huggingface_hub. Add `--allow-download` if the pinned summaries are not cached locally. The output file must not already exist.

Expected SHA-256:

```text
4e186c7b31b11280b98e290a62c77c9c4311903b9913c7a4f4c395488f8810c1
```

The analysis code verifies this checksum before accepting the manifest.

## CPU verification

Requires Python, NumPy and PyTorch. Historical input preparation additionally requires PyYAML, DuckDB, huggingface_hub and a local repository clone containing commit `930b5494a5f9173503541c2537752b3c760ffe43`.

```sh
python -m unittest -v test_precision_analysis historical_reference.ReferenceTests test_runner
python prepare_precision_study.py --self-test
```

After regenerating the manifest, reproduce the historical-input checks:

```sh
python historical_reference.py --repo PATH_TO_REPOSITORY --output historical_inputs_check.json
```

No GPU or model weights are required for these checks.

## Inference

Requires the pinned model, Transformers, Accelerate, a BF16-capable H200 and the dependencies listed above.

```sh
python run_experiment.py --repo PATH_TO_REPOSITORY --output-dir PATH_TO_NEW_OUTPUT --maintainer-approved
```

Execution requires maintainer approval. The output directory must be new. The maximum allocation is 7,200 seconds, including loading and diagnostics, with a main evaluation cap of 5,400 seconds and a maximum of 6,248 passage forwards.

A scheduler should enforce the wall-clock limit. Failed or incomplete evaluations receive no primary verdict. Preserve the completed measurements and diagnostics.

## Results

The experiment was executed on December 12, 2026, using one H200 and the unmodified implementation at commit `d06871f`. All required experimental validity gates passed.

Retaining the largest 4,992 of 27,648 MLP activations per token across all 64 layers increased next-token loss by 5.51%.

| Metric | Estimate | One-sided 95% bounds |
| --- | ---: | ---: |
| Relative loss increase | 5.51% | 5.16% to 5.86% |
| Normalized random-minus-magnitude loss gap | 698 percentage points | 686 to 709 |

The loss increase exceeded the prespecified 5% tolerance, while the random-retention comparison passed. The registered joint claim was therefore refuted at this retention budget.

Following the registered decision criteria, subsequent evaluations should prioritize a retention budget of 6,912.

The complete results and per-document measurements are available in [PR #314](https://github.com/Station-House/marin-neuron-hunt/pull/314).
