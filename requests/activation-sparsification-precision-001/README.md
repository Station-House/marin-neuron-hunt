# Marin 32B activation sparsification: precision study

Station House Marin Neuron Atlas, task #54 (`task:18c7b14c`).
Design-Session: ds_lmZhrW8MSmaaPvZ4bi9GPk

The package contains the fixed sample, finalized design, historical-reference preparation, statistical analysis and inference coordinator. The design and manifest retain their original bytes. CPU tests use synthetic model outputs; no Marin inference has been performed.

## Files

- `DESIGN.md`: registered experimental design.
- `precision_study_manifest_proposed.json`: 8 pilot and 1,024 evaluation documents.
- `prepare_precision_study.py`: fixed sample selection and screening.
- `historical_reference.py`: original manifest reproduction, pinned historical result and hook verification, and eight reference inputs.
- `precision_analysis.py`: paired bootstrap, cluster and influence sensitivity analyses, and gate arithmetic.
- `run_experiment.py`: model loading, pinned original sparsification hooks, scoring, historical and pilot gates, evaluation, execution limits and per-document failure records.
- `test_precision_analysis.py`, `test_runner.py`: statistical and execution-control tests; historical-reference tests are in `historical_reference.py`.
- `test_output.txt`: recorded CPU test output.
- `activation-sparsification-precision-001.yaml`: custom experiment request.

## CPU verification

Requires Python, NumPy and PyTorch. Historical input preparation additionally requires PyYAML, DuckDB, huggingface_hub and a local clone of `Station-House/marin-neuron-hunt` containing commit `930b5494a5f9173503541c2537752b3c760ffe43`.

```sh
python -m unittest -v test_precision_analysis historical_reference.ReferenceTests test_runner
python prepare_precision_study.py --self-test
```

Historical-input verification successfully reproduced the original and follow-up manifests using the cached atlas summaries. To reproduce this check: No GPU or model weights are required. Replace `PATH_TO_REPOSITORY` with the local clone path:

```sh
python historical_reference.py --repo PATH_TO_REPOSITORY --output historical_inputs.json
```

The output file must not already exist. Add `--allow-download` only if the pinned summaries are not cached and downloads are intended. The full historical-input workflow passed locally.

## Inference command for maintainer review

Requires the pinned model, Transformers, Accelerate, a BF16-capable H200 and the dependencies above. The coordinator loads the original intervention implementation directly from the verified Git blob, reproduces the historical inputs, and checks the gates before main evaluation. The following is a proposed execution command, not authorization to run:

```sh
python run_experiment.py --repo PATH_TO_REPOSITORY --output-dir PATH_TO_NEW_OUTPUT --maintainer-approved
```

Only set `--maintainer-approved` after explicit compute approval. The output directory must be new. Maximum allocation: 7,200 seconds, including loading and diagnostics; main evaluation cap: 5,400 seconds; maximum passage forwards: 6,248. A scheduler should enforce the allocation wall-clock limit as the Python coordinator cannot interrupt an in-flight GPU operation. Failed or incomplete evaluations have no primary verdict. Preserve the output directory and report failure diagnostics through the linked request PR and task discussion, as specified in the registered design.

## Submission status

Historical inputs and manifest checksums were verified locally. Repository validation passed with 1,645 files checked. The Experimentation Wizard is finalized and the design gate passed.

CPU tests use synthetic model outputs. Actual model inference, CUDA compatibility, memory requirements and runtime feasibility remain unverified. Execution requires maintainer approval.
