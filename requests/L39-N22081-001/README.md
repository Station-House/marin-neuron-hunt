# L39-N22081-001 preflight and manual run

This is a draft custom request. The existing forecast does not pass the GPU
go/no-go, so do not run inference unless a maintainer has reviewed the screen
and approved an honestly revised forecast that clears every bar.

From the repository root, using an environment with numpy, PyYAML, pyarrow,
huggingface_hub and transformers:

```sh
python requests/L39-N22081-001/screen_overlap.py --output overlap-report.json
python -m unittest discover -s requests/L39-N22081-001 -p 'test_custom.py' -v
```

The overlap report records the prompt-file hash, token positions, exclusions,
retained counts and adjusted cutoffs. It checks exact token sequences only, not
paraphrases. It and `atlas-screen.json` are exploratory, not activation-test
results. Do not revise prompt wording in response to either screen.

If a maintainer approves a revised forecast, save a JSON record containing
`maintainer`, `approval_url`, `rationale`, and `forecast` with numeric fields
`positive_above`, `far_below`, `other_as_below`, and `gap_interval_low`.
The URL must identify the real review and approval; the code checks the
presence and numeric gate, not the authenticity of the URL or approver. The
maintainer must independently verify the report, approval and model checkpoint.
With a pinned bf16 checkpoint in the maintainer's H200 environment:

```sh
python requests/L39-N22081-001/run_custom.py \
  --overlap-report overlap-report.json \
  --authorization approved-forecast.json \
  --model-dir /path/to/pinned/marin-32b-bf16 \
  --output /path/outside/results/custom-run.json
```

The runner checks tokenizer consistency, but it does not cryptographically
verify the contents of the local model checkpoint. Record and verify the
checkpoint revision independently before running. The runner is not exercised
on a GPU by the synthetic tests and needs maintainer review.
