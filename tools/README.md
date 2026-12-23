# Tools

Toolkits you can use in your investigations. Each one has its own folder, its own README and its own tests.
Using them is optional: an explanation or analysis is judged on its evidence, not on which tool produced it.

| Tool | What it does | Runs on | Start here |
|---|---|---|---|
| [concept-geometry](concept-geometry/) | Measures how a model lays out any family of related concepts you have labelled text for: whether one shared direction detects a member it never saw, whether related members sit close together on a map, and whether position on the shared direction tracks intensity. Every number comes with layer-0 and bag-of-words baselines. | Recording activations: Apple-silicon Mac, MLX models. Analysis: anywhere (numpy). **Not Marin 32B yet.** | [README](concept-geometry/README.md), then the [emotions example](concept-geometry/examples/emotions/) |

## What concept-geometry contains

| Part | Files |
|---|---|
| Record activations for any labelled text | `scripts/extract.py` |
| Analyse any family and write a report | `scripts/analyze.py` |
| Worked example (13 emotions, public data), with a finished reference run | `examples/emotions/` |
| Analysis library | `src/concept_geometry/`: `shared_axis`, `family_map`, `magnitude`, `specialists`, `directions`, `baselines`, `stats`, `sink`, `synthetic` |
| Recording and steering (MLX) | `src/concept_geometry/instrument/`: `mlx_capture`, `mlx_moe` |
| Method | `docs/METHOD.md` |
| Tests | `tests/` (run with `uv run pytest -q`) |

## Adding a tool

Put it in `tools/<name>/` with a README that says what it does, what it runs on, and a worked example someone can
run. Add a row to the table above. If it has tests, add a job for them to `.github/workflows/tools.yml`.
