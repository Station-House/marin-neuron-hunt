"""HUNT#310 hand run: activation-sparsification-precision-001 at PR head d06871f, unmodified, on one H200.

  MODAL_PROFILE=likelytobelaura modal run --detach modal_310.py
  modal volume get marin-neuron-atlas runs/hunt-pr310 ./out

Same package pins as the 2026-11-29 run of #261, because the historical gate compares against it.
Weights: pinned fp32 revision from the huggingface-cache volume, cast to bf16 by the runner.
"""
import subprocess
import threading

import modal

HEAD = "d06871fb01f68b5efdba7d8c541d4eac895c5260"
REQ = "/hunt/requests/activation-sparsification-precision-001"
OUT = "/vol/runs/hunt-pr310"

app = modal.App("hunt-pr310-precision")
hf = modal.Volume.from_name("huggingface-cache")
vol = modal.Volume.from_name("marin-neuron-atlas")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.11.*", "transformers==5.10.2", "accelerate", "safetensors", "numpy", "pyarrow",
                 "pyyaml", "duckdb", "huggingface_hub[hf_xet]==1.33.0")
    .env({"HF_HOME": "/hf", "PYTHONUNBUFFERED": "1"})
    .run_commands(
        "git clone https://github.com/Station-House/marin-neuron-hunt.git /hunt",
        f"cd /hunt && git fetch origin pull/310/head && git checkout {HEAD}",
    )
)


@app.function(image=image, volumes={"/hf": hf}, cpu=8, memory=32768, timeout=5400)
def prepare():
    """CPU only: cache weights and the two pinned summaries, then run the PR's tests and input checks."""
    from huggingface_hub import snapshot_download

    print(snapshot_download("marin-community/marin-32b-base", revision="f19b346615212ff9a6d92c10861a9cdb100cbf97"))
    for cmd in (
        ["python", "prepare_precision_study.py", "--self-test"],
        ["python", "-m", "unittest", "precision_analysis", "test_precision_analysis", "historical_reference.ReferenceTests", "test_runner"],
        ["python", "historical_reference.py", "--repo", "/hunt", "--output", "/tmp/hist.json", "--allow-download"],
    ):
        subprocess.run(cmd, cwd=REQ, check=True)
    hf.commit()


@app.function(image=image, volumes={"/hf": hf, "/vol": vol}, gpu="H200", cpu=8, memory=131072, timeout=7500)
def experiment():
    stop = threading.Event()

    def flush():
        while not stop.wait(300):
            vol.commit()

    threading.Thread(target=flush, daemon=True).start()
    try:
        return subprocess.run(
            ["python", "run_experiment.py", "--repo", "/hunt", "--output-dir", OUT, "--maintainer-approved"], cwd=REQ
        ).returncode
    finally:
        stop.set()
        vol.commit()


@app.local_entrypoint()
def main():
    prepare.remote()
    print("experiment exit code:", experiment.remote())
