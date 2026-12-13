# Layer-57 cross-dictionary nomination analysis

See [the report](../../explanations/sae/l57-cross-dictionary-nominations.md).

The archive preserves the three executed scripts and five uploaded result files without changing their bytes. SHA-256 hashes for the checkpoint and atlas inputs are recorded in the JSON outputs. The original environment recorded Python 3.12.10, NumPy 2.5.5 and PyArrow 26.0.1. The scripts require NumPy, PyArrow and huggingface_hub. The exact huggingface_hub version was not recorded.

## Reproduction

From this directory, first populate the Hugging Face cache using the revisions and file paths in the scripts. These commands retrieve the six input files, not the full Marin model:

```python
from huggingface_hub import hf_hub_download
import sae_dictionary_pilot as p
import sae_activation_validation as a
for filename, _, _ in p.SPECS.values():
    hf_hub_download(p.REPO, filename, revision=p.REV)
for filename in a.FILES.values():
    hf_hub_download(a.ATLAS, a.PREFIX + filename, repo_type='dataset', revision=a.ATLAS_REV)
```

Run the scripts in order from this directory. The archived results are in `recorded/` so that they will not be overwritten by the default output directories.

```sh
python sae_dictionary_pilot.py
python sae_activation_validation.py
python sae_shared_neuron_followup.py
```

Each script runs its synthetic self-tests before analysis. The follow-up checks the prior activation results and script versions. Do not edit the scripts when reproducing the recorded runs. Numerical outputs may vary slightly across hardware and numerical libraries; compare metrics and identifiers as well as hashes. The two checkpoints alone occupy about 10.87 GB on disk. The scripts read cached input files and use chunked CPU encoding. No training or full-model inference is required.

The file `recorded/manifest.sha256` lists hashes of the exact scripts and result files in this archive. It does not claim independent verification of the underlying activation files, which are not included.
