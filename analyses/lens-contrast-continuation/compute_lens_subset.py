"""Recompute the logit lens for only this analysis's neurons, using ../lens-neuron-explanations/compute_lens.py.

That script reads the neuron list from its own neurons.json (15 neurons, 10 layers). Here the list is cut to the
neurons in analyze.NEURONS, so only their layers' down_proj tensors (about 0.57 GB each) are read, plus the final
norm weight and lm_head (2.6 GB). Peak RAM stays under about 1 GB; the rest is network time.

Usage: python compute_lens_subset.py <out.npz>
"""

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent / "lens-neuron-explanations"))

import compute_lens  # noqa: E402
from analyze import NEURONS  # noqa: E402


def main(out):
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "neurons.json").write_text(json.dumps({"neurons": [{"id": n} for n in NEURONS]}))
        compute_lens.HERE = Path(tmp)
        compute_lens.main(out)


if __name__ == "__main__":
    main(sys.argv[1])
