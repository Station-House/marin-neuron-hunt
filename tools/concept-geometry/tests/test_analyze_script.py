"""scripts/analyze.py end to end on a synthetic family with known geometry: no emotion-specific labels, fields or files."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze.py"


def _write_run(tmp_path, with_doc=True):
    from concept_geometry.synthetic import make_family
    f = make_family(seed=1)
    rng = np.random.default_rng(0)
    words = [a + b for a in "abcdefghijklmnopqrst" for b in "abcdefghij"]   # 200 made-up words
    units = []
    for i in range(len(f.label)):
        u = {"id": f"u{i}", "text": " ".join(rng.choice(words, 12)), "label": str(f.label[i]),
             "rating": None if np.isnan(f.rating[i]) else float(f.rating[i])}
        if with_doc:
            u["doc"] = str(f.doc[i])
        units.append(u)
    run = tmp_path / "extract"
    run.mkdir()
    noise = rng.standard_normal(f.X.shape)
    np.save(run / "resid.npy", np.stack([noise, f.X, f.X + noise], axis=1).astype(np.float16))   # layers 0, 1, 2
    (run / "meta.jsonl").write_text("".join(json.dumps({"id": u["id"]}) + "\n" for u in units))
    (tmp_path / "units.jsonl").write_text("".join(json.dumps(u) + "\n" for u in units))
    ref = {"members": f.members, "sim": (f.member_vectors @ f.member_vectors.T).tolist()}
    (tmp_path / "ref.json").write_text(json.dumps(ref))
    return run


def _run(tmp_path, *extra):
    out = tmp_path / "analysis"
    cmd = [sys.executable, str(SCRIPT), "--run", str(tmp_path / "extract"), "--units", str(tmp_path / "units.jsonl"),
           "--background", "control", "offdomain", "--n-boot", "40", "--out", str(out), *extra]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads((out / "summary.json").read_text()), (out / "report.md").read_text()


def test_recovers_family_with_ratings_and_reference(tmp_path):
    _write_run(tmp_path)
    s, report = _run(tmp_path, "--intensity-field", "rating", "--ref", f"truth={tmp_path / 'ref.json'}")
    assert s["layer"] == 1 and len(s["members"]) == 12                      # layer chosen by magnitude on the fitting half
    best, l0, bow = s["layer_result"], s["layer0"], s["bow"]
    assert best["shared_axis"]["auroc"]["control"] > 0.7 and l0["shared_axis"]["auroc"]["control"] < 0.6
    assert bow["shared_axis"]["auroc"]["control"] < 0.6                     # random words carry nothing
    assert best["magnitude_held_out"]["mean_rho"] > 0.35 and abs(l0["magnitude_held_out"]["mean_rho"]) < 0.2
    assert best["map"]["rsa_ref"]["truth"]["rsa"] > 0.5 and best["map"]["rsa_ref"]["truth"]["ci_low"] > 0
    assert "Magnitude" in report and "Every layer" in report


def test_runs_without_ratings_references_or_documents(tmp_path):
    _write_run(tmp_path, with_doc=False)
    s, report = _run(tmp_path, "--covariates", "none")
    assert s["layer"] == 1 and s["layer_choice"].startswith("the middle layer")
    assert s["layer_result"]["shared_axis"]["auroc"]["control"] > 0.7
    assert len(s["layer_result"]["map"]["communities"]) == 4
    assert "Magnitude" not in report
