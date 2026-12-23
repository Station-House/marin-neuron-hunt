"""Real-model check (Apple silicon only). Set CG_TEST_MODEL to a local mlx-lm model path or HF id to run, e.g.
CG_TEST_MODEL=mlx-community/Qwen3.5-4B-MLX-bf16 uv run pytest tests/test_mlx_capture.py"""
import os

import pytest

MODEL = os.environ.get("CG_TEST_MODEL")


@pytest.mark.skipif(not MODEL, reason="set CG_TEST_MODEL to run the real-model capture test")
def test_capture_is_exact_and_steering_moves_logits():
    import mlx.core as mx
    from mlx_lm import load

    from concept_geometry.instrument.mlx_capture import Capture, verify_identical

    model, tok = load(MODEL)
    ids = tok.encode("A calm afternoon slowly turned into a furious storm.")
    base = model(mx.array([ids])).astype(mx.float32)
    cap = Capture(model)
    assert float(mx.abs(model(mx.array([ids])).astype(mx.float32) - base).max()) < 1e-3   # patched + idle == original
    assert verify_identical(model, tok) < 1e-3                                             # recording == original
    R = cap.mean_residuals(ids, layers=[0, cap.n_layers // 2, cap.n_layers - 1])
    assert R.shape[0] == 3 and R.shape[1] > 0
    L = cap.n_layers // 2
    cap.steer = {L: mx.ones((R.shape[1],)) * 4.0}
    steered = model(mx.array([ids])).astype(mx.float32)
    cap.reset()
    assert float(mx.abs(steered - base).max()) > 1e-2


MOE = os.environ.get("CG_TEST_MOE_MODEL")


@pytest.mark.skipif(not MOE, reason="set CG_TEST_MOE_MODEL to an mlx-lm Qwen3.5/3.6 MoE model to run")
def test_moe_recording_is_exact():
    import mlx.core as mx
    from mlx_lm import load

    from concept_geometry.instrument.mlx_capture import Capture
    from concept_geometry.instrument.mlx_moe import patch_moe

    model, tok = load(MOE)
    ids = mx.array([tok.encode("The storm rolled over the harbour and the ships pulled at their ropes.")])
    base = model(ids).astype(mx.float32)
    cap = Capture(model)
    assert patch_moe(cap) > 0
    L = cap.n_layers // 2
    cap.state.record_moe, cap.state.want_routed = {L}, {L}
    rec = model(ids).astype(mx.float32)
    m = cap.data[L]["moe"]
    assert m["inds"].shape[:2] == ids.shape and m["routed"].shape[2] == m["inds"].shape[2]
    cap.reset()
    assert float(mx.abs(rec - base).max()) < 5e-2     # unsorted gather path: same math, different summation order
