"""MoE recording for mlx-lm Qwen3-Next-style sparse MoE blocks (Qwen3.5 / Qwen3.6 MoE): router top-k choices and
scores, shared-expert neuron activations, and (on request) routed-expert neuron activations.

    from concept_geometry.instrument.mlx_capture import Capture
    from concept_geometry.instrument.mlx_moe import patch_moe
    cap = Capture(model); n = patch_moe(cap)      # n = number of MoE blocks patched
    cap.state.record_moe = {20}; cap.state.want_routed = {20}
    model(tokens)
    cap.data[20]["moe"] -> {"inds": (1,T,k), "scores": (1,T,k), "shared": (1,T,H_shared) or None,
                            "shared_gate": (1,T,1) or None, "routed": (1,T,k,H) if requested}

A routed neuron is (layer, expert, index): its activation is swiglu(gate, up) inside the expert, present only where
the expert is routed. Idle math is identical to the original block (checked by tests/test_mlx_capture.py on an MoE
model when CG_TEST_MOE_MODEL is set).
"""
from __future__ import annotations

import mlx.core as mx

from .mlx_capture import layers_of

_PATCHED: dict[type, type] = {}


def _moe_subclass(cls: type) -> type:
    if cls in _PATCHED:
        return _PATCHED[cls]
    from mlx_lm.models.activations import swiglu
    from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort
    base_call = cls.__call__

    def __call__(self, x):
        st, L = self._cg_state, self._cg_index
        if L not in st.record_moe and L not in st.want_routed:
            return base_call(self, x)
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        k = self.top_k
        inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if getattr(self, "norm_topk_prob", False):
            scores = scores / scores.sum(axis=-1, keepdims=True)
        sm = self.switch_mlp
        need_routed = L in st.want_routed
        xe = mx.expand_dims(x, (-2, -3))
        do_sort = inds.size >= 64 and not need_routed   # unsorted layout when (token, slot) must be addressable
        idx, inv = inds, None
        if do_sort:
            xe, idx, inv = _gather_sort(xe, inds)
        act = sm.activation(sm.up_proj(xe, idx, sorted_indices=do_sort), sm.gate_proj(xe, idx, sorted_indices=do_sort))
        y = sm.down_proj(act, idx, sorted_indices=do_sort)
        if do_sort:
            y = _scatter_unsort(y, inv, inds.shape)
        y = (y.squeeze(-2) * scores[..., None]).sum(axis=-2)
        sa = sg = None
        if hasattr(self, "shared_expert"):
            se = self.shared_expert
            sa = swiglu(se.gate_proj(x), se.up_proj(x))
            sg = mx.sigmoid(self.shared_expert_gate(x)) if hasattr(self, "shared_expert_gate") else 1.0
            y = y + sg * se.down_proj(sa)
        rec = {"inds": inds, "scores": scores, "shared": sa, "shared_gate": sg if hasattr(self, "shared_expert_gate") else None}
        if need_routed:
            rec["routed"] = act.squeeze(-2)
        st.data.setdefault(L, {})["moe"] = rec
        return y

    sub = type(f"MoECaptured{cls.__name__}", (cls,), {"__call__": __call__})
    _PATCHED[cls] = sub
    return sub


def patch_moe(cap) -> int:
    """Patch every Qwen3-Next-style MoE block (has gate, switch_mlp, top_k) in the captured model. Returns count."""
    n = 0
    for i, layer in enumerate(layers_of(cap.model)):
        mlp = getattr(layer, "mlp", None)
        if mlp is None or not all(hasattr(mlp, a) for a in ("gate", "switch_mlp", "top_k")):
            continue
        if type(mlp).__name__.startswith("MoECaptured"):
            continue
        mlp.__class__ = _moe_subclass(type(mlp))
        mlp._cg_state, mlp._cg_index = cap.state, i
        n += 1
    return n
