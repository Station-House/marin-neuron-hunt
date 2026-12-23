"""Activation capture and steering for mlx-lm decoder models (Apple silicon).

Works by swapping each decoder layer's (and, optionally, each dense MLP's) class for a recording subclass, so the
model's own forward pass (masks, caches, hybrid attention) runs unchanged. When idle the math is identical, and
`verify_identical` checks that on a real model before any measurement is trusted.

    from concept_geometry.instrument.mlx_capture import Capture
    cap = Capture(model)                    # patches in place
    cap.record_layers = {10, 20}            # residual stream after these layers (output of the decoder block)
    cap.record_mlp = {20}                   # dense SwiGLU neuron activations (input to down_proj) at these layers
    cap.steer = {20: vec}                   # add vec (d_model) to the residual after layer 20 (every position)
    model(tokens); cap.data[20]["resid"]    # (1, T, d_model)

MoE layers (router choices, routed and shared experts): see instrument/mlx_moe.py.
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np


def layers_of(model):
    if hasattr(model, "layers"):
        return model.layers
    if hasattr(model, "language_model"):
        return model.language_model.model.layers
    return model.model.layers


class _State:
    def __init__(self):
        self.record_layers: set[int] = set()
        self.record_mlp: set[int] = set()
        self.steer: dict[int, mx.array] = {}
        self.record_moe: set[int] = set()       # router choices + shared-expert activations (mlx_moe)
        self.want_routed: set[int] = set()      # also routed-expert neuron activations at these layers (mlx_moe)
        self.data: dict[int, dict[str, mx.array]] = {}

    def idle(self) -> bool:
        return not (self.record_layers or self.record_mlp or self.steer or self.record_moe or self.want_routed)


_SUBCLASSES: dict[type, type] = {}


def _layer_subclass(cls: type) -> type:
    if cls in _SUBCLASSES:
        return _SUBCLASSES[cls]
    base_call = cls.__call__

    def __call__(self, x, *args, **kwargs):
        out = base_call(self, x, *args, **kwargs)
        st, L = self._cg_state, self._cg_index
        h = out[0] if isinstance(out, tuple) else out
        if L in st.steer:
            h = h + st.steer[L].astype(h.dtype)
            out = (h, *out[1:]) if isinstance(out, tuple) else h
        if L in st.record_layers:
            st.data.setdefault(L, {})["resid"] = h
        return out

    sub = type(f"Captured{cls.__name__}", (cls,), {"__call__": __call__})
    _SUBCLASSES[cls] = sub
    return sub


def _mlp_subclass(cls: type) -> type:
    key = ("mlp", cls)
    if key in _SUBCLASSES:
        return _SUBCLASSES[key]
    from mlx_lm.models.activations import swiglu
    base_call = cls.__call__

    def __call__(self, x):
        st, L = self._cg_state, self._cg_index
        if L not in st.record_mlp:
            return base_call(self, x)
        act = swiglu(self.gate_proj(x), self.up_proj(x))
        st.data.setdefault(L, {})["mlp"] = act
        return self.down_proj(act)

    sub = type(f"Captured{cls.__name__}", (cls,), {"__call__": __call__})
    _SUBCLASSES[key] = sub
    return sub


def _is_dense_swiglu(mlp) -> bool:
    return all(hasattr(mlp, a) for a in ("gate_proj", "up_proj", "down_proj")) and not hasattr(mlp, "switch_mlp")


class Capture:
    def __init__(self, model):
        self.model = model
        self.state = _State()
        for i, layer in enumerate(layers_of(model)):
            layer.__class__ = _layer_subclass(type(layer))
            layer._cg_state, layer._cg_index = self.state, i
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and _is_dense_swiglu(mlp):
                mlp.__class__ = _mlp_subclass(type(mlp))
                mlp._cg_state, mlp._cg_index = self.state, i

    @property
    def n_layers(self) -> int:
        return len(layers_of(self.model))

    # convenience passthroughs
    @property
    def data(self):
        return self.state.data

    @property
    def record_layers(self):
        return self.state.record_layers

    @record_layers.setter
    def record_layers(self, v):
        self.state.record_layers = set(v)

    @property
    def record_mlp(self):
        return self.state.record_mlp

    @record_mlp.setter
    def record_mlp(self, v):
        self.state.record_mlp = set(v)

    @property
    def steer(self):
        return self.state.steer

    @steer.setter
    def steer(self, v):
        self.state.steer = dict(v)

    def reset(self):
        self.state.record_layers, self.state.record_mlp, self.state.steer = set(), set(), {}
        self.state.record_moe, self.state.want_routed = set(), set()
        self.state.data = {}

    def mean_residuals(self, token_ids: list[int], layers=None) -> np.ndarray:
        """Mean-pooled residual stream after each requested layer for one text: (len(layers), d_model) float32."""
        layers = list(range(self.n_layers)) if layers is None else list(layers)
        self.state.data = {}
        self.state.record_layers = set(layers)
        self.model(mx.array([token_ids]))
        out = mx.stack([self.state.data[L]["resid"][0].astype(mx.float32).mean(0) for L in layers])
        mx.eval(out)
        self.state.data, self.state.record_layers = {}, set()
        return np.array(out)


def verify_identical(model, tokenizer, text: str = "The quick brown fox jumps over the lazy dog.", atol: float = 1e-3) -> float:
    """Max |logit difference| between the patched-but-idle model and the same model while recording everything.
    Recording must not change the math; returns the max difference and raises if it exceeds atol."""
    cap = Capture(model) if not hasattr(layers_of(model)[0], "_cg_state") else None
    st = layers_of(model)[0]._cg_state
    ids = mx.array([tokenizer.encode(text)])
    base = model(ids).astype(mx.float32)
    st.record_layers = set(range(len(layers_of(model))))
    st.record_mlp = set(range(len(layers_of(model))))
    rec = model(ids).astype(mx.float32)
    st.record_layers, st.record_mlp, st.data = set(), set(), {}
    diff = float(mx.abs(base - rec).max())
    if diff > atol:
        raise AssertionError(f"recording changed the logits (max diff {diff})")
    del cap
    return diff
