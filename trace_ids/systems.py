"""Detection systems under test. Every system exposes score(raw, cat) with
alert = score > 0.5, so all attacks and metrics treat them the same way."""
from __future__ import annotations
import time
import numpy as np


class System:
    name = "system"
    grad_model = None  # MLP used by feature-space (gradient) attacks

    def __init__(self, pp):
        self.pp = pp

    def X(self, raw, cat):
        return self.pp.features(raw, cat)

    def score(self, raw, cat):
        raise NotImplementedError

    def alert(self, raw, cat):
        return self.score(raw, cat) > 0.5


class MLPSystem(System):
    def __init__(self, pp, mlp, name):
        super().__init__(pp)
        self.mlp, self.grad_model, self.name = mlp, mlp, name

    def score(self, raw, cat):
        return self.mlp.predict_proba(self.X(raw, cat))


class SqueezeSystem(System):
    """Feature squeezing detector (Xu, Evans & Qi, 2018) adapted to flow features:
    numeric features are reduced to `bits` of precision; a large change in the
    model's output between the raw and squeezed input marks the input as adversarial."""

    def __init__(self, pp, mlp, bits=4, name="Feature squeezing"):
        super().__init__(pp)
        self.mlp, self.grad_model, self.bits, self.name = mlp, mlp, bits, name
        self.tau = None

    def _squeeze(self, X):
        Xs = X.copy()
        L = 2 ** self.bits - 1
        n = self.pp.n_num
        Xs[:, :n] = np.round(np.clip(X[:, :n], 0, 1) * L) / L
        return Xs

    def _parts(self, raw, cat):
        X = self.X(raw, cat)
        p = self.mlp.predict_proba(X)
        d = np.abs(p - self.mlp.predict_proba(self._squeeze(X)))
        return p, d

    def calibrate(self, raw_val, cat_val, fpr=0.01):
        _, d = self._parts(raw_val, cat_val)
        self.tau = max(np.quantile(d, 1 - fpr), 1e-6)
        return self

    def score(self, raw, cat):
        p, d = self._parts(raw, cat)
        return np.maximum(p, 0.5 * d / self.tau)


class GBTSystem(System):
    def __init__(self, pp, gbt, name, surrogate=None):
        super().__init__(pp)
        self.gbt, self.name = gbt, name
        self.grad_model = surrogate  # trees have no gradient: feature-space attacks transfer from an MLP

    def score(self, raw, cat):
        return self.gbt.predict_proba(self.X(raw, cat))[:, 1]


class TRACE(System):
    """Proposed system: consistency gate -> traffic-space-hardened MLP + GBT ensemble."""

    def __init__(self, pp, gate, mlp, gbt, w=0.5, use_gate=True, name="TRACE (proposed)"):
        super().__init__(pp)
        self.gate, self.mlp, self.gbt, self.w = gate, mlp, gbt, w
        self.use_gate, self.grad_model, self.name = use_gate, mlp, name

    def score(self, raw, cat):
        X = self.X(raw, cat)
        s = self.w * self.mlp.predict_proba(X)
        if self.gbt is not None:
            s = s + (1 - self.w) * self.gbt.predict_proba(X)[:, 1]
        else:
            s = s / self.w
        if self.use_gate:
            s = np.where(self.gate.reject(raw, cat), 1.0, s)
        return s


def latency(system, raw, cat, n_single=300, seed=0):
    """Mean per-flow latency (ms) for one-at-a-time scoring, and batch throughput."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(raw), n_single, replace=False)
    system.score(raw[idx[:5]], cat[idx[:5]])  # warm-up
    t0 = time.perf_counter()
    for i in idx:
        system.score(raw[i:i + 1], cat[i:i + 1])
    single_ms = (time.perf_counter() - t0) / n_single * 1000
    t0 = time.perf_counter()
    system.score(raw, cat)
    thr = len(raw) / (time.perf_counter() - t0)
    return single_ms, thr
