"""A small multilayer perceptron written in NumPy (forward, backprop, input gradients).

NumPy is used instead of a deep-learning framework so the prototype installs
anywhere with `pip install -r requirements.txt` and every gradient is visible.
"""
from __future__ import annotations
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


class MLP:
    def __init__(self, n_in: int, hidden=(256, 128), seed: int = 0):
        rng = np.random.default_rng(seed)
        sizes = [n_in, *hidden, 1]
        self.W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self._adam = None

    # ---------- forward / backward ----------
    def _forward(self, X):
        acts, h = [X], X
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = np.maximum(z, 0) if k < len(self.W) - 1 else z
            acts.append(h)
        return acts  # last element = logits (n, 1)

    def logits(self, X):
        return self._forward(X)[-1][:, 0]

    def predict_proba(self, X, batch: int = 65536):
        return np.concatenate([sigmoid(self.logits(X[i:i + batch])) for i in range(0, len(X), batch)])

    def _backward(self, acts, dlogit):
        """dlogit: (n,) gradient of loss w.r.t. logits. Returns param grads and input grad."""
        g = dlogit[:, None]
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for k in range(len(self.W) - 1, -1, -1):
            gW[k] = acts[k].T @ g
            gb[k] = g.sum(0)
            g = g @ self.W[k].T
            if k > 0:
                g = g * (acts[k] > 0)
        return gW, gb, g

    def input_grad(self, X, y):
        """Gradient of the binary cross-entropy loss w.r.t. the input features."""
        acts = self._forward(X)
        p = sigmoid(acts[-1][:, 0])
        return self._backward(acts, p - y)[2]

    # ---------- training ----------
    def step(self, X, y, w=None, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        acts = self._forward(X)
        p = sigmoid(acts[-1][:, 0])
        w = np.ones(len(y)) if w is None else w
        gW, gb, _ = self._backward(acts, w * (p - y) / w.sum())
        if self._adam is None:
            self._adam = {"t": 0, "m": [np.zeros_like(a) for a in self.W + self.b],
                          "v": [np.zeros_like(a) for a in self.W + self.b]}
        st = self._adam
        st["t"] += 1
        params, grads = self.W + self.b, gW + gb
        for j, (P, G) in enumerate(zip(params, grads)):
            st["m"][j] = b1 * st["m"][j] + (1 - b1) * G
            st["v"][j] = b2 * st["v"][j] + (1 - b2) * G * G
            mh = st["m"][j] / (1 - b1 ** st["t"])
            vh = st["v"][j] / (1 - b2 ** st["t"])
            P -= lr * mh / (np.sqrt(vh) + eps)

    def fit_epoch(self, X, y, rng, batch=512, lr=1e-3, w=None):
        order = rng.permutation(len(X))
        for i in range(0, len(X), batch):
            j = order[i:i + batch]
            self.step(X[j], y[j], None if w is None else w[j], lr=lr)
