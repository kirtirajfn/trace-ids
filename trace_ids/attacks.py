"""Evasion attacks. All operate on malicious flows and try to push score below 0.5.

Feature-space (the common lab setting; may produce records no real flow can have):
    fs_fgsm  - Fast Gradient Sign Method (Goodfellow et al., 2015)
    fs_pgd   - Projected Gradient Descent, L-infinity (Madry et al., 2018)
Traffic-space (only realisable changes, see traffic.py):
    ts_pgd   - score-based PGD over the 3 traffic actions; gradients by finite
               differences on the FULL deployed system (gate + ensemble), so it
               is an adaptive attack in the sense of Tramer et al. (2020)
    ts_rs    - decision-only random search over the action box (black-box)
"""
from __future__ import annotations
import numpy as np


def _fs_to_raw(system, X):
    n = system.pp.n_num
    return system.pp.unscale(X[:, :n]), X[:, n:]


def fs_fgsm(system, raw, cat, eps=0.1):
    X = system.X(raw, cat)
    g = system.grad_model.input_grad(X, np.ones(len(X)))
    n = system.pp.n_num
    Xa = X.copy()
    Xa[:, :n] = np.clip(X[:, :n] + eps * np.sign(g[:, :n]), 0, np.maximum(1, X[:, :n]))
    return _fs_to_raw(system, Xa)


def fs_pgd(system, raw, cat, eps=0.1, steps=20, alpha=None):
    alpha = alpha or eps / 4
    X0 = system.X(raw, cat)
    n = system.pp.n_num
    Xa = X0.copy()
    best_raw, best_cat = _fs_to_raw(system, Xa)
    best_s = system.score(best_raw, best_cat)
    for _ in range(steps):
        g = system.grad_model.input_grad(Xa, np.ones(len(Xa)))
        Xa[:, :n] += alpha * np.sign(g[:, :n])
        Xa[:, :n] = np.clip(Xa[:, :n], X0[:, :n] - eps, X0[:, :n] + eps)
        Xa[:, :n] = np.clip(Xa[:, :n], 0, np.maximum(1, X0[:, :n]))
        r, c = _fs_to_raw(system, Xa)
        s = system.score(r, c)
        better = s < best_s
        best_raw[better], best_s[better] = r[better], s[better]
    return best_raw, cat


def ts_pgd(system, tm, raw, cat, budget=1.0, steps=20, eta=0.1, h=0.05, restarts=2,
           rng=None, use_ttl=True):
    """Score-based traffic-space PGD. Each step: (1) pick the best TTL option at the
    current continuous actions, (2) a signed finite-difference gradient step on
    (packets, bytes, delay). Returns (adversarial raw flows, (u, ttl index))."""
    rng = rng or np.random.default_rng(0)
    n = len(raw)
    opts = tm.ttl_options(raw, cat) if use_ttl else None
    K = len(tm.ttl_candidates) if use_ttl else 0

    def S(u, k, integer=False):
        return system.score(tm.apply(raw, cat, u, budget, k if use_ttl else None, opts, integer), cat)

    best_u, best_k = np.zeros((n, 3)), np.full(n, -1)
    best_s = system.score(raw, cat)
    for r in range(restarts):
        u = np.zeros((n, 3)) if r == 0 else rng.random((n, 3))
        k = np.full(n, -1)
        for _ in range(steps):
            if use_ttl:
                cand = np.stack([S(u, np.full(n, j)) for j in range(-1, K)], 1)
                k = cand.argmin(1) - 1
            grad = np.zeros((n, 3))
            for d in range(3):
                up, dn = u.copy(), u.copy()
                up[:, d] = np.minimum(u[:, d] + h, 1)
                dn[:, d] = np.maximum(u[:, d] - h, 0)
                grad[:, d] = (S(up, k) - S(dn, k)) / np.maximum(up[:, d] - dn[:, d], 1e-9)
            u = np.clip(u - eta * np.sign(grad), 0, 1)
            s = S(u, k, integer=True)
            better = s < best_s
            best_u[better], best_k[better], best_s[better] = u[better], k[better], s[better]
    adv = tm.apply(raw, cat, best_u, budget, best_k if use_ttl else None, opts, integer=True)
    return adv, (best_u, best_k)


def ts_rs(system, tm, raw, cat, budget=1.0, queries=100, rng=None, use_ttl=True):
    """Decision-only random search: the attacker sees only alert / no alert."""
    rng = rng or np.random.default_rng(0)
    n = len(raw)
    opts = tm.ttl_options(raw, cat) if use_ttl else None
    K = len(tm.ttl_candidates)
    adv = raw.copy()
    found = ~system.alert(raw, cat)
    for q in range(queries):
        if found.all():
            break
        u = rng.random((n, 3))
        if q < 8:  # try the corners of the action box first
            u = np.repeat(np.array([[q & 1, (q >> 1) & 1, (q >> 2) & 1]], float), n, 0)
        k = rng.integers(-1, K, n) if use_ttl else None
        cand = tm.apply(raw, cat, u, budget, k, opts, integer=True)
        ok = ~found & ~system.alert(cand, cat)
        adv[ok], found = cand[ok], found | ok
    return adv, cat
