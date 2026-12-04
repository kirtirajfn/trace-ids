"""Training routines: plain MLP, PGD adversarial training (Madry et al., 2018),
and TRACE's traffic-space adversarial training (CAT) for the MLP and the GBT."""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from .models import MLP
from .systems import MLPSystem
from .attacks import ts_pgd

EPOCHS, BATCH, LR = 10, 512, 1e-3
AT_EPS, AT_STEPS = 0.1, 5
CAT_BUDGET_MAX, CAT_STEPS, CAT_WARMUP, CAT_FRAC = 2.0, 5, 2, 0.5
GBT_PARAMS = dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, l2_regularization=1.0)


def train_mlp(X, y, seed, epochs=EPOCHS):
    rng = np.random.default_rng(seed)
    m = MLP(X.shape[1], seed=seed)
    for _ in range(epochs):
        m.fit_epoch(X, y, rng, BATCH, LR)
    return m


def train_pgd_at(X, y, n_num, seed, epochs=EPOCHS, eps=AT_EPS, steps=AT_STEPS):
    """Feature-space PGD adversarial training; each batch is half clean, half adversarial
    (the mixed objective commonly used for IDS so clean accuracy is not lost)."""
    rng = np.random.default_rng(seed)
    m = MLP(X.shape[1], seed=seed)
    alpha = eps / 2
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for i in range(0, len(X), BATCH):
            j = order[i:i + BATCH]
            Xb, yb = X[j], y[j]
            Xa = Xb.copy()
            Xa[:, :n_num] += rng.uniform(-eps, eps, Xa[:, :n_num].shape)
            for _ in range(steps):
                g = m.input_grad(Xa, yb)  # maximise the loss of the TRUE label
                Xa[:, :n_num] += alpha * np.sign(g[:, :n_num])
                Xa[:, :n_num] = np.clip(np.clip(Xa[:, :n_num], Xb[:, :n_num] - eps, Xb[:, :n_num] + eps), 0, 1)
            m.step(np.vstack([Xb, Xa]), np.concatenate([yb, yb]), lr=LR)
    return m


def make_cat_examples(system, tm, raw_mal, cat_mal, rng, steps=CAT_STEPS):
    """Traffic-space adversarial versions of malicious flows, with a random budget
    per flow in [0, CAT_BUDGET_MAX] so the model sees small and large perturbations."""
    budget = rng.uniform(0, CAT_BUDGET_MAX, len(raw_mal))
    adv, _ = ts_pgd(system, tm, raw_mal, cat_mal, budget=budget, steps=steps, restarts=1, rng=rng)
    return adv


def train_cat_mlp(pp, tm, raw, cat, y, seed, epochs=EPOCHS):
    """Traffic-space adversarial training. After a short clean warm-up, every epoch
    crafts fresh traffic-space attacks against the CURRENT model for a random half of
    the malicious flows. Sample weights keep the benign/malicious balance unchanged,
    so hardening does not simply push the model towards 'malicious' (false positives)."""
    rng = np.random.default_rng(seed)
    X = pp.features(raw, cat)
    m = MLP(X.shape[1], seed=seed)
    mal_idx = np.where(y == 1)[0]
    for ep in range(epochs):
        if ep < CAT_WARMUP:
            m.fit_epoch(X, y, rng, BATCH, LR)
            continue
        j = rng.choice(mal_idx, int(CAT_FRAC * len(mal_idx)), replace=False)
        adv = make_cat_examples(MLPSystem(pp, m, "cat"), tm, raw[j], cat[j], rng)
        Xa = pp.features(adv, cat[j])
        w = np.concatenate([np.where(y == 1, 1 - CAT_FRAC, 1.0), np.ones(len(j))])
        m.fit_epoch(np.vstack([X, Xa]), np.concatenate([y, np.ones(len(j))]), rng, BATCH, LR, w=w)
    return m


def train_gbt(X, y, seed, w=None):
    g = HistGradientBoostingClassifier(random_state=seed, **GBT_PARAMS)
    return g.fit(X, y, sample_weight=w)


def train_cat_gbt(pp, tm, raw, cat, y, cat_mlp, seed):
    """GBT trained on clean flows + traffic-space attacks crafted against the hardened
    MLP + random in-budget traffic perturbations (gradient-free coverage of the action
    space, including TTL changes). Weights keep the class balance of the clean data."""
    rng = np.random.default_rng(seed + 1000)
    mal = np.where(y == 1)[0]
    j = rng.choice(mal, int(CAT_FRAC * len(mal)), replace=False)
    adv = make_cat_examples(MLPSystem(pp, cat_mlp, "cat"), tm, raw[j], cat[j], rng)
    opts = tm.ttl_options(raw[j], cat[j])
    rnd = tm.apply(raw[j], cat[j], rng.random((len(j), 3)), rng.uniform(0, CAT_BUDGET_MAX, len(j)),
                   rng.integers(-1, len(tm.ttl_candidates), len(j)), opts, integer=True)
    Xall = np.vstack([pp.features(raw, cat), pp.features(adv, cat[j]), pp.features(rnd, cat[j])])
    yall = np.concatenate([y, np.ones(2 * len(j))])
    w = np.concatenate([np.where(y == 1, 1 - CAT_FRAC, 1.0), np.full(2 * len(j), 0.5)])
    return train_gbt(Xall, yall, seed, w)
