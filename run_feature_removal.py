"""Third existing defence: remove the features an attacker can manipulate
(the idea behind the perturb-ability score of ElShehaby & Matrawy, 2026a).
Two variants, same seeds, splits, attack sample and attacks as run_experiments.py:
  FR-TTL : remove sttl and ct_state_ttl
  FR-all : remove every attacker-controllable feature (TTL + packets, bytes, timing)
Results are merged into results/seed_<s>.json under the names below."""
from __future__ import annotations
import json, os, time
import numpy as np
from sklearn.model_selection import train_test_split
from trace_ids.data import load_partitions, Preprocessor
from trace_ids.traffic import TrafficModel, ConsistencyGate
from trace_ids.systems import MLPSystem, latency
from trace_ids.attacks import fs_fgsm, fs_pgd, ts_pgd, ts_rs
from trace_ids import train as T
from run_experiments import clean_metrics, attack_metrics, N_ATTACK, EPS, OUT

VARIANTS = {"Feature removal (TTL)": ["sttl", "ct_state_ttl"],
            "Feature removal (all controllable)": ["sttl", "ct_state_ttl", "spkts", "sbytes", "dur",
                                                    "smean", "sload", "rate", "sinpkt"]}


class MaskedMLP(MLPSystem):
    def __init__(self, pp, mlp, name, cols):
        super().__init__(pp, mlp, name)
        self.cols = [pp.idx[c] for c in cols]

    def X(self, raw, cat):
        X = super().X(raw, cat)
        X[:, self.cols] = 0.0  # feature removed: constant input
        return X




def run(seed):
    tr, te = load_partitions()
    tr_fit, _ = train_test_split(tr, test_size=0.1, stratify=tr.label, random_state=seed)
    pp = Preprocessor().fit(tr_fit); tm = TrafficModel(pp, tr_fit); gate = ConsistencyGate(tm)
    R, C, y = pp.split(tr_fit); Rt, Ct, yt = pp.split(te)
    rng = np.random.default_rng(seed)
    pool = np.where((yt == 1) & ~gate.reject(Rt, Ct))[0]
    s_idx = rng.choice(pool, N_ATTACK, replace=False)
    ra, ca = Rt[s_idx], Ct[s_idx]
    path = os.path.join(OUT, f"seed_{seed}.json")
    res = json.load(open(path))
    for name, cols in VARIANTS.items():
        probe = MaskedMLP(pp, None, name, cols)
        t = time.time()
        m = T.train_mlp(probe.X(R, C), y, seed)
        res["train_time_s"][name] = time.time() - t
        S = MaskedMLP(pp, m, name, cols)
        res["clean"][name] = clean_metrics(S, Rt, Ct, yt)
        clean_alert = S.alert(ra, ca)
        res["attack"][name] = {"Clean (no attack)": {"robust_dr": float(clean_alert.mean()), "asr": 0.0}}
        atk = {"FS-FGSM": lambda: fs_fgsm(S, ra, ca, EPS)[0],
               "FS-PGD": lambda: fs_pgd(S, ra, ca, EPS)[0],
               "TS-PGD": lambda: ts_pgd(S, tm, ra, ca, 1.0, rng=np.random.default_rng(seed))[0],
               "TS-PGD (no TTL)": lambda: ts_pgd(S, tm, ra, ca, 1.0, rng=np.random.default_rng(seed), use_ttl=False)[0],
               "TS-RS (black-box)": lambda: ts_rs(S, tm, ra, ca, 1.0, rng=np.random.default_rng(seed))[0]}
        for an, fn in atk.items():
            res["attack"][name][an] = attack_metrics(S, fn(), ca, clean_alert)
        res["latency"][name] = dict(zip(["ms_per_flow", "flows_per_s"], latency(S, Rt, Ct, seed=seed)))
        print(seed, name, {k: round(v, 4) for k, v in res["clean"][name].items()},
              {a: round(v["robust_dr"], 3) for a, v in res["attack"][name].items()}, flush=True)
    json.dump(res, open(path, "w"), indent=1, default=float)


if __name__ == "__main__":
    for s in [0, 1, 2]:
        run(s)
