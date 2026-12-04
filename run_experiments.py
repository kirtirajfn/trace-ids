"""Run every defence against every attack for three seeds and save raw results.

    python run_experiments.py            # seeds 0 1 2  -> results/seed_<s>.json
    python run_experiments.py --seeds 0  # one seed (quick check)
"""
from __future__ import annotations
import argparse, json, os, time
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from trace_ids.data import load_partitions, Preprocessor
from trace_ids.traffic import TrafficModel, ConsistencyGate
from trace_ids.systems import MLPSystem, SqueezeSystem, GBTSystem, TRACE, latency
from trace_ids.attacks import fs_fgsm, fs_pgd, ts_pgd, ts_rs
from trace_ids import train as T

N_ATTACK = 2000          # malicious test flows attacked per seed
N_SWEEP = 1000           # flows per point of the budget sweep
BUDGETS = [0.25, 0.5, 1.0, 2.0, 4.0]
EPS = 0.1
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def clean_metrics(S, raw, cat, y):
    s = S.score(raw, cat)
    a = s > 0.5
    tp, fp = (a & (y == 1)).sum(), (a & (y == 0)).sum()
    fn, tn = ((~a) & (y == 1)).sum(), ((~a) & (y == 0)).sum()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return dict(accuracy=(tp + tn) / len(y), precision=prec, recall=rec,
                f1=2 * prec * rec / max(prec + rec, 1e-12), fpr=fp / max(fp + tn, 1),
                auc=roc_auc_score(y, np.clip(s, 0, 1)))


def attack_metrics(S, raw_adv, cat, clean_alert):
    adv_alert = S.alert(raw_adv, cat)
    return dict(robust_dr=adv_alert.mean(),
                asr=((clean_alert & ~adv_alert).sum() / max(clean_alert.sum(), 1)))


def run_seed(seed):
    t_all = time.time()
    tr, te = load_partitions()
    tr_fit, tr_val = train_test_split(tr, test_size=0.1, stratify=tr.label, random_state=seed)
    pp = Preprocessor().fit(tr_fit)
    tm = TrafficModel(pp, tr_fit)
    gate = ConsistencyGate(tm)
    R, C, y = pp.split(tr_fit)
    Rv, Cv, yv = pp.split(tr_val)
    Rt, Ct, yt = pp.split(te)
    X = pp.features(R, C)
    res = {"seed": seed, "n_train": int(len(y)), "n_val": int(len(yv)), "n_test": int(len(yt)),
           "train_time_s": {}, "clean": {}, "attack": {}, "sweep": {}, "latency": {}, "gate": {}}

    def timed(name, fn):
        t = time.time(); out = fn(); res["train_time_s"][name] = time.time() - t
        print(f"  [seed {seed}] trained {name} in {res['train_time_s'][name]:.0f}s", flush=True)
        return out

    m_base = timed("Baseline MLP", lambda: T.train_mlp(X, y, seed))
    m_at = timed("PGD-AT", lambda: T.train_pgd_at(X, y, pp.n_num, seed))
    g_base = timed("GBT", lambda: T.train_gbt(X, y, seed))
    m_cat = timed("CAT-MLP", lambda: T.train_cat_mlp(pp, tm, R, C, y, seed))
    g_cat = timed("CAT-GBT", lambda: T.train_cat_gbt(pp, tm, R, C, y, m_cat, seed))
    res["train_time_s"]["TRACE (proposed)"] = res["train_time_s"]["CAT-MLP"] + res["train_time_s"]["CAT-GBT"]
    t = time.time()
    sq = SqueezeSystem(pp, m_base).calibrate(Rv[yv == 0], Cv[yv == 0], fpr=0.01)
    res["train_time_s"]["Feature squeezing"] = res["train_time_s"]["Baseline MLP"] + time.time() - t

    systems = {
        "Baseline MLP": MLPSystem(pp, m_base, "Baseline MLP"),
        "PGD-AT": MLPSystem(pp, m_at, "PGD-AT"),
        "Feature squeezing": sq,
        "GBT": GBTSystem(pp, g_base, "GBT", surrogate=m_base),
        "TRACE (proposed)": TRACE(pp, gate, m_cat, g_cat),
        # ablations
        "CAT-MLP only": MLPSystem(pp, m_cat, "CAT-MLP only"),
        "TRACE w/o gate": TRACE(pp, gate, m_cat, g_cat, use_gate=False, name="TRACE w/o gate"),
        "TRACE w/o CAT": TRACE(pp, gate, m_base, g_base, name="TRACE w/o CAT"),
    }
    main = ["Baseline MLP", "PGD-AT", "Feature squeezing", "GBT", "TRACE (proposed)"]

    # gate statistics
    res["gate"]["benign_test_reject_rate"] = float(gate.reject(Rt[yt == 0], Ct[yt == 0]).mean())
    res["gate"]["malicious_test_reject_rate"] = float(gate.reject(Rt[yt == 1], Ct[yt == 1]).mean())
    res["gate"]["ttl_candidates"] = tm.ttl_candidates.tolist()

    # attack sample: malicious test flows the gate accepts (so the gate gets no free credit)
    rng = np.random.default_rng(seed)
    pool = np.where((yt == 1) & ~gate.reject(Rt, Ct))[0]
    s_idx = rng.choice(pool, N_ATTACK, replace=False)
    ra, ca = Rt[s_idx], Ct[s_idx]
    fs_reject = {}

    for name, S in systems.items():
        res["clean"][name] = clean_metrics(S, Rt, Ct, yt)
        clean_alert = S.alert(ra, ca)
        res["attack"][name] = {"Clean (no attack)": {"robust_dr": float(clean_alert.mean()), "asr": 0.0}}
        atk = {
            "FS-FGSM": lambda: fs_fgsm(S, ra, ca, EPS)[0],
            "FS-PGD": lambda: fs_pgd(S, ra, ca, EPS)[0],
            "TS-PGD": lambda: ts_pgd(S, tm, ra, ca, 1.0, rng=np.random.default_rng(seed))[0],
            "TS-PGD (no TTL)": lambda: ts_pgd(S, tm, ra, ca, 1.0, rng=np.random.default_rng(seed), use_ttl=False)[0],
            "TS-RS (black-box)": lambda: ts_rs(S, tm, ra, ca, 1.0, rng=np.random.default_rng(seed))[0],
        }
        for an, fn in atk.items():
            t = time.time()
            adv = fn()
            m = attack_metrics(S, adv, ca, clean_alert)
            m["time_s"] = time.time() - t
            res["attack"][name][an] = m
            if an.startswith("FS") and name == "Baseline MLP":
                fs_reject[an] = float(gate.reject(adv, ca).mean())
        print(f"  [seed {seed}] attacked {name}", flush=True)
        if name in main:
            res["latency"][name] = dict(zip(["ms_per_flow", "flows_per_s"], latency(S, Rt, Ct, seed=seed)))
    res["gate"]["fs_attack_reject_rate"] = fs_reject

    # budget sweep (TS-PGD, white-box on the full system)
    sw = s_idx[:N_SWEEP]
    for name in main:
        S = systems[name]
        res["sweep"][name] = {}
        for b in BUDGETS:
            adv, _ = ts_pgd(S, tm, Rt[sw], Ct[sw], b, steps=10, rng=np.random.default_rng(seed))
            res["sweep"][name][str(b)] = float(S.alert(adv, Ct[sw]).mean())
        print(f"  [seed {seed}] sweep {name}", flush=True)

    res["total_time_s"] = time.time() - t_all
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"seed_{seed}.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(f"seed {seed} done in {res['total_time_s']/60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    for s in ap.parse_args().seeds:
        run_seed(s)
