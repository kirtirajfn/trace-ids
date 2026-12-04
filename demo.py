"""Live attack-and-defence demo for screen recording (about 3-4 minutes on a laptop).

    python demo.py

1. Trains a plain ML detector and the TRACE defence (fast settings).
2. Picks one real attack flow from the UNSW-NB15 test set.
3. Shows the attacker disguising it (padding, delay, TTL) so the plain detector misses it.
4. Shows TRACE still catching the same disguised flow.
5. Runs the attack on 500 flows and prints a before/after scoreboard.
"""
from __future__ import annotations
import time
import numpy as np

from trace_ids.data import load_partitions, Preprocessor
from trace_ids.traffic import TrafficModel, ConsistencyGate
from trace_ids.systems import MLPSystem, TRACE
from trace_ids.attacks import ts_pgd, fs_pgd
from trace_ids import train as T

RED, GREEN, BOLD, DIM, END = "\033[91m", "\033[92m", "\033[1m", "\033[2m", "\033[0m"


def say(msg, pause=1.2):
    print(msg, flush=True)
    time.sleep(pause)


def verdict(score):
    return f"{RED}{BOLD}ALERT  (malicious, score {score:.2f}){END}" if score > 0.5 \
        else f"{GREEN}{BOLD}ALLOW  (looks benign, score {score:.2f}){END}"


def main():
    say(f"{BOLD}TRACE-IDS demo: evasion attack vs. ML intrusion detection (UNSW-NB15){END}\n")
    tr, te = load_partitions()
    pp = Preprocessor().fit(tr)
    tm = TrafficModel(pp, tr)
    gate = ConsistencyGate(tm)
    R, C, y = pp.split(tr)
    Rt, Ct, yt = pp.split(te)
    X = pp.features(R, C)

    say("Training the plain ML detector (no defence)...", 0.2)
    base = MLPSystem(pp, T.train_mlp(X, y, seed=0, epochs=4), "Plain ML detector")
    say("Training TRACE (traffic-space adversarial training + tree ensemble + gate)...", 0.2)
    m_cat = T.train_cat_mlp(pp, tm, R, C, y, seed=0, epochs=5)
    g_cat = T.train_cat_gbt(pp, tm, R, C, y, m_cat, seed=0)
    trace = TRACE(pp, gate, m_cat, g_cat)
    say("Done.\n")

    rng = np.random.default_rng(7)
    pool = np.where((yt == 1) & ~gate.reject(Rt, Ct) & base.alert(Rt, Ct) & trace.alert(Rt, Ct))[0]
    rng.shuffle(pool)
    # find a flow the attacker can disguise against the plain detector
    for i in pool[:300]:
        r, c = Rt[i:i + 1], Ct[i:i + 1]
        adv, (u, k) = ts_pgd(base, tm, r, c, budget=1.0, rng=np.random.default_rng(0))
        if base.alert(adv, c)[0]:
            continue
        fadv, _ = fs_pgd(base, r, c, eps=0.1)
        if not base.alert(fadv, c)[0]:
            break
    idx = pp.idx
    show = ["spkts", "sbytes", "dur", "smean", "sttl", "rate"]
    say(f"{BOLD}STEP 1 - a real attack flow from the test set{END}")
    for f in show:
        print(f"   {f:7s} = {r[0, idx[f]]:,.4g}")
    say(f"   Plain detector : {verdict(base.score(r, c)[0])}")
    say(f"   TRACE          : {verdict(trace.score(r, c)[0])}\n", 2)

    say(f"{BOLD}STEP 2 - the attacker disguises the SAME attack (payload unchanged){END}")
    say(f"   adds {int(adv[0, idx['spkts']] - r[0, idx['spkts']])} dummy packets, "
        f"{int(adv[0, idx['sbytes']] - r[0, idx['sbytes']])} extra bytes (headers + padding), "
        f"{adv[0, idx['dur']] - r[0, idx['dur']]:.3f} s delay, TTL {int(r[0, idx['sttl']])} -> {int(adv[0, idx['sttl']])}")
    for f in show:
        a, b = r[0, idx[f]], adv[0, idx[f]]
        mark = "  <- changed" if abs(a - b) > 1e-9 else ""
        print(f"   {f:7s} = {a:,.4g} -> {b:,.4g}{mark}")
    say(f"   Valid traffic? gate says {'NO' if gate.reject(adv, c)[0] else 'YES - a real network could produce this'}")
    say(f"   Plain detector : {verdict(base.score(adv, c)[0])}", 2)

    say(f"\n{BOLD}STEP 3 - the attacker now attacks TRACE itself (adaptive attack){END}")
    adv2, _ = ts_pgd(trace, tm, r, c, budget=1.0, rng=np.random.default_rng(0))
    say(f"   TRACE          : {verdict(trace.score(adv2, c)[0])}", 2)

    say(f"\n{BOLD}STEP 4 - a 'lab' feature-space attack (unrealistic numbers){END}")
    broken = [ConsistencyGate.RULES[j] for j in np.where(gate.violations(fadv, c)[0])[0]]
    say(f"   Plain detector : {verdict(base.score(fadv, c)[0])}")
    say(f"   TRACE gate     : {'REJECTED - ' + '; '.join(broken) if broken else 'passed'}", 2)

    say(f"\n{BOLD}STEP 5 - scoreboard on 500 attack flows (budget: at most double packets, bytes, time){END}", 0.3)
    s = rng.choice(np.where((yt == 1) & ~gate.reject(Rt, Ct))[0], 500, replace=False)
    for S in (base, trace):
        clean = S.alert(Rt[s], Ct[s]).mean()
        adv_s, _ = ts_pgd(S, tm, Rt[s], Ct[s], budget=1.0, steps=10, rng=np.random.default_rng(1))
        att = S.alert(adv_s, Ct[s]).mean()
        print(f"   {S.name:18s}  detected before attack {clean:6.1%}   after attack {att:6.1%}", flush=True)
    say(f"\n{DIM}Code: trace_ids/ - full experiments: python run_experiments.py{END}", 0)


if __name__ == "__main__":
    main()
