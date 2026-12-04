"""Extra check: exhaustive grid attack on TRACE (seed 0) to rule out a weak-attack artefact.
Every TTL option (incl. keep) x {0, 0.5, 1}^3 actions, budgets x1 and x4 = 189 queries per flow per budget."""
import itertools, json, pickle, time, numpy as np
from sklearn.model_selection import train_test_split
from trace_ids.data import load_partitions, Preprocessor
from trace_ids.traffic import TrafficModel, ConsistencyGate
from trace_ids.systems import MLPSystem, TRACE
from trace_ids import train as T

seed = 0
tr, te = load_partitions()
tr_fit, _ = train_test_split(tr, test_size=0.1, stratify=tr.label, random_state=seed)
pp = Preprocessor().fit(tr_fit); tm = TrafficModel(pp, tr_fit); gate = ConsistencyGate(tm)
R, C, y = pp.split(tr_fit); Rt, Ct, yt = pp.split(te)
base = T.train_mlp(pp.features(R, C), y, seed)
m_cat = T.train_cat_mlp(pp, tm, R, C, y, seed)
g_cat = T.train_cat_gbt(pp, tm, R, C, y, m_cat, seed)
pickle.dump({"pp": pp, "base": base, "m_cat": m_cat, "g_cat": g_cat}, open("results/models_seed0.pkl", "wb"))
systems = {"Baseline MLP": MLPSystem(pp, base, "b"), "TRACE (proposed)": TRACE(pp, gate, m_cat, g_cat)}
rng = np.random.default_rng(seed)
s = rng.choice(np.where((yt == 1) & ~gate.reject(Rt, Ct))[0], 2000, replace=False)
ra, ca = Rt[s], Ct[s]; opts = tm.ttl_options(ra, ca); K = len(tm.ttl_candidates)
grid = list(itertools.product([0, .5, 1], repeat=3))
out = {}
for name, S in systems.items():
    for b in [1.0, 4.0]:
        det = S.alert(ra, ca).copy()
        for k in range(-1, K):
            for g in grid:
                det &= S.alert(tm.apply(ra, ca, np.tile(g, (len(ra), 1)), b, np.full(len(ra), k), opts), ca)
        out[f"{name} budget x{b:g}"] = float(det.mean())
        print(name, b, "still detected after 189-query grid:", round(det.mean(), 4), flush=True)
# which TTL value fools the baseline?
S = systems["Baseline MLP"]
out["baseline_detected_by_ttl"] = {str(int(t)): float(S.alert(tm.apply(ra, ca, np.zeros((len(ra), 3)), 1.0, np.full(len(ra), k), opts), ca).mean())
                                   for k, t in enumerate(tm.ttl_candidates)}
out["ttl_available_share"] = {str(int(t)): float((~np.isnan(opts[:, k])).mean()) for k, t in enumerate(tm.ttl_candidates)}
json.dump(out, open("results/verify_adaptive.json", "w"), indent=1)
print(json.dumps(out, indent=1))
