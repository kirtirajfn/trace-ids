"""Traffic-space threat model and the flow-consistency gate.

Traffic-space model: the attacker controls only its OWN (source-side) packets and
can only ADD to them, so the malicious payload is still delivered intact.
    p    extra packets  (dummy / keep-alive packets, >= 40 bytes each)
    b    extra bytes    (payload padding; mean packet size capped at the 1500-byte MTU)
    t    extra delay    (seconds added to the flow duration)
    ttl  initial IP TTL of its packets (any sender can set this, e.g. hping3 --ttl);
         restricted to observed-TTL values that genuine hosts in the training data show
Continuous actions are u in [0,1]^3 scaled by a budget:
    p <= budget * spkts,   b <= budget * sbytes,   t <= budget * max(dur, 0.1 s)
Every dependent feature (smean, sload, rate, sinpkt, ct_state_ttl) is recomputed the
way the UNSW-NB15 sensor computes it, so every perturbed record is one a real flow
could produce. Features of the victim's replies and connection counters are left as is.
"""
from __future__ import annotations
import numpy as np
from .data import INT_FEATURES

HDR, MTU, T_FLOOR = 40.0, 1500.0, 0.1


def _f_rate(spk, dpk, dur):
    out = np.zeros_like(dur, dtype=float)
    m = (dur > 0) & (spk + dpk - 1 > 0)
    out[m] = (spk[m] + dpk[m] - 1) / dur[m]
    return out


def _f_sload(sby, spk, dur):
    out = np.zeros_like(dur, dtype=float)
    m = (dur > 0) & (spk > 1)
    out[m] = 8 * sby[m] * (spk[m] - 1) / (spk[m] * dur[m])
    return out


def _f_sinpkt(dur, spk):
    out = np.zeros_like(dur, dtype=float)
    m = spk > 1
    out[m] = 1000 * dur[m] / (spk[m] - 1)
    return out


def _rescale(v, f_old, f_new):
    """Ratio scaling keeps each record's own small deviation from the formula."""
    out = v.copy()
    ok = (f_old > 0) & (v > 0)
    out[ok] = v[ok] * f_new[ok] / f_old[ok]
    ch = ~ok & (np.abs(f_new - f_old) > 1e-12)
    out[ch] = f_new[ch]
    return out


class TrafficModel:
    """Holds what the attacker may change and how the sensor derives features."""

    def __init__(self, pp, train_df, min_count=30):
        self.pp, self.idx = pp, pp.idx
        ben = train_df[train_df.label == 0]
        vc = ben.sttl.value_counts()
        self.ttl_candidates = np.array(sorted(int(t) for t in vc[vc >= min_count].index if t > 0), float)
        # sensor rule for ct_state_ttl, learned exactly from training records
        self.ct_table = {(int(s), int(a), int(b)): int(c) for (s, a, b), c in
                         train_df.groupby(["xState", "sttl", "dttl"]).ct_state_ttl
                         .agg(lambda x: x.mode().iloc[0]).items()}
        keys = np.array([self._key(*k) for k in self.ct_table], dtype=np.int64)
        order = np.argsort(keys)
        self._keys = keys[order]
        self._vals = np.array(list(self.ct_table.values()), float)[order]
        lv = pp.cat_levels
        self.state_off = len(lv["xProt"]) + 1 + len(lv["xServ"]) + 1
        self.state_levels = np.array(lv["xState"] + [-1])

    def state(self, cat):
        return self.state_levels[cat[:, self.state_off:self.state_off + len(self.state_levels)].argmax(1)]

    @staticmethod
    def _key(state, sttl, dttl):
        return (np.asarray(state, np.int64) + 10) * 1_000_000 + np.asarray(sttl, np.int64) * 1000 + np.asarray(dttl, np.int64)

    def ct_lookup(self, state, sttl, dttl):
        """Sensor's ct_state_ttl for each (state, sttl, dttl); returns (value, known)."""
        k = self._key(state, np.clip(sttl, 0, 999), np.clip(dttl, 0, 999))
        pos = np.clip(np.searchsorted(self._keys, k), 0, len(self._keys) - 1)
        known = self._keys[pos] == k
        return np.where(known, self._vals[pos], 0.0), known

    def ttl_options(self, raw, cat):
        """ct_state_ttl value for each (flow, candidate TTL); NaN where the combination
        never occurs in real traffic (the attacker cannot use that TTL there)."""
        st, dt = self.state(cat), raw[:, self.idx["dttl"]]
        opts = np.full((len(raw), len(self.ttl_candidates)), np.nan)
        for k, ttl in enumerate(self.ttl_candidates):
            v, kn = self.ct_lookup(st, np.full(len(raw), ttl), dt)
            opts[kn, k] = v[kn]
        return opts

    def apply(self, raw, cat, u, budget, ttl_k=None, ttl_opts=None, integer=True):
        """Perturbed copy of raw flows. u: (n,3) in [0,1]; ttl_k: (n,) candidate index or -1."""
        idx = self.idx
        u = np.clip(u, 0.0, 1.0)
        out = raw.copy()
        spk, sby, dur = raw[:, idx["spkts"]], raw[:, idx["sbytes"]], raw[:, idx["dur"]]
        dpk = raw[:, idx["dpkts"]]
        p = u[:, 0] * budget * np.maximum(spk, 1.0)
        b = u[:, 1] * budget * sby
        t = u[:, 2] * budget * np.maximum(dur, T_FLOOR)
        if integer:
            p, b = np.round(p), np.round(b)
        spk2 = spk + p
        sby2 = np.minimum(sby + HDR * p + b, np.maximum(MTU * spk2, sby + HDR * p))
        if integer:
            sby2 = np.floor(sby2)
        dur2 = dur + t
        out[:, idx["spkts"]], out[:, idx["sbytes"]], out[:, idx["dur"]] = spk2, sby2, dur2
        sm = sby2 / np.maximum(spk2, 1.0)
        if integer:
            sm = np.round(sm)
        out[:, idx["smean"]] = np.where((p == 0) & (sby2 == sby), raw[:, idx["smean"]], sm)
        out[:, idx["rate"]] = _rescale(raw[:, idx["rate"]], _f_rate(spk, dpk, dur), _f_rate(spk2, dpk, dur2))
        out[:, idx["sload"]] = _rescale(raw[:, idx["sload"]], _f_sload(sby, spk, dur), _f_sload(sby2, spk2, dur2))
        out[:, idx["sinpkt"]] = _rescale(raw[:, idx["sinpkt"]], _f_sinpkt(dur, spk), _f_sinpkt(dur2, spk2))
        if ttl_k is not None:
            if ttl_opts is None:
                ttl_opts = self.ttl_options(raw, cat)
            k = np.broadcast_to(np.asarray(ttl_k), (len(raw),))
            rows = np.where(k >= 0)[0]
            ct = ttl_opts[rows, k[rows]]
            ok = ~np.isnan(ct)
            r = rows[ok]
            out[r, idx["sttl"]] = self.ttl_candidates[k[r]]
            out[r, idx["ct_state_ttl"]] = ct[ok]
        return out


class ConsistencyGate:
    """Layer 1 of TRACE: reject flow records that no real flow could produce.
    Rules follow the UNSW-NB15 feature definitions; tolerances absorb the rounding
    found in genuine records (duration is stored to 6 decimal places)."""
    RULES = ["R1 mean packet size = bytes / packets", "R2 packet-rate formula",
             "R3 source-load formula", "R4 whole-number counters", "R5 no negative values",
             "R6 packet size within 24 bytes .. MTU", "R7 TTL-state counter matches sensor rule"]

    def __init__(self, tm: TrafficModel, tol: float = 0.02):
        self.tm, self.idx, self.tol = tm, tm.idx, tol
        self.int_cols = [tm.idx[c] for c in INT_FEATURES if c in tm.idx]

    def violations(self, raw, cat):
        i = self.idx
        spk, dpk, sby = raw[:, i["spkts"]], raw[:, i["dpkts"]], raw[:, i["sbytes"]]
        dur, sm, dm = raw[:, i["dur"]], raw[:, i["smean"]], raw[:, i["dmean"]]
        v = np.zeros((len(raw), 7), dtype=bool)
        with np.errstate(divide="ignore", invalid="ignore"):
            v[:, 0] = (spk > 0) & (np.abs(sm - sby / np.maximum(spk, 1)) > 1.0)
            rel = self.tol + 0.5e-6 / np.maximum(dur, 1e-6)
            fr = _f_rate(spk, dpk, dur)
            v[:, 1] = (fr > 0) & (np.abs(raw[:, i["rate"]] - fr) > rel * fr)
            fs = _f_sload(sby, spk, dur)
            v[:, 2] = (fs > 0) & (np.abs(raw[:, i["sload"]] - fs) > rel * fs)
        ints = raw[:, self.int_cols]
        v[:, 3] = (np.abs(ints - np.round(ints)) > 1e-6).any(1)
        v[:, 4] = (raw < 0).any(1)
        v[:, 5] = ((spk > 0) & ((sm < 24) | (sm > 1504))) | (dm > 1504)
        val, known = self.tm.ct_lookup(self.tm.state(cat), np.round(raw[:, i["sttl"]]), np.round(raw[:, i["dttl"]]))
        v[:, 6] = known & (np.abs(raw[:, i["ct_state_ttl"]] - val) > 0.5)
        return v

    def reject(self, raw, cat):
        return self.violations(raw, cat).any(1)
