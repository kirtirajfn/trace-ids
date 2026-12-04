"""Data loading and preprocessing for UNSW-NB15 (official partition).

Note on file names: in the InitRoot/UNSW_NB15 mirror the two partition files are
named the wrong way round. The file with 175,341 rows is the official TRAINING
partition and the one with 82,332 rows is the official TESTING partition
(Moustafa & Slay, 2015). We pick them by row count, not by name.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

CAT_COLS = ["xProt", "xServ", "xState"]
DROP_COLS = ["id", "label"]

# Source-side (attacker-controlled) features that the traffic-space model changes.
TS_FEATURES = ["spkts", "sbytes", "dur", "smean", "sload", "rate", "sinpkt"]
# Features that must be whole numbers in a real flow record.
INT_FEATURES = ["spkts", "dpkts", "sbytes", "dbytes", "sttl", "dttl", "sloss", "dloss",
                "swin", "dwin", "stcpb", "dtcpb", "smean", "dmean", "trans_depth",
                "response_body_len", "ct_srv_src", "ct_state_ttl", "ct_dst_ltm",
                "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm", "is_ftp_login",
                "ct_ftp_cmd", "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst", "is_sm_ips_ports"]


def load_partitions():
    files = [os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if f.endswith(".csv")]
    frames = sorted((pd.read_csv(f) for f in files), key=len, reverse=True)
    train, test = frames[0], frames[1]
    assert len(train) == 175341 and len(test) == 82332, (len(train), len(test))
    return train, test


class Preprocessor:
    """log1p + min-max scaling for numeric features, one-hot for categoricals."""

    def fit(self, df: pd.DataFrame):
        self.num_cols = [c for c in df.columns if c not in CAT_COLS + DROP_COLS]
        logs = np.log1p(df[self.num_cols].to_numpy(float))
        self.lo = logs.min(0)
        self.hi = logs.max(0)
        self.rng = np.where(self.hi - self.lo > 0, self.hi - self.lo, 1.0)
        top_prot = df["xProt"].value_counts().index[:7].tolist()
        self.cat_levels = {"xProt": top_prot,
                           "xServ": sorted(df["xServ"].unique().tolist()),
                           "xState": sorted(df["xState"].unique().tolist())}
        self.idx = {c: i for i, c in enumerate(self.num_cols)}
        self.n_num = len(self.num_cols)
        self.n_cat = sum(len(v) + 1 for v in self.cat_levels.values())  # +1 = "other"
        return self

    # raw numeric matrix <-> scaled numeric matrix
    def scale(self, raw: np.ndarray) -> np.ndarray:
        return (np.log1p(np.maximum(raw, 0.0)) - self.lo) / self.rng

    def unscale(self, x: np.ndarray) -> np.ndarray:
        return np.expm1(x * self.rng + self.lo)

    def onehot(self, df: pd.DataFrame) -> np.ndarray:
        blocks = []
        for c, levels in self.cat_levels.items():
            v = df[c].to_numpy()
            m = np.zeros((len(df), len(levels) + 1), dtype=float)
            for j, lv in enumerate(levels):
                m[:, j] = v == lv
            m[:, -1] = ~np.isin(v, levels)
            blocks.append(m)
        return np.hstack(blocks)

    def split(self, df: pd.DataFrame):
        """Return (raw numeric, one-hot categorical, label)."""
        return (df[self.num_cols].to_numpy(float), self.onehot(df),
                df["label"].to_numpy(int))

    def features(self, raw: np.ndarray, cat: np.ndarray) -> np.ndarray:
        return np.hstack([self.scale(raw), cat])
