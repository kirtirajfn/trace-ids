"""Aggregate results/seed_*.json into mean ± SD tables (CSV + Markdown) and figures."""
from __future__ import annotations
import glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
MAIN = ["Baseline MLP", "PGD-AT", "Feature squeezing", "Feature removal (all controllable)", "GBT", "TRACE (proposed)"]
SWEEP = ["Baseline MLP", "PGD-AT", "Feature squeezing", "GBT", "TRACE (proposed)"]
SHORT = {"Feature removal (all controllable)": "Feature removal"}
ABL = ["Baseline MLP", "CAT-MLP only", "TRACE w/o gate", "TRACE w/o CAT", "TRACE (proposed)"]
ATTACKS = ["Clean (no attack)", "FS-FGSM", "FS-PGD", "TS-PGD", "TS-PGD (no TTL)", "TS-RS (black-box)"]
GREY, BLUE, LIGHT = "#9aa3ad", "#2f6fb0", "#d5dae0"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load():
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, "seed_*.json")))]
    assert runs, "run run_experiments.py first"
    return runs


def ms(vals, pct=True, d=1):
    v = np.array(vals, float) * (100 if pct else 1)
    return f"{v.mean():.{d}f} ± {v.std(ddof=1) if len(v) > 1 else 0:.{d}f}"


def tables(runs):
    out = {}
    rows = []
    for s in MAIN + ["Feature removal (TTL)"] + ABL[1:4]:
        c = [r["clean"][s] for r in runs]
        rows.append({"System": s, **{k: ms([x[k] for x in c]) for k in ["accuracy", "precision", "recall", "f1", "fpr"]},
                     "ROC-AUC": ms([x["auc"] for x in c], pct=False, d=3)})
    out["clean"] = pd.DataFrame(rows).rename(columns={"accuracy": "Accuracy (%)", "precision": "Precision (%)",
                                                       "recall": "Detection rate (%)", "f1": "F1 (%)", "fpr": "FPR (%)"})
    rows = []
    for s in MAIN + ["Feature removal (TTL)"]:
        rows.append({"System": s, **{a: ms([r["attack"][s][a]["robust_dr"] for r in runs]) for a in ATTACKS}})
    out["robust_dr"] = pd.DataFrame(rows)
    rows = []
    for s in MAIN:
        rows.append({"System": s, **{a: ms([r["attack"][s][a]["asr"] for r in runs]) for a in ATTACKS[1:]}})
    out["asr"] = pd.DataFrame(rows)
    rows = []
    for s in ABL:
        rows.append({"Variant": s, "F1 (%)": ms([r["clean"][s]["f1"] for r in runs]),
                     "FPR (%)": ms([r["clean"][s]["fpr"] for r in runs]),
                     **{a + " DR (%)": ms([r["attack"][s][a]["robust_dr"] for r in runs]) for a in ["FS-PGD", "TS-PGD", "TS-RS (black-box)"]}})
    out["ablation"] = pd.DataFrame(rows)
    rows = []
    for s in MAIN:
        rows.append({"System": s, "Training time (s)": ms([r["train_time_s"][s] for r in runs], pct=False, d=0),
                     "Latency, single flow (ms)": ms([r["latency"][s]["ms_per_flow"] for r in runs], pct=False, d=2),
                     "Throughput, batch (flows/s)": ms([r["latency"][s]["flows_per_s"] for r in runs], pct=False, d=0)})
    out["cost"] = pd.DataFrame(rows)
    bud = list(runs[0]["sweep"]["TRACE (proposed)"].keys())
    rows = []
    for s in SWEEP:
        rows.append({"System": s, **{f"budget {b}": ms([r["sweep"][s][b] for r in runs]) for b in bud}})
    out["sweep"] = pd.DataFrame(rows)
    g = runs[0]["gate"]
    out["gate"] = pd.DataFrame([{
        "Benign test flows rejected (%)": ms([r["gate"]["benign_test_reject_rate"] for r in runs], d=3),
        "Malicious test flows rejected (%)": ms([r["gate"]["malicious_test_reject_rate"] for r in runs], d=2),
        "FS-FGSM records rejected (%)": ms([r["gate"]["fs_attack_reject_rate"]["FS-FGSM"] for r in runs]),
        "FS-PGD records rejected (%)": ms([r["gate"]["fs_attack_reject_rate"]["FS-PGD"] for r in runs]),
        "TTL options": ", ".join(str(int(t)) for t in g["ttl_candidates"])}])
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "tables.md"), "w") as f:
        for k, df in out.items():
            df.to_csv(os.path.join(RES, f"table_{k}.csv"), index=False)
            f.write(f"### {k}\n\n{df.to_markdown(index=False)}\n\n")
    return out


def arr(runs, fn):
    v = np.array([fn(r) for r in runs], float) * 100
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0)


def fig_robust(runs):
    atks = ["Clean (no attack)", "FS-PGD", "TS-PGD", "TS-RS (black-box)"]
    labels = ["No attack", "Feature-space PGD\n(lab setting)", "Traffic-space PGD\n(white-box, adaptive)", "Traffic-space random\nsearch (black-box)"]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    w = 0.135
    shades = ["#d5dae0", "#bcc3cb", "#a3acb6", "#8a95a2", "#6b7886"]
    for i, s in enumerate(MAIN):
        mv = [arr(runs, lambda r: r["attack"][s][a]["robust_dr"]) for a in atks]
        m, e = zip(*mv)
        col = BLUE if s.startswith("TRACE") else shades[i % 5]
        b = ax.bar(np.arange(4) + (i - 2.5) * w, m, w, yerr=e, capsize=2, color=col, label=SHORT.get(s, s), edgecolor="white", linewidth=0.5)
        if s.startswith("TRACE"):
            for x, v in zip(np.arange(4) + (i - 2.5) * w, m):
                ax.text(x, v + 2, f"{v:.0f}", ha="center", fontsize=8, color=BLUE)
    ax.set_xticks(np.arange(4)); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Attack flows still detected (%)"); ax.set_ylim(0, 108)
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_robust_detection.png"), dpi=200); plt.close(fig)


def fig_sweep(runs):
    bud = list(runs[0]["sweep"]["TRACE (proposed)"].keys())
    x = [float(b) for b in bud]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    shades = {"Baseline MLP": "#6b7886", "PGD-AT": "#8a95a2", "Feature squeezing": "#aab3bd", "GBT": "#c3c9d0"}
    for s in SWEEP:
        mv = [arr(runs, lambda r: r["sweep"][s][b]) for b in bud]
        m, e = map(np.array, zip(*mv))
        col = BLUE if s.startswith("TRACE") else shades[s]
        ax.plot(x, m, marker="o", ms=4, color=col, lw=2.2 if s.startswith("TRACE") else 1.4, label=s)
        ax.fill_between(x, m - e, m + e, color=col, alpha=0.15, lw=0)
    ax.axvline(2.0, color="#555", ls=":", lw=1)
    ax.text(2.05, 8, "largest budget seen\nin CAT training", fontsize=8, color="#555")
    ax.set_xscale("log", base=2); ax.set_xticks(x); ax.set_xticklabels([f"×{b:g}" for b in x])
    ax.set_xlabel("Attacker budget (max. extra packets / bytes / duration, as a multiple of the original)")
    ax.set_ylabel("Attack flows still detected (%)"); ax.set_ylim(0, 105)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_budget_sweep.png"), dpi=200); plt.close(fig)


def fig_tradeoff(runs):
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    offs = {"Baseline MLP": (-8, 10, "right"), "Feature squeezing": (8, 10, "left"), "GBT": (-8, -14, "right"),
            "PGD-AT": (-8, 10, "right"), "TRACE (proposed)": (8, -14, "left"), "Feature removal (all controllable)": (8, 6, "left")}
    for s in MAIN:
        fx = arr(runs, lambda r: r["clean"][s]["fpr"])
        ry = arr(runs, lambda r: r["attack"][s]["TS-RS (black-box)"]["robust_dr"])
        col = BLUE if s.startswith("TRACE") else GREY
        ax.errorbar(fx[0], ry[0], xerr=fx[1], yerr=ry[1], fmt="o", color=col, ms=6, capsize=2)
        dx, dy, ha = offs[s]
        ax.annotate(SHORT.get(s, s), (fx[0], ry[0]), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=8.5,
                    color=BLUE if s.startswith("TRACE") else "#333")
    ax.set_xlabel("False-positive rate on clean test traffic (%), lower is better")
    ax.set_ylabel("Detected under black-box\ntraffic-space attack (%)")
    ax.set_ylim(0, 105); ax.set_xlim(20, 47)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_tradeoff.png"), dpi=200); plt.close(fig)


def fig_components(runs):
    atks = [("Clean (no attack)", "No attack"), ("TS-PGD (no TTL)", "Padding + packets + delay"),
            ("TS-PGD", "... + TTL change")]
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    w = 0.26
    shades = ["#c9cfd6", "#8a95a2", "#4f5a66"]
    for j, (a, lab) in enumerate(atks):
        m, e = zip(*[arr(runs, lambda r: r["attack"][s][a]["robust_dr"]) for s in MAIN])
        cols = [BLUE if (s.startswith("TRACE") and j == 2) else shades[j] for s in MAIN]
        ax.bar(np.arange(len(MAIN)) + (j - 1) * w, m, w, yerr=e, capsize=2, color=cols, label=lab, edgecolor="white")
        if j == 2:
            for x, v in zip(np.arange(len(MAIN)) + w, m):
                ax.text(x, 4, f"{v:.0f}%", ha="center", fontsize=8.5, color="white", fontweight="bold")
    ax.set_xticks(np.arange(len(MAIN))); ax.set_xticklabels([SHORT.get(m, m) for m in MAIN], fontsize=9)
    ax.set_ylabel("Attack flows still detected (%)"); ax.set_ylim(0, 110)
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_attack_components.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    runs = load()
    t = tables(runs)
    for k, df in t.items():
        print(f"\n== {k}\n{df.to_string(index=False)}")
    fig_robust(runs); fig_sweep(runs); fig_tradeoff(runs); fig_components(runs)
    print("\nfigures written to", FIG)
