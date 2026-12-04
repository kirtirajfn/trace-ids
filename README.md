# TRACE-IDS

**T**raffic-**R**ealistic **A**dversarially-hardened, **C**onsistency-checked **E**nsemble for network intrusion detection.
Prototype for Group 9, ITS611404/ITS64904 Computer Intrusion Detection (Taylor's University, Sept 2026) —
topic 9, *Adversarial Attacks & Defences in AI Systems*.

TRACE keeps an ML-based network IDS working when an attacker reshapes its own traffic (padding, dummy packets,
delays, a chosen IP TTL) to evade detection. It has three layers:

1. **Flow-consistency gate** – 7 rules from the UNSW-NB15 feature definitions reject records no real flow could produce.
2. **Traffic-space adversarial training (CAT)** of an MLP and a gradient-boosted tree ensemble, using attacks that only make realistic changes.
3. **Score fusion** – average of the two scores, alert above 0.5.

## Quick start

```bash
pip install -r requirements.txt
python demo.py                 # ~3 min: live attack-and-defence demo (use this for the screen recording)
python run_experiments.py      # ~15 min per seed on 2 CPU cores: all defences x all attacks, seeds 0 1 2
python run_feature_removal.py  # extra baseline: drop attacker-controllable features
python verify_adaptive.py      # extra check: exhaustive 189-query grid attack on TRACE
python make_figures.py         # mean ± SD tables (results/*.csv, results/tables.md) and figures/
```

No GPU or deep-learning framework is needed; the neural network is written in NumPy.

## Data

`data/` holds the official UNSW-NB15 partition (Moustafa & Slay, 2015), from the
[InitRoot/UNSW_NB15](https://github.com/InitRoot/UNSW_NB15) mirror. In that mirror the two files are named the wrong
way round; the code picks the 175,341-row file as training and the 82,332-row file as test. Free for academic use
(see the [UNSW-NB15 page](https://research.unsw.edu.au/projects/unsw-nb15-dataset)).

## Layout

| Path | What it does |
| --- | --- |
| `trace_ids/data.py` | Loading, log1p + min-max scaling, one-hot encoding |
| `trace_ids/traffic.py` | Traffic model (attacker actions + sensor feature formulas) and the consistency gate |
| `trace_ids/models.py` | NumPy MLP with backprop, input gradients and Adam |
| `trace_ids/attacks.py` | FS-FGSM, FS-PGD (feature space); TS-PGD, TS-RS (traffic space) |
| `trace_ids/train.py` | Plain training, PGD adversarial training, CAT for the MLP and the GBT |
| `trace_ids/systems.py` | Baseline, PGD-AT, feature squeezing, GBT and TRACE behind one `score()` interface |
| `run_experiments.py` | Main experiment, 3 seeds → `results/seed_*.json` |
| `make_figures.py` | Tables and figures |
| `demo.py` | Narrated demo for screen recording |

## Threat model (short)

The attacker controls only its own packets and may only add to them: extra packets (≥ 40 bytes), padding bytes
(mean packet ≤ 1500 B), extra delay, each up to a budget (default ×1, i.e. at most double), and it may set its IP
TTL to a value genuine hosts use. All dependent features are recomputed, so every adversarial record is valid.

## Headline result (mean ± SD over seeds 0, 1, 2; see results/tables.md)

| System | F1 clean (%) | FPR clean (%) | Detected under traffic-space PGD (%) |
| --- | --- | --- | --- |
| Baseline MLP | 89.1 ± 0.8 | 28.2 ± 2.6 | 40.2 ± 1.4 |
| PGD adversarial training | 85.3 ± 0.0 | 42.2 ± 0.0 | 40.1 ± 3.6 |
| Feature squeezing | 88.8 ± 0.7 | 29.3 ± 2.4 | 40.4 ± 1.3 |
| Feature removal (attacker-controllable features dropped) | 88.3 ± 1.0 | 30.7 ± 3.2 | 98.9 ± 0.5 (but 56.6 ± 0.8 under feature-space PGD) |
| **TRACE** | **89.4 ± 0.9** | **26.9 ± 3.2** | **98.6 ± 0.5** |

## Limits

One dataset (UNSW-NB15, which has known artefacts such as the TTL shortcut); attacks modify flow records, not
replayed pcaps; victim-side features and connection counters are held fixed; three seeds only.
