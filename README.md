<div align="center">

# 🫀 Huawei Finland Tech Arena 2026: Stress Detection

**Classifying a person's state as _Rest_, _Stress_ or _Activity_ from wrist-worn physiological signals**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.31-005CED?logo=onnx&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Model](https://img.shields.io/badge/model-BART-8A2BE2)
![Data license](https://img.shields.io/badge/data-ODC--By-lightgrey)

</div>

---

## 👥 Team

| Name | Affiliation |
|---|---|
| **Rajarshi Ray** | Tampere University, Finland |
| **Yunseon (Sunnie) Lee** | University of Helsinki, Finland |

## 📌 Overview

The task: given raw signals from a wristband (**BVP, IBI, EDA, skin temperature**, no motion data), label every timestamp with one of three states:

| State | Protocol phases |
|---|---|
| 😌 **Rest** | Baseline, Rest |
| 😰 **Stress** | Stroop, TMCT, Real opinion, Opposite opinion, Subtraction |
| 🚴 **Activity** | Warm-up, any `rpm` phase, Sprint, Cooldown |

Phases not listed (e.g. `Undefined`) are not scored. Submissions are graded on **macro-F1 over 10-second windows** (80 points) and on the **execution time of `run()`** (20 points).

## 🧠 Approach

```mermaid
flowchart LR
    A[Raw wrist signals<br/>BVP · EDA · HR · IBI · TEMP] --> B[10 s clock-aligned<br/>windows]
    B --> C[Per-window statistics<br/>mean · std · range · RMSSD …]
    C --> D[Temporal context<br/>rolling means over 3 / 7 / 19 windows]
    D --> E[Recording-relative features<br/>deviation from own median · rank]
    E --> F[BART ensemble<br/>exported to ONNX]
    F --> G[Label per window<br/>→ broadcast to every row]
```

1. **Windowing**: the input is split into the same 10 s windows the scorer uses.
2. **Feature extraction**: fully vectorised NumPy statistics per signal (**130 features**), for example HR mean/std, EDA level and slope, IBI RMSSD, BVP amplitude and missed-beat gaps.
3. **Context**: centred rolling means over neighbouring windows capture slow physiological trends.
4. **Personalisation**: features relative to the recording's own median, 10th percentile and rank remove between-person baseline differences.
5. **Classification**: one ONNX inference call per recording, single-threaded.

The same `extract_features` function is used in training and in the submission, so the two feature sets are always identical.

### 🌳 Bayesian Additive Regression Trees (BART)

The submitted model is a **BART** classifier ([Chipman, George & McCulloch, 2010](https://arxiv.org/abs/0806.3286)), implemented from scratch in [`bart.py`](bart.py):

- **One probit BART per class** (one-vs-rest): `P(y=k | x) = Φ(f₀ + Σⱼ gⱼ(x))`, a sum of 50 small trees.
- **Priors keep each tree weak**: split probability `0.95·(1+d)^-2`, leaf values `μ ~ N(0, (3 / (2√m))²)`.
- **MCMC inference**: Albert–Chib data augmentation plus Bayesian backfitting, with Metropolis–Hastings grow/prune moves.
- **Posterior averaging**: 100 posterior draws × 50 trees × 3 classes = **15,000 trees**.
- **Decision rule**: `argmax Φ(f̄ₖ) / √freqₖ` (sqrt-balanced), which lifts the rare Stress class.
- **Native ONNX export** via `TreeEnsembleRegressor → Erf → ArgMax`, so the grader needs only `onnxruntime`. Missing values go right in both NumPy and ONNX, so no imputer is needed and the ONNX predictions match the Python predictions exactly.

## 📊 Results

5-fold `GroupKFold` cross-validation **by participant** (no person appears in both train and validation):

| Model | CV macro-F1 | Mean `run()` time |
|---|:---:|:---:|
| HistGradientBoosting (`--model=hgb`) | 0.7269 | 50.9 ms |
| BART, 50 trees, balanced rule | 0.6757 | – |
| BART, 50 trees, argmax | 0.6923 | – |
| **BART, 50 trees, sqrt-balanced** ✅ submitted | **0.7047** | **75.4 ms** |
| BART, 200 trees, sqrt-balanced | 0.7212 | slower (not used) |

> The most-used BART features are recording-relative temperature and IBI levels, long-context IBI/HRV and EDA trends.

## 📁 Repository structure

```
├── bart.py                  # BART sampler + ONNX export
├── train.py                 # feature dataset, participant CV, model training & ONNX export
├── evaluate_local.py        # simulates the grader and builds submission.zip
├── project.ipynb            # exploration, baselines (RF, HGB, Naive Bayes) and BART analysis
├── submission/
│   ├── stress_model.py      # ADM_Base implementation: feature extraction + ONNX inference
│   └── stress_model.onnx    # trained model
├── adm_base_class.py        # interface required by the grader
├── data/                    # STRESS / AEROBIC / ANAEROBIC, one Parquet file per participant
├── phases_to_activity.txt   # phase → target-state mapping
├── Data_Dictionary.csv      # signals, sampling rates and units
├── subject-info.csv         # participant demographics
├── data_constraints.txt     # known data issues (early stops, sensor problems)
└── requirements.txt         # evaluation environment
```

## 🚀 Quickstart

```bash
# 1. Environment (Python 3.13)
python -m venv .venv
.venv/Scripts/activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt onnx skl2onnx

# 2. Train: participant CV, then fit on all data and export submission/stress_model.onnx
python train.py                   # BART (default)
python train.py --model=hgb       # HistGradientBoosting alternative
python train.py --no-cv           # skip cross-validation

# 3. Check like the grader does and build submission.zip
python evaluate_local.py
```

`evaluate_local.py` checks that `get_model()` loads, that the output format is correct and that the 10 s window F1 can be computed, and it times `run()`. Its F1 is **in-sample** (optimistic); use the CV score from `train.py` to judge accuracy.

## 📦 Submission

`submission.zip` contains exactly two files:

| File | Purpose |
|---|---|
| `stress_model.py` | `StressModel(ADM_Base)` with `load_model()` / `run()`, plus `get_model()` |
| `stress_model.onnx` | BART ensemble (5.6 MB) |

`run(input)` takes a DataFrame with `BVP, EDA, HR, IBI_dt, IBI_duration, Temperature` and a datetime index. It returns a DataFrame with one `Activity` column (`Rest` / `Stress` / `Activity`) aligned to the input index.

## 📚 Data

35 participants (`Sxx` = first collection stage, `fxx` = second) recorded in three protocols: **STRESS**, **AEROBIC** and **ANAEROBIC**. See [`data_constraints.txt`](data_constraints.txt) for known issues such as incomplete protocols.

The dataset is released under the **ODC Attribution License (ODC-By)**; see [`LICENSE.txt`](LICENSE.txt).
