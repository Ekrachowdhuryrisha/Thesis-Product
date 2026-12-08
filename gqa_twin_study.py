"""
GQA-Net twin study: hybrid quantum-classical vs parameter-matched classical twin,
compared on performance AND on explanations in the original clinical features.

Dataset: fedesoriano "Heart Failure Prediction" (heart.csv, 918 rows, 11 features + HeartDisease).

Architecture (GQA-Net = Group-Qubit Attention Network)
  1. Feature attention over the 11 ORIGINAL clinical features (no PCA).
  2. Clinical-group projection: one angle per clinical group -> one qubit per group
       q0 Demographics      : Age, Sex
       q1 Symptoms          : ChestPainType
       q2 Metabolic / BP    : RestingBP, Cholesterol (+missing flag), FastingBS
       q3 Resting ECG       : RestingECG
       q4 Exercise test     : MaxHR, ExerciseAngina, Oldpeak, ST_Slope
  3. Middle block
       hybrid        : 5-qubit data re-uploading circuit, L layers, Rot + ring CNOT,
                       readout <Z_i> and <Z_i Z_i+1>  (10 outputs in [-1, 1])
       hybrid_noent  : same circuit without CNOTs (tests whether entanglement matters)
       twin          : classical MLP 5 -> h -> 10 with tanh output, h chosen so the
                       trainable parameter count matches the circuit as closely as possible
  4. Linear head -> logit.
Everything except the middle block is identical across variants, so differences in
scores or explanations are attributable to the middle block.

Protocol
  - Deduplication check, zero-cholesterol / zero-BP treated as missing.
  - Repeated stratified K-fold; ALL preprocessing fitted on the training fold only.
  - Several seeds per fold (for explanation stability).
  - Metrics: AUROC, AUPRC, accuracy, Brier score, ECE.
  - Explanations: Integrated Gradients per original feature (one-hot columns summed),
    optional KernelSHAP; attention weights for the attention-based variants.
  - Explanation comparison: hybrid vs twin rank agreement (Spearman, Kendall, top-3 Jaccard),
    attention-vs-IG agreement, deletion faithfulness (top-k vs random-k),
    stability across seeds (mean pairwise Kendall tau).
  - Group consistency: importance of each clinical group (= qubit) measured three ways:
    (a) attention summed per group, (b) |IG| summed per group, (c) AUROC drop when that
    qubit's input angle is replaced by its training-mean angle; pairwise rank agreement
    and top-1 match between the three (saved to group_consistency.csv).
  - Wilcoxon signed-rank tests across folds x seeds.

Usage
  python gqa_twin_study.py --csv heart.csv                 # full run
  python gqa_twin_study.py --csv heart.csv --fast          # quick smoke test
  python gqa_twin_study.py --csv heart.csv --shap          # also KernelSHAP (slow)
  python gqa_twin_study.py --csv heart.csv --out results --report_only   # rebuild report.pdf only
Outputs (in --out): performance.csv, importance.csv, faithfulness.csv, group_consistency.csv,
  predictions.csv, local_attributions.csv (per-patient explanations), circuit_*.json, run_info.json,
  summary.json, xai_findings.md (plain-language explanation of the results), report.pdf, and
  figures/ (every report page as a PNG, plus circuit_*.txt text drawings).
Requires: pennylane, torch, scikit-learn, scipy, pandas, numpy, matplotlib (shap only with --shap)
"""

import argparse
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn
from scipy.stats import kendalltau, spearmanr, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             brier_score_loss, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

# ----------------------------------------------------------------------------
# Data schema
# ----------------------------------------------------------------------------
TARGET = "HeartDisease"
NUMERIC = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
BINARY = {"Sex": "M", "FastingBS": 1, "ExerciseAngina": "Y"}  # value mapped to 1
CATEGORICAL = {
    "ChestPainType": ["ASY", "ATA", "NAP", "TA"],
    "RestingECG": ["Normal", "ST", "LVH"],
    "ST_Slope": ["Up", "Flat", "Down"],
}
FEATURES = ["Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol", "FastingBS",
            "RestingECG", "MaxHR", "ExerciseAngina", "Oldpeak", "ST_Slope"]
GROUPS = {
    "Demographics": ["Age", "Sex"],
    "Symptoms": ["ChestPainType"],
    "Metabolic_BP": ["RestingBP", "Cholesterol", "FastingBS"],
    "Resting_ECG": ["RestingECG"],
    "Exercise_test": ["MaxHR", "ExerciseAngina", "Oldpeak", "ST_Slope"],
}
N_QUBITS = len(GROUPS)


def load_data(path):
    df = pd.read_csv(path)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Columns missing from {path}: {missing}")
    n_raw = len(df)
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[data] rows={n_raw}  exact duplicates={n_dup}  rows after dedup={len(df)}")
    print(f"[data] Cholesterol==0: {(df['Cholesterol'] == 0).sum()}  "
          f"RestingBP==0: {(df['RestingBP'] == 0).sum()}  (treated as missing)")
    print(f"[data] class balance: {df[TARGET].value_counts().to_dict()}")
    load_data.info = {"file": os.path.basename(path), "rows_raw": n_raw, "duplicates": n_dup,
                      "rows": len(df), "chol_zero": int((df["Cholesterol"] == 0).sum()),
                      "bp_zero": int((df["RestingBP"] == 0).sum()),
                      "class_balance": {str(k): int(v) for k, v in df[TARGET].value_counts().items()}}
    return df


class Preprocessor:
    """Fitted on the training fold only. Produces a column matrix plus the
    column -> original-feature map used to aggregate attributions."""

    def fit(self, df):
        d = df.copy()
        d.loc[d["Cholesterol"] == 0, "Cholesterol"] = np.nan
        d.loc[d["RestingBP"] == 0, "RestingBP"] = np.nan
        self.medians = d[NUMERIC].median()
        d[NUMERIC] = d[NUMERIC].fillna(self.medians)
        self.mean = d[NUMERIC].mean()
        self.std = d[NUMERIC].std().replace(0, 1.0)
        cols, owner = [], []
        for f in FEATURES:
            if f in NUMERIC:
                cols.append(f); owner.append(f)
                if f == "Cholesterol":
                    cols.append("Chol_missing"); owner.append(f)
            elif f in BINARY:
                cols.append(f); owner.append(f)
            else:
                for c in CATEGORICAL[f]:
                    cols.append(f"{f}={c}"); owner.append(f)
        self.columns, self.owner = cols, owner
        self.col_feature_idx = np.array([FEATURES.index(o) for o in owner])
        return self

    def transform(self, df):
        d = df.copy()
        chol_missing = (d["Cholesterol"] == 0).astype(float)
        d.loc[d["Cholesterol"] == 0, "Cholesterol"] = np.nan
        d.loc[d["RestingBP"] == 0, "RestingBP"] = np.nan
        d[NUMERIC] = d[NUMERIC].fillna(self.medians)
        out = {}
        for f in FEATURES:
            if f in NUMERIC:
                out[f] = (d[f] - self.mean[f]) / self.std[f]
                if f == "Cholesterol":
                    out["Chol_missing"] = chol_missing
            elif f in BINARY:
                out[f] = (d[f] == BINARY[f]).astype(float)
            else:
                for c in CATEGORICAL[f]:
                    out[f"{f}={c}"] = (d[f] == c).astype(float)
        X = pd.DataFrame(out)[self.columns].to_numpy(dtype=np.float32)
        return X


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def make_qlayer(n_layers, entangle):
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        for l in range(n_layers):
            for q in range(N_QUBITS):                      # data re-uploading
                qml.RY(inputs[..., q], wires=q)
            for q in range(N_QUBITS):
                qml.Rot(weights[l, q, 0], weights[l, q, 1], weights[l, q, 2], wires=q)
            if entangle:
                for q in range(N_QUBITS):
                    qml.CNOT(wires=[q, (q + 1) % N_QUBITS])
        z = [qml.expval(qml.PauliZ(q)) for q in range(N_QUBITS)]
        zz = [qml.expval(qml.PauliZ(q) @ qml.PauliZ((q + 1) % N_QUBITS)) for q in range(N_QUBITS)]
        return z + zz

    return qml.qnn.TorchLayer(circuit, {"weights": (n_layers, N_QUBITS, 3)})


def matched_hidden(target_params, d_in=N_QUBITS, d_out=2 * N_QUBITS):
    """Hidden width h for MLP d_in -> h -> d_out whose parameter count is closest."""
    best = min(range(1, 64), key=lambda h: abs((d_in * h + h + h * d_out + d_out) - target_params))
    return best, d_in * best + best + best * d_out + d_out


class GQANet(nn.Module):
    def __init__(self, n_cols, col_feature_idx, col_group_idx, middle="hybrid",
                 n_layers=3, attention=True, bound_angles=False):
        super().__init__()
        self.n_features = len(FEATURES)
        self.attention = attention
        self.bound_angles = bound_angles
        self.register_buffer("col_feat", torch.tensor(col_feature_idx, dtype=torch.long))
        mask = torch.zeros(N_QUBITS, n_cols)
        mask[torch.tensor(col_group_idx), torch.arange(n_cols)] = 1.0
        self.register_buffer("group_mask", mask)
        if attention:
            self.att = nn.Sequential(nn.Linear(n_cols, 16), nn.Tanh(), nn.Linear(16, self.n_features))
        self.proj_w = nn.Parameter(torch.randn(N_QUBITS, n_cols) * 0.3)
        self.proj_b = nn.Parameter(torch.zeros(N_QUBITS))
        q_params = n_layers * N_QUBITS * 3
        if middle in ("hybrid", "hybrid_noent"):
            self.middle = make_qlayer(n_layers, entangle=(middle == "hybrid"))
            self.middle_params = q_params
        elif middle == "twin":
            h, p = matched_hidden(q_params)
            self.middle = nn.Sequential(nn.Linear(N_QUBITS, h), nn.Tanh(),
                                        nn.Linear(h, 2 * N_QUBITS), nn.Tanh())
            self.middle_params = p
        else:
            raise ValueError(middle)
        self.head = nn.Linear(2 * N_QUBITS, 1)

    def feature_attention(self, x):
        if not self.attention:
            return torch.full((x.shape[0], self.n_features), 1.0 / self.n_features, device=x.device)
        return torch.softmax(self.att(x), dim=-1)

    def group_angles(self, x):
        """Per-group angles fed to the middle block (one per qubit / group unit)."""
        a = self.feature_attention(x)                          # (B, 11)
        col_w = a[:, self.col_feat] * self.n_features          # mean weight 1
        xa = x * col_w
        angles = xa @ (self.proj_w * self.group_mask).T + self.proj_b   # (B, 5)
        if self.bound_angles:
            angles = np.pi * torch.tanh(angles)
        return angles, a

    def forward(self, x, return_attention=False, ablate_group=None, fill_value=None):
        """ablate_group: index of a qubit / group unit whose input angle is replaced by
        fill_value (the training-mean angle), i.e. that qubit's input is switched off."""
        angles, a = self.group_angles(x)
        if ablate_group is not None:
            angles = angles.clone()
            angles[:, ablate_group] = fill_value
        m = self.middle(angles).to(x.dtype)
        logit = self.head(m).squeeze(-1)
        return (logit, a) if return_attention else logit


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------
# Training and metrics
# ----------------------------------------------------------------------------
def ece_score(y, p, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def metrics(y, p):
    return {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
            "acc": accuracy_score(y, (p >= 0.5).astype(int)),
            "brier": brier_score_loss(y, p), "ece": ece_score(y, p)}


def predict(model, X, batch=256):
    model.eval()
    with torch.no_grad():
        out = [torch.sigmoid(model(torch.tensor(X[i:i + batch]))) for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()


def train_model(model, X, y, seed, epochs, lr, batch, val_frac=0.15):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=val_frac, stratify=y, random_state=seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
        val_auc = roc_auc_score(yva, predict(model, Xva))
        if val_auc > best:
            best = val_auc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


# ----------------------------------------------------------------------------
# Explanations
# ----------------------------------------------------------------------------
def integrated_gradients(model, X, baseline, col_feat, steps=32, return_cols=False):
    """IG in column space, summed to the 11 original features. Returns (N, 11)
    (and the column-level (N, n_cols) attributions when return_cols=True)."""
    model.eval()
    x = torch.tensor(X)
    b = torch.tensor(baseline).expand_as(x)
    total = torch.zeros_like(x)
    for alpha in torch.linspace(1.0 / steps, 1.0, steps):
        xs = (b + alpha * (x - b)).clone().requires_grad_(True)
        out = model(xs).sum()
        g, = torch.autograd.grad(out, xs)
        total += g
    ig_cols = ((x - b) * total / steps).detach().numpy()
    ig = np.zeros((len(X), len(FEATURES)))
    for c, f in enumerate(col_feat):
        ig[:, f] += ig_cols[:, c]
    return (ig, ig_cols) if return_cols else ig


def kernel_shap(model, Xbg, Xexp, col_feat, nsamples=200):
    import shap
    f = lambda Z: predict(model, Z.astype(np.float32))
    bg = shap.kmeans(Xbg, 20)
    sv = shap.KernelExplainer(f, bg).shap_values(Xexp, nsamples=nsamples, silent=True)
    out = np.zeros((len(Xexp), len(FEATURES)))
    for c, fi in enumerate(col_feat):
        out[:, fi] += sv[:, c]
    return out


def mean_attention(model, X):
    model.eval()
    with torch.no_grad():
        _, a = model(torch.tensor(X), return_attention=True)
    return a.numpy().mean(0)


def deletion_curve(model, X, y, attr, baseline, col_feat, ks=(1, 2, 3, 4, 5), n_random=5, seed=0):
    """AUROC after replacing each sample's top-k features (by |attr|) with the baseline,
    versus replacing k random features. Bigger drop for top-k = more faithful."""
    rng = np.random.default_rng(seed)
    base_auc = roc_auc_score(y, predict(model, X))
    order = np.argsort(-np.abs(attr), axis=1)
    res = {}
    for k in ks:
        Xt = X.copy()
        for i in range(len(X)):
            cols = np.isin(col_feat, order[i, :k])
            Xt[i, cols] = baseline[cols]
        top = base_auc - roc_auc_score(y, predict(model, Xt))
        rnd = []
        for _ in range(n_random):
            Xr = X.copy()
            for i in range(len(X)):
                cols = np.isin(col_feat, rng.choice(len(FEATURES), k, replace=False))
                Xr[i, cols] = baseline[cols]
            rnd.append(base_auc - roc_auc_score(y, predict(model, Xr)))
        res[k] = (top, float(np.mean(rnd)))
    return res


GROUP_NAMES = list(GROUPS.keys())
FEATURE_GROUP = np.array([next(gi for gi, fs in enumerate(GROUPS.values()) if f in fs) for f in FEATURES])


def to_groups(feature_vec):
    """Sum an 11-feature vector into the 5 clinical groups."""
    out = np.zeros(N_QUBITS)
    for fi, g in enumerate(FEATURE_GROUP):
        out[g] += feature_vec[fi]
    return out


def group_consistency(model, Xtr, Xte, yte, ig, attention_on):
    """Group importance measured three independent ways:
       (1) attention weights summed per group,
       (2) |integrated gradients| summed per group,
       (3) AUROC drop when one qubit's input angle is replaced by its training mean.
    Returns the three normalised 5-vectors and their pairwise rank agreement."""
    model.eval()
    with torch.no_grad():
        train_angles, _ = model.group_angles(torch.tensor(Xtr))
        fill = train_angles.mean(0)
        base_auc = roc_auc_score(yte, predict(model, Xte))
        drops = np.zeros(N_QUBITS)
        xt = torch.tensor(Xte)
        for g in range(N_QUBITS):
            p = torch.sigmoid(model(xt, ablate_group=g, fill_value=fill[g])).numpy()
            drops[g] = base_auc - roc_auc_score(yte, p)
    abl = np.clip(drops, 0, None)
    abl = abl / (abl.sum() + 1e-12)
    ig_g = to_groups(np.abs(ig).mean(0)); ig_g = ig_g / (ig_g.sum() + 1e-12)
    att_g = to_groups(mean_attention(model, Xte)) if attention_on else np.full(N_QUBITS, np.nan)

    def agree(a, b):
        if np.isnan(a).any() or np.isnan(b).any() or np.std(a) == 0 or np.std(b) == 0:
            return np.nan, np.nan, np.nan
        return spearmanr(a, b)[0], kendalltau(a, b)[0], float(np.argmax(a) == np.argmax(b))

    res = {}
    for name, (a, b) in {"att_vs_ig": (att_g, ig_g), "att_vs_ablation": (att_g, abl),
                         "ig_vs_ablation": (ig_g, abl)}.items():
        s, k, t1 = agree(a, b)
        res.update({f"{name}_spearman": s, f"{name}_kendall": k, f"{name}_top1_match": t1})
    for g, gname in enumerate(GROUP_NAMES):
        res[f"ATT_{gname}"] = att_g[g]
        res[f"IG_{gname}"] = ig_g[g]
        res[f"ABL_{gname}"] = abl[g]
        res[f"ABL_raw_auroc_drop_{gname}"] = drops[g]
    return res


def jaccard_topk(a, b, k=3):
    A, B = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
    return len(A & B) / len(A | B)


# ----------------------------------------------------------------------------
# PDF report
# ----------------------------------------------------------------------------
NEURAL = ["hybrid", "hybrid_noent", "twin"]
ALL_MODELS = NEURAL + ["logreg", "random_forest"]
LABEL = {"hybrid": "Hybrid (quantum)", "hybrid_noent": "Hybrid, no entanglement",
         "twin": "Classical twin", "logreg": "Logistic regression", "random_forest": "Random forest"}
# Validated categorical slots (blue, orange, aqua); classical references in neutral grays.
COLOR = {"hybrid": "#257de0", "hybrid_noent": "#f47230", "twin": "#00b894",
         "logreg": "#8c8c8c", "random_forest": "#b3b3b3"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
        "figure.facecolor": "white", "savefig.facecolor": "white"})


def _page(pdf, fig, note=None):
    if note:
        fig.text(0.06, 0.025, note, fontsize=8.5, color=INK2, wrap=True)
    pdf.savefig(fig)
    import matplotlib.pyplot as plt
    plt.close(fig)


def _dot_panel(ax, perf, metric, models, title, lower_better=False):
    """Every fold x seed run as a dot, mean ± SD as a bar-free error mark."""
    rng = np.random.default_rng(0)
    for i, m in enumerate(models):
        vals = perf.loc[perf.variant == m, metric].dropna().to_numpy()
        if len(vals) == 0:
            continue
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, s=22, color=COLOR[m],
                   alpha=0.55, edgecolor="white", linewidth=0.6, zorder=3)
        ax.errorbar(i + 0.28, vals.mean(), yerr=vals.std(), fmt="o", color=INK, ms=6,
                    capsize=4, lw=1.5, zorder=4)
        ax.text(i + 0.36, vals.mean(), f"{vals.mean():.3f}", va="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(models)))
    import textwrap
    ax.set_xticklabels([textwrap.fill(LABEL[m], 12) for m in models], fontsize=8)
    ax.set_xlim(-0.5, len(models) - 0.2)
    ax.set_title(title + ("  (lower is better)" if lower_better else ""), loc="left")


# ----------------------------------------------------------------------------
# Circuit snapshot and drawings
# ----------------------------------------------------------------------------
def save_circuit_snapshot(model, Xte, yte, p, raw_df, variant, args):
    """Store the trained circuit weights and the input angles of one example patient
    (fold 0, seed 0) so the report can draw the circuit with real numbers."""
    model.eval()
    with torch.no_grad():
        angles, _ = model.group_angles(torch.tensor(Xte))
    i = int(np.argmax(p * (yte == 1))) if (yte == 1).any() else 0
    w = model.middle.weights.detach().numpy() if hasattr(model.middle, "weights") else None
    snap = {"variant": variant, "layers": args.layers, "entangle": variant == "hybrid",
            "weights": None if w is None else w.tolist(),
            "example_angles": angles[i].numpy().tolist(),
            "example_patient": {k: (v.item() if hasattr(v, "item") else v)
                                for k, v in raw_df.iloc[i][FEATURES + [TARGET]].items()},
            "example_risk": float(p[i])}
    with open(f"{args.out}/circuit_{variant}.json", "w") as fh:
        json.dump(snap, fh, indent=2, default=str)


def draw_circuit(n_layers, entangle, weights=None, angles=None, decimals=None, title=""):
    """Draw the re-uploading circuit with one labelled wire per clinical group."""
    import matplotlib.pyplot as plt
    wires = [f"q{i}: {g.replace('_', ' ')}" for i, g in enumerate(GROUP_NAMES)]
    dev = qml.device("default.qubit", wires=wires)
    if weights is None:
        weights = np.zeros((n_layers, N_QUBITS, 3))
    if angles is None:
        angles = np.zeros(N_QUBITS)
    weights, angles = np.asarray(weights, float), np.asarray(angles, float)

    @qml.qnode(dev)
    def circ(a, w):
        for l in range(n_layers):
            for q in range(N_QUBITS):
                qml.RY(a[q], wires=wires[q])
            for q in range(N_QUBITS):
                qml.Rot(w[l, q, 0], w[l, q, 1], w[l, q, 2], wires=wires[q])
            if entangle:
                for q in range(N_QUBITS):
                    qml.CNOT(wires=[wires[q], wires[(q + 1) % N_QUBITS]])
            if l < n_layers - 1:
                qml.Barrier(wires=wires)
        return ([qml.expval(qml.PauliZ(wires[q])) for q in range(N_QUBITS)] +
                [qml.expval(qml.PauliZ(wires[q]) @ qml.PauliZ(wires[(q + 1) % N_QUBITS]))
                 for q in range(N_QUBITS)])

    fig, ax = qml.draw_mpl(circ, decimals=decimals, style="black_white")(angles, weights)
    x0, x1 = ax.get_xlim()
    ax.set_xlim(x0 - 2.2, x1)          # room for the clinical-group wire labels
    w_in, h_in = fig.get_size_inches()
    fig.set_size_inches(max(w_in, 11), max(h_in, 4.5))
    if title:
        fig.suptitle(title, x=0.02, ha="left", fontsize=13, weight="bold")
    text = qml.draw(circ, decimals=decimals)(angles, weights)
    return fig, text


def draw_architecture(params_total=None, middle_params=None, twin_middle=None):
    """Block diagram of GQA-Net and its classical twin."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    def box(x, y, w, h, title, body, edge=INK2, fill="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    linewidth=1.5, edgecolor=edge, facecolor=fill))
        ax.text(x + w / 2, y + h - 3.2, title, ha="center", va="top", fontsize=10, weight="bold")
        ax.text(x + w / 2, y + h - 8.2, body, ha="center", va="top", fontsize=8.2, color=INK, linespacing=1.4)

    def arrow(x0, x1, y):
        ax.annotate("", xy=(x1, y), xytext=(x0, y),
                    arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 1.5})

    y0, h = 52, 34
    box(1, y0, 15, h, "1. Inputs", "11 clinical features\n(19 columns after\none-hot encoding;\nno PCA)")
    box(19.5, y0, 15, h, "2. Feature attention", "small network ->\nsoftmax weight per\nfeature (11)\n\nintrinsic, readable\nexplanation")
    box(38, y0, 15, h, "3. Group projection", "one learned angle per\nclinical group\n\n5 groups -> 5 qubits")
    qtxt = "5 qubits, data\nre-uploading,\nRot + ring CNOT\nx layers"
    if middle_params:
        qtxt += f"\n\n{middle_params} trainable\nparameters"
    box(56.5, y0, 17, h, "4a. Quantum block", qtxt, edge=COLOR["hybrid"], fill="#eef5fd")
    box(77, y0, 9.5, h, "5. Readout", "<Z_i> x5\n<Z_i Z_i+1> x5\n\n10 values\nin [-1, 1]")
    box(89.5, y0, 9.5, h, "6. Head", "linear ->\nheart-disease\nprobability")
    for a, b in [(16.8, 19.2), (35.3, 37.7), (53.8, 56.2), (74.3, 76.7), (87.3, 89.2)]:
        arrow(a, b, y0 + h / 2)
    ttxt = "classical MLP 5 -> h -> 10\n(tanh), same inputs and\noutputs"
    if twin_middle:
        ttxt += f", {twin_middle} parameters"
    box(56.5, 18, 17, 24, "4b. Classical twin", ttxt, edge=COLOR["twin"], fill="#e8f8f4")
    ax.annotate("", xy=(65, 42.5), xytext=(65, 51.5),
                arrowprops={"arrowstyle": "<|-|>", "color": INK2, "lw": 1.2, "ls": "--"})
    ax.text(66, 47, "swapped in for the\nfair comparison", fontsize=8, color=INK2, va="center")
    rows = "\n".join(f"q{i}  {g.replace('_', ' '):<14} {', '.join(fs)}" for i, (g, fs) in enumerate(GROUPS.items()))
    ax.text(1, 40, "Clinical group -> qubit", fontsize=10, weight="bold", va="top")
    ax.text(1, 35, rows, fontsize=8.6, va="top", family="monospace", linespacing=1.6)
    note = "Everything except block 4 is identical in all variants (hybrid, hybrid without entanglement, twin)."
    if params_total:
        note += f" Total trainable parameters: hybrid {params_total}."
    ax.text(1, 4, note, fontsize=8.5, color=INK2)
    fig.suptitle("GQA-Net architecture (Group-Qubit Attention Network)", x=0.06, ha="left",
                 fontsize=15, weight="bold")
    return fig


# ----------------------------------------------------------------------------
# Explanation module: turns the numbers into plain-language findings
# ----------------------------------------------------------------------------
EXPECTED_DIRECTION = {  # established clinical associations with coronary disease
    "Age": "+", "Oldpeak": "+", "MaxHR": "-", "RestingBP": "+", "Cholesterol": "+",
    "Sex": ("M", "+"), "FastingBS": (1, "+"), "ExerciseAngina": ("Y", "+"),
    "ChestPainType": ("ASY", "+"), "ST_Slope": ("Flat", "+"),
}


def _strength(t):
    return "strong" if t >= 0.6 else "moderate" if t >= 0.3 else "weak"


def _fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def feature_directions(local, variant):
    """Direction of each feature's effect from signed per-patient IG."""
    d = local[local.variant == variant]
    out = {}
    for f in FEATURES:
        x, a = d[f"raw_{f}"], d[f"IG_{f}"]
        if f in NUMERIC:
            xx = pd.to_numeric(x, errors="coerce")
            m = xx.notna() & ~((f == "Cholesterol") & (xx == 0))
            rho = spearmanr(xx[m], a[m])[0] if m.sum() > 10 else np.nan
            out[f] = {"type": "numeric", "rho": rho,
                      "text": (f"higher {f} raises predicted risk" if rho > 0.3 else
                               f"higher {f} lowers predicted risk" if rho < -0.3 else
                               f"{f} has no consistent direction") + f" (rank corr. {rho:+.2f})"}
        else:
            means = a.groupby(x.astype(str)).mean().sort_values()
            up, down = means.index[-1], means.index[0]
            out[f] = {"type": "categorical", "means": means.to_dict(),
                      "text": f"{f} = {up} raises predicted risk ({means.iloc[-1]:+.3f}), "
                              f"{f} = {down} lowers it ({means.iloc[0]:+.3f})", "up": up}
    return out


def _plausibility(f, info):
    exp = EXPECTED_DIRECTION.get(f)
    if exp is None:
        return None
    if info["type"] == "numeric":
        if np.isnan(info["rho"]) or abs(info["rho"]) <= 0.3:
            return None
        return (info["rho"] > 0) == (exp == "+")
    cat, _ = exp
    return str(info["up"]) == str(cat)


def _indicator_frame(local_rows):
    cols = {}
    for f in FEATURES:
        x = local_rows[f"raw_{f}"]
        if f in NUMERIC:
            xx = pd.to_numeric(x, errors="coerce")
            if f == "Cholesterol":
                cols["Cholesterol recorded as 0"] = (xx == 0).astype(float)
                xx = xx.where(xx != 0)
            cols[f] = xx
        else:
            for c in sorted(x.astype(str).unique()):
                cols[f"{f} = {c}"] = (x.astype(str) == c).astype(float)
    return pd.DataFrame(cols)


def error_profile(local, variant, seed=0):
    """Standardised differences between misclassified and correctly classified patients."""
    d = local[(local.variant == variant) & (local.seed == seed)].reset_index(drop=True)
    pred = (d.p >= 0.5).astype(int)
    ind = _indicator_frame(d)
    res = {}
    for name, err, ok in [("missed disease (false negatives vs true positives)",
                           (d.y == 1) & (pred == 0), (d.y == 1) & (pred == 1)),
                          ("false alarms (false positives vs true negatives)",
                           (d.y == 0) & (pred == 1), (d.y == 0) & (pred == 0))]:
        if err.sum() < 3 or ok.sum() < 3:
            continue
        a, b = ind[err], ind[ok]
        sd = np.sqrt((a.var() + b.var()) / 2).replace(0, np.nan)
        smd = ((a.mean() - b.mean()) / sd).dropna()
        top = smd.reindex(smd.abs().sort_values(ascending=False).index)[:8]
        res[name] = {"n_err": int(err.sum()), "n_ok": int(ok.sum()), "smd": top,
                     "err_mean": a.mean(), "ok_mean": b.mean()}
    return res


def build_findings(perf, imp, faith, grp, local, info):
    """Rule-based, number-backed plain-language findings. Returns [(heading, [paragraphs])]."""
    out = []
    neural = [m for m in NEURAL if m in set(perf.variant)]
    rargs = info.get("args", {})

    def paired(a, b):
        A = perf[perf.variant == a].sort_values(["fold", "seed"]).auroc.to_numpy()
        B = perf[perf.variant == b].sort_values(["fold", "seed"]).auroc.to_numpy()
        d = A - B
        return d.mean(), (wilcoxon(A, B).pvalue if np.any(d != 0) else 1.0)

    mean_auc = perf.groupby("variant").auroc.mean()
    facts = {}
    # ---- 1. Does the quantum part help?
    paras = []
    if {"hybrid", "twin"} <= set(neural):
        d, p = paired("hybrid", "twin")
        facts["q"] = "better" if (p < 0.05 and d > 0) else "worse" if p < 0.05 else "same"
        verdict = ("The hybrid is significantly better" if (p < 0.05 and d > 0) else
                   "The hybrid is significantly worse" if (p < 0.05 and d < 0) else
                   "There is no evidence that the quantum block changes accuracy")
        paras.append(f"{verdict}: hybrid AUROC {mean_auc['hybrid']:.3f} vs classical twin "
                     f"{mean_auc['twin']:.3f} (mean paired difference {d:+.4f}, {_fmt_p(p)}, "
                     f"{len(perf[perf.variant == 'hybrid'])} paired runs).")
    if {"hybrid", "hybrid_noent"} <= set(neural):
        d, p = paired("hybrid", "hybrid_noent")
        facts["ent"] = p < 0.05
        paras.append(("Removing the entangling gates made no measurable difference" if p >= 0.05 else
                      "Entanglement had a measurable effect") +
                     f" (difference {d:+.4f}, {_fmt_p(p)}), so entanglement is not what drives performance.")
    refs = [r for r in ("logreg", "random_forest") if r in set(perf.variant)]
    if refs and neural:
        best_ref = max(refs, key=lambda r: mean_auc[r])
        R = perf[perf.variant == best_ref].set_index("fold").auroc
        wins = []
        for m in neural:
            M = perf[perf.variant == m].groupby("fold").auroc.mean().reindex(R.index)
            wins.append((m, int((R > M).sum()), wilcoxon(R, M).pvalue if np.any(R != M) else 1.0))
        txt = ", ".join(f"{LABEL[m]} in {w}/{len(R)} folds ({_fmt_p(pv)})" for m, w, pv in wins)
        facts["ref_best"] = all(pv < 0.05 and w > len(R) / 2 for _, w, pv in wins)
        facts["ref_name"] = LABEL[best_ref].lower()
        paras.append(f"{LABEL[best_ref]} (AUROC {mean_auc[best_ref]:.3f}) beat {txt}. "
                     "On this dataset a simple classical model is at least as accurate as every neural variant.")
    out.append(("1. Does the quantum part improve prediction?", paras))

    # ---- 2. What is causing this result?
    paras = []
    hp = perf[perf.variant == "hybrid"]
    if len(hp) and hp.params.notna().any():
        tot, mid = int(hp.params.iloc[0]), int(hp.middle_params.iloc[0])
        paras.append(f"Small share of the model: the quantum block holds {mid} of {tot} trainable parameters "
                     f"({100 * mid / tot:.1f}%). Attention, group projection and head do most of the learning, "
                     "and they are identical in the hybrid and the twin.")
    ig_cols = [f"IG_{f}" for f in FEATURES]
    if {"hybrid", "twin"} <= set(imp.variant):
        H = imp[imp.variant == "hybrid"].sort_values(["fold", "seed"])
        T = imp[imp.variant == "twin"].sort_values(["fold", "seed"])
        rhos = [spearmanr(a, b)[0] for a, b in zip(H[ig_cols].to_numpy(float), T[ig_cols].to_numpy(float))]
        sig = [f for f in FEATURES if wilcoxon(H[f"IG_{f}"], T[f"IG_{f}"]).pvalue < 0.05 / len(FEATURES)]
        paras.append(f"Same decision rule: the hybrid and the twin rank the 11 features similarly "
                     f"(mean Spearman {np.nanmean(rhos):.2f}), and {len(sig)} of 11 features differ significantly "
                     f"in importance after Bonferroni correction" + (f" ({', '.join(sig)})" if sig else "") +
                     ". The quantum block learns essentially the same function as a "
                     f"{int(perf[perf.variant == 'twin'].middle_params.iloc[0]) if 'twin' in set(perf.variant) else ''}"
                     "-parameter classical layer.")
    if refs and neural and mean_auc[refs].max() >= mean_auc[neural].max():
        paras.append("Little room for extra expressivity: logistic regression, a linear model, scores highest. "
                     "This suggests the outcome depends on the features in a largely additive way, so a more "
                     "expressive (quantum or non-linear) block has little to add.")
    sd = {m: perf[perf.variant == m].groupby("fold").auroc.std().mean() for m in neural}
    worst = {m: perf[perf.variant == m].auroc.min() for m in neural}
    if "hybrid" in sd and "twin" in sd:
        paras.append(f"Training stability: across random seeds on the same fold, AUROC varies by "
                     f"{sd['hybrid']:.3f} (SD) for the hybrid vs {sd['twin']:.3f} for the twin; the worst single "
                     f"run was {worst['hybrid']:.3f} vs {worst['twin']:.3f}. "
                     + ("The quantum model is less stable to train." if sd["hybrid"] > 1.15 * sd["twin"]
                        else "Stability is similar."))
    ece = perf.groupby("variant").ece.mean()
    if refs:
        paras.append(f"Calibration: mean calibration error is {ece[neural].min():.3f}-{ece[neural].max():.3f} for "
                     f"the neural variants vs {ece[refs].min():.3f} for the best classical reference, so the neural "
                     "models' probabilities are less reliable as risk estimates.")
    out.append(("2. What is causing these results?", paras))

    # ---- 3. Which clinical factors drive predictions?
    paras = []
    mi = imp[imp.variant.isin(neural)][ig_cols].mean().sort_values(ascending=False)
    top = [c[3:] for c in mi.index[:4]]
    paras.append("Most influential features (share of total attribution, all neural variants): " +
                 ", ".join(f"{c[3:]} {v:.0%}" for c, v in mi.iloc[:5].items()) +
                 f". Least influential: {mi.index[-1][3:]} ({mi.iloc[-1]:.0%}).")
    gcols = [f"IG_{g}" for g in GROUP_NAMES]
    gm = grp[grp.variant.isin(neural)][gcols].mean().sort_values(ascending=False)
    paras.append(f"By clinical group (qubit), the largest share goes to {gm.index[0][3:].replace('_', ' ')}: "
                 + ", ".join(f"{c[3:].replace('_', ' ')} {v:.0%}" for c, v in gm.items()) + ".")
    if local is not None and "hybrid" in set(local.variant):
        dirs = feature_directions(local, "hybrid")
        lines, implaus = [], []
        for f in list(mi.index[:6].str[3:]):
            lines.append(dirs[f]["text"])
            ok = _plausibility(f, dirs[f])
            if ok is False:
                implaus.append(f)
        paras.append("Direction of effect in the hybrid (from signed per-patient attributions): " + "; ".join(lines) + ".")
        facts["plausible"] = not implaus
        paras.append("These directions match established cardiology associations." if not implaus else
                     "Directions that contradict established associations and need checking: " + ", ".join(implaus) + ".")
        flag = local[local.variant == "hybrid"]["IG_Cholesterol_missing_flag"].abs().mean()
        tot_ch = local[local.variant == "hybrid"]["IG_Cholesterol"].abs().mean()
        if tot_ch > 0:
            share = flag / (flag + (local[local.variant == "hybrid"]["IG_Cholesterol"] -
                                    local[local.variant == "hybrid"]["IG_Cholesterol_missing_flag"]).abs().mean())
            paras.append(f"Cholesterol caveat: {info.get('data', {}).get('chol_zero', '?')} patients have cholesterol "
                         f"recorded as 0. About {share:.0%} of cholesterol's attribution comes from the 'recorded as 0' "
                         "flag rather than the measured level, " +
                         ("so much of its importance reflects how the data was recorded, not cholesterol itself."
                          if share > 0.5 else "so most of it reflects the measured level."))
    else:
        paras.append("Re-run the study with this version of the script to add the direction of each feature's "
                     "effect and the cholesterol-flag check (they need local_attributions.csv).")
    facts["top"] = top
    out.append(("3. Which clinical factors drive the predictions?", paras))

    # ---- 4. Can the explanations be trusted?
    paras = []
    f3 = faith[faith.k == 3].groupby("variant")[["auroc_drop_topk", "auroc_drop_randomk"]].mean()
    paras.append("Faithfulness: removing each patient's top-3 features cuts AUROC by " +
                 ", ".join(f"{f3.loc[m, 'auroc_drop_topk']:.3f} ({LABEL[m]})" for m in neural if m in f3.index) +
                 f" vs about {f3.auroc_drop_randomk.mean():.3f} for 3 random features, so the attributions point "
                 "at features the models genuinely use.")
    stab = {}
    for m in neural:
        taus = []
        for f in imp.fold.unique():
            vecs = imp[(imp.variant == m) & (imp.fold == f)][ig_cols].to_numpy(float)
            taus += [kendalltau(a, b)[0] for a, b in itertools.combinations(vecs, 2)]
        stab[m] = np.nanmean(taus)
    paras.append("Stability across seeds (Kendall tau): " + ", ".join(
        f"{LABEL[m]} {stab[m]:.2f} ({_strength(stab[m])})" for m in neural) +
        ". The top features are consistent, but lower-ranked features shuffle between training runs.")
    if "att_vs_ig_spearman" in imp and imp.att_vs_ig_spearman.notna().any():
        av = imp.groupby("variant").att_vs_ig_spearman.mean()
        paras.append("Attention as an explanation: attention weights agree only " + ", ".join(
            f"{_strength(av[m])}ly with the model's actual reliance in the {LABEL[m]} (Spearman {av[m]:.2f})"
            for m in neural if m in av.index) + ". Attention alone should not be presented as the explanation; "
            "use integrated gradients or SHAP, with attention as a secondary view.")
    out.append(("4. Can the explanations be trusted?", paras))

    # ---- 5. Is the circuit's group structure readable?
    paras = []
    k = grp.groupby("variant")[["ig_vs_ablation_kendall", "ig_vs_ablation_top1_match"]].mean()
    paras.append("Agreement between integrated gradients and switching each qubit off (Kendall tau, share of runs "
                 "naming the same top group): " + ", ".join(
                     f"{LABEL[m]} {k.loc[m, 'ig_vs_ablation_kendall']:.2f} / {k.loc[m, 'ig_vs_ablation_top1_match']:.0%}"
                     for m in neural if m in k.index) + ".")
    if {"hybrid", "twin"} <= set(k.index):
        better = k.loc["twin", "ig_vs_ablation_kendall"] > k.loc["hybrid", "ig_vs_ablation_kendall"]
        paras.append(("Mapping one qubit to each clinical group did not make the quantum model easier to read: "
                      "its group importances are less consistent than the twin's." if better else
                      "The quantum model's group importances are at least as consistent as the twin's, so the "
                      "qubit-per-group design gives a readable structure."))
    out.append(("5. Is the qubit-per-group structure readable?", paras))

    # ---- 6. Where do the models fail?
    if local is not None and "hybrid" in set(local.variant):
        paras = []
        for name, r in error_profile(local, "hybrid").items():
            items = []
            for feat, v in r["smd"].iloc[:3].items():
                em, om = r["err_mean"][feat], r["ok_mean"][feat]
                if feat in NUMERIC:
                    items.append(f"{feat} {'higher' if v > 0 else 'lower'} (mean {em:.1f} vs {om:.1f})")
                else:
                    items.append(f"{feat} {'more' if v > 0 else 'less'} common ({em:.0%} vs {om:.0%})")
            paras.append(f"Hybrid, {name}: {r['n_err']} vs {r['n_ok']} patients. Most distinctive: " +
                         "; ".join(items) + ".")
        if "twin" in set(local.variant):
            L0 = local[local.seed == 0]
            err = {m: set(zip(*L0[(L0.variant == m) & ((L0.p >= 0.5).astype(int) != L0.y)][["fold", "row_id"]]
                              .to_numpy().T)) for m in ("hybrid", "twin")}
            inter, union = len(err["hybrid"] & err["twin"]), len(err["hybrid"] | err["twin"])
            if union:
                jac = inter / union
                paras.append(f"The hybrid and the twin misclassify largely the same patients: {inter} shared errors, "
                             f"overlap (Jaccard) {jac:.2f}. " +
                             ("Errors are therefore driven mainly by the patients' data, not by the quantum layer."
                              if jac >= 0.5 else
                              "The two models fail on noticeably different patients, so the layer type does change "
                              "which cases are hard."))
        out.append(("6. Where do the models fail?", paras))

    # ---- Bottom line
    n_rows = info.get("data", {}).get("rows", "?")
    q = facts.get("q", "same")
    bl = [f"On this {n_rows}-patient dataset the quantum block "
          + {"same": "neither helps nor hurts accuracy", "better": "significantly improves accuracy",
             "worse": "significantly reduces accuracy"}[q]
          + " compared with a parameter-matched classical twin"
          + ("" if "ent" not in facts else
             (", and entanglement is not needed" if not facts["ent"] else ", and entanglement has a measurable effect"))
          + "."]
    if facts.get("ref_best"):
        bl.append(f"A plain {facts['ref_name']} is significantly more accurate than every neural variant.")
    bl.append("All models base their predictions mainly on " + ", ".join(facts.get("top", [])) + "."
              + (" Their directions of effect match established cardiology associations."
                 if facts.get("plausible") else ""))
    bl.append("Report this as a careful negative result: the value of the study is the controlled comparison and the "
              "validated explanations, not a quantum accuracy gain." if q == "same" else
              "Check that the difference holds on a second dataset before claiming it.")
    out.append(("Bottom line for the thesis", [" ".join(bl)]))
    if rargs.get("fast"):
        out.insert(0, ("Warning", ["These results come from --fast smoke-test settings and must not be reported."]))
    return out


def findings_pages(findings, title="What the results mean (automated explanation)"):
    """Render findings as text pages; returns a list of figures."""
    import matplotlib.pyplot as plt
    import textwrap
    figs, fig, y = [], None, 0

    def new():
        f = plt.figure(figsize=(11, 8.5))
        f.text(0.06, 0.93, title, fontsize=16, weight="bold")
        return f, 0.88

    fig, y = new()
    for head, paras in findings:
        line_h = 0.0285
        first = line_h * len(textwrap.wrap(paras[0], 115)) if paras else 0
        if y - (0.045 + first) < 0.05:          # keep a heading with its first paragraph
            figs.append(fig); fig, y = new()
        fig.text(0.06, y, head, fontsize=12, weight="bold", va="top"); y -= 0.04
        for p in paras:
            lines = textwrap.wrap(p, 115)
            if y - line_h * len(lines) < 0.05:
                figs.append(fig); fig, y = new()
            fig.text(0.075, y, "\n".join(lines), fontsize=9.5, va="top", linespacing=1.45)
            y -= line_h * len(lines) + 0.012
        y -= 0.015
    figs.append(fig)
    return figs


def _local_pages(local, neural, page, imp):
    """Pages that need per-patient attributions: direction of effects, example patients, errors."""
    import matplotlib.pyplot as plt
    ig_cols = [f"IG_{f}" for f in FEATURES]
    show = [m for m in ("hybrid", "twin") if m in neural]
    L0 = local[local.seed == 0]
    top = imp[imp.variant.isin(neural)][ig_cols].mean().sort_values(ascending=False).index[:6].str[3:]

    # ---- direction of effects
    fig, axs = plt.subplots(2, 3, figsize=(11, 8.5))
    for ax, f in zip(axs.ravel(), top):
        if f in NUMERIC:
            for m in show:
                d = L0[L0.variant == m]
                x = pd.to_numeric(d[f"raw_{f}"], errors="coerce")
                ok = ~((f == "Cholesterol") & (x == 0))
                ax.scatter(x[ok], d[f"IG_{f}"][ok], s=9, alpha=0.35, color=COLOR[m], label=LABEL[m],
                           edgecolor="none")
            ax.set_xlabel(f + (" (zeros excluded)" if f == "Cholesterol" else ""))
        else:
            cats = sorted(L0[f"raw_{f}"].astype(str).unique())
            w = 0.8 / len(show)
            for j, m in enumerate(show):
                d = L0[L0.variant == m]
                mm = d.groupby(d[f"raw_{f}"].astype(str))[f"IG_{f}"].mean().reindex(cats)
                ax.bar(np.arange(len(cats)) + (j - (len(show) - 1) / 2) * w, mm, width=w * 0.9,
                       color=COLOR[m], label=LABEL[m])
            ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats)
            ax.set_xlabel(f)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_title(f, loc="left", fontsize=11)
        ax.set_ylabel("Attribution (+ raises risk)", fontsize=8.5)
    axs[0][0].legend(loc="best", fontsize=8)
    fig.suptitle("Direction of effect: how each of the six most important features moves predicted risk",
                 x=0.06, ha="left", fontsize=13, weight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    page(fig, "14_direction_of_effects", "Signed integrated gradients per patient (seed 0, all test folds). Above "
         "zero = pushes the prediction towards heart disease. Bars = mean attribution per category.")

    # ---- example patients
    H = L0[L0.variant == "hybrid"] if "hybrid" in show else L0[L0.variant == show[0]]
    cases = []
    pos, neg = H[H.y == 1], H[H.y == 0]
    if len(pos):
        cases.append(("Correctly flagged (true positive)", pos.loc[pos.p.idxmax()]))
        cases.append(("Missed disease (false negative)", pos.loc[pos.p.idxmin()]))
    if len(neg):
        cases.append(("False alarm (false positive)", neg.loc[neg.p.idxmax()]))
    fig, axs = plt.subplots(1, len(cases), figsize=(11, 8.5), sharex=True, squeeze=False)
    for ax, (title, r) in zip(axs[0], cases):
        w = 0.8 / len(show)
        for j, m in enumerate(show):
            rr = L0[(L0.variant == m) & (L0.row_id == r.row_id) & (L0.fold == r.fold)]
            if rr.empty:
                continue
            vals = rr.iloc[0][ig_cols].to_numpy(float)
            ax.barh(np.arange(len(FEATURES)) + (j - (len(show) - 1) / 2) * w, vals, height=w * 0.9,
                    color=COLOR[m], label=f"{LABEL[m]} (risk {rr.iloc[0].p:.2f})")
        ax.set_yticks(range(len(FEATURES)))
        ax.set_yticklabels([f"{f} = {r[f'raw_{f}']}" for f in FEATURES], fontsize=8)
        ax.axvline(0, color=INK2, lw=1)
        ax.invert_yaxis()
        ax.set_title(f"{title}\nactual: {'disease' if r.y == 1 else 'no disease'}", loc="left", fontsize=10)
        ax.set_xlabel("Attribution (+ raises risk)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), fontsize=7.5)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Why did the model decide this? Three example patients", x=0.06, ha="left", fontsize=13,
                 weight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    page(fig, "15_patient_explanations", "Each bar shows how much a measurement pushed this patient's predicted "
         "risk up (right) or down (left), relative to an average patient. Hybrid and twin shown side by side.")

    # ---- error profile
    prof = error_profile(local, "hybrid" if "hybrid" in show else show[0])
    if prof:
        fig, axs = plt.subplots(1, len(prof), figsize=(11, 8.5), squeeze=False)
        for ax, (name, r) in zip(axs[0], prof.items()):
            s = r["smd"].iloc[::-1]
            ax.barh(range(len(s)), s.values, color=[COLOR["hybrid"] if v > 0 else "#9dc8f7" for v in s.values])
            ax.set_yticks(range(len(s))); ax.set_yticklabels(s.index, fontsize=8.5)
            ax.axvline(0, color=INK2, lw=1)
            lo, hi = min(s.min(), 0), max(s.max(), 0)
            pad = 0.18 * (hi - lo + 1e-9)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_xlabel("Standardised difference (misclassified minus correct)")
            ax.set_title(f"{name[0].upper() + name[1:]}\n{r['n_err']} vs {r['n_ok']} patients", loc="left",
                         fontsize=10)
            ax.grid(axis="y", visible=False)
            for i, v in enumerate(s.values):
                ax.text(v + (0.03 if v >= 0 else -0.03), i, f"{v:+.2f}", va="center",
                        ha="left" if v >= 0 else "right", fontsize=8)
        fig.suptitle("What do misclassified patients have in common? (hybrid, seed 0)", x=0.06, ha="left",
                     fontsize=13, weight="bold")
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        page(fig, "16_error_profile", "Positive = more common / higher among misclassified patients. Values "
             "above about 0.5 in size are large differences.")


def make_report(outdir):
    """Build report.pdf from the CSVs written by a run (works with --report_only)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    _style()

    perf = pd.read_csv(f"{outdir}/performance.csv")
    imp = pd.read_csv(f"{outdir}/importance.csv")
    faith = pd.read_csv(f"{outdir}/faithfulness.csv")
    grp = pd.read_csv(f"{outdir}/group_consistency.csv")
    preds = pd.read_csv(f"{outdir}/predictions.csv")
    info = json.load(open(f"{outdir}/run_info.json")) if os.path.exists(f"{outdir}/run_info.json") else {}
    local = (pd.read_csv(f"{outdir}/local_attributions.csv")
             if os.path.exists(f"{outdir}/local_attributions.csv") else None)
    figdir = f"{outdir}/figures"
    os.makedirs(figdir, exist_ok=True)
    import glob
    for old in glob.glob(f"{figdir}/02_explanation_*.png"):   # page count can change between builds
        os.remove(old)

    def page(fig, name, note=None):
        """Save the page to the PDF and as a separate PNG image in figures/."""
        if note:
            fig.text(0.06, 0.025, note, fontsize=8.5, color=INK2, wrap=True)
        fig.savefig(f"{figdir}/{name}.png", dpi=200)
        pdf.savefig(fig)
        plt.close(fig)
    data, rargs = info.get("data", {}), info.get("args", {})
    attention_on = not rargs.get("no_attention", False)
    models = [m for m in ALL_MODELS if m in set(perf.variant)]
    neural = [m for m in NEURAL if m in set(perf.variant)]

    def paired(a, b, metric="auroc"):
        A = perf[perf.variant == a].sort_values(["fold", "seed"])[metric].to_numpy()
        B = perf[perf.variant == b].sort_values(["fold", "seed"])[metric].to_numpy()
        d = A - B
        p = wilcoxon(A, B).pvalue if len(d) > 0 and np.any(d != 0) else 1.0
        return d, p

    ig_cols = [f"IG_{f}" for f in FEATURES]
    path = f"{outdir}/report.pdf"
    with PdfPages(path) as pdf:
        # ---------- 1. Title page ----------
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.06, 0.90, "GQA-Net twin study: results report", fontsize=22, weight="bold")
        fig.text(0.06, 0.835, "Hybrid quantum-classical model vs parameter-matched classical twin,\n"
                 "compared on performance and on explanations in the original clinical features",
                 fontsize=11, color=INK2)
        lines = [
            f"Data file: {data.get('file', '?')}   rows read: {data.get('rows_raw', '?')}   "
            f"duplicates removed: {data.get('duplicates', '?')}   rows used: {data.get('rows', '?')}",
            f"Cholesterol = 0 treated as missing: {data.get('chol_zero', '?')} rows   "
            f"RestingBP = 0: {data.get('bp_zero', '?')} rows   class balance: {data.get('class_balance', '?')}",
            f"Protocol: {rargs.get('folds', '?')}-fold stratified CV x {rargs.get('repeats', '?')} repeats x "
            f"{rargs.get('seeds', '?')} seeds   circuit layers: {rargs.get('layers', '?')}   "
            f"epochs: {rargs.get('epochs', '?')}   attention: {'on' if attention_on else 'off'}   "
            f"bounded angles: {rargs.get('bound_angles', False)}",
            f"Runtime: {info.get('runtime_s', '?')} s" + ("   (FAST smoke-test settings - not for reporting)"
                                                          if rargs.get("fast") else ""),
        ]
        for i, t in enumerate(lines):
            fig.text(0.06, 0.79 - i * 0.035, t, fontsize=10)
        # key-numbers table
        rows = []
        for m in models:
            d = perf[perf.variant == m]
            rows.append([LABEL[m], f"{d.auroc.mean():.3f} ± {d.auroc.std():.3f}",
                         f"{d.auprc.mean():.3f}", f"{d.acc.mean():.3f}", f"{d.brier.mean():.3f}",
                         f"{d.ece.mean():.3f}",
                         "-" if pd.isna(d.params).all() else f"{int(d.params.iloc[0])}"])
        ax = fig.add_axes([0.06, 0.36, 0.88, 0.26]); ax.axis("off")
        tb = ax.table(cellText=rows, colLabels=["Model", "AUROC (mean ± SD)", "AUPRC", "Accuracy",
                                                "Brier", "ECE", "Trainable params"],
                      loc="upper left", cellLoc="left", colLoc="left",
                      colWidths=[0.24, 0.16, 0.10, 0.10, 0.10, 0.10, 0.14])
        tb.auto_set_font_size(False); tb.set_fontsize(9.5); tb.scale(1, 1.6)
        for (r, c), cell in tb.get_celld().items():
            cell.set_edgecolor(GRID)
            if r == 0:
                cell.set_text_props(weight="bold")
        tests = []
        for a, b in [("hybrid", "twin"), ("hybrid", "hybrid_noent"), ("hybrid_noent", "twin")]:
            if a in neural and b in neural:
                d, p = paired(a, b)
                tests.append(f"{LABEL[a]} minus {LABEL[b]}: mean AUROC difference {d.mean():+.4f}, "
                             f"Wilcoxon p = {p:.4f}")
        fig.text(0.06, 0.30, "Paired tests (same folds and seeds)", fontsize=12, weight="bold")
        for i, t in enumerate(tests):
            fig.text(0.06, 0.26 - i * 0.03, t, fontsize=10)
        fig.text(0.06, 0.12, "p >= 0.05 means no evidence of a difference, not evidence that the models are "
                 "equal. Report effect size and p together.", fontsize=9, color=INK2)
        page(fig, "01_summary")

        # ---------- 2. Automated explanation of the results ----------
        findings = build_findings(perf, imp, faith, grp, local, info)
        with open(f"{outdir}/xai_findings.md", "w", encoding="utf-8") as fh:
            fh.write("# What the results mean (automated explanation)\n\n")
            for head, paras in findings:
                fh.write(f"## {head}\n\n" + "\n\n".join(paras) + "\n\n")
        for i, f in enumerate(findings_pages(findings)):
            page(f, f"02_explanation_{i + 1}")

        # ---------- 3. Architecture ----------
        hp = perf[perf.variant == "hybrid"]
        tp = perf[perf.variant == "twin"]
        page(draw_architecture(int(hp.params.iloc[0]) if len(hp) else None,
                               int(hp.middle_params.iloc[0]) if len(hp) else None,
                               int(tp.middle_params.iloc[0]) if len(tp) else None), "03_architecture")

        # ---------- 4. Circuit diagrams ----------
        layers = int(rargs.get("layers", 3))
        for v, ent in [("hybrid", True), ("hybrid_noent", False)]:
            snap_path = f"{outdir}/circuit_{v}.json"
            if os.path.exists(snap_path):
                snap = json.load(open(snap_path))
                pt = snap["example_patient"]
                title = (f"{LABEL[v]}: trained circuit (fold 0, seed 0) for one patient, predicted risk "
                         f"{snap['example_risk']:.2f}")
                fig, txt = draw_circuit(snap["layers"], ent, snap["weights"], snap["example_angles"], decimals=2,
                                        title=title)
                note = ("Patient: " + ", ".join(f"{k}={pt[k]}" for k in FEATURES) +
                        ". RY angles = this patient's group inputs; Rot angles = trained weights.")
            else:
                fig, txt = draw_circuit(layers, ent, title=f"{LABEL[v]}: circuit structure ({layers} layers)")
                note = ("RY(x_g): input angle of clinical group g, re-uploaded every layer. Rot: trainable rotation "
                        "(3 parameters). " + ("CNOT ring entangles neighbouring groups." if ent else
                                              "No entangling gates.") + " Barriers separate layers.")
            with open(f"{figdir}/circuit_{v}.txt", "w", encoding="utf-8") as fh:
                fh.write(txt)
            page(fig, f"04_circuit_{v}", note)

        # ---------- 2. Performance ----------
        fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))
        _dot_panel(axs[0, 0], perf, "auroc", models, "AUROC")
        _dot_panel(axs[0, 1], perf, "auprc", models, "AUPRC")
        _dot_panel(axs[1, 0], perf, "brier", models, "Brier score", lower_better=True)
        _dot_panel(axs[1, 1], perf, "ece", models, "Expected calibration error", lower_better=True)
        fig.suptitle("Test-fold performance (dots = individual fold x seed runs; black = mean ± SD)",
                     x=0.06, ha="left", fontsize=13, weight="bold")
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        page(fig, "05_performance", "Logistic regression and random forest are performance references only; they have "
                        "one run per fold.")

        # ---------- 3. Paired differences ----------
        pairs = [(a, b) for a, b in [("hybrid", "twin"), ("hybrid", "hybrid_noent"), ("hybrid_noent", "twin")]
                 if a in neural and b in neural]
        if pairs:
            fig, ax = plt.subplots(figsize=(11, 8.5))
            rng = np.random.default_rng(1)
            for i, (a, b) in enumerate(pairs):
                d, p = paired(a, b)
                ax.scatter(d, i + rng.uniform(-0.12, 0.12, len(d)), s=26, color=COLOR[a], alpha=0.6,
                           edgecolor="white", linewidth=0.6, zorder=3)
                ax.errorbar(d.mean(), i + 0.3, xerr=d.std(), fmt="o", color=INK, ms=6, capsize=4, lw=1.5)
                ax.text(d.mean(), i + 0.42, f"mean {d.mean():+.4f}   p = {p:.4f}", ha="center", fontsize=9)
            ax.axvline(0, color=INK2, lw=1.2, ls="--")
            ax.set_yticks(range(len(pairs)))
            ax.set_yticklabels([f"{LABEL[a]}\nminus {LABEL[b]}" for a, b in pairs])
            ax.set_ylim(-0.6, len(pairs) - 0.3)
            ax.set_xlabel("AUROC difference (positive = first model better)")
            ax.set_title("Does the quantum part change AUROC? Paired differences per fold x seed", loc="left")
            fig.tight_layout(rect=(0, 0.04, 1, 1))
            page(fig, "06_paired_auroc_differences", "Dots right of the dashed line favour the first model. The twin replaces only the "
                            "quantum block, with a matched parameter count.")

        # ---------- 4. Calibration ----------
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.plot([0, 1], [0, 1], color=INK2, lw=1.2, ls="--", label="Perfect calibration")
        bins = np.linspace(0, 1, 11)
        for m in neural:
            d = preds[preds.variant == m]
            idx = np.clip(np.digitize(d.p, bins) - 1, 0, 9)
            mp = [d.p[idx == b].mean() for b in range(10) if (idx == b).sum() >= 5]
            fy = [d.y[idx == b].mean() for b in range(10) if (idx == b).sum() >= 5]
            ax.plot(mp, fy, marker="o", ms=6, color=COLOR[m], label=LABEL[m],
                    markeredgecolor="white", markeredgewidth=1.2)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted probability (bin)"); ax.set_ylabel("Observed share with heart disease")
        ax.set_title("Calibration (reliability diagram, all test folds and seeds pooled)", loc="left")
        ax.legend(loc="upper left")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        page(fig, "07_calibration", "Bins with fewer than 5 predictions are omitted. Points below the diagonal mean the "
                        "model overestimates risk.")

        # ---------- 5. Global feature importance ----------
        order = imp[imp.variant == neural[0]][ig_cols].mean().sort_values().index
        fig, ax = plt.subplots(figsize=(11, 8.5))
        h = 0.8 / len(neural)
        for j, m in enumerate(neural):
            d = imp[imp.variant == m][order]
            y = np.arange(len(order)) + (j - (len(neural) - 1) / 2) * h
            ax.barh(y, d.mean(), height=h * 0.9, xerr=d.std(), color=COLOR[m], label=LABEL[m],
                    error_kw={"elinewidth": 1, "ecolor": INK2, "capsize": 2})
        ax.set_yticks(range(len(order))); ax.set_yticklabels([c[3:] for c in order])
        ax.set_xlabel("Share of total |integrated gradients| (mean ± SD over runs)")
        ax.set_title("Which clinical features each model relies on", loc="left")
        ax.legend(loc="lower right")
        ax.grid(axis="y", visible=False)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        page(fig, "08_feature_importance", "Attributions are computed on the 11 original features (one-hot columns summed back "
                        "to their feature), so they can be read clinically.")

        # ---------- 6. Hybrid vs twin explanation agreement ----------
        if "hybrid" in neural and "twin" in neural:
            H = imp[imp.variant == "hybrid"].sort_values(["fold", "seed"])
            T = imp[imp.variant == "twin"].sort_values(["fold", "seed"])
            ag = []
            for (_, hr), (_, tr) in zip(H.iterrows(), T.iterrows()):
                a, b = hr[ig_cols].to_numpy(float), tr[ig_cols].to_numpy(float)
                ag.append({"Spearman": spearmanr(a, b)[0], "Kendall": kendalltau(a, b)[0],
                           "Top-3 Jaccard": jaccard_topk(a, b)})
            ag = pd.DataFrame(ag)
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 8.5), gridspec_kw={"width_ratios": [1.25, 1]})
            hm, tm = H[ig_cols].mean(), T[ig_cols].mean()
            lim = max(hm.max(), tm.max()) * 1.15
            a1.plot([0, lim], [0, lim], color=INK2, ls="--", lw=1.2)
            a1.scatter(tm, hm, s=60, color=COLOR["hybrid"], edgecolor="white", linewidth=1.5, zorder=3)
            for f in FEATURES:
                a1.annotate(f, (tm[f"IG_{f}"], hm[f"IG_{f}"]), xytext=(5, 4), textcoords="offset points",
                            fontsize=8.5, color=INK)
            a1.set_xlim(0, lim); a1.set_ylim(0, lim)
            a1.set_xlabel("Classical twin: importance share"); a1.set_ylabel("Hybrid: importance share")
            a1.set_title("Mean importance per feature", loc="left")
            rng = np.random.default_rng(2)
            for i, c in enumerate(ag.columns):
                v = ag[c].dropna().to_numpy()
                a2.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=24, color=COLOR["hybrid"], alpha=0.55,
                           edgecolor="white", linewidth=0.6)
                a2.errorbar(i + 0.28, v.mean(), yerr=v.std(), fmt="o", color=INK, ms=6, capsize=4, lw=1.5)
                a2.text(i + 0.36, v.mean(), f"{v.mean():.2f}", va="center", fontsize=8.5)
            a2.set_xticks(range(len(ag.columns))); a2.set_xticklabels(ag.columns)
            a2.set_ylim(-1.05, 1.05); a2.axhline(0, color=INK2, lw=1)
            a2.set_title("Rank agreement per run", loc="left")
            fig.suptitle("Do the hybrid and its classical twin rely on the same features?", x=0.06,
                         ha="left", fontsize=13, weight="bold")
            fig.tight_layout(rect=(0, 0.04, 1, 0.95))
            page(fig, "09_hybrid_vs_twin_explanations", "Left: features on the dashed line are equally important to both models. "
                            "Right: 1 = identical ranking, 0 = unrelated; same fold and seed compared.")

        # ---------- 7. Faithfulness ----------
        fig, axs = plt.subplots(1, len(neural), figsize=(11, 8.5), sharey=True, squeeze=False)
        for ax, m in zip(axs[0], neural):
            d = faith[faith.variant == m].groupby("k")[["auroc_drop_topk", "auroc_drop_randomk"]].mean()
            ax.plot(d.index, d.auroc_drop_topk, marker="o", ms=6, color=COLOR[m], label="Top-k features removed")
            ax.plot(d.index, d.auroc_drop_randomk, marker="o", ms=6, color=INK2, ls="--",
                    label="Random k features removed")
            ax.set_title(LABEL[m], loc="left", fontsize=11)
            ax.set_xlabel("k features replaced by the training mean")
            ax.set_xticks(d.index)
            ax.legend(loc="upper left", fontsize=8.5)
        axs[0][0].set_ylabel("AUROC drop")
        fig.suptitle("Faithfulness: removing the features the explanation ranks highest should hurt most",
                     x=0.06, ha="left", fontsize=13, weight="bold")
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        page(fig, "10_faithfulness", "A wide gap between the solid and dashed lines means the explanation points at features "
                        "the model genuinely uses.")

        # ---------- 8. Stability + attention agreement ----------
        stab = {}
        for m in neural:
            taus = []
            for f in imp.fold.unique():
                vecs = imp[(imp.variant == m) & (imp.fold == f)][ig_cols].to_numpy(float)
                taus += [kendalltau(a, b)[0] for a, b in itertools.combinations(vecs, 2)]
            stab[m] = (np.nanmean(taus) if taus else np.nan, np.nanstd(taus) if taus else np.nan)
        ncol = 2 if attention_on else 1
        fig, axs = plt.subplots(1, ncol, figsize=(11, 8.5), squeeze=False)
        ax = axs[0][0]
        ax.bar(range(len(neural)), [stab[m][0] for m in neural], yerr=[stab[m][1] for m in neural],
               color=[COLOR[m] for m in neural], width=0.55, error_kw={"ecolor": INK2, "capsize": 4})
        for i, m in enumerate(neural):
            ax.text(i, stab[m][0] + np.nan_to_num(stab[m][1]) + 0.03, f"{stab[m][0]:.2f}", ha="center",
                    fontsize=9)
        ax.set_xticks(range(len(neural))); ax.set_xticklabels([LABEL[m] for m in neural], fontsize=8.5)
        ax.set_ylim(-0.1, 1.05); ax.set_ylabel("Mean pairwise Kendall tau across seeds")
        ax.set_title("Explanation stability across seeds", loc="left")
        if attention_on:
            ax = axs[0][1]
            d = imp.groupby("variant")["att_vs_ig_spearman"].agg(["mean", "std"]).reindex(neural)
            ax.bar(range(len(neural)), d["mean"], yerr=d["std"], color=[COLOR[m] for m in neural], width=0.55,
                   error_kw={"ecolor": INK2, "capsize": 4})
            for i, m in enumerate(neural):
                top = d.loc[m, "mean"] + np.nan_to_num(d.loc[m, "std"])
                ax.text(i, top + 0.03, f"{d.loc[m, 'mean']:.2f}", ha="center", fontsize=9)
            ax.axhline(0, color=INK2, lw=1)
            ax.set_xticks(range(len(neural))); ax.set_xticklabels([LABEL[m] for m in neural], fontsize=8.5)
            ax.set_ylim(-1.05, 1.05); ax.set_ylabel("Spearman correlation")
            ax.set_title("Do attention weights agree with integrated gradients?", loc="left")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        page(fig, "11_stability_and_attention", "Stability: 1 = the same feature ranking from every seed. Attention agreement: whether "
                        "attention can be read as an explanation (attention alone is not proof).")

        # ---------- 9. Group importance heatmaps ----------
        methods = ([("ATT", "Attention per group")] if attention_on else []) + \
                  [("IG", "|Integrated gradients| per group"), ("ABL", "AUROC drop, qubit input switched off")]
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("blues", SEQ_BLUES)
        fig, axs = plt.subplots(len(methods), 1, figsize=(11, 8.5), squeeze=False)
        for ax, (code, title) in zip(axs[:, 0], methods):
            M = grp.groupby("variant")[[f"{code}_{g}" for g in GROUP_NAMES]].mean().reindex(neural).to_numpy()
            ax.imshow(M, cmap=cmap, vmin=0, vmax=max(0.01, np.nanmax(M)), aspect="auto")
            for r in range(M.shape[0]):
                for c in range(M.shape[1]):
                    v = M[r, c]
                    ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=9,
                            color="white" if v > 0.6 * np.nanmax(M) else INK)
            ax.set_yticks(range(len(neural))); ax.set_yticklabels([LABEL[m] for m in neural], fontsize=8.5)
            ax.set_xticks(range(N_QUBITS))
            ax.set_xticklabels([f"q{i} {g.replace('_', ' ')}" for i, g in enumerate(GROUP_NAMES)], fontsize=8.5)
            ax.set_title(title, loc="left", fontsize=11)
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
        fig.suptitle("Importance of each clinical group (one qubit each), measured three independent ways",
                     x=0.06, ha="left", fontsize=13, weight="bold")
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        page(fig, "12_group_importance", "Each row is normalised to sum to 1. If the circuit's structure is readable, the three "
                        "panels should rank the groups the same way.")

        # ---------- 10. Group consistency ----------
        pnames = (["att_vs_ig", "att_vs_ablation"] if attention_on else []) + ["ig_vs_ablation"]
        plabel = {"att_vs_ig": "Attention vs IG", "att_vs_ablation": "Attention vs qubit-off",
                  "ig_vs_ablation": "IG vs qubit-off"}
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 8.5))
        w = 0.8 / len(neural)
        for j, m in enumerate(neural):
            d = grp[grp.variant == m]
            x = np.arange(len(pnames)) + (j - (len(neural) - 1) / 2) * w
            a1.bar(x, [d[f"{p}_kendall"].mean() for p in pnames], width=w * 0.9, color=COLOR[m], label=LABEL[m],
                   yerr=[d[f"{p}_kendall"].std() for p in pnames], error_kw={"ecolor": INK2, "capsize": 3})
            a2.bar(x, [d[f"{p}_top1_match"].mean() for p in pnames], width=w * 0.9, color=COLOR[m],
                   label=LABEL[m])
        for ax in (a1, a2):
            ax.set_xticks(range(len(pnames))); ax.set_xticklabels([plabel[p] for p in pnames], fontsize=9)
        a1.axhline(0, color=INK2, lw=1); a1.set_ylim(-1.05, 1.05)
        a1.set_ylabel("Kendall tau over the 5 groups"); a1.set_title("Rank agreement", loc="left")
        a2.set_ylim(0, 1.05); a2.set_ylabel("Share of runs")
        a2.set_title("Same most-important group?", loc="left")
        a2.legend(loc="upper right", fontsize=8.5)
        fig.suptitle("Group consistency: do the three measures of group importance agree?", x=0.06,
                     ha="left", fontsize=13, weight="bold")
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        page(fig, "13_group_consistency", "With only 5 groups, rank correlations are coarse; read them together with the top-1 "
                        "match rate and the heatmaps.")

        if local is not None:
            _local_pages(local, neural, page, imp)
    print(f"[report] wrote {path}")
    return path


# ----------------------------------------------------------------------------
# Main experiment
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--ig_steps", type=int, default=32)
    ap.add_argument("--bound_angles", action="store_true", help="angles = pi*tanh(.) (ablation)")
    ap.add_argument("--no_attention", action="store_true", help="ablation: uniform feature weights")
    ap.add_argument("--shap", action="store_true", help="also compute KernelSHAP on 40 test rows")
    ap.add_argument("--fast", action="store_true", help="tiny run for checking the pipeline")
    ap.add_argument("--out", default="results")
    ap.add_argument("--report_only", action="store_true",
                    help="skip training; rebuild report.pdf from the CSVs already in --out")
    args = ap.parse_args()
    if args.fast:
        args.folds, args.repeats, args.seeds, args.epochs, args.ig_steps = 3, 1, 2, 3, 8

    os.makedirs(args.out, exist_ok=True)
    if args.report_only:
        make_report(args.out)
        return
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    df = load_data(args.csv)
    y_all = df[TARGET].to_numpy()
    variants = ["hybrid", "hybrid_noent", "twin"]

    fold_rows, imp_rows, faith_rows, group_rows, pred_rows, local_rows = [], [], [], [], [], []
    importances = {}  # (variant, fold, seed) -> mean |IG| vector
    cv = RepeatedStratifiedKFold(n_splits=args.folds, n_repeats=args.repeats, random_state=42)
    t0 = time.time()

    for fold, (tr, te) in enumerate(cv.split(df, y_all)):
        prep = Preprocessor().fit(df.iloc[tr])
        Xtr, Xte = prep.transform(df.iloc[tr]), prep.transform(df.iloc[te])
        ytr, yte = y_all[tr], y_all[te]
        col_feat = prep.col_feature_idx
        group_of_feature = {f: gi for gi, fs in enumerate(GROUPS.values()) for f in fs}
        col_group = np.array([group_of_feature[FEATURES[f]] for f in col_feat])
        baseline = Xtr.mean(0).astype(np.float32)

        # classical references (performance only)
        for name, clf in [("logreg", LogisticRegression(max_iter=2000)),
                          ("random_forest", RandomForestClassifier(n_estimators=300, random_state=fold))]:
            p = clf.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
            fold_rows.append({"fold": fold, "seed": -1, "variant": name, "params": np.nan, **metrics(yte, p)})

        for seed in range(args.seeds):
            for v in variants:
                model = GQANet(Xtr.shape[1], col_feat, col_group, middle=v, n_layers=args.layers,
                               attention=not args.no_attention, bound_angles=args.bound_angles)
                model = train_model(model, Xtr, ytr, seed=1000 * fold + seed, epochs=args.epochs,
                                    lr=args.lr, batch=args.batch)
                p = predict(model, Xte)
                pred_rows += [{"fold": fold, "seed": seed, "variant": v, "row_id": int(r), "y": int(a),
                               "p": float(b)} for r, a, b in zip(te, yte, p)]
                fold_rows.append({"fold": fold, "seed": seed, "variant": v,
                                  "params": count_params(model), "middle_params": model.middle_params,
                                  **metrics(yte, p)})
                ig, ig_cols = integrated_gradients(model, Xte, baseline, col_feat, steps=args.ig_steps,
                                                   return_cols=True)
                flag_col = prep.columns.index("Chol_missing")
                raw = df.iloc[te][FEATURES].reset_index(drop=True)
                for i in range(len(te)):
                    local_rows.append({"fold": fold, "seed": seed, "variant": v, "row_id": int(te[i]),
                                       "y": int(yte[i]), "p": float(p[i]),
                                       **{f"raw_{f}": raw.at[i, f] for f in FEATURES},
                                       **{f"IG_{f}": float(ig[i, j]) for j, f in enumerate(FEATURES)},
                                       "IG_Cholesterol_missing_flag": float(ig_cols[i, flag_col])})
                if fold == 0 and seed == 0 and v in ("hybrid", "hybrid_noent"):
                    save_circuit_snapshot(model, Xte, yte, p, df.iloc[te], v, args)
                gimp = np.abs(ig).mean(0)
                gimp = gimp / (gimp.sum() + 1e-12)
                importances[(v, fold, seed)] = gimp
                att = mean_attention(model, Xte)
                row = {"fold": fold, "seed": seed, "variant": v,
                       **{f"IG_{f}": gimp[i] for i, f in enumerate(FEATURES)},
                       **{f"ATT_{f}": att[i] for i, f in enumerate(FEATURES)},
                       "att_vs_ig_spearman": spearmanr(att, gimp)[0] if not args.no_attention else np.nan}
                if args.shap:
                    sub = np.random.default_rng(seed).choice(len(Xte), min(40, len(Xte)), replace=False)
                    sv = np.abs(kernel_shap(model, Xtr, Xte[sub], col_feat)).mean(0)
                    sv = sv / (sv.sum() + 1e-12)
                    row.update({f"SHAP_{f}": sv[i] for i, f in enumerate(FEATURES)})
                    row["shap_vs_ig_spearman"] = spearmanr(sv, gimp)[0]
                imp_rows.append(row)
                group_rows.append({"fold": fold, "seed": seed, "variant": v,
                                   **group_consistency(model, Xtr, Xte, yte, ig,
                                                       attention_on=not args.no_attention)})
                dc = deletion_curve(model, Xte, yte, ig, baseline, col_feat, seed=seed)
                for k, (top, rnd) in dc.items():
                    faith_rows.append({"fold": fold, "seed": seed, "variant": v, "k": k,
                                       "auroc_drop_topk": top, "auroc_drop_randomk": rnd})
        print(f"[fold {fold + 1}/{args.folds * args.repeats}] done  ({time.time() - t0:.0f}s)")

    perf = pd.DataFrame(fold_rows); imp = pd.DataFrame(imp_rows); faith = pd.DataFrame(faith_rows)
    perf.to_csv(f"{args.out}/performance.csv", index=False)
    imp.to_csv(f"{args.out}/importance.csv", index=False)
    faith.to_csv(f"{args.out}/faithfulness.csv", index=False)
    grp = pd.DataFrame(group_rows)
    grp.to_csv(f"{args.out}/group_consistency.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(f"{args.out}/predictions.csv", index=False)
    pd.DataFrame(local_rows).to_csv(f"{args.out}/local_attributions.csv", index=False)
    with open(f"{args.out}/run_info.json", "w") as fh:
        json.dump({"data": load_data.info, "args": vars(args),
                   "runtime_s": round(time.time() - t0)}, fh, indent=2, default=str)

    # ---------------- summaries ----------------
    print("\n=== Performance (mean ± SD over folds x seeds) ===")
    print(perf.groupby("variant")[["auroc", "auprc", "acc", "brier", "ece", "params"]]
          .agg(["mean", "std"]).round(4).to_string())

    def paired(a, b, metric="auroc"):
        A = perf[perf.variant == a].sort_values(["fold", "seed"])[metric].to_numpy()
        B = perf[perf.variant == b].sort_values(["fold", "seed"])[metric].to_numpy()
        d = A - B
        p = wilcoxon(A, B).pvalue if np.any(d != 0) else 1.0
        return d.mean(), p

    stats = {}
    print("\n=== Paired Wilcoxon on AUROC ===")
    for a, b in [("hybrid", "twin"), ("hybrid", "hybrid_noent"), ("hybrid_noent", "twin")]:
        md, p = paired(a, b)
        stats[f"{a}_vs_{b}_auroc"] = {"mean_diff": md, "p": p}
        print(f"{a:>13} - {b:<13} mean diff = {md:+.4f}   p = {p:.4f}")

    print("\n=== Explanation agreement: hybrid vs twin (same fold, same seed) ===")
    agree = []
    for (v, f, s), g in importances.items():
        if v == "hybrid" and ("twin", f, s) in importances:
            t = importances[("twin", f, s)]
            agree.append({"spearman": spearmanr(g, t)[0], "kendall": kendalltau(g, t)[0],
                          "top3_jaccard": jaccard_topk(g, t)})
    agree = pd.DataFrame(agree)
    print(agree.agg(["mean", "std"]).round(3).to_string())

    print("\n=== Explanation stability across seeds (mean pairwise Kendall tau, same fold) ===")
    stab = {}
    for v in variants:
        taus = []
        for f in perf["fold"].unique():
            vecs = [importances[(v, f, s)] for s in range(args.seeds) if (v, f, s) in importances]
            taus += [kendalltau(a, b)[0] for a, b in itertools.combinations(vecs, 2)]
        stab[v] = float(np.nanmean(taus)) if taus else np.nan
        print(f"{v:>13}: {stab[v]:.3f}")

    print("\n=== Faithfulness: AUROC drop when top-k vs random-k features are removed ===")
    print(faith.groupby(["variant", "k"])[["auroc_drop_topk", "auroc_drop_randomk"]]
          .mean().round(4).to_string())

    if not args.no_attention:
        print("\n=== Attention vs IG rank agreement (Spearman) ===")
        print(imp.groupby("variant")["att_vs_ig_spearman"].agg(["mean", "std"]).round(3).to_string())

    print("\n=== Global feature importance (mean normalised |IG|) ===")
    cols = [f"IG_{f}" for f in FEATURES]
    print(imp.groupby("variant")[cols].mean().T.round(3).to_string())

    print("\n=== Group (qubit) importance measured three ways (mean, normalised) ===")
    for method, label in [("ATT", "attention summed per group"), ("IG", "|IG| summed per group"),
                          ("ABL", "AUROC drop when the qubit's input is switched off")]:
        if method == "ATT" and args.no_attention:
            continue
        print(f"-- {label}")
        print(grp.groupby("variant")[[f"{method}_{g}" for g in GROUP_NAMES]].mean()
              .rename(columns=lambda c: c.split("_", 1)[1]).round(3).to_string())

    print("\n=== Group consistency: do the three measures agree? (mean over folds x seeds) ===")
    pairs = ["ig_vs_ablation"] if args.no_attention else ["att_vs_ig", "att_vs_ablation", "ig_vs_ablation"]
    cons_cols = [f"{p}_{m}" for p in pairs for m in ("spearman", "kendall", "top1_match")]
    cons = grp.groupby("variant")[cons_cols].mean().round(3)
    print(cons.T.to_string())
    print("(spearman/kendall = rank agreement of the 5 groups; top1_match = share of runs where "
          "both measures pick the same most important group)")

    with open(f"{args.out}/summary.json", "w") as fh:
        json.dump({"tests": stats, "stability_kendall": stab,
                   "group_consistency": cons.to_dict(),
                   "hybrid_vs_twin_agreement": agree.mean().to_dict(),
                   "args": vars(args)}, fh, indent=2, default=float)
    print(f"\nSaved CSVs and summary.json to ./{args.out}/  (total {time.time() - t0:.0f}s)")
    make_report(args.out)


if __name__ == "__main__":
    main()
