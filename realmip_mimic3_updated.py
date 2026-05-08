"""
RealMIP Updated Baseline on MIMIC-III
=====================================
Upgrade idea:
  1) clinically plausible imputation penalty
  2) uncertainty estimate via Monte Carlo dropout
    3) explicit time-gap encoding for missingness-aware / irregular-time modeling
  3) same end-to-end diffusion + mortality pipeline as the current baseline

This script is intentionally compact and runnable. It reuses the same MIMIC-III
layout handling as realmip_mimic3.py, but adds an updated idea suitable for a
presentation/demo.
"""

import os
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

# -----------------------------
# CONFIG
# -----------------------------
VITALS_ITEMIDS = {
    211: "heart_rate", 220045: "heart_rate",
    51: "sbp", 442: "sbp", 455: "sbp", 6701: "sbp", 220179: "sbp", 220050: "sbp",
    8368: "dbp", 8440: "dbp", 8441: "dbp", 8555: "dbp", 220180: "dbp", 220051: "dbp",
    456: "mbp", 52: "mbp", 6702: "mbp", 443: "mbp", 220052: "mbp", 220181: "mbp", 225312: "mbp",
    615: "resp_rate", 618: "resp_rate", 220210: "resp_rate", 224690: "resp_rate",
    646: "spo2", 220277: "spo2",
    223761: "temperature", 678: "temperature", 223762: "temperature", 676: "temperature",
    198: "gcs", 220739: "gcs",
}
FEATURE_NAMES = ["heart_rate", "sbp", "dbp", "mbp", "resp_rate", "spo2", "temperature", "gcs"]
BOUNDS = {
    "heart_rate": (10, 300),
    "sbp": (40, 300),
    "dbp": (10, 200),
    "mbp": (20, 250),
    "resp_rate": (1, 80),
    "spo2": (50, 100),
    "temperature": (25, 45),
    "gcs": (3, 15),
}

N_FEATURES = len(FEATURE_NAMES)
MAX_SEQ_LEN = 48
BATCH_SIZE = 64
EPOCHS = 10
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DIFF_STEPS = 30
BETA_START = 1e-4
BETA_END = 0.02
HIDDEN_DIM = 128
DROPOUT = 0.25
MC_SAMPLES = 5


def resolve_table_path(data_dir, table_name):
    direct = os.path.join(data_dir, f"{table_name}.csv")
    nested = os.path.join(direct, f"{table_name}.csv")
    if os.path.isfile(direct):
        return direct
    if os.path.isfile(nested):
        return nested
    raise FileNotFoundError(f"Could not find {table_name}.csv in {data_dir}")


def load_admissions(data_dir):
    adm = pd.read_csv(
        resolve_table_path(data_dir, "ADMISSIONS"),
        usecols=["SUBJECT_ID", "HADM_ID", "ADMITTIME", "DISCHTIME", "HOSPITAL_EXPIRE_FLAG"],
        parse_dates=["ADMITTIME", "DISCHTIME"],
    )
    icu = pd.read_csv(
        resolve_table_path(data_dir, "ICUSTAYS"),
        usecols=["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "INTIME", "OUTTIME", "LOS"],
        parse_dates=["INTIME", "OUTTIME"],
    )
    pat = pd.read_csv(
        resolve_table_path(data_dir, "PATIENTS"),
        usecols=["SUBJECT_ID", "GENDER", "DOB", "DOD"],
        parse_dates=["DOB", "DOD"],
    )

    df = icu.merge(adm[["HADM_ID", "HOSPITAL_EXPIRE_FLAG"]], on="HADM_ID", how="left")
    df = df.merge(pat[["SUBJECT_ID", "DOB"]], on="SUBJECT_ID", how="left")
    df["age"] = (df["INTIME"] - df["DOB"]).dt.days / 365.25
    df = df[(df["age"] >= 18) & (df["age"] <= 120)]
    df = df.sort_values(["HADM_ID", "INTIME"]).drop_duplicates("HADM_ID", keep="first")
    df["los_hours"] = (df["OUTTIME"] - df["INTIME"]).dt.total_seconds() / 3600
    df = df[df["los_hours"] >= 4]
    return df.reset_index(drop=True)


def load_chartevents(data_dir, icustay_ids, intime_map):
    chunks = []
    for chunk in pd.read_csv(
        resolve_table_path(data_dir, "CHARTEVENTS"),
        usecols=["ICUSTAY_ID", "ITEMID", "CHARTTIME", "VALUENUM"],
        parse_dates=["CHARTTIME"],
        chunksize=500000,
        low_memory=False,
    ):
        chunk = chunk[chunk["ICUSTAY_ID"].isin(icustay_ids)]
        chunk = chunk[chunk["ITEMID"].isin(VITALS_ITEMIDS.keys())]
        chunk = chunk.dropna(subset=["VALUENUM", "ICUSTAY_ID"])
        if len(chunk) > 0:
            chunks.append(chunk)

    if not chunks:
        raise ValueError("No CHARTEVENTS found for the selected stays.")

    ce = pd.concat(chunks, ignore_index=True)
    ce["feature"] = ce["ITEMID"].map(VITALS_ITEMIDS)
    intime_series = pd.Series(intime_map)
    ce["ICUSTAY_ID"] = ce["ICUSTAY_ID"].astype(int)
    ce["intime"] = ce["ICUSTAY_ID"].map(intime_series)
    ce = ce.dropna(subset=["intime"])
    ce["hour"] = ((ce["CHARTTIME"] - ce["intime"]).dt.total_seconds() / 3600).astype(int)
    ce = ce[(ce["hour"] >= 0) & (ce["hour"] < MAX_SEQ_LEN)]
    return ce


def build_time_series(ce, icustay_ids):
    feat_idx = {f: i for i, f in enumerate(FEATURE_NAMES)}
    stay_idx = {sid: i for i, sid in enumerate(icustay_ids)}
    X = np.full((len(icustay_ids), MAX_SEQ_LEN, N_FEATURES), np.nan, dtype=np.float32)

    for _, row in ce.iterrows():
        sid = int(row["ICUSTAY_ID"])
        feat = row["feature"]
        hour = int(row["hour"])
        if sid in stay_idx and feat in feat_idx:
            i = stay_idx[sid]
            j = feat_idx[feat]
            val = float(row["VALUENUM"])
            if np.isnan(X[i, hour, j]):
                X[i, hour, j] = val
            else:
                X[i, hour, j] = (X[i, hour, j] + val) / 2.0

    for j, feat in enumerate(FEATURE_NAMES):
        lo, hi = BOUNDS[feat]
        X[:, :, j] = np.clip(X[:, :, j], lo, hi)

    return X


def normalise(X_train, X_val, X_test):
    mean = np.nanmean(X_train.reshape(-1, N_FEATURES), axis=0)
    std = np.nanstd(X_train.reshape(-1, N_FEATURES), axis=0) + 1e-8
    return (X_train - mean) / std, (X_val - mean) / std, (X_test - mean) / std, mean, std


class ICUData(Dataset):
    def __init__(self, X, delta_t, y):
        self.mask = (~np.isnan(X)).astype(np.float32)
        X_filled = np.nan_to_num(X, nan=0.0)
        delta_filled = np.nan_to_num(delta_t, nan=0.0)
        self.X = torch.tensor(X_filled, dtype=torch.float32)
        self.delta_t = torch.tensor(delta_filled, dtype=torch.float32)
        self.mask = torch.tensor(self.mask, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.mask[idx], self.delta_t[idx], self.y[idx]


def make_beta_schedule(steps, beta_start, beta_end):
    return torch.linspace(beta_start, beta_end, steps)


def compute_time_gaps(observed_mask):
    """Compute per-feature time since last observation, then log-scale it."""
    delta = np.zeros_like(observed_mask, dtype=np.float32)
    for i in range(observed_mask.shape[0]):
        running = np.zeros(N_FEATURES, dtype=np.float32)
        for t in range(observed_mask.shape[1]):
            running = running + 1.0
            observed = observed_mask[i, t] > 0
            running[observed] = 0.0
            delta[i, t] = running
    return np.log1p(delta)


class DiffusionImputer(nn.Module):
    def __init__(self, n_features=N_FEATURES, hidden=HIDDEN_DIM):
        super().__init__()
        self.time_embed = nn.Sequential(
            nn.Linear(1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.input_proj = nn.Linear(n_features * 3, hidden)
        enc = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=hidden * 4,
            dropout=0.15,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=2)
        self.output_proj = nn.Linear(hidden, n_features)

    def forward(self, x_noisy, mask, delta_t, t):
        b, T, f = x_noisy.shape
        t_emb = self.time_embed(t.unsqueeze(-1)).unsqueeze(1).expand(-1, T, -1)
        h = torch.cat([x_noisy, mask, delta_t], dim=-1)
        h = self.input_proj(h) + t_emb
        h = self.transformer(h)
        return self.output_proj(h)


class DDPM:
    def __init__(self, model, steps=DIFF_STEPS, beta_start=BETA_START, beta_end=BETA_END):
        self.model = model
        self.steps = steps
        betas = make_beta_schedule(steps, beta_start, beta_end).to(DEVICE)
        alphas = 1.0 - betas
        self.alpha_bar = torch.cumprod(alphas, dim=0)

    def impute(self, x_obs, mask, delta_t):
        self.model.eval()
        x = torch.randn_like(x_obs)
        with torch.no_grad():
            for t_idx in reversed(range(self.steps)):
                t = torch.full((x_obs.size(0),), t_idx / self.steps, device=DEVICE)
                x_cond = mask * x_obs + (1 - mask) * x
                eps_pred = self.model(x_cond, mask, delta_t, t)
                ab = self.alpha_bar[t_idx]
                ab_prev = self.alpha_bar[t_idx - 1] if t_idx > 0 else torch.tensor(1.0, device=DEVICE)
                x0_pred = (x - torch.sqrt(1 - ab) * eps_pred) / (torch.sqrt(ab) + 1e-8)
                x0_pred = torch.clamp(x0_pred, -3, 3)
                if t_idx > 0:
                    x = torch.sqrt(ab_prev) * x0_pred + torch.sqrt(1 - ab_prev) * torch.randn_like(x)
                else:
                    x = x0_pred
                x = mask * x_obs + (1 - mask) * x
        return x


class MortalityPredictor(nn.Module):
    def __init__(self, n_features=N_FEATURES, hidden=HIDDEN_DIM):
        super().__init__()
        self.input_proj = nn.Linear(n_features * 3, hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=DROPOUT)
        self.attn = nn.Linear(hidden * 2, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, mask, delta_t):
        h = torch.cat([x, mask, delta_t], dim=-1)
        h = self.input_proj(h)
        out, _ = self.lstm(h)
        attn_w = torch.softmax(self.attn(out), dim=1)
        ctx = (attn_w * out).sum(dim=1)
        return self.classifier(ctx).squeeze(-1)


class RealMIPUpdated(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.mean = torch.tensor(mean, dtype=torch.float32, device=DEVICE)
        self.std = torch.tensor(std, dtype=torch.float32, device=DEVICE)
        self.imputer = DiffusionImputer().to(DEVICE)
        self.predictor = MortalityPredictor().to(DEVICE)
        self.ddpm = DDPM(self.imputer)

    def plausibility_loss(self, x_imputed, mask):
        raw = x_imputed * self.std + self.mean
        loss = 0.0
        for j, feat in enumerate(FEATURE_NAMES):
            lo, hi = BOUNDS[feat]
            over = torch.clamp(raw[:, :, j] - hi, min=0)
            under = torch.clamp(lo - raw[:, :, j], min=0)
            loss = loss + ((over ** 2 + under ** 2) * (1 - mask[:, :, j])).mean()
        return loss / len(FEATURE_NAMES)

    def forward(self, x_obs, mask, delta_t):
        b = x_obs.size(0)
        t = torch.randint(0, self.ddpm.steps, (b,), device=DEVICE)
        noise = torch.randn_like(x_obs)
        ab = self.ddpm.alpha_bar[t].view(-1, 1, 1)
        x_noisy = torch.sqrt(ab) * x_obs + torch.sqrt(1 - ab) * noise
        x_cond = mask * x_obs + (1 - mask) * x_noisy
        eps_pred = self.imputer(x_cond, mask, delta_t, t.float() / self.ddpm.steps)
        x0_pred = (x_cond - torch.sqrt(1 - ab) * eps_pred) / (torch.sqrt(ab) + 1e-8)
        x_imputed = mask * x_obs + (1 - mask) * x0_pred
        logit = self.predictor(x_imputed, mask, delta_t)
        return logit, eps_pred, noise, mask, x_imputed


@torch.no_grad()
def collect_mc_outputs(model, loader, mc_samples=MC_SAMPLES, use_dropout=True):
    """Collect mean logits, probabilities, and predictive uncertainty from MC sampling."""
    logits_all, probs_all, labels_all, uncertainty_all = [], [], [], []
    for x, mask, delta_t, y in loader:
        x, mask, delta_t = x.to(DEVICE), mask.to(DEVICE), delta_t.to(DEVICE)
        mc_logits = []

        if use_dropout:
            model.train()
        else:
            model.eval()

        for _ in range(mc_samples):
            x_imp = model.ddpm.impute(x, mask, delta_t)
            logit = model.predictor(x_imp, mask, delta_t)
            mc_logits.append(logit)

        model.eval()
        mc_logits = torch.stack(mc_logits, dim=0)
        mean_logits = mc_logits.mean(dim=0)
        mean_probs = torch.sigmoid(mean_logits)
        uncertainty = mc_logits.std(dim=0)

        logits_all.extend(mean_logits.cpu().numpy())
        probs_all.extend(mean_probs.cpu().numpy())
        uncertainty_all.extend(uncertainty.cpu().numpy())
        labels_all.extend(y.numpy())

    return (
        np.asarray(logits_all),
        np.asarray(probs_all),
        np.asarray(labels_all),
        np.asarray(uncertainty_all),
    )


def expected_calibration_error(y_true, probs, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lower, upper = bins[i], bins[i + 1]
        if i < n_bins - 1:
            mask = (probs >= lower) & (probs < upper)
        else:
            mask = (probs >= lower) & (probs <= upper)
        if np.any(mask):
            acc = np.mean(y_true[mask])
            conf = np.mean(probs[mask])
            ece += np.abs(acc - conf) * np.mean(mask)
    return float(ece)


def find_temperature(model, loader, mc_samples=MC_SAMPLES):
    """Simple grid search for temperature scaling on validation logits."""
    logits, _, labels, _ = collect_mc_outputs(model, loader, mc_samples=mc_samples, use_dropout=True)
    best_temp = 1.0
    best_loss = float("inf")
    temps = np.linspace(0.5, 3.0, 16)
    labels_t = torch.tensor(labels, dtype=torch.float32, device=DEVICE)
    logits_t = torch.tensor(logits, dtype=torch.float32, device=DEVICE)

    for temp in temps:
        probs = torch.sigmoid(logits_t / temp)
        loss = F.binary_cross_entropy(probs, labels_t).item()
        if loss < best_loss:
            best_loss = loss
            best_temp = float(temp)

    return best_temp


def train_epoch(model, loader, optimizer, pos_weight):
    model.train()
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    total = 0.0
    for x, mask, delta_t, y in loader:
        x, mask, delta_t, y = x.to(DEVICE), mask.to(DEVICE), delta_t.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        logit, eps_pred, noise, obs_mask, x_imputed = model(x, mask, delta_t)
        pred_loss = bce(logit, y)
        diff_loss = F.mse_loss(eps_pred * (1 - obs_mask), noise * (1 - obs_mask))
        plaus_loss = model.plausibility_loss(x_imputed, obs_mask)
        loss = pred_loss + 0.10 * diff_loss + 0.05 * plaus_loss
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item()
    return total / max(len(loader), 1)


@torch.no_grad()
def evaluate(model, loader, mc_samples=MC_SAMPLES, temperature=1.0):
    logits, probs, labels, uncertainty = collect_mc_outputs(model, loader, mc_samples=mc_samples, use_dropout=True)
    probs = torch.sigmoid(torch.tensor(logits / temperature, dtype=torch.float32)).cpu().numpy()
    labels = np.asarray(labels)
    return {
        "auc_roc": roc_auc_score(labels, probs),
        "auc_pr": average_precision_score(labels, probs),
        "brier": brier_score_loss(labels, probs),
        "ece": expected_calibration_error(labels, probs),
        "uncertainty": float(np.mean(uncertainty)),
        "probs": probs,
        "labels": labels,
    }


def main(data_dir, epochs=EPOCHS, batch_size=BATCH_SIZE):
    print(f"Device: {DEVICE}")
    stays = load_admissions(data_dir)
    icu_ids = set(stays["ICUSTAY_ID"].astype(int).tolist())
    intime_map = dict(zip(stays["ICUSTAY_ID"].astype(int), stays["INTIME"]))
    ce = load_chartevents(data_dir, icu_ids, intime_map)

    stays_with_data = set(ce["ICUSTAY_ID"].astype(int).unique())
    stays = stays[stays["ICUSTAY_ID"].astype(int).isin(stays_with_data)].reset_index(drop=True)
    icu_ids_list = stays["ICUSTAY_ID"].astype(int).tolist()
    X = build_time_series(ce, icu_ids_list)
    raw_mask = (~np.isnan(X)).astype(np.float32)
    delta_t = compute_time_gaps(raw_mask)
    y = stays["HOSPITAL_EXPIRE_FLAG"].values.astype(np.float32)

    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)
    train_idx, val_idx = train_test_split(train_idx, test_size=0.1, random_state=42, stratify=y[train_idx])
    X_train, X_val, X_test, mean, std = normalise(X[train_idx], X[val_idx], X[test_idx])
    delta_train, delta_val, delta_test, _, _ = normalise(delta_t[train_idx], delta_t[val_idx], delta_t[test_idx])
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    train_loader = DataLoader(ICUData(X_train, delta_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(ICUData(X_val, delta_val, y_val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(ICUData(X_test, delta_test, y_test), batch_size=batch_size, shuffle=False)

    model = RealMIPUpdated(mean, std).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    pos_weight = torch.tensor([(1 - y_train.mean()) / (y_train.mean() + 1e-8)], device=DEVICE)

    best_auc = -1
    best_state = None
    print("Epoch | TrainLoss | ValAUC | ValAUPRC | ValUncertainty")
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, pos_weight)
        val_metrics = evaluate(model, val_loader)
        val_auc, val_pr, val_unc = val_metrics["auc_roc"], val_metrics["auc_pr"], val_metrics["uncertainty"]
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"{epoch:>5} | {train_loss:>9.4f} | {val_auc:>6.4f} | {val_pr:>8.4f} | {val_unc:>13.4f}")

    model.load_state_dict(best_state)
    best_temp = find_temperature(model, val_loader)
    test_metrics = evaluate(model, test_loader, temperature=best_temp)
    print("\nFINAL TEST")
    print(f"Chosen temperature: {best_temp:.2f}")
    print(f"Test AUC-ROC: {test_metrics['auc_roc']:.4f}")
    print(f"Test AUC-PR : {test_metrics['auc_pr']:.4f}")
    print(f"Test Brier   : {test_metrics['brier']:.4f}")
    print(f"Test ECE     : {test_metrics['ece']:.4f}")
    print(f"Avg Uncertainty: {test_metrics['uncertainty']:.4f}")

    torch.save(best_state, "realmip_updated_best.pt")
    print("Saved checkpoint: realmip_updated_best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    main(args.data_dir, args.epochs, args.batch_size)
