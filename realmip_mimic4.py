"""
RealMIP Reimplementation on MIMIC-IV
======================================
Paper: "Unlocking the potential of real-time ICU mortality prediction:
        redefining risk assessment with continuous data recovery"
        npj Digital Medicine, 2025

Architecture:
  1. Data Pipeline   — Extract vitals/labs from MIMIC-IV, build hourly time-series
  2. Diffusion Imputer (DDPM) — Generative model to impute missing values
  3. LSTM Predictor  — Takes imputed time-series → predicts ICU mortality risk
  4. End-to-End Training — Both modules trained jointly
  5. Evaluation      — AUC-ROC, AUC-PR, calibration

Usage:
    python realmip_mimic4.py --data_dir "path/to/mimic-iv"
"""

import os
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
VITALS_ITEMIDS = {
    # Heart Rate
    220045: "heart_rate",
    # Systolic BP
    220179: "sbp", 220050: "sbp",
    # Diastolic BP
    220180: "dbp", 220051: "dbp",
    # Mean BP
    220052: "mbp", 220181: "mbp", 225312: "mbp",
    # Respiratory Rate
    220210: "resp_rate", 224690: "resp_rate",
    # SpO2
    220277: "spo2",
    # Temperature
    223761: "temperature", 223762: "temperature",
    # GCS Components
    220739: "gcs_eye",
    223900: "gcs_verbal",
    223901: "gcs_motor",
}

FEATURE_NAMES = ["heart_rate", "sbp", "dbp", "mbp", "resp_rate", "spo2", "temperature", "gcs_eye", "gcs_verbal", "gcs_motor"]
N_FEATURES = len(FEATURE_NAMES)
MAX_SEQ_LEN = 48       # 48 hours
BATCH_SIZE  = 64
EPOCHS      = 5
LR          = 1e-3
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available. GPU is required for this project.")
DEVICE = torch.device("cuda")
#DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Diffusion params
DIFF_STEPS  = 50
BETA_START  = 1e-4
BETA_END    = 0.02

# LSTM params
HIDDEN_DIM  = 128
N_LAYERS    = 2
DROPOUT     = 0.3


# ─────────────────────────────────────────────
# 1. DATA PIPELINE
# ─────────────────────────────────────────────

def resolve_table_path(data_dir, table_name, module):
    """Resolve a MIMIC-IV table path for hosp/ or icu/ modules (.csv.gz)."""
    # Assuming standard structure: data_dir / module / table_name.csv.gz
    path = os.path.join(data_dir, module, f"{table_name}.csv.gz")
    if os.path.isfile(path):
        return path
    
    # Try uncompressed just in case
    path_uncomp = os.path.join(data_dir, module, f"{table_name}.csv")
    if os.path.isfile(path_uncomp):
        return path_uncomp
        
    raise FileNotFoundError(f"Could not find {table_name}.csv.gz or .csv in {data_dir}/{module}/")

def load_admissions(data_dir):
    """Load and filter adult ICU admissions."""
    print("[1/5] Loading admissions + icustays + patients...")
    adm = pd.read_csv(resolve_table_path(data_dir, "admissions", "hosp"),
                      usecols=["subject_id","hadm_id","admittime","dischtime","hospital_expire_flag"],
                      parse_dates=["admittime","dischtime"])

    icu = pd.read_csv(resolve_table_path(data_dir, "icustays", "icu"),
                      usecols=["subject_id","hadm_id","stay_id","intime","outtime","los"],
                      parse_dates=["intime","outtime"])

    pat = pd.read_csv(resolve_table_path(data_dir, "patients", "hosp"),
                      usecols=["subject_id","gender","anchor_age","anchor_year"])

    # Merge
    df = icu.merge(adm[["hadm_id","hospital_expire_flag", "admittime"]], on="hadm_id", how="left")
    df = df.merge(pat[["subject_id","anchor_age", "anchor_year"]], on="subject_id", how="left")

    # Compute age at ICU admission; filter adults ≥18
    df["age"] = df["anchor_age"] + (df["admittime"].dt.year - df["anchor_year"])
    df = df[(df["age"] >= 18) & (df["age"] <= 120)]

    # Keep first ICU stay per admission
    df = df.sort_values(["hadm_id","intime"]).drop_duplicates("hadm_id", keep="first")

    # Need at least 4 h of ICU stay
    df["los_hours"] = (df["outtime"] - df["intime"]).dt.total_seconds() / 3600
    df = df[df["los_hours"] >= 4]

    print(f"    → {len(df)} ICU stays | mortality rate: {df['hospital_expire_flag'].mean():.2%}")
    return df.reset_index(drop=True)


def load_chartevents(data_dir, stay_ids, intime_map):
    """Load CHARTEVENTS for the selected ICU stays and build hourly time-series."""
    print("[2/5] Loading chartevents (this may take a while)...")

    item_ids = list(VITALS_ITEMIDS.keys())
    chunks = []
    chunksize = 500_000

    csv_path = resolve_table_path(data_dir, "chartevents", "icu")
    
    # Try different compression inferred from pandas automatically based on extension 
    for chunk in pd.read_csv(csv_path,
                              usecols=["stay_id","itemid","charttime","valuenum"],
                              parse_dates=["charttime"],
                              chunksize=chunksize,
                              low_memory=False):
        chunk = chunk[chunk["stay_id"].isin(stay_ids)]
        chunk = chunk[chunk["itemid"].isin(item_ids)]
        chunk = chunk.dropna(subset=["valuenum","stay_id"])
        if len(chunk) > 0:
            chunks.append(chunk)

    if not chunks:
        raise ValueError("No chartevents found — check your itemid list or file path.")

    ce = pd.concat(chunks, ignore_index=True)
    ce["feature"] = ce["itemid"].map(VITALS_ITEMIDS)

    # Map intime
    intime_series = pd.Series(intime_map)
    ce["stay_id"] = ce["stay_id"].astype(int)
    ce["intime"] = ce["stay_id"].map(intime_series)
    ce = ce.dropna(subset=["intime"])

    # Compute hour offset from ICU admission
    ce["hour"] = ((ce["charttime"] - ce["intime"]).dt.total_seconds() / 3600).astype(int)
    ce = ce[(ce["hour"] >= 0) & (ce["hour"] < MAX_SEQ_LEN)]

    print(f"    → {len(ce)} chart event rows loaded")
    return ce


def build_time_series(ce, stay_ids):
    """Build (N, T, F) array with NaN where data is missing."""
    print("[3/5] Building time-series tensors...")
    feat_idx = {f: i for i, f in enumerate(FEATURE_NAMES)}
    n = len(stay_ids)
    stay_idx = {sid: i for i, sid in enumerate(stay_ids)}

    # Shape: (N_stays, T_hours, N_features)
    X = np.full((n, MAX_SEQ_LEN, N_FEATURES), np.nan, dtype=np.float32)

    for _, row in ce.iterrows():
        sid = int(row["stay_id"])
        feat = row["feature"]
        hour = int(row["hour"])
        val  = row["valuenum"]
        if sid in stay_idx and feat in feat_idx:
            i = stay_idx[sid]
            j = feat_idx[feat]
            # Take mean if multiple readings in same hour
            if np.isnan(X[i, hour, j]):
                X[i, hour, j] = val
            else:
                X[i, hour, j] = (X[i, hour, j] + val) / 2.0

    # Clip obvious outliers
    BOUNDS = {
        "heart_rate":   (10,  300),
        "sbp":          (40,  300),
        "dbp":          (10,  200),
        "mbp":          (20,  250),
        "resp_rate":    (1,   80),
        "spo2":         (50,  100),
        "temperature":  (25,  45),
        "gcs_eye":      (1,   4),
        "gcs_verbal":   (1,   5),
        "gcs_motor":    (1,   6),
    }
    for j, feat in enumerate(FEATURE_NAMES):
        lo, hi = BOUNDS[feat]
        X[:, :, j] = np.clip(X[:, :, j], lo, hi)

    miss_rate = np.isnan(X).mean()
    print(f"    → Tensor shape: {X.shape} | overall missingness: {miss_rate:.1%}")
    return X


def normalise(X_train, X_val, X_test):
    """Standardise per feature using training stats (ignoring NaN)."""
    mean = np.nanmean(X_train.reshape(-1, N_FEATURES), axis=0)
    std  = np.nanstd( X_train.reshape(-1, N_FEATURES), axis=0) + 1e-8

    def _norm(X):
        return (X - mean) / std

    return _norm(X_train), _norm(X_val), _norm(X_test), mean, std


# ─────────────────────────────────────────────
# 2. DATASET
# ─────────────────────────────────────────────

class ICUDataset(Dataset):
    def __init__(self, X, y):
        """
        X: (N, T, F) float32 array with NaN for missing
        y: (N,)   int array  {0, 1}
        """
        self.mask = (~np.isnan(X)).astype(np.float32)      # 1 = observed
        X_filled  = np.nan_to_num(X, nan=0.0)              # replace NaN with 0
        self.X    = torch.tensor(X_filled, dtype=torch.float32)
        self.mask = torch.tensor(self.mask, dtype=torch.float32)
        self.y    = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.mask[idx], self.y[idx]


# ─────────────────────────────────────────────
# 3. DIFFUSION IMPUTER (DDPM-based)
# ─────────────────────────────────────────────

def make_beta_schedule(steps, beta_start, beta_end):
    return torch.linspace(beta_start, beta_end, steps)


class DiffusionImputer(nn.Module):
    """
    Denoising Diffusion Probabilistic Model for missing value imputation
    in multivariate ICU time series.

    Architecture: lightweight U-Net style Transformer
    Input:  noisy x_t (N, T, F), mask (N, T, F), time embedding scalar t
    Output: predicted noise epsilon (N, T, F)
    """
    def __init__(self, n_features=N_FEATURES, seq_len=MAX_SEQ_LEN,
                 hidden=128, n_heads=4, n_layers=3):
        super().__init__()
        self.n_features = n_features
        self.seq_len    = seq_len

        # Time-step embedding
        self.time_embed = nn.Sequential(
            nn.Linear(1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

        # Input projection
        self.input_proj = nn.Linear(n_features * 2, hidden)  # concat(x, mask)

        # Transformer backbone
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=n_heads, dim_feedforward=hidden*4,
            dropout=0.1, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Output projection → predict noise
        self.output_proj = nn.Linear(hidden, n_features)

    def forward(self, x_noisy, mask, t):
        """
        x_noisy: (B, T, F)
        mask:    (B, T, F)  1=observed, 0=missing
        t:       (B,)       diffusion timestep ∈ [0, 1]
        """
        B, T, F = x_noisy.shape

        # Time embedding broadcast over sequence
        t_emb = self.time_embed(t.unsqueeze(-1))          # (B, hidden)
        t_emb = t_emb.unsqueeze(1).expand(-1, T, -1)      # (B, T, hidden)

        # Concatenate input + mask
        h = torch.cat([x_noisy, mask], dim=-1)            # (B, T, 2F)
        h = self.input_proj(h) + t_emb                    # (B, T, hidden)

        # Transformer
        h = self.transformer(h)                           # (B, T, hidden)

        # Predict noise
        eps = self.output_proj(h)                         # (B, T, F)
        return eps


class DDPM:
    """Wrapper for forward/reverse diffusion process."""
    def __init__(self, model, steps=DIFF_STEPS, beta_start=BETA_START, beta_end=BETA_END):
        self.model  = model
        self.steps  = steps
        betas       = make_beta_schedule(steps, beta_start, beta_end).to(DEVICE)
        alphas      = 1.0 - betas
        self.alpha_bar = torch.cumprod(alphas, dim=0)  # ᾱ_t

    def q_sample(self, x0, t, noise=None):
        """Forward process: add noise to x0 at timestep t."""
        if noise is None:
            noise = torch.randn_like(x0)
        ab = self.alpha_bar[t].view(-1, 1, 1)
        return torch.sqrt(ab) * x0 + torch.sqrt(1 - ab) * noise, noise

    def impute(self, x_obs, mask, inference_steps=10):
        """
        Reverse diffusion using DDIM (Denoising Diffusion Implicit Model) for 5x faster inference.
        x_obs: (B, T, F) — observed values (0 where missing)
        mask:  (B, T, F) — 1=observed
        inference_steps: number of steps for fast inference (default 10 instead of 50)
        Returns imputed x (B, T, F)
        """
        self.model.eval()
        B, T, F = x_obs.shape
        x = torch.randn(B, T, F, device=DEVICE)

        step_size = self.steps // inference_steps
        timesteps = list(range(0, self.steps, step_size))[::-1]

        with torch.no_grad():
            for i, t_idx in enumerate(timesteps):
                t_tensor = torch.full((B,), t_idx / self.steps,
                                      dtype=torch.float32, device=DEVICE)
                # Mix observed with noisy for conditioning
                x_cond = mask * x_obs + (1 - mask) * x
                eps_pred = self.model(x_cond, mask, t_tensor)

                # Reverse step (DDIM deterministic update)
                ab = self.alpha_bar[t_idx]
                ab_prev = self.alpha_bar[timesteps[i + 1]] if i < len(timesteps) - 1 else torch.tensor(1.0, device=DEVICE)
                
                x0_pred = (x - torch.sqrt(1 - ab) * eps_pred) / torch.sqrt(ab)
                x0_pred = torch.clamp(x0_pred, -3, 3)

                if i < len(timesteps) - 1:
                    x = torch.sqrt(ab_prev) * x0_pred + torch.sqrt(1 - ab_prev) * eps_pred
                else:
                    x = x0_pred

                # Always keep observed values
                x = mask * x_obs + (1 - mask) * x

        return x


# ─────────────────────────────────────────────
# 4. LSTM MORTALITY PREDICTOR
# ─────────────────────────────────────────────

class MortalityPredictor(nn.Module):
    """
    Bidirectional LSTM that takes imputed time-series and predicts ICU mortality.
    Inputs:  x (B, T, F) — imputed vitals
             mask (B, T, F) — observation mask (concatenated as auxiliary input)
    Output:  mortality probability (B,)
    """
    def __init__(self, n_features=N_FEATURES, hidden_dim=HIDDEN_DIM,
                 n_layers=N_LAYERS, dropout=DROPOUT):
        super().__init__()
        self.input_proj = nn.Linear(n_features * 2, hidden_dim)  # concat(x, mask)
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, mask):
        # Concatenate observation mask as auxiliary feature
        h = torch.cat([x, mask], dim=-1)         # (B, T, 2F)
        h = self.input_proj(h)                   # (B, T, H)

        out, _ = self.lstm(h)                    # (B, T, 2H)

        # Temporal attention pooling
        attn_w = torch.softmax(self.attn(out), dim=1)   # (B, T, 1)
        ctx    = (attn_w * out).sum(dim=1)               # (B, 2H)

        logit  = self.classifier(ctx).squeeze(-1)        # (B,)
        return logit


# ─────────────────────────────────────────────
# 5. JOINT TRAINING
# ─────────────────────────────────────────────

class RealMIP(nn.Module):
    """
    End-to-end RealMIP: Diffusion Imputer + LSTM Predictor trained jointly.
    """
    def __init__(self):
        super().__init__()
        self.imputer   = DiffusionImputer().to(DEVICE)
        self.predictor = MortalityPredictor().to(DEVICE)
        self.ddpm      = DDPM(self.imputer)

    def forward(self, x_obs, mask, t=None):
        """
        Training forward pass:
          1. Sample noisy version of x_obs at timestep t (diffusion)
          2. Predict noise (diffusion loss)
          3. Impute missing values (hard: replace mask=0 positions with model output)
          4. Predict mortality
        """
        B, T, F = x_obs.shape

        # ── Diffusion step ──
        if t is None:
            t = torch.randint(0, self.ddpm.steps, (B,), device=DEVICE)

        noise = torch.randn_like(x_obs)
        ab    = self.ddpm.alpha_bar[t].view(-1, 1, 1)
        x_noisy = torch.sqrt(ab) * x_obs + torch.sqrt(1 - ab) * noise

        # Only add noise to missing positions; keep observed
        x_cond  = mask * x_obs + (1 - mask) * x_noisy
        t_norm  = t.float() / self.ddpm.steps
        eps_pred = self.imputer(x_cond, mask, t_norm)

        # Imputation: reconstruct x0 from predicted noise
        x0_pred = (x_cond - torch.sqrt(1 - ab) * eps_pred) / (torch.sqrt(ab) + 1e-8)
        x_imputed = mask * x_obs + (1 - mask) * x0_pred   # keep observed values

        # ── Mortality prediction ──
        logit = self.predictor(x_imputed, mask)

        return logit, eps_pred, noise, mask


def train_epoch(model, loader, optimizer, pos_weight):
    model.train()
    total_loss = 0
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    for x, mask, y in loader:
        x, mask, y = x.to(DEVICE), mask.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()

        logit, eps_pred, noise, obs_mask = model(x, mask)

        # Prediction loss
        pred_loss = bce(logit, y)

        # Diffusion loss (only on missing positions — where mask=0)
        missing = (1 - obs_mask)
        diff_loss = F.mse_loss(eps_pred * missing, noise * missing + 1e-8)

        loss = pred_loss + 0.1 * diff_loss
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_probs, all_labels = [], []

    for x, mask, y in loader:
        x, mask = x.to(DEVICE), mask.to(DEVICE)
        # At inference: use full diffusion imputation
        x_imputed = model.ddpm.impute(x, mask)
        logit = model.predictor(x_imputed, mask)
        probs = torch.sigmoid(logit).cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(y.numpy())

    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)
    auc_roc = roc_auc_score(all_labels, all_probs)
    auc_pr  = average_precision_score(all_labels, all_probs)
    return auc_roc, auc_pr


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────

def main(data_dir):
    print(f"\n{'='*60}")
    print("  RealMIP Reimplementation — MIMIC-IV")
    print(f"  Device: {DEVICE}")
    print(f"{'='*60}\n")

    # ── Load data ──
    stays = load_admissions(data_dir)
    stay_ids = set(stays["stay_id"].astype(int).tolist())
    intime_map  = dict(zip(stays["stay_id"].astype(int), stays["intime"]))

    ce = load_chartevents(data_dir, stay_ids, intime_map)

    # Keep only stays that have at least some chart events
    stays_with_data = set(ce["stay_id"].astype(int).unique())
    stays = stays[stays["stay_id"].astype(int).isin(stays_with_data)].reset_index(drop=True)
    stay_ids_list = stays["stay_id"].astype(int).tolist()

    X = build_time_series(ce, stay_ids_list)
    y = stays["hospital_expire_flag"].values.astype(np.float32)

    # ── Train / Val / Test split ──
    print("[4/5] Splitting dataset...")
    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)
    train_idx, val_idx  = train_test_split(train_idx, test_size=0.1, random_state=42,
                                           stratify=y[train_idx])

    X_train, X_val, X_test, _, _ = normalise(X[train_idx], X[val_idx], X[test_idx])
    y_train, y_val, y_test        = y[train_idx], y[val_idx], y[test_idx]

    print(f"    Train: {len(y_train)} | Val: {len(y_val)} | Test: {len(y_test)}")
    print(f"    Train mortality: {y_train.mean():.2%} | Test mortality: {y_test.mean():.2%}")

    train_ds = ICUDataset(X_train, y_train)
    val_ds   = ICUDataset(X_val,   y_val)
    test_ds  = ICUDataset(X_test,  y_test)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── Build model ──
    print("[5/5] Training RealMIP...\n")
    model = RealMIP()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # Class imbalance weight
    pos_weight = torch.tensor([(1 - y_train.mean()) / (y_train.mean() + 1e-8)]).to(DEVICE)

    best_val_auc = 0
    best_state   = None

    print(f"{'Epoch':>5}  {'Train Loss':>10}  {'Val AUC-ROC':>11}  {'Val AUC-PR':>10}")
    print("-" * 45)

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, pos_weight)
        val_auc, val_pr = evaluate(model, val_loader)
        scheduler.step()

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"{epoch:>5}  {train_loss:>10.4f}  {val_auc:>11.4f}  {val_pr:>10.4f}")

    # ── Test ──
    print("\n" + "=" * 45)
    print("  FINAL TEST RESULTS")
    print("=" * 45)
    model.load_state_dict(best_state)
    model.to(DEVICE)
    test_auc, test_pr = evaluate(model, test_loader)
    print(f"  Test AUC-ROC : {test_auc:.4f}")
    print(f"  Test AUC-PR  : {test_pr:.4f}")
    print("=" * 45)

    # ── Save decoupled models ──
    save_path_imputer = "imputer_best.pt"
    save_path_predictor = "predictor_best.pt"
    
    # model.state_dict() keys are prefixed with 'imputer.' or 'predictor.'
    imputer_state = {k.replace('imputer.', ''): v for k, v in best_state.items() if k.startswith('imputer.')}
    predictor_state = {k.replace('predictor.', ''): v for k, v in best_state.items() if k.startswith('predictor.')}
    
    torch.save(imputer_state, save_path_imputer)
    torch.save(predictor_state, save_path_predictor)
    print(f"\n  Decoupled models saved to: {save_path_imputer} and {save_path_predictor}")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RealMIP reimplementation on MIMIC-IV")
    parser.add_argument(
        "--data_dir",
        type=str,
        default=r"D:\8th semester\A&E\Project_RealMIP\mimic-iv-3.1\mimic-iv-3.1",
        help="Path to MIMIC-IV parent directory (containing hosp/ and icu/)"
    )
    args = parser.parse_args()
    main(args.data_dir)
