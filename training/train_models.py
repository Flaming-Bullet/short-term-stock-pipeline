# =========================================================
# LightGBM LambdaRank V94
# SUPERVISED Relational Rotation (Top-k Winner–Loser Weighted PCA Rotation)
# =========================================================

import os
import glob
import json
import joblib
import numpy as np
import pandas as pd
import optuna
import lightgbm as lgb

"""
SCRIPT OVERVIEW (for reviewers)

This script trains a LightGBM LambdaRank model using a *global, supervised relational scaling*
pipeline designed specifically for cross-ticker, cross-day stability.

Pipeline summary:

1) Load daily feature CSVs (one file per day) and build a single training table.
   - Each row = one ticker on one trading day
   - `target` is the forward-return target used for ranking
   - We convert `target` into discrete relevance labels per day:
       label 3 = top 10 tickers
       label 2 = ranks 11–25
       label 1 = ranks 26–50
       label 0 = the rest

2) Build a GLOBAL scaler (saved once to disk) that performs three steps:
   (A) Robust normalization
       - Compute per-feature MEDIAN and MAD on the training split only:
           med[j] = median(X_train[:, j])
           mad[j] = median(|X_train[:, j] - med[j]|) + eps
       - Robust z-score:
           z = (X - med) / mad

   (B) Soft clipping
       - Apply tanh squashing:
           z_clip = tanh(z / 6) * 6
       This keeps normal structure but compresses extreme outliers smoothly.

   (C) Supervised orthogonal rotation (Winner–Loser pair-diff PCA style)
       - Within each day, sample i from top-k by realized return and j from the rest.
       - Form relational difference vectors (winner − loser), accumulate difᵀdif,
         then eigen-decompose to get an orthogonal rotation W.
       No random probe transforms; this is direct supervised pair-difference PCA.

3) Run Optuna to tune LightGBM hyperparameters.
   - Train uses groups = per-day counts (LambdaRank is grouped by day).
   - Evaluation uses a practical top-k trading proxy (here: EVAL_TOP_K=3):
       for each day, pick the k tickers with max predicted score
       compute the actual forward return of those picks (equal-weight mean)
     Final objective = median(topk_returns) / std(topk_returns)

4) Save each trial model + log trial stats to JSONL.

Important: The feature scaling + rotation is deterministic and shared across trials.
It is learned once from the train split and saved to Models/GlobalScaler.npz,
then reused to ensure all trials operate in the same transformed space.
"""

# =========================================================
# CONFIG
# =========================================================
DATA_GLOB = "data/features/*.csv"
SPLIT_DATE = "2024-01-01"

os.makedirs("training-results", exist_ok=True)
os.makedirs("Models", exist_ok=True)  # <-- needed for GlobalScaler.npz + trial models

BUCKET_LOG_PATH = "training-results/ModelStats_Log.jsonl"
GLOBAL_SCALER_PATH = "Models/GlobalScaler.npz"

N_TRIALS = 2000
SEED = 42

N_TRANSFORMS = 24
PAIRS_PER_DAY = 200      # pairs per trading day
MAX_ROT_SAMPLES = 200_000

# ---- Scaler controls (Winner–Loser PCA rotation) ----
TOP_K_ANCHOR = 50        # winners drawn from top-k by return within each day
BOTTOM_FRAC  = 0.80      # unused, kept for compatibility
DELTA_CAP    = 0.10      # unused, kept for compatibility
USE_SQRT_W   = True      # unused, kept for compatibility

EVAL_TOP_K = 3

# =========================================================
# HELPERS
# =========================================================
def _group_indices(groups):
    idx, start = [], 0
    for g in groups:
        idx.append((start, start + g))
        start += g
    return idx


# =========================================================
# SUPERVISED RELATIONAL ROTATION (Winner–Loser pair-diff PCA style)
# =========================================================
def learn_supervised_rotation(
    X,
    y_ret,
    dates,
    n_transforms=24,
    pairs_per_day=200,
    seed=42,
    top_k=50,
    bottom_frac=0.80,      # unused, kept for compatibility
    delta_cap=0.10,        # unused, kept for compatibility
    use_sqrt_weight=True,  # unused, kept for compatibility
):
    """
    Unweighted Top-k vs Random-Not-Top-k rotation:
      - i sampled from top-k by return within each day
      - j sampled uniformly from the rest of the day (not in top-k)
      - NO weighting, NO caps, NO clipping
    """
    rng = np.random.default_rng(seed)
    _, D = X.shape

    S = np.zeros((D, D), dtype=np.float64)
    unique_dates = np.unique(dates)

    for _ in range(n_transforms):
        for d in unique_dates:
            idx = np.where(dates == d)[0]
            if len(idx) < 60:
                continue

            day_sorted = idx[np.argsort(y_ret[idx])[::-1]]

            k_top = min(int(top_k), len(day_sorted) - 1)
            if k_top <= 0:
                continue

            winners = day_sorted[:k_top]
            j_pool  = day_sorted[k_top:]   # all stocks NOT in top-k (includes bottom)

            if len(j_pool) == 0:
                continue

            k = min(int(pairs_per_day), len(winners), len(j_pool))
            if k <= 0:
                continue

            i = rng.choice(winners, size=k, replace=(k > len(winners)))
            j = rng.choice(j_pool,  size=k, replace=(k > len(j_pool)))

            dif = X[i] - X[j]          # <-- no weights, no clips
            S += dif.T @ dif

    eigvals, eigvecs = np.linalg.eigh(S)
    order = np.argsort(eigvals)[::-1]
    W = eigvecs[:, order].astype(np.float32)
    return W


# =========================================================
# DATA LOADER
# =========================================================
def load_and_label(
    files,
    target_col="target",
    drop_cols=("Date", "ticker", "rel"),
    start_date="2021-01-01",
    end_date="2025-12-01"
):
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=[target_col]).dropna()
        dfs.append(df)

    df_all = pd.concat(dfs, ignore_index=True)
    df_all = df_all[
        (df_all["Date"] >= start_date) &
        (df_all["Date"] <= end_date)
    ].sort_values("Date").reset_index(drop=True)

    def label_by_rank(x):
        r = x.rank(ascending=False, method="first")
        y = np.zeros(len(x), dtype=np.int32)
        y[r <= 10] = 10
        y[(r > 10) & (r <= 25)] = 5
        y[(r > 25) & (r <= 50)] = 3
        return y

    df_all["label"] = df_all.groupby("Date")[target_col].transform(label_by_rank)

    drop_set = set(drop_cols) | {"label", target_col}
    feature_cols = [
        c for c in df_all.columns
        if c not in drop_set and pd.api.types.is_numeric_dtype(df_all[c])
    ]

    X = df_all[feature_cols].to_numpy(np.float32)
    y_rel = df_all["label"].to_numpy(np.float32)
    y_ret = df_all[target_col].to_numpy(np.float32)
    dates = df_all["Date"].to_numpy()
    weights = np.ones(len(df_all), np.float32)

    return df_all, feature_cols, X, y_rel, y_ret, dates, weights


# =========================================================
# BUILD GLOBAL SUPERVISED SCALER (MEDIAN/MAD + TANH + W ROTATION)
# =========================================================
def build_global_scaler(X_train, y_ret_train, dates_train, feature_cols):
    if os.path.exists(GLOBAL_SCALER_PATH):
        return np.load(GLOBAL_SCALER_PATH)

    print("🧠 Learning SUPERVISED Winner–Loser PCA rotation (Top-k gated)...")
    print("   (If you changed scaler logic and want to rebuild, delete GlobalScaler.npz)")

    med = np.median(X_train, axis=0)
    mad = np.median(np.abs(X_train - med), axis=0) + 1e-9

    Xn = (X_train - med) / mad
    Xn = np.tanh(Xn / 6) * 6

    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(Xn), size=min(MAX_ROT_SAMPLES, len(Xn)), replace=False)

    W = learn_supervised_rotation(
        Xn[idx],
        y_ret_train[idx],
        dates_train[idx],
        n_transforms=N_TRANSFORMS,
        pairs_per_day=PAIRS_PER_DAY,
        seed=SEED,
        top_k=TOP_K_ANCHOR,
        bottom_frac=BOTTOM_FRAC,
        delta_cap=DELTA_CAP,
        use_sqrt_weight=USE_SQRT_W,
    )

    np.savez_compressed(
        GLOBAL_SCALER_PATH,
        median=med.astype(np.float32),
        mad=mad.astype(np.float32),
        W=W.astype(np.float32),
        feature_cols=np.array(feature_cols)
    )

    print("✅ Supervised global rotation saved")
    return np.load(GLOBAL_SCALER_PATH)


# =========================================================
# LIGHTGBM PARAMS
# =========================================================
def build_lgbm_params(trial):
    return {
        "objective": "lambdarank",
        "metric": "ndcg",
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "num_leaves": trial.suggest_int("num_leaves", 16, 128),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 80),
        "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.0, 0.05),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 0.9),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.4, 0.9),
        "bagging_freq": 1,
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-4, 3.0, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-4, 3.0, log=True),
        "max_bin": trial.suggest_int("max_bin", 127, 255),
        "lambdarank_truncation_level": 50,
        "verbosity": -1,
        "random_state": SEED + trial.number,
        "n_jobs": -1,
    }


# =========================================================
# OPTUNA OBJECTIVE
# =========================================================
def objective(trial):
    files = sorted(glob.glob(DATA_GLOB))
    df_all, FEATURES, X_all, y_rel, y_ret, dates, WTS = load_and_label(files)

    mask_train = (df_all["Date"] < SPLIT_DATE).to_numpy()
    mask_val = ~mask_train

    X_train, X_val = X_all[mask_train], X_all[mask_val]
    y_train, y_val = y_rel[mask_train], y_rel[mask_val]
    y_val_ret = y_ret[mask_val]
    dates_train = dates[mask_train]
    y_ret_train = y_ret[mask_train]

    # --- Build/load global scaler (median/MAD + tanh + supervised rotation W) ---
    scaler = build_global_scaler(X_train, y_ret_train, dates_train, FEATURES)
    med, mad, W = scaler["median"], scaler["mad"], scaler["W"]

    # --- Apply the EXACT same robust scaling to train + val ---
    Xn_train = np.tanh(((X_train - med) / mad) / 6) * 6
    Xn_val   = np.tanh(((X_val   - med) / mad) / 6) * 6

    # --- Rotate into the supervised basis ---
    X_train = Xn_train @ W
    X_val   = Xn_val   @ W

    train_groups = df_all.loc[mask_train].groupby("Date").size().tolist()
    val_groups   = df_all.loc[mask_val].groupby("Date").size().tolist()

    train_data = lgb.Dataset(X_train, y_train, group=train_groups, weight=WTS[mask_train])
    valid_data = lgb.Dataset(X_val, y_val, group=val_groups, weight=WTS[mask_val])

    params = build_lgbm_params(trial)
    n_estimators = trial.suggest_int("n_estimators", 400, 1400)

    model = lgb.train(
        params,
        train_data,
        num_boost_round=n_estimators,
        valid_sets=[valid_data],
        callbacks=[lgb.early_stopping(200)],
    )

    preds = model.predict(X_val)
    gi = _group_indices(val_groups)

    topk = []
    for (s, e) in gi:
        n = e - s
        k = min(EVAL_TOP_K, n)
        if k <= 0:
            continue

        day_preds = preds[s:e]
        day_rets  = y_val_ret[s:e]

        # top-k predicted picks (highest scores)
        topk_idx = np.argsort(day_preds)[-k:]
        day_port_ret = float(np.mean(day_rets[topk_idx]))

        topk.append(day_port_ret)

    topk = np.array(topk, np.float64)

    median_ret = float(np.median(topk))
    mean_ret   = float(np.mean(topk))
    std_ret    = float(np.std(topk) + 1e-9)
    score = median_ret / std_ret

    model_path = f"Models/Model_{trial.number}.pkl"
    joblib.dump(model, model_path, compress=3)

    with open(BUCKET_LOG_PATH, "a") as f:
        json.dump({
            "trial": trial.number,
            "model_path": model_path,
            "optuna_score": score,
            "median_topk_return": median_ret,
            "mean_topk_return": mean_ret,
            "std_topk_return": std_ret,
            "n_days": int(len(topk)),
            "eval_top_k": int(EVAL_TOP_K),
            "params": params | {"n_estimators": n_estimators},
        }, f)
        f.write("\n")

    return score


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=N_TRIALS)
