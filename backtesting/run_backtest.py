import os
import sys
import glob
import gc
import pickle
import warnings
import traceback
import datetime

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import multiprocessing as mp

from tqdm import tqdm
from more_itertools import chunked  # (kept as-is; not required but preserved)
from numpy.lib.stride_tricks import sliding_window_view
import xgboost as xgb

"""
SCRIPT OVERVIEW (for reviewers)

This single script runs TWO stages end-to-end:

(1) Historical prediction generation (feature engineering + ensemble scoring):
    - Loads daily OHLCV CSVs per ticker from data/raw/
    - Builds the exact engineered feature set used by the pipeline (including deviation scores)
    - Uses two pretrained deviation models (buyers/sellers) to compute deviation_score_* features
    - Scores every valid ticker-day using an ensemble of 10 pretrained ranking models
    - Converts scores into per-day ranks, averages ranks into a conviction_score (lower = better)
    - Writes a single historical predictions CSV containing all ticker-days in the date window

(2) Backtest simulation driven by the saved predictions:
    - Loads the historical predictions CSV and raw OHLCV again
    - Applies an SPY ATR regime filter to optionally pause trading / liquidate positions
    - Buys 1 stock per day (best conviction_score) and sells positions after HOLD_DAYS
    - Logs trades, equity curve, and prints portfolio + trade statistics
    - Plots equity and per-trade returns

Important constraints:
- Feature logic is kept identical to the prediction script (no simplification).
- The backtest consumes the same conviction_score produced by the ensemble ranking pass.
- Multiprocessing uses "spawn" to remain compatible with macOS.
"""

warnings.filterwarnings("ignore")

# =========================================================
# CONFIG: PREDICTION GENERATION
# =========================================================
PREDICTIONS_OUTPUT = "predictions/historical-predictions/historical-prediction.csv"
TEST_OHLC_FOLDER = "data/raw"
SPY_PATH = "data/spy_data.csv"
TICKERS_PATH = "data/all_tickers.csv"

os.makedirs(os.path.dirname(PREDICTIONS_OUTPUT), exist_ok=True)

# =========================================================
# CONFIG: BACKTEST
# =========================================================
DATA_FOLDER = "data/raw"
PREDICTIONS_PATH = PREDICTIONS_OUTPUT

START_DATE = datetime.date(2024, 1, 1)
END_DATE = datetime.date(2025, 12, 16)

INITIAL_CASH = 100_000
HOLD_DAYS = 5
TOTAL_SLOTS = HOLD_DAYS * 1  # 5 slots (1 buy/day * 5-day hold)
BLACKLIST = ("WOLF")

TARGET_SLOT_VALUE = INITIAL_CASH / TOTAL_SLOTS
ATR_THRESHOLD = 0.015  # 1.5% SPY ATR regime filter

GLOBAL_SCALER_PATH = "Models/GlobalScaler.npz"   

os.makedirs("backtest-results", exist_ok=True)

# =========================================================
# LOAD TICKERS
# =========================================================
tickers = pd.read_csv(TICKERS_PATH)["ticker"].tolist()

# =========================================================
# FEATURE DEFINITIONS (MUST MATCH TRAINING)
# =========================================================
DEVIATION_FEATURES = [
    # 🚀 Volume & Surge
    'volume_change',
    'volume_rroc',
    'previous_volume_change',
    'previous_volume_rroc',
    'volume_to_avg_30d',
    'volume_percentile_30d',
    'vol_momentum_ratio',
    'volume_price_corr_10d',

    # 📈 Price Action / Momentum
    'previous_price_change',
    'momentum_3',
    'ema_diff_12_26',
    'price_ratio',
    'price_percentile_10d',
    'bb_position',

    # 📉 Volatility / Compression
    'volatility_10',
    'rolling_range_5d',
    'bb_width',
    'skew',

    # 🧠 Market Context / Microstructure
    'intraday_strength',
    'price_to_volume_corr_10d',
    'overnight_return',

    # 📊 Behavioral Signals
    'reversal_candle_flag',

    # 📎 Macro / Benchmark Context
    'spy_return_1d',
    'spy_return_3d',
    'spy_return_5d',
    'spy_return_10d'
]

FINAL_FEATURES = [
    'price_change_1d','price_change_3d','price_change_5d','price_change_10d',
    'volume_change_1d','volume_change_3d','volume_change_5d','volume_change_10d',

    'price_to_ma_3d', 'price_to_ma_5d','price_to_ma_10d',

    'bb_width_3d', 'bb_width_5d','bb_width_10d',

    'RSI_3d', 'RSI_5d','RSI_10d',

    'MACD_diff_3d', 'MACD_diff_5d','MACD_diff_10d',

    'ATR_3d', 'ATR_5d','ATR_10d',

    'price_percentile_3d', 'price_percentile_5d', 'price_percentile_10d',
    'volume_percentile_3d', 'volume_percentile_5d', 'volume_percentile_10d',

    'deviation_score_1d','deviation_score_3d','deviation_score_5d','deviation_score_10d',

    'spy_return_1d','spy_return_3d','spy_return_5d','spy_return_10d',

    'overnight_gap',
    'high_low_ratio_1d','high_low_ratio_3d','high_low_ratio_5d','high_low_ratio_10d'
]

# =========================================================
# GLOBALS (PER-WORKER, LOADED IN init_worker)
# =========================================================
MODELS = None
BUYERS_MODEL = None
SELLERS_MODEL = None
spy_df = None
spy_returns = None  # kept as-is from your script
SCALER = None
SCALER_FEATURES = None

# =========================================================
# FEATURE ENGINEERING (UNCHANGED LOGIC)
# =========================================================
def compute_features(df):
    try:
        global spy_df, BUYERS_MODEL, SELLERS_MODEL

        # === Prepare base ===
        df = df.reset_index(drop=True)
        df['timestamp'] = pd.to_datetime(df['timestamp']).dt.date
        spy_df['timestamp'] = pd.to_datetime(spy_df['timestamp']).dt.date
        df = df.merge(spy_df, on='timestamp', how='left')
        df.reset_index(drop=True, inplace=True)

        # === Basic price/volume returns ===
        df["price_change"] = df["Close"].pct_change()
        df["previous_price_change"] = df["price_change"].shift(1)
        df["volume_change"] = df["Volume"].pct_change()
        df["previous_volume_change"] = df["volume_change"].shift(1)

        # === Rate of rate of change ===
        df["volume_rroc"] = df["volume_change"].diff()
        df["previous_volume_rroc"] = df["volume_rroc"].shift(1)

        # === Rolling volume structure ===
        df["volume_to_avg_30d"] = df["Volume"] / df["Volume"].rolling(30).mean()
        df["volume_percentile_30d"] = df["Volume"].rolling(30).apply(
            lambda x: np.argsort(np.argsort(x.to_numpy()))[-1] / (len(x) - 1)
            if len(x) > 1 else np.nan, raw=False
        )

        # === Ratios & correlations ===
        df["price_ratio"] = df["Close"].shift(1) / df["Open"].shift(1)
        df["momentum_3"] = df["Close"].shift(1) / df["Close"].shift(4) - 1
        df["vol_momentum_ratio"] = df["momentum_3"] / (df["volume_change"].abs().shift(1) + 1e-9)
        df["price_to_volume_corr_10d"] = df["Close"].shift(1).rolling(10).corr(df["Volume"].shift(1))
        df["volume_price_corr_10d"] = df["Volume"].shift(1).rolling(10).corr(df["Close"].shift(1))

        # === MACD ===
        ema_12 = df["Close"].shift(1).ewm(span=12, adjust=False).mean()
        ema_26 = df["Close"].shift(1).ewm(span=26, adjust=False).mean()
        df["ema_diff_12_26"] = ema_12 - ema_26

        # === Bollinger Bands & Percentiles ===
        mean_20 = df["Close"].shift(1).rolling(20).mean()
        std_20 = df["Close"].shift(1).rolling(20).std()
        upper_bb = mean_20 + 2 * std_20
        lower_bb = mean_20 - 2 * std_20
        df["bb_width"] = (upper_bb - lower_bb) / mean_20
        df["bb_position"] = (df["Close"].shift(1) - lower_bb) / (upper_bb - lower_bb + 1e-9)
        df["price_percentile_10d"] = df["Close"].shift(1).rolling(10).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1]
        )

        # === Volatility, Range, Candle structure ===
        df["volatility_10"] = df["Close"].shift(1).pct_change().rolling(10).std()
        df["atr_14"] = (df["High"].shift(1) - df["Low"].shift(1)).rolling(14).mean()
        df["rolling_range_5d"] = df["High"].shift(1).rolling(5).max() - df["Low"].shift(1).rolling(5).min()
        df["rolling_range_10d"] = df["High"].shift(1).rolling(10).max() - df["Low"].shift(1).rolling(10).min()
        df["skew"] = df["Close"].shift(1).rolling(10).apply(lambda x: pd.Series(x).skew())
        df["intraday_strength"] = (df["Close"].shift(1) - df["Open"].shift(1)) / (df["High"].shift(1) - df["Low"].shift(1) + 1e-9)
        wick = df["High"].shift(1) - df[["Open", "Close"]].shift(1).max(axis=1)
        body = (df["Open"].shift(1) - df["Close"].shift(1)).abs()
        df["reversal_candle_flag"] = ((wick > 2 * body) & (body / (df["High"].shift(1) - df["Low"].shift(1) + 1e-9) < 0.5)).astype(int)

        # === Overnight Return ===
        df["overnight_return"] = df["Open"].shift(1) / df["Close"].shift(2) - 1

        # === Rolling technical indicators ===
        for window in [1, 3, 5, 10]:
            delta = df["Close"].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window).mean()
            rs = gain / (loss + 1e-6)
            df[f"RSI_{window}d"] = 100 - (100 / (1 + rs))

            ema_fast = df["Close"].ewm(span=window, adjust=False).mean()
            ema_slow = df["Close"].ewm(span=2 * window, adjust=False).mean()
            df[f"MACD_diff_{window}d"] = ema_fast - ema_slow

            high = df["High"].rolling(window).max()
            low = df["Low"].rolling(window).min()
            close = df["Close"]
            tr = pd.concat([
                high - low,
                (high - close.shift()).abs(),
                (low - close.shift()).abs()
            ], axis=1).max(axis=1)
            df[f"ATR_{window}d"] = tr.rolling(window).mean()

            df[f"price_change_{window}d"] = df["Close"].pct_change(window)
            df[f"volume_change_{window}d"] = df["Volume"].pct_change(window)
            df[f"price_to_ma_{window}d"] = df["Close"] / (df["Close"].rolling(window).mean() + 1e-9)
            df[f"bb_width_{window}d"] = (df["Close"].rolling(window).std() * 4) / (df["Close"].rolling(window).mean() + 1e-9)
            df[f"price_percentile_{window}d"] = df["Close"].rolling(window).apply(
                lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) == window else np.nan, raw=False
            )
            df[f"volume_percentile_{window}d"] = df["Volume"].rolling(window).apply(
                lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) == window else np.nan, raw=False
            )

        # === Deviation Scores (exact window loop) ===
        X_df = df[DEVIATION_FEATURES]
        y = df["price_change"].to_numpy()
        buyers_pred = BUYERS_MODEL.predict(xgb.DMatrix(X_df))
        sellers_pred = SELLERS_MODEL.predict(xgb.DMatrix(X_df))
        for window in [1, 3, 5, 10]:
            scores = np.full(len(df), np.nan)
            y_all = sliding_window_view(y, window)
            for i in range(window, len(df)):
                y_slice = y_all[i - window]
                buyers = y_slice > 0
                sellers = y_slice < 0
                buyer_dev = seller_dev = 0
                if buyers.any():
                    buyer_actuals = y_slice[buyers]
                    buyer_preds = buyers_pred[i - window:i][buyers]
                    buyer_dev = np.abs(buyer_actuals - buyer_preds).mean()
                if sellers.any():
                    seller_actuals = y_slice[sellers]
                    seller_preds = sellers_pred[i - window:i][sellers]
                    seller_dev = np.abs(seller_preds - seller_actuals).mean()
                scores[i] = 100 * np.mean([buyer_dev, seller_dev])
            df[f"deviation_score_{window}d"] = scores

        # === Overnight gap & structural ratios ===
        df["overnight_gap"] = df["Open"] / df["Close"].shift(1) - 1
        for window in [1, 3, 5, 10]:
            high = df["High"].rolling(window).max()
            low = df["Low"].rolling(window).min()
            df[f"high_low_ratio_{window}d"] = high / (low + 1e-9)

        # === Final cleanup ===
        df = df.replace([np.inf, -np.inf], np.nan).infer_objects(copy=False)
        df = df.astype("float32", errors="ignore")

        keep_cols = ["timestamp"] + FINAL_FEATURES
        return df[keep_cols]

    except Exception as e:
        print(f"❌ Error processing: {e}")
        traceback.print_exc()
        return None

# =========================================================
# PER-TICKER WRAPPER (RUNS IN WORKERS)
# =========================================================
def wrapper(ticker):
    try:
        global spy_df

        path = os.path.join(TEST_OHLC_FOLDER, f"{ticker}.csv")
        if not os.path.exists(path):
            return None

        df = pd.read_csv(path, parse_dates=["timestamp"])
        df = df[
            (df['timestamp'] >= pd.Timestamp("2023-10-01")) &
            (df['timestamp'] <= pd.Timestamp("2025-12-16"))
        ]
        if df.empty:
            return None

        # === Daily-level liquidity filtering (per-day mask, not whole-ticker skip) ===
        df["dv"] = df["Close"] * df["Volume"]
        df["dv_10d_avg"] = df["dv"].rolling(10, min_periods=10).mean()

        mask = (
            (df["dv_10d_avg"] >= 10_000_000) &
            (df["Volume"] >= 250_000)
        )
        filtered_df = df[mask].copy()

        if filtered_df.empty:
            print(f"⛔ {ticker} skipped — no days pass DV/Volume filters")
            return None

        df = filtered_df

        # === Feature computation ===
        df = compute_features(df)
        if df is None or df.empty:
            return None

        # === Model scoring (ensemble scores per row) ===
        df["ticker"] = ticker

        # NEW: scale ALL FINAL_FEATURES before prediction
        X_scaled = apply_global_scaler_df(df[FINAL_FEATURES], SCALER)

        for i, m in enumerate(MODELS):
            df[f"score_{i}"] = m.predict(X_scaled)

        gc.collect()

        return df[["timestamp", "ticker"] + FINAL_FEATURES + [f"score_{i}" for i in range(len(MODELS))]]

    except Exception as e:
        print(f"❌ Wrapper failed for {ticker}: {e}")
        traceback.print_exc()
        return None

def _npz_get(npz, *names):
    for n in names:
        if n in npz.files:
            return npz[n]
    return None

def load_global_scaler(path):
    """
    Supports common saved formats:
      - med/mad/c (+ optional feature_names)
      - median/mad/c
      - center/scale
    """
    npz = np.load(path, allow_pickle=True)

    med = _npz_get(npz, "med", "median", "center")
    mad = _npz_get(npz, "mad", "mads", "scale")
    c   = _npz_get(npz, "c", "clip", "tanh_c")

    feat_names = _npz_get(npz, "feature_names", "features", "cols", "columns")

    if med is None or mad is None:
        raise ValueError(f"Global scaler missing med/mad (or center/scale). Keys={npz.files}")

    med = np.asarray(med, dtype=np.float32).reshape(-1)
    mad = np.asarray(mad, dtype=np.float32).reshape(-1)
    if c is None:
        c = 6.0  # safe default if you used robust_tanh_normalize(c=6.0)
    else:
        c = float(np.asarray(c).reshape(-1)[0])

    if feat_names is not None:
        feat_names = np.asarray(feat_names).astype(str).tolist()

    return {"med": med, "mad": mad, "c": c, "feature_names": feat_names}

def apply_global_scaler_df(X_df, scaler):
    """
    Applies robust tanh scaling:
        z = (x - med) / (mad + eps)
        z = tanh(z / c) * c
    If scaler has feature_names, aligns by column name.
    Otherwise assumes order == FINAL_FEATURES order.
    """
    eps = 1e-9

    X = X_df.astype(np.float32, errors="ignore").copy()

    feat_names = scaler.get("feature_names", None)
    med = scaler["med"]
    mad = scaler["mad"]
    c = scaler["c"]

    if feat_names is not None:
        # align med/mad to the dataframe columns by name
        if len(feat_names) != len(med) or len(feat_names) != len(mad):
            raise ValueError("Scaler feature_names length does not match med/mad length")

        med_map = dict(zip(feat_names, med))
        mad_map = dict(zip(feat_names, mad))

        # only scale columns present in X
        cols = [col for col in X.columns if col in med_map and col in mad_map]
        if not cols:
            raise ValueError("No overlapping columns between scaler and X_df")

        med_vec = np.array([med_map[c_] for c_ in cols], dtype=np.float32)
        mad_vec = np.array([mad_map[c_] for c_ in cols], dtype=np.float32)

        Z = X[cols].to_numpy(dtype=np.float32)
        Z = (Z - med_vec) / (mad_vec + eps)
        Z = np.tanh(Z / c) * c
        X.loc[:, cols] = Z
        return X

    # fallback: assume exact order matches
    if X.shape[1] != len(med) or X.shape[1] != len(mad):
        raise ValueError(
            f"Scaler shape mismatch: X has {X.shape[1]} cols, med={len(med)}, mad={len(mad)}. "
            "Save feature_names in scaler OR ensure FINAL_FEATURES order matches training."
        )

    Z = X.to_numpy(dtype=np.float32)
    Z = (Z - med) / (mad + eps)
    Z = np.tanh(Z / c) * c
    return pd.DataFrame(Z, columns=X.columns, index=X.index)

# =========================================================
# WORKER INITIALIZER (LOAD MODELS + SPY CONTEXT ONCE/WORKER)
# =========================================================
def init_worker():
    global MODELS, BUYERS_MODEL, SELLERS_MODEL, spy_df, spy_returns
    global SCALER, SCALER_FEATURES

    # === Load global scaler (NEW) ===
    SCALER = load_global_scaler(GLOBAL_SCALER_PATH)
    SCALER_FEATURES = SCALER.get("feature_names", None)

    model_paths = [
        "Models/Model_1.pkl",
        "Models/Model_2.pkl",
        "Models/Model_3.pkl",
        "Models/Model_4.pkl",
        "Models/Model_5.pkl",
        "Models/Model_6.pkl",
        "Models/Model_7.pkl",
        "Models/Model_8.pkl",
        "Models/Model_9.pkl",
        "Models/Model_10.pkl"
    ]
    MODELS = [joblib.load(p) for p in model_paths]

    SELLERS_MODEL = xgb.Booster()
    SELLERS_MODEL.load_model("Models/Negative_Deviation_Model.json")

    BUYERS_MODEL = xgb.Booster()
    BUYERS_MODEL.load_model("Models/Positive_Deviation_Model.json")

    spy_df_local = pd.read_csv(SPY_PATH, skiprows=3, header=None)
    spy_df_local.columns = ['timestamp', 'Close', 'High', 'Low', 'Open', 'Volume']
    spy_df_local['timestamp'] = pd.to_datetime(spy_df_local['timestamp']).dt.date
    spy_df_local['spy_return'] = spy_df_local['Close'].pct_change()
    for window in [1, 3, 5, 10]:
        spy_df_local[f'spy_return_{window}d'] = spy_df_local['Close'].pct_change(window)

    spy_returns = spy_df_local.set_index("timestamp")[['spy_return_1d', 'spy_return_3d', 'spy_return_5d', 'spy_return_10d']]
    spy_df = spy_df_local[['timestamp', 'spy_return_1d', 'spy_return_3d', 'spy_return_5d', 'spy_return_10d']]

# =========================================================
# STAGE 1: GENERATE HISTORICAL PREDICTIONS CSV
# =========================================================
def generate_historical_predictions():
    print(f"✅ Starting multiprocess with {len(tickers)} tickers...")

    ctx = mp.get_context("spawn")  # still needed on macOS
    with ctx.Pool(processes=4, initializer=init_worker) as pool:
        results = []
        for r in tqdm(pool.imap_unordered(wrapper, tickers), total=len(tickers), desc="Scoring tickers"):
            results.append(r)

    # Combine and compute per-day ensemble ranks -> conviction_score
    all_predictions = [df.dropna() for df in results if df is not None]
    if not all_predictions:
        print("⚠️ No predictions generated (all tickers failed/filtered).")
        return False

    for i, df in enumerate(all_predictions):
        assert list(df.columns) == list(all_predictions[0].columns), f"❌ Column mismatch in df {i}"

    df_final = pd.concat(all_predictions)
    model_cols = [col for col in df_final.columns if col.startswith("score_")]

    # Step 1: Compute ranks per model (0 = best)
    for col in model_cols:
        df_final[col + "_rank"] = (
            df_final.groupby("timestamp")[col]
            .transform(lambda x: pd.Series(-x).rank(method="first").sub(1))
        )

    rank_cols = [col + "_rank" for col in model_cols]
    df_final["conviction_score"] = df_final[rank_cols].mean(axis=1)

    print(f"✅ Final shape: {df_final.shape}")
    print(f"✅ Memory usage: {df_final.memory_usage(deep=True).sum() / 1e6:.2f} MB")

    # Step 2: Sort by timestamp and final_score (higher is better)
    df_final["final_score"] = -df_final["conviction_score"]  # higher = better
    df_final_sorted = df_final.sort_values(["timestamp", "final_score"], ascending=[True, False])

    df_final_sorted.to_csv(PREDICTIONS_OUTPUT, index=False)
    print(f"✅ Saved temporally adjusted predictions to {PREDICTIONS_OUTPUT}")

    gc.collect()
    return True

# =========================================================
# BACKTEST HELPERS (UNCHANGED LOGIC)
# =========================================================
def load_data():
    preds = pd.read_csv(PREDICTIONS_PATH)
    preds["timestamp"] = pd.to_datetime(preds["timestamp"]).dt.date
    preds = preds[(preds["timestamp"] >= START_DATE) & (preds["timestamp"] <= END_DATE)]

    data = {}
    for f in os.listdir(DATA_FOLDER):
        if not f.endswith(".csv"):
            continue
        tkr = f.replace(".csv", "")
        if tkr in BLACKLIST:
            continue
        df = pd.read_csv(os.path.join(DATA_FOLDER, f), parse_dates=["timestamp"])
        df = df.set_index("timestamp")
        df.index = df.index.date
        data[tkr] = df

    dates = sorted(preds["timestamp"].unique())
    return preds, data, dates

def load_spy_atr():
    spy = pd.read_csv("data/spy_data.csv")

    spy = spy.drop(index=0).reset_index(drop=True)
    spy.columns = ["Date", "Close", "High", "Low", "Open", "Volume"]

    spy["Date"] = pd.to_datetime(spy["Date"])
    for col in ["Close", "High", "Low", "Open"]:
        spy[col] = spy[col].astype(float)

    spy = spy.set_index("Date")
    spy.index = spy.index.date

    hl = spy["High"] - spy["Low"]
    hc = (spy["High"] - spy["Close"].shift()).abs()
    lc = (spy["Low"] - spy["Close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)

    spy["ATR10"] = tr.rolling(5).mean()
    spy["ATR_pct"] = spy["ATR10"] / spy["Close"]

    return spy["ATR_pct"].to_dict()

def snapshot_value(day, portfolio, cash, data):
    total = cash
    for pos in portfolio:
        if pos is None:
            continue
        tkr = pos["ticker"]
        if tkr in data and day in data[tkr].index:
            total += float(data[tkr].loc[day, "Close"]) * pos["shares"]
    return total

def calc_cagr(pv_df):
    start_val = pv_df["Total"].iloc[0]
    end_val = pv_df["Total"].iloc[-1]
    days = (pv_df["Date"].iloc[-1] - pv_df["Date"].iloc[0]).days
    years = days / 365.25
    return (end_val / start_val) ** (1 / years) - 1 if years > 0 else np.nan

def calc_max_drawdown(series):
    cum = series / series.iloc[0]
    roll_max = cum.cummax()
    dd = (cum - roll_max) / roll_max
    return dd.min()

def calc_sharpe(daily_returns, rf=0.0):
    excess = daily_returns - rf / 252
    std = excess.std()
    return np.sqrt(252) * excess.mean() / std if std != 0 else np.nan

def calc_sortino(daily_returns, rf=0.0):
    excess = daily_returns - rf / 252
    downside = excess[excess < 0]
    dd_std = downside.std()
    return np.sqrt(252) * excess.mean() / dd_std if dd_std != 0 else np.nan

def calc_calmar(cagr, max_dd):
    if pd.isna(max_dd) or max_dd == 0:
        return np.nan
    return cagr / abs(max_dd)

def calc_stability(pv_df):
    y = np.log(pv_df["Total"])
    x = np.arange(len(y))
    slope, intercept = np.polyfit(x, y, 1)
    y_pred = slope * x + intercept
    ss_res = ((y - y_pred)**2).sum()
    ss_tot = ((y - y.mean())**2).sum()
    return 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

def print_stats(eq_df, trades_df):
    eq_df = eq_df.copy()
    eq_df["Date"] = pd.to_datetime(eq_df["Date"])
    eq_df["Return"] = eq_df["Total"].pct_change().fillna(0)
    daily_returns = eq_df["Return"]

    cagr = calc_cagr(eq_df)
    sharpe = calc_sharpe(daily_returns)
    sortino = calc_sortino(daily_returns)
    max_dd = calc_max_drawdown(eq_df["Total"])
    calmar = calc_calmar(cagr, max_dd)
    vol = daily_returns.std() * np.sqrt(252)
    stability = calc_stability(eq_df)
    daily_winrate = (daily_returns > 0).mean() * 100

    print("\n=== Portfolio Metrics ===")
    print(f"CAGR:               {cagr*100:.2f}%")
    print(f"Sharpe:             {sharpe:.3f}")
    print(f"Sortino:            {sortino:.3f}")
    print(f"Max Drawdown:       {max_dd*100:.2f}%")
    print(f"Calmar:             {calmar:.3f}")
    print(f"Annual Volatility:  {vol*100:.2f}%")
    print(f"Stability (R²):     {stability:.3f}")
    print(f"Daily Win Rate:     {daily_winrate:.2f}%")

    sells = trades_df[trades_df["ACTION"] == "SELL"]
    trades_per_year = len(sells) / ((eq_df["Date"].iloc[-1] - eq_df["Date"].iloc[0]).days / 365.25)

    print(f"Trades/Year:        {trades_per_year:.1f}")

    if sells.empty:
        print("No SELL trades.")
        return

    winners = sells[sells["RETURN_%"] > 0]["RETURN_%"]
    losers = sells[sells["RETURN_%"] <= 0]["RETURN_%"]
    profit_factor = abs(winners.sum() / losers.sum()) if len(losers) else np.inf

    print("\n=== Trade Stats (SELL legs) ===")
    print(f"Trades:             {len(sells)}")
    print(f"Win Rate:           {(len(winners)/len(sells)*100):.2f}%")
    print(f"Avg Trade:          {sells['RETURN_%'].mean():.2f}%")
    print(f"Median Trade:       {sells['RETURN_%'].median():.2f}%")
    print(f"Best Trade:         {sells['RETURN_%'].max():.2f}%")
    print(f"Worst Trade:        {sells['RETURN_%'].min():.2f}%")
    print(f"Avg Winner:         {winners.mean():.2f}%")
    print(f"Avg Loser:          {losers.mean():.2f}%")
    print(f"Profit Factor:      {profit_factor:.2f}")

# =========================================================
# STAGE 2: BACKTEST (UNCHANGED LOGIC)
# =========================================================
def run_backtest():
    preds, data, dates = load_data()
    spy_atr_pct = load_spy_atr()

    cash = INITIAL_CASH
    portfolio = [None] * TOTAL_SLOTS

    trade_history = []
    equity_curve = []

    regime_on = True

    for i, today in enumerate(dates):
        if i + 1 >= len(dates):
            break
        next_day = dates[i + 1]

        # ============================
        # SPY REGIME FILTER
        # ============================
        today_atr = spy_atr_pct.get(today, None)

        if today_atr is not None:
            if today_atr > ATR_THRESHOLD and regime_on:
                regime_on = False
                for idx, pos in enumerate(portfolio):
                    if pos is None:
                        continue
                    tkr = pos["ticker"]
                    if tkr in data and next_day in data[tkr].index:
                        sell_px = float(data[tkr].loc[next_day, "Open"])
                        cash += sell_px * pos["shares"]
                        trade_history.append({
                            "DATE": next_day,
                            "ACTION": "SELL",
                            "TICKER": tkr,
                            "PRICE": sell_px,
                            "SHARES": pos["shares"],
                            "BUY_PRICE": pos["buy_price"],
                            "RETURN_%": (sell_px / pos["buy_price"] - 1) * 100,
                            "HOLD_DAYS": i - pos["buy_index"],
                            "BUY_DATE": dates[pos["buy_index"] + 1],
                            "SELL_DATE": next_day
                        })
                    portfolio[idx] = None

            elif today_atr <= ATR_THRESHOLD and not regime_on:
                regime_on = True

        # ============================
        # SELL ONLY IF REGIME ON
        # ============================
        if regime_on:
            for idx, pos in enumerate(portfolio):
                if pos is None:
                    continue
                hold_bars = i - pos["buy_index"]
                if hold_bars >= HOLD_DAYS:
                    tkr = pos["ticker"]
                    if tkr in data and next_day in data[tkr].index:
                        sell_px = float(data[tkr].loc[next_day, "Open"])
                        cash += sell_px * pos["shares"]
                        trade_history.append({
                            "DATE": next_day,
                            "ACTION": "SELL",
                            "TICKER": tkr,
                            "PRICE": sell_px,
                            "SHARES": pos["shares"],
                            "BUY_PRICE": pos["buy_price"],
                            "RETURN_%": (sell_px / pos["buy_price"] - 1) * 100,
                            "HOLD_DAYS": hold_bars,
                            "BUY_DATE": dates[pos["buy_index"] + 1],
                            "SELL_DATE": next_day
                        })
                    portfolio[idx] = None

        # ============================
        # BUY UP TO 1 STOCK PER DAY (1 EMPTY SLOT)
        # ============================
        if regime_on:
            day_df = preds[preds["timestamp"] == today]

            if not day_df.empty:
                ranked = day_df.sort_values("conviction_score")

                empty_slots = [j for j, p in enumerate(portfolio) if p is None][:1]
                buys_done = 0

                for _, row in ranked.iterrows():
                    if buys_done >= len(empty_slots):
                        break

                    slot = empty_slots[buys_done]
                    tkr = row["ticker"]

                    if tkr in BLACKLIST or tkr not in data:
                        continue
                    df_tkr = data[tkr]

                    if next_day not in df_tkr.index or today not in df_tkr.index:
                        continue

                    idx_today = list(df_tkr.index).index(today)
                    start_idx = max(0, idx_today - 5)
                    window = df_tkr.iloc[start_idx:idx_today]

                    recent_moves = window["Close"].pct_change().dropna()
                    recent_gaps = (window["Open"] / window["Close"].shift(1) - 1).dropna()

                    if (recent_moves < -0.15).any() or (recent_gaps.abs() > 0.1).any():
                        continue

                    buy_px = float(df_tkr.loc[next_day, "Open"])
                    allocation = min(cash, TARGET_SLOT_VALUE)
                    shares = int(allocation // buy_px)
                    if shares <= 0:
                        continue

                    cost = shares * buy_px
                    cash -= cost
                    portfolio[slot] = {
                        "ticker": tkr,
                        "shares": shares,
                        "buy_price": buy_px,
                        "buy_index": i
                    }
                    trade_history.append({
                        "DATE": next_day,
                        "ACTION": "BUY",
                        "TICKER": tkr,
                        "PRICE": buy_px,
                        "SHARES": shares
                    })

                    buys_done += 1

        # ============================
        # RECORD EQUITY
        # ============================
        total_val = snapshot_value(next_day, portfolio, cash, data)
        equity_curve.append((next_day, total_val))

    # ============================
    # SAVE RESULTS
    # ============================
    trades = pd.DataFrame(trade_history)
    trades.to_csv("backtest-results/trade_history.csv", index=False)

    eq = pd.DataFrame(equity_curve, columns=["Date", "Total"])
    eq.to_csv("backtest-results/portfolio_values.csv", index=False)

    if not eq.empty:
        print(f"Final value: {eq['Total'].iloc[-1]:,.2f}")
        print(f"Return %: {(eq['Total'].iloc[-1] / INITIAL_CASH - 1) * 100:.2f}%")
    else:
        print("No trades executed.")

    if not eq.empty:
        print_stats(eq, trades)

    if not eq.empty and not trades.empty:
        fig, axs = plt.subplots(2, 1, figsize=(12, 8), height_ratios=[2, 1])

        axs[0].plot(eq["Date"], eq["Total"], color="blue", linewidth=2)
        axs[0].set_title("Portfolio 3 Month Performance")
        axs[0].set_ylabel("Portfolio Value")
        axs[0].grid(alpha=0.3)

        sell_returns = trades[trades["ACTION"] == "SELL"]["RETURN_%"]
        axs[1].bar(
            range(len(sell_returns)),
            sell_returns,
            color=["green" if r > 0 else "red" for r in sell_returns]
        )
        axs[1].axhline(0, color="black", lw=0.8)
        axs[1].set_title("Per-Trade Return (%)")
        axs[1].set_xlabel("Trade #")
        axs[1].set_ylabel("% Return")
        axs[1].grid(alpha=0.2, axis="y")

        plt.tight_layout()
        plt.show()

# =========================================================
# MAIN
# =========================================================
def main():
    ok = generate_historical_predictions()
    if not ok:
        print("⚠️ Skipping backtest because predictions generation failed.")
        return

    if not os.path.exists(PREDICTIONS_PATH):
        print(f"⚠️ Predictions file not found: {PREDICTIONS_PATH}")
        return

    run_backtest()

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
