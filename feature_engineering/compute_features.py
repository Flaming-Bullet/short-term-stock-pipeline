import os
import glob
import pickle
import warnings
import numpy as np
import pandas as pd
import multiprocessing as mp
from tqdm import tqdm
import traceback
from numpy.lib.stride_tricks import sliding_window_view
import xgboost as xgb

"""
============================================================
SCRIPT OVERVIEW — PER-TICKER FEATURE GENERATION (PARALLEL)
============================================================

Purpose
-------
This script converts raw OHLCV time series (one CSV per ticker) into
per-ticker, multi-day feature datasets suitable for training a downstream
ranking/regression model.

High-level flow
---------------
1) Load a universe of raw ticker CSVs.
2) Restrict processing to a predefined ticker universe (data/all_tickers.csv).
3) Skip tickers already processed into output files.
4) In each multiprocessing worker:
   - Load pretrained deviation models (buyer/seller) into memory
   - Load SPY market context returns into memory
5) For each ticker:
   - Parse and normalize timestamps to daily granularity
   - Merge SPY rolling returns as macro context features
   - Compute a large engineered feature set:
       • volume surges, accelerations, percentiles
       • price momentum, EMA spreads, Bollinger structure
       • volatility / range measures and distribution shape
       • reversal candle flags and overnight moves
       • multi-horizon technical expansions (1/3/5/10d)
       • deviation scores computed against expected buyer/seller behavior
   - Build a 5-day forward return target
   - Apply liquidity filters and write output incrementally per ticker

Outputs
-------
For each ticker that survives filtering, data is appended to:
  data/features/{TICKER}_all_days.csv

"""

# ============================================================
# Environment & warnings
# ============================================================
# Disable XGBoost filesystem warnings and suppress noisy user warnings.
# This keeps logs readable when running large batch jobs.
os.environ['XGBOOST_DISABLE_FILE_SYSTEM_IO'] = '1'
warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================
# Input / output configuration
# ============================================================
# Raw OHLCV CSVs (one file per ticker)
input_path = "data/raw/*.csv"

# Where processed per-ticker feature files are written
output_path = "data/features/"
os.makedirs(output_path, exist_ok=True)

# Load all raw ticker files
file_paths_all = glob.glob(input_path)

# ============================================================
# Filter tickers to a fixed universe
# ============================================================
# Only process tickers that are part of a predefined universe.
# This avoids wasting compute on illiquid or irrelevant symbols.
valid_tickers_df = pd.read_csv("data/all_tickers.csv")
valid_tickers = set(valid_tickers_df["ticker"].astype(str).str.strip())

# Keep only raw files whose ticker is in the valid universe
file_paths_all = [
    f for f in file_paths_all
    if os.path.basename(f).replace(".csv", "").strip() in valid_tickers
]

# ============================================================
# Skip already-processed tickers
# ============================================================
# Each ticker writes to a *_all_days.csv file.
# If it already exists, we skip recomputation.
processed_files = set(
    f.replace("_all_days.csv", "")
    for f in os.listdir(output_path)
    if f.endswith("_all_days.csv")
)

file_paths = [
    f for f in file_paths_all
    if os.path.basename(f).replace(".csv", "") not in processed_files
]

# ============================================================
# Feature definitions
# ============================================================
# These are the features required by the deviation models.
# They focus on volume surges, price momentum, volatility,
# and market context.
DEVIATION_FEATURES = [
    'volume_change','volume_rroc','previous_volume_change','previous_volume_rroc',
    'volume_to_avg_30d','volume_percentile_30d','vol_momentum_ratio',
    'volume_price_corr_10d','previous_price_change','momentum_3',
    'ema_diff_12_26','price_ratio','price_percentile_10d','bb_position',
    'volatility_10','rolling_range_5d','bb_width','skew',
    'intraday_strength','price_to_volume_corr_10d','overnight_return',
    'reversal_candle_flag','spy_return_1d','spy_return_3d',
    'spy_return_5d','spy_return_10d'
]

# Final feature set used by the ranking model downstream
FINAL_FEATURES = [
    'price_change_1d','price_change_3d','price_change_5d','price_change_10d',
    'volume_change_1d','volume_change_3d','volume_change_5d','volume_change_10d',
    'price_to_ma_3d','price_to_ma_5d','price_to_ma_10d',
    'bb_width_3d','bb_width_5d','bb_width_10d',
    'RSI_3d','RSI_5d','RSI_10d',
    'MACD_diff_3d','MACD_diff_5d','MACD_diff_10d',
    'ATR_3d','ATR_5d','ATR_10d',
    'price_percentile_3d','price_percentile_5d','price_percentile_10d',
    'volume_percentile_3d','volume_percentile_5d','volume_percentile_10d',
    'deviation_score_1d','deviation_score_3d','deviation_score_5d','deviation_score_10d',
    'spy_return_1d','spy_return_3d','spy_return_5d','spy_return_10d',
    'overnight_gap',
    'high_low_ratio_1d','high_low_ratio_3d','high_low_ratio_5d','high_low_ratio_10d'
]

# ============================================================
# Globals shared across worker processes
# ============================================================
models = None
spy_df = None

def init_worker():
    """
    Runs once per multiprocessing worker.

    Loads:
      - pretrained deviation models (positive-day / negative-day expectation models)
      - SPY daily data, converted into rolling return features used as macro context

    The objective is to avoid re-loading these assets for every ticker.
    """
    global models, spy_df


    neg = xgb.Booster()
    neg.load_model("Models/Negative_Deviation_Model.json")

    pos = xgb.Booster()
    pos.load_model("Models/Positive_Deviation_Model.json")

    models = {
        "Negative_Deviation_Model": neg,
        "Positive_Deviation_Model": pos,
    }

    # Load SPY daily data and compute rolling returns
    spy_df_raw = pd.read_csv("data/spy_data.csv", skiprows=3)
    spy_df_raw.columns = ['Date', 'Close', 'High', 'Low', 'Open', 'Volume']
    spy_df_raw['Date'] = pd.to_datetime(spy_df_raw['Date']).dt.date
    spy_df_raw['spy_return'] = spy_df_raw['Close'].pct_change()

    for window in [1, 3, 5, 10]:
        spy_df_raw[f'spy_return_{window}d'] = spy_df_raw['Close'].pct_change(window)

    spy_df = spy_df_raw[['Date','spy_return_1d','spy_return_3d','spy_return_5d','spy_return_10d']]

# ============================================================
# Utility helpers
# ============================================================
def chunk_list(lst, chunk_size):
    """Split a list into fixed-size chunks for batch processing."""
    for i in range(0, len(lst), chunk_size):
        yield lst[i:i + chunk_size]

def safe_process(file_batch):
    """Wrapper so each batch can be safely mapped in multiprocessing."""
    return [process_ticker(f) for f in file_batch]

# ============================================================
# Core per-ticker processing function
# ============================================================
def process_ticker(file_path):
    try:
        # ------------------------------------------------------------
        # Load raw OHLCV data for a single ticker
        # ------------------------------------------------------------
        df = pd.read_csv(file_path, parse_dates=["timestamp"])

        # Normalize timestamps:
        # - parse as UTC
        # - remove timezone info
        # - keep only the date (daily granularity)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df["timestamp"] = df["timestamp"].dt.tz_convert(None)
        df["timestamp"] = df["timestamp"].dt.date

        # Sort chronologically and prepare merge key
        df.sort_values("timestamp", inplace=True)
        df['Date'] = pd.to_datetime(df['timestamp'])

        # Ensure SPY context dates align and merge market context
        spy_df['Date'] = pd.to_datetime(spy_df['Date'])
        df = df.merge(spy_df, on='Date', how='left')
        df.reset_index(drop=True, inplace=True)

        # Store ticker symbol from filename
        df["ticker"] = os.path.basename(file_path).replace(".csv", "")

        # ------------------------------------------------------------
        # Basic price and volume returns
        # ------------------------------------------------------------
        df["price_change"] = df["Close"].pct_change()
        df["previous_price_change"] = df["price_change"].shift(1)
        df["volume_change"] = df["Volume"].pct_change()
        df["previous_volume_change"] = df["volume_change"].shift(1)

        # Rate-of-rate of change for volume (detecting accelerations)
        df["volume_rroc"] = df["volume_change"].diff()
        df["previous_volume_rroc"] = df["volume_rroc"].shift(1)

        # ------------------------------------------------------------
        # Rolling volume context
        # ------------------------------------------------------------
        df["volume_to_avg_30d"] = df["Volume"] / df["Volume"].rolling(30).mean()

        # Rolling percentile rank of volume within a 30-day window
        ranked_vol = df['Volume'].rolling(30).apply(
            lambda x: np.argsort(np.argsort(x.to_numpy()))[-1] / (len(x) - 1)
            if len(x) > 1 else np.nan,
            raw=False
        )
        df["volume_percentile_30d"] = ranked_vol

        # ------------------------------------------------------------
        # Price ratios and short-term momentum
        # ------------------------------------------------------------
        df["price_ratio"] = df["Close"].shift(1) / df["Open"].shift(1)

        df["momentum_3"] = df["Close"].shift(1) / df["Close"].shift(4) - 1
        df["vol_momentum_ratio"] = df["momentum_3"] / (df["volume_change"].abs().shift(1) + 1e-9)

        # Rolling correlations between price and volume
        df['price_to_volume_corr_10d'] = (
            df['Close'].shift(1).rolling(10).corr(df['Volume'].shift(1))
        )
        df['volume_price_corr_10d'] = (
            df['Volume'].shift(1).rolling(10).corr(df['Close'].shift(1))
        )

        # ------------------------------------------------------------
        # EMA-based momentum (MACD-style signal)
        # ------------------------------------------------------------
        ema_12 = df["Close"].shift(1).ewm(span=12, adjust=False).mean()
        ema_26 = df["Close"].shift(1).ewm(span=26, adjust=False).mean()
        df["ema_diff_12_26"] = ema_12 - ema_26

        # ------------------------------------------------------------
        # Price percentile within recent range
        # ------------------------------------------------------------
        df["price_percentile_10d"] = df["Close"].shift(1).rolling(10).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1]
        )

        # ------------------------------------------------------------
        # Bollinger band structure
        # ------------------------------------------------------------
        rolling_mean = df["Close"].shift(1).rolling(20).mean()
        rolling_std = df["Close"].shift(1).rolling(20).std()
        upper_bb = rolling_mean + 2 * rolling_std
        lower_bb = rolling_mean - 2 * rolling_std

        df["bb_width"] = (upper_bb - lower_bb) / rolling_mean
        df["bb_position"] = (
            (df["Close"].shift(1) - lower_bb) /
            (upper_bb - lower_bb + 1e-9)
        )

        # ------------------------------------------------------------
        # Volatility and range-based features
        # ------------------------------------------------------------
        df["volatility_10"] = df["Close"].shift(1).pct_change().rolling(10).std()
        df["atr_14"] = (df["High"].shift(1) - df["Low"].shift(1)).rolling(14).mean()
        df["rolling_range_5d"] = (
            df["High"].shift(1).rolling(5).max() -
            df["Low"].shift(1).rolling(5).min()
        )
        df["rolling_range_10d"] = (
            df["High"].shift(1).rolling(10).max() -
            df["Low"].shift(1).rolling(10).min()
        )

        # ------------------------------------------------------------
        # Distribution shape and intraday behavior
        # ------------------------------------------------------------
        df["skew"] = df["Close"].shift(1).rolling(10).apply(
            lambda x: pd.Series(x).skew()
        )

        df["intraday_strength"] = (
            (df["Close"].shift(1) - df["Open"].shift(1)) /
            (df["High"].shift(1) - df["Low"].shift(1) + 1e-9)
        )

        # Rolling drawdown context
        df["rolling_max"] = df["Close"].shift(1).rolling(10).max()

        # ------------------------------------------------------------
        # Simple reversal candle pattern
        # ------------------------------------------------------------
        wick = (
            df["High"].shift(1) -
            df[["Open", "Close"]].shift(1).max(axis=1)
        )
        body = (df["Open"].shift(1) - df["Close"].shift(1)).abs()
        df["reversal_candle_flag"] = (
            (wick > 2 * body) &
            (body / (df["High"].shift(1) - df["Low"].shift(1) + 1e-9) < 0.5)
        ).astype(int)

        # ------------------------------------------------------------
        # Overnight gap (open vs prior close)
        # ------------------------------------------------------------
        df["overnight_return"] = df["Open"].shift(1) / df["Close"].shift(2) - 1

        # ------------------------------------------------------------
        # Multi-horizon technical feature expansion
        # ------------------------------------------------------------
        for window in [1, 3, 5, 10]:
            # Directional price/volume moves across a fixed horizon
            df[f'price_change_{window}d'] = df['Close'].pct_change(window)
            df[f'volume_change_{window}d'] = df['Volume'].pct_change(window)

            # Close position within daily range averaged over a window
            skew = (
                (df['Close'] - df['Low']) /
                (df['High'] - df['Low'] + 1e-6)
            ).rolling(window).mean()
            df[f'highlow_skew_{window}d'] = skew

            # Sharpe-like return/std ratios (windowed)
            ret = df['Close'].pct_change()
            df[f'price_ratio_{window}d'] = (
                ret.rolling(window).mean() /
                (ret.rolling(window).std() + 1e-6)
            )

            vol_chg = df['Volume'].pct_change()
            df[f'volume_ratio_{window}d'] = (
                vol_chg.rolling(window).mean() /
                (vol_chg.rolling(window).std() + 1e-6)
            )

            # Rolling percentile ranks (within-window normalization)
            df[f'price_percentile_{window}d'] = df['Close'].rolling(window).apply(
                lambda x: pd.Series(x).rank(pct=True).iloc[-1]
                if len(x) == window else np.nan,
                raw=False
            )
            df[f'volume_percentile_{window}d'] = df['Volume'].rolling(window).apply(
                lambda x: pd.Series(x).rank(pct=True).iloc[-1]
                if len(x) == window else np.nan,
                raw=False
            )

            # RSI computed at each window size
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window).mean()
            rs = gain / (loss + 1e-6)
            df[f'RSI_{window}d'] = 100 - (100 / (1 + rs))

            # ATR derived from true range components, then averaged
            high_low = df['High'] - df['Low']
            high_close = (df['High'] - df['Close'].shift()).abs()
            low_close = (df['Low'] - df['Close'].shift()).abs()
            tr = (
                high_low.to_frame("hl")
                .join(high_close.to_frame("hc"))
                .join(low_close.to_frame("lc"))
                .max(axis=1)
            )
            df[f'ATR_{window}d'] = tr.rolling(window).mean()

            # EMA spread using fast/slow horizons tied to the window size
            ema_fast = df['Close'].ewm(span=window, adjust=False).mean()
            ema_slow = df['Close'].ewm(span=2 * window, adjust=False).mean()
            df[f'MACD_diff_{window}d'] = ema_fast - ema_slow

            # Only compute these for a subset of windows, consistent with downstream expectations
            if window in [3, 5, 10]:
                ma = df['Close'].rolling(window).mean()
                df[f'price_to_ma_{window}d'] = df['Close'] / (ma + 1e-9)

                mean = df['Close'].rolling(window).mean()
                std = df['Close'].rolling(window).std()
                upper_bb = mean + 2 * std
                lower_bb = mean - 2 * std
                df[f'bb_width_{window}d'] = (upper_bb - lower_bb) / (mean + 1e-9)

        # ------------------------------------------------------------
        # Deviation score computation
        # ------------------------------------------------------------
        # Deviation scores quantify how unusual recent returns are relative
        # to the expected (model-predicted) behavior for buyers vs sellers.
        for window in [1, 3, 5, 10]:
            scores = np.full(len(df), np.nan)

            # Model predictions for expected buyer/seller behavior
            X_dev = df[DEVIATION_FEATURES].to_numpy(np.float32)
            dmat = xgb.DMatrix(X_dev, feature_names=DEVIATION_FEATURES)

            full_preds_buyers = models['Positive_Deviation_Model'].predict(dmat)
            full_preds_sellers = models['Negative_Deviation_Model'].predict(dmat)

            price_change = df["price_change"].to_numpy()

            y_all = sliding_window_view(price_change, window)

            for i in range(window, len(df)):
                y_slice = y_all[i - window]

                buyers = y_slice > 0
                sellers = y_slice < 0

                buyer_dev = seller_dev = 0

                if buyers.any():
                    buyer_actuals = y_slice[buyers]
                    buyer_preds = full_preds_buyers[i - window:i][buyers]
                    buyer_dev = np.abs(buyer_actuals - buyer_preds).mean()

                if sellers.any():
                    seller_actuals = y_slice[sellers]
                    seller_preds = full_preds_sellers[i - window:i][sellers]
                    seller_dev = np.abs(seller_preds - seller_actuals).mean()

                scores[i] = 100 * np.mean([buyer_dev, seller_dev])

            df[f'deviation_score_{window}d'] = scores

        # ------------------------------------------------------------
        # Overnight gap and range ratios
        # ------------------------------------------------------------
        df['overnight_gap'] = df['Open'] / df['Close'].shift(1) - 1

        for window in [1, 3, 5, 10]:
            high = df['High'].rolling(window).max()
            low = df['Low'].rolling(window).min()
            df[f'high_low_ratio_{window}d'] = high / (low + 1e-9)

        # ------------------------------------------------------------
        # Target construction (5-day forward return)
        # ------------------------------------------------------------
        df['total_return_5d'] = df['Open'].shift(-6) / df['Open'].shift(-1) - 1
        df['target'] = df['total_return_5d']

        # ------------------------------------------------------------
        # Cleanup and filtering
        # ------------------------------------------------------------
        df['pc1'] = df['Close'].pct_change()
        df['vol_ma10'] = df['Volume'].rolling(10).mean()

        df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=['target'])
        df = df.iloc[10:-3].reset_index(drop=True)

        keep_cols = ['Date','ticker','target','Close','Volume'] + FINAL_FEATURES
        df = df[keep_cols]

        # Liquidity filter to remove unusable trading days
        df["dv_10d_avg"] = (df["Volume"] * df["Close"]).rolling(10).mean()
        df = df[
            (df["dv_10d_avg"] >= 10_000_000) &
            (df["Volume"] >= 250_000)
        ]
        df = df.drop(columns=["Volume", "Close", "dv_10d_avg"])

        if df.empty:
            print(f"⛔ {os.path.basename(file_path)} — no rows left after filtering, skipping save")
            return None

        # Append results to per-ticker output file
        ticker_name = df['ticker'].iloc[0]
        output_file = os.path.join(output_path, f"{ticker_name}_all_days.csv")
        header = not os.path.exists(output_file)
        df.to_csv(output_file, mode='a', header=header, index=False, float_format="%.4f")

        return None

    except Exception as e:
        print(f"❌ Error processing {file_path}: {e}")
        traceback.print_exc()
        return None

# ============================================================
# Multiprocessing entry point
# ============================================================
if __name__ == '__main__':
    # Spawn is used for compatibility and to avoid state leakage across workers.
    mp.set_start_method("spawn", force=True)
    chunked_files = list(chunk_list(file_paths, chunk_size=10))

    # Each worker loads the models + SPY context once via init_worker().
    with mp.Pool(processes=mp.cpu_count() - 1, initializer=init_worker) as pool:
        for _ in tqdm(
            pool.imap_unordered(safe_process, chunked_files),
            total=len(chunked_files),
            desc="Processing"
        ):
            pass
