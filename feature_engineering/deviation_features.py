import os
import glob
import pickle
import warnings
import numpy as np
import pandas as pd
import multiprocessing as mp
from tqdm import tqdm

"""
SCRIPT OVERVIEW (for reviewers)

This script builds the training dataset for the deviation-model stage of the pipeline by converting
raw per-ticker daily OHLCV histories into a standardized per-day feature snapshot across the ticker universe.

What this script outputs:
- One CSV per trading day saved to: data/deviation-features/
- Each daily file contains many tickers (rows) with the same engineered feature columns plus the realized
  1-day return ("price_change"), which later acts as the regression target.

Why this dataset exists:
- Two regression models are trained from these daily files:
  (1) a “buyers” model trained only on positive-return days
  (2) a “sellers” model trained only on negative-return days
- These models learn the expected magnitude of movement given market/stock conditions.
  Downstream, the gap between expected vs actual movement becomes a deviation signal used in ranking.

High-level flow:
1) Load SPY market data and compute rolling returns (1/3/5/10d) to provide market-context features.
2) For each ticker file:
   - Align dates and merge SPY context
   - Compute engineered features capturing volume surge/acceleration, momentum and EMA spread,
     Bollinger structure, volatility/range behavior, and reversal-candle patterns
   - Apply warmup trimming and liquidity filtering using rolling dollar-volume
3) Parallelize per-ticker feature computation, then regroup all rows by trading day and write
   one consolidated file per day.

"""

# =========================================================
# ENVIRONMENT & WARNINGS
# =========================================================

# Suppress an XGBoost-related filesystem warning that is irrelevant
# for this feature-generation step.
os.environ['XGBOOST_DISABLE_FILE_SYSTEM_IO'] = '1'
warnings.filterwarnings("ignore", category=UserWarning)


# =========================================================
# CONFIG
# =========================================================

# Raw OHLCV input files (one CSV per ticker)
input_path = "data/raw/*.csv"

# Output folder for daily deviation-feature files
output_path = "data/deviation-features/"
os.makedirs(output_path, exist_ok=True)

# All raw ticker files
file_paths = glob.glob(input_path)


# =========================================================
# LOAD SPY MARKET CONTEXT
# =========================================================

# Load SPY price data to provide market-wide context features.
# These returns are later merged into each stock’s daily data.
spy_df = pd.read_csv("data/spy_data.csv", skiprows=3)
spy_df.columns = ['Date', 'Close', 'High', 'Low', 'Open', 'Volume']

# Convert SPY dates to plain date objects
spy_df['Date'] = pd.to_datetime(spy_df['Date']).dt.date

# Compute rolling SPY returns used as contextual features
spy_df['spy_return'] = spy_df['Close'].pct_change()
for window in [1, 3, 5, 10]:
    spy_df[f'spy_return_{window}d'] = spy_df['Close'].pct_change(window)

spy_df = spy_df[['Date', 'spy_return_1d', 'spy_return_3d', 'spy_return_5d', 'spy_return_10d']]


# =========================================================
# DEVIATION FEATURE SET
# =========================================================

# These features are used later by the deviation regression models.
# They emphasize volume structure, momentum, volatility compression,
# intraday behavior, and broader market context.
DEVIATION_FEATURES = [
    'volume_change',
    'volume_rroc',
    'previous_volume_change',
    'previous_volume_rroc',
    'volume_to_avg_30d',
    'volume_percentile_30d',
    'vol_momentum_ratio',
    'volume_price_corr_10d',
    'previous_price_change',
    'momentum_3',
    'ema_diff_12_26',
    'price_ratio',
    'price_percentile_10d',
    'bb_position',
    'volatility_10',
    'rolling_range_5d',
    'bb_width',
    'skew',
    'intraday_strength',
    'price_to_volume_corr_10d',
    'overnight_return',
    'reversal_candle_flag',
    'spy_return_1d',
    'spy_return_3d',
    'spy_return_5d',
    'spy_return_10d'
]


# =========================================================
# UTILITY: CHUNK FILES
# =========================================================

# Splits a list into fixed-size chunks.
# Used to control memory usage during multiprocessing.
def chunk_list(lst, chunk_size):
    for i in range(0, len(lst), chunk_size):
        yield lst[i:i + chunk_size]


# =========================================================
# PROCESS A SINGLE TICKER FILE
# =========================================================

def process_ticker(file_path):
    """
    Loads raw OHLCV data for one ticker and computes
    all deviation-related features on a daily basis.
    """
    try:
        # Load raw data and ensure chronological order
        df = pd.read_csv(file_path, parse_dates=["timestamp"], index_col="timestamp")
        df.sort_index(inplace=True)

        # Extract date for merging with SPY context
        df['Date'] = pd.to_datetime(df.index).to_series().dt.date
        spy_df['Date'] = pd.to_datetime(spy_df['Date']).dt.date

        # Merge market context (SPY returns)
        df = df.merge(spy_df, on='Date', how='left')
        df.reset_index(drop=True, inplace=True)

        # -------------------------------------------------
        # Basic price & volume dynamics
        # -------------------------------------------------
        df["price_change"] = df["Close"].pct_change()
        df["previous_price_change"] = df["price_change"].shift(1)
        df["volume_change"] = df["Volume"].pct_change()
        df["previous_volume_change"] = df["volume_change"].shift(1)

        # Rate of change of volume acceleration
        df["volume_rroc"] = df["volume_change"].diff()
        df["previous_volume_rroc"] = df["volume_rroc"].shift(1)

        # Rolling volume structure
        df["volume_to_avg_30d"] = df["Volume"] / df["Volume"].rolling(30).mean()
        df["volume_percentile_30d"] = df["Volume"].rolling(30).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1]
        )

        # -------------------------------------------------
        # Price ratios and momentum
        # -------------------------------------------------
        df["price_ratio"] = df["Close"].shift(1) / df["Open"].shift(1)
        df["momentum_3"] = df["Close"].shift(1) / df["Close"].shift(4) - 1
        df["vol_momentum_ratio"] = df["momentum_3"] / (df["volume_change"].abs().shift(1) + 1e-9)

        df['price_to_volume_corr_10d'] = df['Close'].shift(1).rolling(10).corr(df['Volume'].shift(1))
        df['volume_price_corr_10d'] = df['Volume'].shift(1).rolling(10).corr(df['Close'].shift(1))

        # -------------------------------------------------
        # Trend and volatility structure
        # -------------------------------------------------
        ema_12 = df["Close"].shift(1).ewm(span=12, adjust=False).mean()
        ema_26 = df["Close"].shift(1).ewm(span=26, adjust=False).mean()
        df["ema_diff_12_26"] = ema_12 - ema_26

        df["price_percentile_10d"] = df["Close"].shift(1).rolling(10).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1]
        )

        rolling_mean = df["Close"].shift(1).rolling(20).mean()
        rolling_std = df["Close"].shift(1).rolling(20).std()
        upper_bb = rolling_mean + 2 * rolling_std
        lower_bb = rolling_mean - 2 * rolling_std
        df["bb_width"] = (upper_bb - lower_bb) / rolling_mean
        df["bb_position"] = (df["Close"].shift(1) - lower_bb) / (upper_bb - lower_bb + 1e-9)

        # -------------------------------------------------
        # Volatility, range, and candle behavior
        # -------------------------------------------------
        df["volatility_10"] = df["Close"].shift(1).pct_change().rolling(10).std()
        df["atr_14"] = (df["High"].shift(1) - df["Low"].shift(1)).rolling(14).mean()
        df["rolling_range_5d"] = df["High"].shift(1).rolling(5).max() - df["Low"].shift(1).rolling(5).min()
        df["rolling_range_10d"] = df["High"].shift(1).rolling(10).max() - df["Low"].shift(1).rolling(10).min()

        df["skew"] = df["Close"].shift(1).rolling(10).apply(lambda x: pd.Series(x).skew())
        df["intraday_strength"] = (
            (df["Close"].shift(1) - df["Open"].shift(1)) /
            (df["High"].shift(1) - df["Low"].shift(1) + 1e-9)
        )

        wick = df["High"].shift(1) - df[["Open", "Close"]].shift(1).max(axis=1)
        body = (df["Open"].shift(1) - df["Close"].shift(1)).abs()
        df["reversal_candle_flag"] = (
            (wick > 2 * body) &
            (body / (df["High"].shift(1) - df["Low"].shift(1) + 1e-9) < 0.5)
        ).astype(int)

        # Overnight gap signal
        df["overnight_return"] = df["Open"].shift(1) / df["Close"].shift(2) - 1

        # -------------------------------------------------
        # Cleanup and liquidity filtering
        # -------------------------------------------------
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna(subset=['price_change'])
        df = df.iloc[30:].reset_index(drop=True)

        keep_cols = ['Date', 'price_change', 'Volume', 'Close'] + DEVIATION_FEATURES
        df = df[keep_cols]

        # Dollar-volume filter to remove illiquid regimes
        df["dv_10d_avg"] = (df["Volume"] * df["Close"]).rolling(10).mean()
        df = df[df["dv_10d_avg"] > 10_000_000]

        df = df.drop(columns=["Volume", "Close", "dv_10d_avg"])

        return df

    except Exception as e:
        print(f"❌ Error processing {file_path}: {e}")
        return None


# =========================================================
# PROCESS FILE BATCH
# =========================================================

def process_batch(file_list):
    result = []
    for file in file_list:
        df = process_ticker(file)
        if df is not None:
            result.append(df)
    return result


# =========================================================
# MAIN EXECUTION
# =========================================================

if __name__ == '__main__':
    chunked_files = list(chunk_list(file_paths, chunk_size=10))

    # Parallel processing across tickers
    with mp.Pool(mp.cpu_count()) as pool:
        all_dfs = list(
            tqdm(
                pool.imap_unordered(process_batch, chunked_files),
                total=len(chunked_files),
                desc="Processing batches"
            )
        )

    # Combine all processed data
    dfs = [df for batch in all_dfs for df in batch if not df.empty]
    full_df = pd.concat(dfs)

    # Save one CSV per trading day
    grouped = full_df.groupby(full_df['Date'])
    for date, group in tqdm(grouped, desc="Saving daily files"):
        if not group.empty:
            fname = os.path.join(output_path, f"{date}_all_tickers.csv")
            group.to_csv(fname, index=False, float_format="%.4f")

    print("✅ Daily stock feature files saved.")
