import os
import pandas as pd
import numpy as np
import joblib
import aiohttp
import asyncio
import traceback
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool, cpu_count, get_context
from tqdm import tqdm
from numpy.lib.stride_tricks import sliding_window_view
from zoneinfo import ZoneInfo
import yfinance as yf
import xgboost as xgb
from collections import Counter
import requests

"""
SCRIPT OVERVIEW (for reviewers)

This script performs a full daily inference run of a stock-ranking pipeline and writes a single
consensus-ranked CSV for the most recent trading day present in the fetched data.

What this script does end-to-end:
1) Data acquisition (scale-focused):
   - Pulls ~90 days of daily OHLCV candles for a large ticker universe from Polygon using asyncio
     (network I/O concurrency).
   - Pulls SPY daily prices from Yahoo Finance and converts them into rolling SPY return features
     for market-context conditioning.

2) Universe pruning before heavy compute:
   - Computes 10-day average dollar volume per ticker and filters the universe to retain only
     sufficiently liquid names (>= $10M avg dollar volume on the latest available day).

3) Feature construction (training-consistent):
   - For each ticker, computes the same engineered feature set used at training time:
     momentum/EMA structure, Bollinger positioning/width, volatility and range metrics,
     rolling technical indicators across multiple horizons, and structural behavior signals.
   - Merges SPY return context by exact date to prevent implicit forward-looking leakage.

4) Deviation scoring (model-based):
   - Applies two pretrained XGBoost Booster models:
       • “buyers” model: expected move conditioned on positive-return behavior
       • “sellers” model: expected move conditioned on negative-return behavior
   - Converts their errors over rolling windows (1/3/5/10d) into deviation_score_* features,
     which are treated as core signals by the downstream ranking ensemble.

5) Risk screening:
   - Rejects tickers that exhibit recent instability:
       • any single-day crash > 15% within the last 5 days
       • any overnight gap magnitude > 10% within the last 5 days

6) Ensemble ranking + consensus output:
   - Scores each valid ticker using an ensemble of 10 trained ranking models.
   - Converts each model’s scores into within-day ranks and averages ranks to form a consensus.
   - Saves the final ranked list (timestamp, ticker, avg_rank) for the latest date to:
     predictions/current-predictions/<today>_predictions.csv

"""

# =========================================================
# GLOBALS
# =========================================================

# Paths for the 10-model ensemble used to produce final ranking scores.
model_paths = [
        "Models/Final_Model_1.pkl",
        "Models/Final_Model_2.pkl",
        "Models/Final_Model_3.pkl",
        "Models/Final_Model_4.pkl",
        "Models/Final_Model_5.pkl",
        "Models/Final_Model_6.pkl",
        "Models/Final_Model_7.pkl",
        "Models/Final_Model_8.pkl",
        "Models/Final_Model_9.pkl",
        "Models/Final_Model_10.pkl"
]

# These globals are populated inside worker processes by init_worker().
# - `models` holds the two deviation models (XGBoost Boosters).
# - `spy_df` holds SPY return features for merging market context into each ticker.
models = None
spy_df = None
shared_spy_df = None

# =========================================================
# CONFIG
# =========================================================

# Polygon API key for market data
POLYGON_API_KEY = ""

# Output path for today's ranked predictions
OUTPUT_FOLDER = "predictions/current-predictions"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# "today" is anchored to America/Los_Angeles to align with U.S. market calendar conventions.
today = (datetime.now(ZoneInfo("America/Los_Angeles"))).date()
OUTPUT_CSV = f"{OUTPUT_FOLDER}/{today}_predictions.csv"

# =========================================================
# FEATURE DEFINITIONS
# =========================================================

# Features used by the deviation models.
# These columns must match the feature names used when those deviation models were trained.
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

# Final features required by the ranking models.
# compute_features() returns ONLY these columns for the most recent row in each ticker series.
REQUIRED_FEATURES = [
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
# WORKER INITIALIZER (multiprocessing)
# =========================================================
def init_worker(spy_data):
    """
    This runs once per worker process.
    Each worker loads the pretrained models into memory so they don't get reloaded for every ticker.

    Loaded objects:
      - `model`: list of 10 final ranking models (joblib .pkl)
      - `models`: dict with 2 XGBoost Booster models used for deviation scoring
      - `spy_df`: SPY return feature table used for merging market context
    """
    global model, models, spy_df

    model_paths = [
            "Models/Final_Model_1.pkl",
            "Models/Final_Model_2.pkl",
            "Models/Final_Model_3.pkl",
            "Models/Final_Model_4.pkl",
            "Models/Final_Model_5.pkl",
            "Models/Final_Model_6.pkl",
            "Models/Final_Model_7.pkl",
            "Models/Final_Model_8.pkl",
            "Models/Final_Model_9.pkl",
            "Models/Final_Model_10.pkl"
    ]
    model = [joblib.load(p) for p in model_paths]

    # Deviation models are stored as XGBoost "Booster" objects (JSON model files).
    sellers = xgb.Booster()
    sellers.load_model("Models/Negative_Deviation_Model.json")

    buyers = xgb.Booster()
    buyers.load_model("Models/Positive_Deviation_Model.json")

    models = {
        "Negative_Deviation_Model": sellers,
        "Positive_Deviation_Model": buyers,
    }

    spy_df = spy_data.copy()

# =========================================================
# MARKET DATA FETCH (Polygon, async)
# =========================================================
async def fetch_ticker_data(session, ticker, start_date, end_date):
    """
    Fetch daily OHLCV candles from Polygon for one ticker.

    The returned 'timestamp' is shifted by +1 day after converting to Los Angeles time.
    This matches the pipeline’s convention where a row’s timestamp represents the day
    the prediction is being made for (aligned with training / backtest setup).
    """
    url = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/day/{start_date}/{end_date}?apiKey={POLYGON_API_KEY}"
    try:
        async with session.get(url, timeout=10) as response:
            if response.status == 200:
                data = await response.json()
                if "results" in data:
                    print(f"{ticker} | Latest date: {datetime.fromtimestamp(data['results'][-1]['t'] / 1000)}")
                    print(f"{ticker} | Close: {data['results'][-1]['c']}")
                    return [{
                        "timestamp": datetime.fromtimestamp(ohlc["t"] / 1000, tz=timezone.utc)
                            .astimezone(ZoneInfo("America/Los_Angeles")).date() + timedelta(days=1),
                        "ticker": ticker,
                        "Close": ohlc["c"], "Volume": ohlc["v"], "High": ohlc["h"],
                        "Low": ohlc["l"], "Open": ohlc["o"]
                    } for ohlc in data["results"]]
    except:
        # Any network / parsing failure returns no rows for that ticker.
        return []
    return []

async def fetch_ohlc_data(tickers, start_date, end_date):
    """
    Fetch OHLCV for the full ticker list concurrently.
    Output is a single DataFrame containing rows for all tickers.
    """
    async with aiohttp.ClientSession() as session:
        tasks = [fetch_ticker_data(session, t, start_date, end_date) for t in tickers]
        results = await asyncio.gather(*tasks)

    rows = [row for res in results if res for row in res]
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

# =========================================================
# SPY CONTEXT (Yahoo Finance)
# =========================================================
def get_spy_returns(start, end):
    """
    Download SPY data from Yahoo Finance and compute lagged market-return features.
    The timestamp is also shifted by +1 day to match the Polygon alignment convention.
    """
    spy_df = yf.download("SPY", start=start, end=end, auto_adjust=False)

    # yfinance sometimes returns MultiIndex columns depending on parameters/version.
    if isinstance(spy_df.columns, pd.MultiIndex):
        spy_df.columns = spy_df.columns.get_level_values(0)

    spy_df.reset_index(inplace=True)

    spy_df["timestamp"] = (
        pd.to_datetime(spy_df["Date"])
        .dt.tz_localize("UTC")
        .dt.tz_convert("America/Los_Angeles")
        .dt.date
        + pd.to_timedelta(1, "d")
    )
    spy_df.drop(columns=["Date"], inplace=True)

    spy_df["spy_return"] = spy_df["Close"].pct_change()
    for w in [1, 3, 5, 10]:
        spy_df[f"spy_return_{w}d"] = spy_df["Close"].pct_change(w)

    print("Latest SPY date:", spy_df["timestamp"].iloc[-1])
    print("SPY Close:", spy_df["Close"].iloc[-1])

    return spy_df[["timestamp", "spy_return_1d", "spy_return_3d", "spy_return_5d", "spy_return_10d"]]

# =========================================================
# FEATURE ENGINEERING (per ticker)
# =========================================================
def compute_features(df):
    """
    Build all engineered features for a single ticker time series.

    Output behavior:
      - Returns only the most recent row
      - Returns only REQUIRED_FEATURES (plus timestamp)
      - Any exceptions return None (ticker is skipped)
    """
    try:
        global models, spy_df

        # ---------------------------------------------------------
        # 1) Timestamp normalization + merge SPY context
        # ---------------------------------------------------------
        df = df.reset_index(drop=True)
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.date
        spy_df["timestamp"] = pd.to_datetime(spy_df["timestamp"]).dt.date

        # Merge SPY returns by exact day (no forward fill / no interpolation).
        df = df.merge(spy_df, on="timestamp", how="left")
        df = df.sort_values("timestamp").reset_index(drop=True)

        # ---------------------------------------------------------
        # 2) Base changes used throughout feature computation
        # ---------------------------------------------------------
        df["price_change"] = df["Close"].pct_change()
        df["previous_price_change"] = df["price_change"].shift(1)
        df["volume_change"] = df["Volume"].pct_change()
        df["previous_volume_change"] = df["volume_change"].shift(1)

        df["volume_rroc"] = df["volume_change"].diff()
        df["previous_volume_rroc"] = df["volume_rroc"].shift(1)

        # ---------------------------------------------------------
        # 3) Rolling volume structure and percentiles
        # ---------------------------------------------------------
        df["volume_to_avg_30d"] = df["Volume"] / df["Volume"].rolling(30).mean()
        df["volume_percentile_30d"] = df["Volume"].rolling(30).apply(
            lambda x: np.argsort(np.argsort(x.to_numpy()))[-1] / (len(x) - 1)
            if len(x) > 1 else np.nan, raw=False
        )

        # ---------------------------------------------------------
        # 4) Ratios and correlations (momentum + price/volume coupling)
        # ---------------------------------------------------------
        df["price_ratio"] = df["Close"].shift(1) / df["Open"].shift(1)
        df["momentum_3"] = df["Close"].shift(1) / df["Close"].shift(4) - 1
        df["vol_momentum_ratio"] = df["momentum_3"] / (df["volume_change"].abs().shift(1) + 1e-9)
        df["price_to_volume_corr_10d"] = df["Close"].shift(1).rolling(10).corr(df["Volume"].shift(1))
        df["volume_price_corr_10d"] = df["Volume"].shift(1).rolling(10).corr(df["Close"].shift(1))

        # ---------------------------------------------------------
        # 5) MACD-style EMA difference (12 vs 26)
        # ---------------------------------------------------------
        ema_12 = df["Close"].shift(1).ewm(span=12, adjust=False).mean()
        ema_26 = df["Close"].shift(1).ewm(span=26, adjust=False).mean()
        df["ema_diff_12_26"] = ema_12 - ema_26

        # ---------------------------------------------------------
        # 6) Bollinger metrics + price percentile
        # ---------------------------------------------------------
        mean_20 = df["Close"].shift(1).rolling(20).mean()
        std_20 = df["Close"].shift(1).rolling(20).std()
        upper_bb = mean_20 + 2 * std_20
        lower_bb = mean_20 - 2 * std_20
        df["bb_width"] = (upper_bb - lower_bb) / mean_20
        df["bb_position"] = (df["Close"].shift(1) - lower_bb) / (upper_bb - lower_bb + 1e-9)

        df["price_percentile_10d"] = df["Close"].shift(1).rolling(10).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1]
        )

        # ---------------------------------------------------------
        # 7) Volatility/range and candle structure
        # ---------------------------------------------------------
        df["volatility_10"] = df["Close"].shift(1).pct_change().rolling(10).std()
        df["atr_14"] = (df["High"].shift(1) - df["Low"].shift(1)).rolling(14).mean()
        df["rolling_range_5d"] = df["High"].shift(1).rolling(5).max() - df["Low"].shift(1).rolling(5).min()
        df["rolling_range_10d"] = df["High"].shift(1).rolling(10).max() - df["Low"].shift(1).rolling(10).min()
        df["skew"] = df["Close"].shift(1).rolling(10).apply(lambda x: pd.Series(x).skew())
        df["intraday_strength"] = (df["Close"].shift(1) - df["Open"].shift(1)) / (df["High"].shift(1) - df["Low"].shift(1) + 1e-9)

        # Reversal pattern: large upper wick relative to body (simple heuristic)
        wick = df["High"].shift(1) - df[["Open", "Close"]].shift(1).max(axis=1)
        body = (df["Open"].shift(1) - df["Close"].shift(1)).abs()
        df["reversal_candle_flag"] = (
            (wick > 2 * body) &
            (body / (df["High"].shift(1) - df["Low"].shift(1) + 1e-9) < 0.5)
        ).astype(int)

        # ---------------------------------------------------------
        # 8) Overnight return (open-to-prior-close)
        # ---------------------------------------------------------
        df["overnight_return"] = df["Open"].shift(1) / df["Close"].shift(2) - 1

        # ---------------------------------------------------------
        # 9) Rolling indicator block (1/3/5/10 day horizons)
        # ---------------------------------------------------------
        for window in [1, 3, 5, 10]:
            # RSI
            delta = df["Close"].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window).mean()
            loss = (-delta.where(delta.where(delta < 0, 0)).rolling(window).mean())
            rs = gain / (loss + 1e-6)
            df[f"RSI_{window}d"] = 100 - (100 / (1 + rs))

            # MACD diff (fast EMA minus slow EMA at each window scale)
            ema_fast = df["Close"].ewm(span=window, adjust=False).mean()
            ema_slow = df["Close"].ewm(span=2 * window, adjust=False).mean()
            df[f"MACD_diff_{window}d"] = ema_fast - ema_slow

            # ATR
            high = df["High"].rolling(window).max()
            low = df["Low"].rolling(window).min()
            close = df["Close"]
            tr = pd.concat([
                high - low,
                (high - close.shift()).abs(),
                (low - close.shift()).abs()
            ], axis=1).max(axis=1)
            df[f"ATR_{window}d"] = tr.rolling(window).mean()

            # Rolling price/volume changes
            df[f"price_change_{window}d"] = df["Close"].pct_change(window)
            df[f"volume_change_{window}d"] = df["Volume"].pct_change(window)

            # Price vs moving average (trend positioning)
            df[f"price_to_ma_{window}d"] = df["Close"] / (df["Close"].rolling(window).mean() + 1e-9)

            # Width proxy based on std/mean (Bollinger-style)
            df[f"bb_width_{window}d"] = (df["Close"].rolling(window).std() * 4) / (df["Close"].rolling(window).mean() + 1e-9)

            # Rolling percentiles
            df[f"price_percentile_{window}d"] = df["Close"].rolling(window).apply(
                lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) == window else np.nan, raw=False
            )
            df[f"volume_percentile_{window}d"] = df["Volume"].rolling(window).apply(
                lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) == window else np.nan, raw=False
            )

        # ---------------------------------------------------------
        # 10) Deviation score block (uses two pretrained XGBoost models)
        # ---------------------------------------------------------
        # Concept:
        # - A "buyers" model predicts expected move on positive return days.
        # - A "sellers" model predicts expected move on negative return days.
        # - The deviation score measures average absolute error between predicted and actual,
        #   separately for positive and negative moves, then averages them.
        X_df = df[DEVIATION_FEATURES]
        y = df["price_change"].to_numpy()

        buyers_pred = models["Positive_Deviation_Model"].predict(xgb.DMatrix(X_df))
        sellers_pred = models["Negative_Deviation_Model"].predict(xgb.DMatrix(X_df))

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

        # ---------------------------------------------------------
        # 11) Overnight gap + range ratios
        # ---------------------------------------------------------
        df["overnight_gap"] = df["Open"] / df["Close"].shift(1) - 1

        for window in [1, 3, 5, 10]:
            high = df["High"].rolling(window).max()
            low = df["Low"].rolling(window).min()
            df[f"high_low_ratio_{window}d"] = high / (low + 1e-9)

        # ---------------------------------------------------------
        # 12) Cleanup and return most recent feature row only
        # ---------------------------------------------------------
        df = df.replace([np.inf, -np.inf], np.nan).infer_objects(copy=False)
        df = df.astype("float32", errors="ignore")

        latest = df.iloc[-1:]
        return latest[["timestamp"] + REQUIRED_FEATURES]

    except Exception as e:
        print(f"❌ Error in compute_features: {e}")
        traceback.print_exc()
        return None

# =========================================================
# PER-TICKER WRAPPER (for multiprocessing)
# =========================================================
def wrapper(args):
    """
    Called once per ticker by the multiprocessing pool.

    Inputs:
      - ticker: the symbol
      - df: that ticker's OHLCV time series
      - spy_data: SPY return table used for context

    Output:
      - returns a 1-row dataframe containing features for the latest date (or None if rejected)
    """
    global spy_df, models
    ticker, df, spy_data = args
    spy_df = spy_data

    if df.empty or models is None:
        return None

    # Preserve raw OHLCV to apply risk filters on real price series
    raw_df = df.copy()

    df = compute_features(df)
    if df is None or df.empty:
        return None

    # Use the newest timestamp only
    row = df[df['timestamp'] == df['timestamp'].max()].copy()
    if row.empty:
        return None

    # ---------------------------------------------------------
    # Risk filters: reject unstable names before final ranking
    # ---------------------------------------------------------
    idx_today = len(raw_df) - 1

    if idx_today >= 5:
        # Filter 1: reject any ticker with a single-day drop > 15% in last 5 days
        recent_moves = raw_df["Close"].iloc[idx_today-5:idx_today+1].pct_change().dropna()
        if (recent_moves < -0.15).any():
            return None

        # Filter 2: reject any ticker with an overnight gap > 10% in magnitude in last 5 days
        recent_opens = raw_df["Open"].iloc[idx_today-5:idx_today+1]
        recent_closes = raw_df["Close"].iloc[idx_today-5:idx_today+1]
        overnight_gaps = (recent_opens / recent_closes.shift(1) - 1).dropna()

        if (overnight_gaps.abs() > 0.10).any():
            return None

    # Add ticker label and return the row
    row.loc[:, "ticker"] = ticker
    return row

# =========================================================
# MAIN PIPELINE
# =========================================================
if __name__ == "__main__":
    print("📡 Fetching data...")

    # Universe of tickers
    tickers = pd.read_csv("data/all_tickers.csv")["ticker"].tolist()

    # Fetch 90 calendar days to support rolling windows (30d volume features, etc.)
    start = (today - timedelta(days=90)).strftime("%Y-%m-%d")
    end = today.strftime("%Y-%m-%d")

    # 1) Pull OHLCV from Polygon (async network I/O)
    ohlc_data = asyncio.run(fetch_ohlc_data(tickers, start, end))

    # ---------------------------------------------------------
    # Liquidity filter: keep only tickers with sufficient dollar volume
    # ---------------------------------------------------------
    latest_date = ohlc_data["timestamp"].max()

    # Dollar volume = price * volume
    ohlc_data["dollar_volume"] = ohlc_data["Close"] * ohlc_data["Volume"]
    ohlc_data = ohlc_data.sort_values(["ticker", "timestamp"])

    # 10-day rolling dollar-volume average
    ohlc_data["dv_10d_avg"] = (
        ohlc_data.groupby("ticker")["dollar_volume"]
        .transform(lambda x: x.rolling(10, min_periods=10).mean())
    )

    # Keep only tickers where the most recent day meets the threshold
    latest_rows = ohlc_data[ohlc_data["timestamp"] == latest_date]
    tickers_above_10m = latest_rows[latest_rows["dv_10d_avg"] >= 10_000_000]["ticker"].unique().tolist()

    ohlc_data = ohlc_data[ohlc_data["ticker"].isin(tickers_above_10m)]
    print(f"✅ Done fetching ({len(ohlc_data)} rows)")

    # 2) Pull SPY returns (market context features)
    spy_returns = get_spy_returns(
        start,
        (datetime.strptime(end, "%Y-%m-%d").date() + timedelta(days=1)).strftime("%Y-%m-%d")
    )

    # SPY data is passed to worker initializer so every worker has its own local copy
    shared_spy_df = spy_returns.copy()

    # Group OHLCV by ticker for per-ticker feature computation
    grouped = {ticker: df for ticker, df in ohlc_data.groupby("ticker")}
    args_list = [(ticker, df, spy_returns) for ticker, df in grouped.items()]

    # 3) Multiprocessing: compute features in parallel, ticker by ticker
    with get_context("spawn").Pool(
        processes=cpu_count(),
        initializer=init_worker,
        initargs=(shared_spy_df,)
    ) as pool:
        results = list(tqdm(pool.imap(wrapper, args_list), total=len(args_list)))

    # Keep only tickers that produced a valid feature row
    valid = [r for r in results if r is not None]

    if valid:
        # Load the 10 final ranking models in the main process for scoring
        model_paths = [
                "Models/Final_Model_1.pkl",
                "Models/Final_Model_2.pkl",
                "Models/Final_Model_3.pkl",
                "Models/Final_Model_4.pkl",
                "Models/Final_Model_5.pkl",
                "Models/Final_Model_6.pkl",
                "Models/Final_Model_7.pkl",
                "Models/Final_Model_8.pkl",
                "Models/Final_Model_9.pkl",
                "Models/Final_Model_10.pkl"
        ]
        models = [joblib.load(p) for p in model_paths]

        # Combine all per-ticker rows into one scoring table
        df_all = pd.concat(valid).reset_index(drop=True)
        df_all["predicted_day"] = df_all["timestamp"]

        # Feature set used for the final models (matches REQUIRED_FEATURES)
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

        # Optional warning if feature generation failed for any expected column
        missing = [f for f in FINAL_FEATURES if f not in df_all.columns]
        if missing:
            print("⚠️ Missing features:", missing)

        # Build the numeric feature matrix
        X = df_all[FINAL_FEATURES].fillna(0).values

        # ---------------------------------------------------------
        # Ensemble scoring: each model outputs a raw score per ticker
        # ---------------------------------------------------------
        for i, m in enumerate(models):
            df_all[f"score_{i}"] = m.predict(X)

        # Convert scores into within-day ranks (rank 0 is best)
        for i in range(len(models)):
            df_all[f"rank_{i}"] = df_all.groupby("timestamp")[f"score_{i}"] \
                .transform(lambda x: (-x).rank(method="first") - 1)

        # Consensus: average rank across the 10 models
        rank_cols = [f"rank_{i}" for i in range(len(models))]
        df_all["avg_rank"] = df_all[rank_cols].mean(axis=1)

        # Only output the most recent day available in the fetched dataset
        most_recent_date = df_all["timestamp"].max()
        df_all = df_all[df_all["timestamp"] == most_recent_date]

        # Save ranked tickers (lower avg_rank = higher consensus)
        df_all[["timestamp", "ticker", "avg_rank"]] \
            .sort_values("avg_rank") \
            .to_csv(OUTPUT_CSV, index=False)

        print(f"✅ Saved consensus-ranked predictions to {OUTPUT_CSV}")
    else:
        print("⚠️ No predictions made.")
