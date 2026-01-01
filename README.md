# short-term-stock-pipeline

This repo is my short-term stock ranking pipeline. It’s a set of scripts that go from raw OHLCV → engineered features → deviation models → final ranking models → historical backtest → optional daily inference.

## AI / sources disclaimer (read this first)
I used AI tools (mostly ChatGPT) as a coding assistant the same way I use docs and debugging tools: speeding up implementation, refactoring, and helping me write clean scripts and comments. It did not decide what the pipeline should be or what signals matter. The structure, modeling choices, feature design, deviation logic, and the supervised scaler/rotation are mine.

Data comes from Polygon (OHLCV) and Yahoo Finance (SPY), plus standard open-source libs. LightGBM and XGBoost are the learning algorithms.

---

## What the pipeline is actually doing

The core idea is simple:
- build a feature set that describes each stock-day
- compute a “deviation” signal that measures how abnormal recent movement is relative to what the market structure says should happen
- feed that plus the rest of the features into an ensemble of LambdaRank models that ranks stocks each day
- backtest that ranking with a fixed holding rule and a regime filter

There are two model stages:
1) deviation models (two regressors)
2) final ranking models (LightGBM LambdaRank ensemble)

And there are two feature datasets:
1) a deviation training dataset (cross-sectional, one file per day)
2) a final training dataset (per ticker, all days)

People usually miss that part. The deviation dataset is not the final dataset. It’s just training data for the deviation models.

---

## The deviation models

I train two XGBoost regressors:
- buyers model: only trained on days where return > 0
- sellers model: only trained on days where return < 0

These models are not trying to predict direction. They learn what a normal magnitude of move looks like given the structure of the day, separately for up-days vs down-days.

Then during final feature building, I compute rolling deviation scores:
- for each day, predict expected move from both models
- look back over a window of recent returns
- split those days into up-days and down-days
- compute mean absolute error actual vs predicted for each side
- average the two and scale it

That gives deviation_score_1d, 3d, 5d, 10d. Those are just one block of the final feature set.

---

## The final model training and my scaling + rotation

Final models are LightGBM LambdaRank. The target is bucketed within each day using forward returns:
- top 10 = 3
- 11–25 = 2
- 26–50 = 1
- rest = 0

The part I care about most is the global transform I apply before training, because normal scaling treats every feature direction like it matters equally, and ranking problems don’t work like that.

The transform has three steps:

1) robust scaling  
I use median and MAD per feature:
- center by median
- scale by MAD
This holds up better than mean/std because stock features have fat tails and random regime spikes.

2) soft clipping  
After robust scaling:
- tanh(x / 6) * 6
This keeps normal structure but compresses extreme outliers smoothly instead of hard clipping.

3) supervised orthogonal rotation  
I learn an orthogonal matrix W that rotates feature space so the top-k names separate better from the rest within each day. It’s supervised by realized returns (top-k winners vs everyone else), not unsupervised like PCA. It works by sampling winner–loser pairs per day, forming relational difference vectors (winner − loser), accumulating their covariance (difᵀdif), and then taking the eigenvectors to get a stable global rotation basis. 

I save median, MAD, and W into GlobalScaler.npz and then reuse the exact same transform anywhere the final models run.

---

## Run the full pipeline in order

```bash
# 1) Generate deviation training features
# Builds one file per trading day across the universe
python feature_engineering/deviation_features.py
# Outputs: data/deviation-features/YYYY-MM-DD_all_tickers.csv

# 2) Train deviation models (buyers + sellers)
python training/train_deviation_models.py
# Outputs:
#   Models/Positive_Deviation_Model.json
#   Models/Negative_Deviation_Model.json

# 3) Build full feature training set (per ticker)
# This step uses the trained deviation models to compute deviation scores
python feature_engineering/compute_features.py
# Outputs: data/features/{TICKER}_all_days.csv

# 4) Train final ranking models + scaler/rotation
python training/train_model.py
# Outputs:
#   SavedModels.../GlobalScaler.npz
#   Models/Model_*.pkl (or whatever the script names them)

# 5) Run historical scoring + backtest
python backtesting/run_backtest.py
# Outputs:
#   predictions CSV (historical)
#   trade history + equity curve under backtest-results/

# 6) Run daily inference (optional)
# Requires Polygon API key
export POLYGON_API_KEY="YOUR_KEY"
python inference/run_inference.py
# Outputs: predictions/current-predictions/{today}_predictions.csv
