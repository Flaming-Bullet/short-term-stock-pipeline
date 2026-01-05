import pandas as pd
import numpy as np
import glob
import os
import optuna
import matplotlib.pyplot as plt

from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from datetime import date

"""
SCRIPT OVERVIEW (for reviewers)

This script trains the two auxiliary regression models that power the pipeline’s
“deviation score” feature family.

Rather than ranking stocks directly, these models learn a baseline expectation:
given a day’s engineered market-structure features (volume behavior, momentum,
volatility, and SPY context), what magnitude of price change would be considered
“normal” under similar conditions?

Key design choice: directional separation.
- The BUYERS model is trained only on rows where the target (price_change) is positive.
- The SELLERS model is trained only on rows where the target (price_change) is negative.

Why split the data this way:
- Up moves and down moves are often asymmetric in both frequency and structure.
- Training two specialized regressors avoids forcing a single symmetric model to
  explain both regimes, which can blur the signal the deviation score is intended to capture.

Training procedure (mirrors how these models are used later):
1) Load the precomputed daily deviation-feature datasets (2021+), clip extreme returns,
   and select all numeric columns except Date and the target as inputs.
2) Split the dataset into positive-return rows (buyers_df) and negative-return rows (sellers_df).
3) For each subset:
   - Run a lightweight Optuna search to tune XGBoost hyperparameters using validation RMSE.
   - Refit the best model on the full subset (all available rows for that regime).
   - Save a predicted-vs-actual scatter plot for sanity checking.
   - Save the final model in native XGBoost JSON format for Booster-compatible loading at inference.

Downstream usage:
- At inference time, both models are applied to compute windowed deviation_score_* features:
  rolling absolute error between predicted and realized moves, separately for “buyer days”
  and “seller days,” then averaged. These deviation scores become core inputs to the final
  ranking ensemble.
"""


# =========================================================
# CONFIG
# =========================================================

# Folder containing precomputed feature CSVs.
# Each CSV represents engineered daily features for a set of tickers.
INPUT_FOLDER = "data/deviation-features/"

# Output paths for the trained deviation models.
# Models are saved in native XGBoost JSON format so they can be loaded
# directly as Booster objects during inference.
BUYERS_MODEL_PATH = "Models/Positive_Deviation_Model.json"
SELLERS_MODEL_PATH = "Models/Negative_Deviation_Model.json"

# Folder for diagnostic visualizations (sanity checks only)
VISUALS_FOLDER = "visuals"

# Regression target variable
TARGET = "price_change"

START = date(2021, 1, 1)
END   = date(2024, 1, 1)   # inclusive (Jan 2024)

# Ensure output directories exist
os.makedirs("Models", exist_ok=True)
os.makedirs(VISUALS_FOLDER, exist_ok=True)


# =========================================================
# LOAD DATA
# =========================================================

# Load all CSV files whose filenames begin with a year >= 2021.
# This keeps the training data relatively recent and aligned
# with the regime the models will be applied to.

all_files = []
for f in glob.glob(os.path.join(INPUT_FOLDER, "*.csv")):
    base = os.path.basename(f)

    # expects "YYYY-MM-DD..." at start of filename
    try:
        d = pd.to_datetime(base[:10], format="%Y-%m-%d").date()
    except Exception:
        continue

    if START <= d <= END:
        all_files.append(f)

all_files = sorted(all_files)

df = pd.concat([pd.read_csv(f) for f in all_files], ignore_index=True)
print(f"Loaded {len(all_files)} files from {START} to {END}")

# =========================================================
# CLEANING & FEATURE SELECTION
# =========================================================

# Clip extreme daily returns.
# This prevents rare, noisy outliers from dominating the regression loss
# while still preserving meaningful variation.
df['price_change'] = df['price_change'].clip(-0.3, 0.3)

# Drop rows with missing values to keep training strictly numeric
df = df.dropna()

# Use all numeric columns except the date and target as model inputs.
# This mirrors how these models are later called during inference.
features = [col for col in df.columns if col not in ["Date", TARGET]]


# =========================================================
# SPLIT DATA BY DIRECTION
# =========================================================

# Buyers model:
# Trained only on days where price_change > 0.
# This isolates behavior when buyers dominate price action.
buyers_df = df[df[TARGET] > 0].copy()

# Sellers model:
# Trained only on days where price_change < 0.
# This isolates behavior when sellers dominate price action.
sellers_df = df[df[TARGET] < 0].copy()


# =========================================================
# TRAINING HELPER (WITH OPTUNA)
# =========================================================

def train_model_optuna(data, name):
    """
    Train a directional XGBoost regression model using Optuna
    to tune hyperparameters.

    Each model learns to predict the *expected* price change
    conditioned on market structure features, not direction.

    Parameters
    ----------
    data : DataFrame
        Subset of rows filtered by return direction.
    name : str
        Label used for logging and plot naming ("buyers" or "sellers").

    Returns
    -------
    model : XGBRegressor
        Trained regression model fitted on all available data.
    """

    # Feature matrix and regression target
    X = data[features]
    y = data[TARGET]

    # Train/validation split for hyperparameter evaluation
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # -----------------------------------------------------
    # Optuna objective: minimize validation RMSE
    # -----------------------------------------------------
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 5),
            "reg_lambda": trial.suggest_float("reg_lambda", 0, 5),
        }

        model = XGBRegressor(
            **params,
            random_state=42,
            n_jobs=-1
        )

        # Fit only on the training split
        model.fit(X_train, y_train)

        # Evaluate on validation split
        preds = model.predict(X_valid)
        rmse = np.sqrt(mean_squared_error(y_valid, preds))

        return rmse

    # Run Optuna hyperparameter search.
    # The number of trials is intentionally modest to balance exploration
    # with training time, since these models are auxiliary components.
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=5)

    # -----------------------------------------------------
    # Train final model on full dataset
    # -----------------------------------------------------
    best_params = study.best_params
    model = XGBRegressor(
        **best_params,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X, y)

    # -----------------------------------------------------
    # Diagnostic plot: predicted vs actual (validation split)
    # -----------------------------------------------------
    preds = model.predict(X_valid)

    plt.figure(figsize=(6, 6))
    plt.scatter(y_valid, preds, alpha=0.3)
    plt.plot(
        [y_valid.min(), y_valid.max()],
        [y_valid.min(), y_valid.max()],
        'r--'
    )
    plt.title(f"{name.capitalize()} Model: Predicted vs Actual")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.grid(True)
    plt.tight_layout()

    # Save diagnostic plot for qualitative inspection
    plt.savefig(os.path.join(VISUALS_FOLDER, f"{name}_scatter.png"))
    plt.close()

    print(f"✅ Trained {name} model | RMSE: {study.best_value:.6f}")

    return model


# =========================================================
# TRAIN & SAVE MODELS
# =========================================================

# Train buyers deviation model (positive-return regime)
buyers_model = train_model_optuna(buyers_df, "buyers")
buyers_model.save_model(BUYERS_MODEL_PATH)

# Train sellers deviation model (negative-return regime)
sellers_model = train_model_optuna(sellers_df, "sellers")
sellers_model.save_model(SELLERS_MODEL_PATH)

print("✅ Deviation models and plots saved successfully.")
