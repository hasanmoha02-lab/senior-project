
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import gc
import warnings
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import tensorflow as tf

from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.preprocessing import MinMaxScaler

from xgboost import XGBRegressor

from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Input, LSTM, GRU, Dropout, Dense
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam


# ==========================================================
# 1. SETTINGS
# ==========================================================

warnings.filterwarnings("ignore")

SEED = 42

np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

MI_RATES = [
    0.20, 0.30, 0.40, 0.50,
    0.60, 0.70, 0.80, 0.90
]

DATA_URL = (
    "https://www.cryptodatadownload.com/"
    "cdd/Binance_XRPUSDT_d.csv"
)

LOCAL_CSV = "Binance_XRPUSDT_d.csv"

OUTPUT_DIR = Path.home() / "XRP_MI_45_Results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. FEATURES
# ==========================================================

# Always fixed
BASIC = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume"
]

# MI selects ONLY from these seven technical features
TECHNICAL = [
    "L1",
    "L2",
    "L3",
    "M7",
    "M14",
    "RSI",
    "MACD"
]

# Liquidity indicators remain fixed in each combination
LIQUIDITY_CASES = [
    ("No Liquidity", []),
    ("VVR", ["VVR"]),
    ("VWAP", ["VWAP"]),
    ("Amihud", ["Amihud"]),
    ("VVR + VWAP", ["VVR", "VWAP"]),
    ("VVR + Amihud", ["VVR", "Amihud"]),
    ("VWAP + Amihud", ["VWAP", "Amihud"]),
    (
        "VVR + VWAP + Amihud",
        ["VVR", "VWAP", "Amihud"]
    )
]

MODELS = [
    "Linear Regression",
    "Random Forest",
    "XGBoost",
    "LSTM",
    "GRU"
]


# ==========================================================
# 3. ORIGINAL HYPERPARAMETER GRIDS
# ==========================================================

RF_SETTINGS = [
    (100, None, 1),
    (100, 10, 1),
    (100, 20, 2),
    (200, None, 1),
    (200, 10, 1),
    (200, 20, 2),
    (300, None, 1),
    (300, 10, 2),
    (300, 20, 2)
]

XGB_SETTINGS = [
    (100, 3, 0.05),
    (100, 3, 0.10),
    (100, 5, 0.05),
    (100, 5, 0.10),
    (200, 3, 0.05),
    (200, 3, 0.10),
    (200, 5, 0.05),
    (200, 5, 0.10)
]

LSTM_SETTINGS = [
    (5, 16, 0.10, 0.001, 16),
    (5, 32, 0.10, 0.001, 16),
    (5, 32, 0.20, 0.0005, 32),
    (10, 16, 0.10, 0.001, 16),
    (10, 32, 0.10, 0.001, 16),
    (10, 32, 0.20, 0.0005, 32),
    (10, 64, 0.10, 0.0005, 32),
    (20, 16, 0.10, 0.001, 16),
    (20, 32, 0.10, 0.0005, 32),
    (20, 64, 0.20, 0.0005, 32),
    (30, 32, 0.10, 0.0005, 32),
    (30, 64, 0.20, 0.0005, 32)
]

GRU_SETTINGS = [
    (5, 16, 0.10, 0.001, 16),
    (5, 32, 0.10, 0.001, 16),
    (5, 32, 0.20, 0.0005, 32),
    (10, 16, 0.10, 0.001, 16),
    (10, 32, 0.10, 0.001, 16),
    (10, 32, 0.20, 0.0005, 32),
    (10, 64, 0.10, 0.0005, 32),
    (20, 32, 0.10, 0.0005, 32),
    (20, 64, 0.20, 0.0005, 32),
    (30, 32, 0.10, 0.0005, 32)
]


# ==========================================================
# 4. LOAD XRP DATA
# ==========================================================

def load_data():

    candidates = [
        Path.home() / LOCAL_CSV,
        Path.home() / "Downloads" / LOCAL_CSV,
        Path.home() / "Desktop" / LOCAL_CSV,
        Path(__file__).resolve().parent / LOCAL_CSV,
        Path.cwd() / LOCAL_CSV
    ]

    raw = None

    # Read local file first
    for path in candidates:

        if path.is_file():

            raw = path.read_text(
                encoding="utf-8-sig"
            )

            print(
                f"Data source: {path}",
                flush=True
            )

            break

    # Download only if local CSV is unavailable
    if raw is None:

        print(
            "Local CSV not found; attempting download...",
            flush=True
        )

        try:

            response = requests.get(
                DATA_URL,
                headers={
                    "User-Agent": "Mozilla/5.0"
                },
                timeout=(8, 20)
            )

            response.raise_for_status()

            raw = response.text

        except requests.RequestException as exc:

            raise RuntimeError(
                f"Cannot download data ({exc}). "
                f"Place {LOCAL_CSV} in your home, "
                "Downloads, Desktop, or script folder."
            ) from exc

        cache_path = Path.home() / LOCAL_CSV

        cache_path.write_text(
            raw,
            encoding="utf-8"
        )

        print(
            f"Saved local copy: {cache_path}",
            flush=True
        )

    first = (
        raw.splitlines()[0]
        .lstrip("\ufeff")
        .strip()
        .lower()
    )

    skiprows = (
        0
        if first.startswith(("unix,", "date,"))
        else 1
    )

    data = pd.read_csv(
        StringIO(raw),
        skiprows=skiprows
    )

    data.columns = data.columns.str.strip()

    required = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume USDT"
    ]

    missing = [
        c for c in required
        if c not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing CSV columns: {missing}"
        )

    data["Date"] = pd.to_datetime(
        data["Date"],
        errors="coerce"
    )

    numeric_cols = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume USDT"
    ]

    data[numeric_cols] = data[numeric_cols].apply(
        pd.to_numeric,
        errors="coerce"
    )

    data["Volume"] = data["Volume USDT"]

    data = data[
        ["Date", *BASIC]
    ].sort_values(
        "Date"
    ).reset_index(drop=True)

    data = data.dropna()

    data = data.drop_duplicates().reset_index(
        drop=True
    )

    if len(data) < 100:
        raise ValueError(
            "Not enough usable rows in the CSV"
        )

    return data


# ==========================================================
# 5. FEATURE ENGINEERING
# ==========================================================

def engineer_features(data):

    data = data.copy()

    # Lag features
    data["L1"] = data["Close"].shift(1)
    data["L2"] = data["Close"].shift(2)
    data["L3"] = data["Close"].shift(3)

    # Moving averages
    data["M7"] = data["Close"].rolling(7).mean()
    data["M14"] = data["Close"].rolling(14).mean()

    # RSI
    delta = data["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    rs = (
        gain.rolling(14).mean()
        /
        (
            loss.rolling(14).mean()
            + 1e-10
        )
    )

    data["RSI"] = 100 - 100 / (1 + rs)

    # MACD
    ema12 = data["Close"].ewm(
        span=12,
        adjust=False
    ).mean()

    ema26 = data["Close"].ewm(
        span=26,
        adjust=False
    ).mean()

    data["MACD"] = ema12 - ema26

    # VVR
    data["VVR"] = (
        data["Volume"]
        /
        (
            data["High"]
            - data["Low"]
            + 1e-6
        )
    )

    # VWAP
    data["TP"] = (
        data["High"]
        + data["Low"]
        + data["Close"]
    ) / 3

    data["VWAP"] = (
        (
            data["TP"]
            * data["Volume"]
        ).cumsum()
        /
        data["Volume"].cumsum()
    )

    # Amihud
    data["Return"] = data["Close"].pct_change()

    data["Amihud"] = (
        data["Return"].abs()
        /
        (
            data["Volume"]
            + 1e-10
        )
    )

    # Target: next-day closing price
    data["Y"] = data["Close"].shift(-1)

    return data.dropna().reset_index(drop=True)


# ==========================================================
# 6. CHRONOLOGICAL DATA SPLIT
# ==========================================================

df = engineer_features(
    load_data()
)

n = len(df)

tr = int(n * 0.70)
va = int(n * 0.85)

dtr = df.iloc[:tr]
dv = df.iloc[tr:va]
dt = df.iloc[va:]

print("\n========== DATA SPLIT ==========")

print("Total rows:", n)
print("Training:", len(dtr))
print("Validation:", len(dv))
print("Testing:", len(dt))

print(
    "Dates:",
    df["Date"].min().date(),
    "to",
    df["Date"].max().date()
)


# ==========================================================
# 7. MUTUAL INFORMATION
# ==========================================================

def calculate_mi_scores():

    # ONLY seven technical features
    # MI is calculated using TRAINING data only

    scaler = MinMaxScaler()

    X = scaler.fit_transform(
        dtr[TECHNICAL]
    )

    y = dtr["Y"].values

    scores = mutual_info_regression(
        X,
        y,
        random_state=SEED
    )

    return dict(
        zip(
            TECHNICAL,
            map(float, scores)
        )
    )


def mi_features(liquidity, scores, rate):

    maximum = max(scores.values())

    threshold = maximum * rate

    chosen_technical = [
        feature
        for feature in TECHNICAL
        if scores[feature] >= threshold
    ]

    # BASIC and current liquidity are fixed
    selected = (
        BASIC
        + chosen_technical
        + liquidity
    )

    assert all(
        feature in selected
        for feature in BASIC + liquidity
    )

    return selected


# ==========================================================
# 8. PREPARE ML DATA
# ==========================================================

def prepare_ml(features):

    scaler = MinMaxScaler()

    Xtr = scaler.fit_transform(
        dtr[features]
    )

    Xv = scaler.transform(
        dv[features]
    )

    Xt = scaler.transform(
        dt[features]
    )

    ytr = dtr["Y"].values
    yv = dv["Y"].values
    yt = dt["Y"].values

    return Xtr, ytr, Xv, yv, Xt, yt


# ==========================================================
# 9. PREPARE LSTM / GRU SEQUENCES
# ==========================================================

def prepare_sequence(features, window):

    X = df[features].values
    y = df[["Y"]].values

    sx = MinMaxScaler()
    sy = MinMaxScaler()

    sx.fit(X[:tr])
    sy.fit(y[:tr])

    X_scaled = sx.transform(X)
    y_scaled = sy.transform(y)

    sequences = []
    targets = []
    indices = []

    for i in range(window - 1, len(X_scaled)):

        sequences.append(
            X_scaled[i-window+1:i+1]
        )

        targets.append(
            y_scaled[i]
        )

        indices.append(i)

    sequences = np.asarray(sequences)
    targets = np.asarray(targets)
    indices = np.asarray(indices)

    train_mask = indices < tr

    val_mask = (
        (indices >= tr)
        &
        (indices < va)
    )

    test_mask = indices >= va

    return (
        sequences[train_mask],
        targets[train_mask],
        sequences[val_mask],
        targets[val_mask],
        sequences[test_mask],
        targets[test_mask],
        sy
    )


# ==========================================================
# 10. BUILD LSTM / GRU
# ==========================================================

def build_sequence_model(
    name,
    timesteps,
    nfeatures,
    units,
    dropout,
    learning_rate
):

    tf.keras.backend.clear_session()

    tf.keras.utils.set_random_seed(SEED)

    model = Sequential()

    model.add(
        Input(
            shape=(timesteps, nfeatures)
        )
    )

    if name == "LSTM":

        model.add(
            LSTM(units)
        )

    else:

        model.add(
            GRU(units)
        )

    model.add(
        Dropout(dropout)
    )

    model.add(
        Dense(1)
    )

    model.compile(
        optimizer=Adam(
            learning_rate=learning_rate
        ),
        loss="mse"
    )

    return model


# ==========================================================
# 11. TRAIN LSTM / GRU
# ==========================================================

def fit_sequence(
    name,
    features,
    setting,
    test=False
):

    window, units, dropout, lr, batch = setting

    (
        Xtr, ytr,
        Xv, yv,
        Xt, yt,
        sy
    ) = prepare_sequence(
        features,
        window
    )

    model = build_sequence_model(
        name,
        Xtr.shape[1],
        Xtr.shape[2],
        units,
        dropout,
        lr
    )

    stop = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    )

    model.fit(
        Xtr,
        ytr,
        validation_data=(Xv, yv),
        epochs=80,
        batch_size=batch,
        shuffle=False,
        callbacks=[stop],
        verbose=0
    )

    if test:

        predicted = sy.inverse_transform(
            model.predict(
                Xt,
                verbose=0
            )
        ).flatten()

        actual = sy.inverse_transform(
            yt
        ).flatten()

    else:

        predicted = model.predict(
            Xv,
            verbose=0
        ).flatten()

        actual = yv.flatten()

    del model

    tf.keras.backend.clear_session()

    gc.collect()

    return actual, predicted


# ==========================================================
# 12. MANUAL HYPERPARAMETER TUNING
# ==========================================================

validation_cache = {}


def tune_model(name, features):

    key = (
        name,
        tuple(features)
    )

    if key in validation_cache:
        return validation_cache[key]

    # Traditional ML
    if name in [
        "Linear Regression",
        "Random Forest",
        "XGBoost"
    ]:

        Xtr, ytr, Xv, yv, _, _ = prepare_ml(
            features
        )

        # Linear Regression
        if name == "Linear Regression":

            model = LinearRegression()

            model.fit(Xtr, ytr)

            predicted = model.predict(Xv)

            best_mse = mean_squared_error(
                yv,
                predicted
            )

            answer = (
                float(best_mse),
                None
            )

        # Random Forest and XGBoost
        else:

            grid = (
                RF_SETTINGS
                if name == "Random Forest"
                else XGB_SETTINGS
            )

            best_mse = float("inf")
            best_setting = None

            for setting in grid:

                if name == "Random Forest":

                    nt, md, leaf = setting

                    model = RandomForestRegressor(
                        n_estimators=nt,
                        max_depth=md,
                        min_samples_leaf=leaf,
                        random_state=SEED,
                        n_jobs=-1
                    )

                else:

                    nt, md, lr = setting

                    model = XGBRegressor(
                        n_estimators=nt,
                        max_depth=md,
                        learning_rate=lr,
                        objective="reg:squarederror",
                        random_state=SEED,
                        n_jobs=-1
                    )

                model.fit(
                    Xtr,
                    ytr
                )

                predicted = model.predict(
                    Xv
                )

                mse = mean_squared_error(
                    yv,
                    predicted
                )

                if mse < best_mse:

                    best_mse = float(mse)
                    best_setting = setting

            answer = (
                best_mse,
                best_setting
            )

    # Deep Learning
    else:

        grid = (
            LSTM_SETTINGS
            if name == "LSTM"
            else GRU_SETTINGS
        )

        best_mse = float("inf")
        best_setting = None

        for i, setting in enumerate(
            grid,
            start=1
        ):

            print(
                f"    {name} tuning "
                f"{i}/{len(grid)}: {setting}",
                flush=True
            )

            actual, predicted = fit_sequence(
                name,
                features,
                setting,
                test=False
            )

            mse = mean_squared_error(
                actual,
                predicted
            )

            if mse < best_mse:

                best_mse = float(mse)
                best_setting = setting

        answer = (
            best_mse,
            best_setting
        )

    validation_cache[key] = answer

    return answer


# ==========================================================
# 13. FINAL TEST
# ==========================================================

def test_model(
    name,
    features,
    setting
):

    if name in ["LSTM", "GRU"]:

        return fit_sequence(
            name,
            features,
            setting,
            test=True
        )

    Xtr, ytr, _, _, Xt, yt = prepare_ml(
        features
    )

    if name == "Linear Regression":

        model = LinearRegression()

    elif name == "Random Forest":

        nt, md, leaf = setting

        model = RandomForestRegressor(
            n_estimators=nt,
            max_depth=md,
            min_samples_leaf=leaf,
            random_state=SEED,
            n_jobs=-1
        )

    else:

        nt, md, lr = setting

        model = XGBRegressor(
            n_estimators=nt,
            max_depth=md,
            learning_rate=lr,
            objective="reg:squarederror",
            random_state=SEED,
            n_jobs=-1
        )

    model.fit(
        Xtr,
        ytr
    )

    predicted = model.predict(
        Xt
    )

    return yt, predicted


# ==========================================================
# 14. RESULT ROW
# ==========================================================

def result_row(
    model_name,
    condition,
    strategy,
    features,
    val_mse,
    params,
    mi_rate,
    actual,
    predicted
):

    return {
        "Model": model_name,

        "Liquidity": condition,

        "Strategy": strategy,

        "MI_Rate": mi_rate,

        "Num_Features": len(features),

        "Selected_Features": ", ".join(
            features
        ),

        "Selected_Liquidity_Features": ", ".join(
            f
            for f in ["VVR", "VWAP", "Amihud"]
            if f in features
        ),

        "Best_Hyperparameters": (
            str(params)
            if params is not None
            else "Default"
        ),

        "Validation_MSE": val_mse,

        "MAE": mean_absolute_error(
            actual,
            predicted
        ),

        "MSE": mean_squared_error(
            actual,
            predicted
        ),

        "R2": r2_score(
            actual,
            predicted
        )
    }


# ==========================================================
# 15. EXPERIMENT
# ==========================================================

rows = []
rate_rows = []

mi_scores = calculate_mi_scores()

# Save MI scores
pd.DataFrame([
    {
        "Feature": feature,
        "MI_Score": score
    }
    for feature, score in mi_scores.items()
]).to_csv(
    OUTPUT_DIR / "XRP_MI_Technical_Training_Scores.csv",
    index=False
)


# All 15 features for WITHOUT MI
ALL_15_FEATURES = (
    BASIC
    + TECHNICAL
    + ["VVR", "VWAP", "Amihud"]
)

assert len(ALL_15_FEATURES) == 15


# ==========================================================
# 16. SAVE PROGRESS
# ==========================================================

def save_progress():

    pd.DataFrame(rows).to_csv(
        OUTPUT_DIR / "XRP_All_45_Results.csv",
        index=False
    )

    pd.DataFrame(rate_rows).to_csv(
        OUTPUT_DIR / "XRP_MI_All_Rates_Validation.csv",
        index=False
    )


# ==========================================================
# 17. RUN ALL MODELS
# ==========================================================

for model_name in MODELS:

    print(
        f"\n{'=' * 70}\n"
        f"MODEL: {model_name}\n"
        f"{'=' * 70}",
        flush=True
    )

    # ------------------------------------------------------
    # WITHOUT MI
    # ALL 15 FEATURES
    # ONLY ONE BASELINE PER MODEL
    # ------------------------------------------------------

    print(
        "\nWITHOUT MI: all 15 features (one baseline)",
        flush=True
    )

    base_val, base_params = tune_model(
        model_name,
        ALL_15_FEATURES
    )

    y_true, y_pred = test_model(
        model_name,
        ALL_15_FEATURES,
        base_params
    )

    rows.append(
        result_row(
            model_name,
            "All Liquidity (15 Features)",
            "Without MI",
            ALL_15_FEATURES,
            base_val,
            base_params,
            np.nan,
            y_true,
            y_pred
        )
    )

    print(
        f"Baseline validation MSE={base_val:.8f}; "
        f"test R2={rows[-1]['R2']:.6f}",
        flush=True
    )

    save_progress()

    # ------------------------------------------------------
    # WITH MI
    # 8 LIQUIDITY COMBINATIONS
    # ------------------------------------------------------

    for condition, liquidity in LIQUIDITY_CASES:

        print(
            f"\nWITH MI | {model_name} | {condition}",
            flush=True
        )

        best = None

        # Try all 8 MI thresholds
        for rate in MI_RATES:

            # Basic features remain fixed
            # Liquidity combination remains fixed
            # MI selects technical features only

            selected = mi_features(
                liquidity,
                mi_scores,
                rate
            )

            val_mse, params = tune_model(
                model_name,
                selected
            )

            rate_rows.append({
                "Model": model_name,

                "Liquidity": condition,

                "MI_Rate": rate,

                "Validation_MSE": val_mse,

                "Num_Features": len(selected),

                "Selected_Features": ", ".join(
                    selected
                ),

                "Selected_Technical": ", ".join(
                    f
                    for f in TECHNICAL
                    if f in selected
                ),

                "Fixed_Liquidity": ", ".join(
                    liquidity
                ),

                "Best_Hyperparameters": (
                    str(params)
                    if params is not None
                    else "Default"
                )
            })

            print(
                f"MI rate={rate:.2f}"
                f" | features={len(selected)}"
                f" | validation MSE={val_mse:.8f}",
                flush=True
            )

            if best is None or val_mse < best[0]:

                best = (
                    val_mse,
                    rate,
                    selected,
                    params
                )

        # Best MI rate selected by validation
        (
            best_val,
            best_rate,
            best_features,
            best_params
        ) = best

        # Final test
        y_true, y_pred = test_model(
            model_name,
            best_features,
            best_params
        )

        rows.append(
            result_row(
                model_name,
                condition,
                "With MI",
                best_features,
                best_val,
                best_params,
                best_rate,
                y_true,
                y_pred
            )
        )

        print(
            f"BEST rate={best_rate:.2f}"
            f" | selected={best_features}"
            f" | test R2={rows[-1]['R2']:.6f}",
            flush=True
        )

        save_progress()


# ==========================================================
# 18. FINAL RESULTS
# ==========================================================

results = pd.DataFrame(rows)

assert len(results) == 45, (
    f"Expected 45 results, got {len(results)}"
)

assert (
    results["Strategy"] == "Without MI"
).sum() == 5

assert (
    results["Strategy"] == "With MI"
).sum() == 40

results.to_csv(
    OUTPUT_DIR / "XRP_All_45_Results.csv",
    index=False
)

print(
    "\n========== FINAL RESULTS =========="
)

print(
    results.to_string(index=False)
)


# ==========================================================
# 19. COMPARISON WITH ALL-15-FEATURE BASELINE
# ==========================================================

for metric in [
    "R2",
    "MAE",
    "MSE",
    "Validation_MSE"
]:

    comparison_rows = []

    for model_name in MODELS:

        subset = results[
            results["Model"] == model_name
        ]

        baseline = subset[
            subset["Strategy"] == "Without MI"
        ].iloc[0][metric]

        for condition, _ in LIQUIDITY_CASES:

            mi_value = subset[
                (subset["Strategy"] == "With MI")
                &
                (subset["Liquidity"] == condition)
            ].iloc[0][metric]

            comparison_rows.append({
                "Model": model_name,
                "Liquidity": condition,
                "Without_MI_All_15": baseline,
                "With_MI": mi_value,
                "Difference_WithMI_minus_Baseline": (
                    mi_value - baseline
                )
            })

    comparison = pd.DataFrame(
        comparison_rows
    )

    comparison.to_csv(
        OUTPUT_DIR
        / f"XRP_{metric}_Comparison_To_All15_Baseline.csv",
        index=False
    )

    print(
        f"\n========== {metric} COMPARISON "
        f"TO 15-FEATURE BASELINE =========="
    )

    print(
        comparison.to_string(index=False)
    )


# ==========================================================
# 20. BEST WITH MI BY VALIDATION
# ==========================================================

mi_best = (
    results[
        results["Strategy"] == "With MI"
    ]
    .sort_values(
        "Validation_MSE",
        ascending=True
    )
    .groupby(
        "Model",
        sort=False
    )
    .head(1)
)

baselines = results[
    results["Strategy"] == "Without MI"
]

best_by_validation = pd.concat(
    [baselines, mi_best],
    ignore_index=True
)

best_by_validation = best_by_validation.sort_values(
    ["Model", "Strategy"]
)

best_by_validation.to_csv(
    OUTPUT_DIR / "XRP_Best_By_Validation.csv",
    index=False
)


# ==========================================================
# 21. PRINT BEST RESULTS
# ==========================================================

print(
    "\n========== BEST BY VALIDATION =========="
)

print(
    best_by_validation[
        [
            "Model",
            "Strategy",
            "Liquidity",
            "MI_Rate",
            "Num_Features",
            "Validation_MSE",
            "MAE",
            "MSE",
            "R2"
        ]
    ].to_string(index=False)
)

print("\n======================================")
print("EXPERIMENT COMPLETED")
print("TOTAL RESULTS:", len(results))
print("WITHOUT MI:", 5)
print("WITH MI:", 40)
print("RESULTS SAVED TO:")
print(OUTPUT_DIR)
print("======================================")
