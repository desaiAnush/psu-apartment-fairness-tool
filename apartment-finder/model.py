"""Regression models to predict fair apartment rent.

Compares multiple algorithms and uses cross-validation to find the best one.
This version uses the engineered feature set from feature_engineering.py.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, RepeatedKFold
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "apartments_features.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

# These must match the feature columns from feature_engineering.py
FEATURES = [
    "bedrooms", "bathrooms",
    "distance_to_campus", "distance_sq", "near_campus", "far_from_campus",
    "has_parking", "has_laundry", "pets_allowed", "has_gym", "amenity_count",
    "is_complex", "is_house", "is_condo",
    "bed_bath_interaction", "bed_distance",
]
TARGET = "rent"


def load_data():
    df = pd.read_csv(DATA_PATH)
    # Filter to only columns that exist
    available = [f for f in FEATURES if f in df.columns]
    print(f"Loaded {len(df)} listings with {len(available)} features")
    return df, available


def evaluate_models(df, features):
    X = df[features]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # RepeatedKFold gives more stable CV estimates on small datasets
    # 5 folds × 3 repeats = 15 evaluations
    cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)

    # linear regression alone was R2 ~ 0.07, basically useless
    # kept adding models to see what actually worked on this dataset
    models = {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "Ridge (α=10)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10)),
        ]),
        "Ridge (α=100)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=100)),
        ]),
        "Lasso (α=10)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Lasso(alpha=10)),
        ]),
        "ElasticNet": Pipeline([
            ("scaler", StandardScaler()),
            ("model", ElasticNet(alpha=10, l1_ratio=0.5)),
        ]),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=4, min_samples_leaf=5, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=80, max_depth=3, min_samples_leaf=5,
            learning_rate=0.1, random_state=42,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=80, max_depth=3, min_child_weight=5,
            learning_rate=0.1, reg_alpha=1, reg_lambda=5,
            random_state=42, verbosity=0,
        ),
    }

    print(f"\n{'Model':<25} {'CV R²':>8} {'±':>5} {'Test R²':>8} {'Test RMSE':>10} {'Test MAE':>9}")
    print("-" * 70)

    results = {}
    for name, model in models.items():
        # Cross-validation on full data
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring="r2")

        # Train/test evaluation
        model.fit(X_train, y_train)
        test_pred = model.predict(X_test)
        test_r2 = r2_score(y_test, test_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
        test_mae = mean_absolute_error(y_test, test_pred)

        results[name] = {
            "model": model,
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "test_r2": test_r2,
            "test_rmse": test_rmse,
            "test_mae": test_mae,
            "test_pred": test_pred,
        }

        print(f"{name:<25} {cv_scores.mean():>7.3f} {cv_scores.std():>5.3f} "
              f"{test_r2:>8.3f} ${test_rmse:>8,.0f} ${test_mae:>7,.0f}")

    return results, X_train, X_test, y_train, y_test


def analyze_best_model(results, features, X_test, y_test):
    """Deep dive into the best performing model."""
    # Pick best by CV R²
    best_name = max(results, key=lambda k: results[k]["cv_mean"])
    best = results[best_name]
    model = best["model"]

    print(f"\n{'='*60}")
    print(f"BEST MODEL: {best_name}")
    print(f"{'='*60}")
    print(f"CV R²:     {best['cv_mean']:.3f} (±{best['cv_std']:.3f})")
    print(f"Test R²:   {best['test_r2']:.3f}")
    print(f"Test RMSE: ${best['test_rmse']:,.0f}")
    print(f"Test MAE:  ${best['test_mae']:,.0f}")

    # Feature importance (if available)
    actual_model = model[-1] if hasattr(model, "__getitem__") else model

    if hasattr(actual_model, "feature_importances_"):
        print(f"\nFeature importance:")
        importances = sorted(
            zip(features, actual_model.feature_importances_),
            key=lambda x: -x[1]
        )
        for feat, imp in importances:
            bar = "█" * int(imp * 50)
            print(f"  {feat:<25} {imp:.3f} {bar}")
    elif hasattr(actual_model, "coef_"):
        print(f"\nCoefficients:")
        coefs = sorted(
            zip(features, actual_model.coef_),
            key=lambda x: -abs(x[1])
        )
        for feat, coef in coefs:
            print(f"  {feat:<25} {'+' if coef >= 0 else ''}{coef:>8.1f}")

    # Prediction analysis
    print(f"\nSample predictions:")
    print(f"  {'Actual':>8} {'Predicted':>10} {'Error':>8} {'%Error':>8}")
    print(f"  {'-'*38}")
    test_pred = best["test_pred"]
    for i in range(min(15, len(X_test))):
        actual = y_test.iloc[i]
        pred = test_pred[i]
        error = pred - actual
        pct = error / actual * 100
        print(f"  ${actual:>7,.0f} ${pred:>9,.0f} {'+' if error >= 0 else ''}{error:>7,.0f} "
              f"{'+' if pct >= 0 else ''}{pct:>6.1f}%")

    # Error distribution
    errors = test_pred - y_test.values
    abs_errors = np.abs(errors)
    print(f"\nError distribution:")
    print(f"  Within $100: {(abs_errors <= 100).sum()}/{len(abs_errors)} predictions")
    print(f"  Within $200: {(abs_errors <= 200).sum()}/{len(abs_errors)} predictions")
    print(f"  Within $300: {(abs_errors <= 300).sum()}/{len(abs_errors)} predictions")
    print(f"  Worst miss:  ${abs_errors.max():,.0f}")

    return best_name, model


def try_log_transform(df, features):
    """Try log-transforming the target variable.
    Rent distributions are right-skewed — log transform can help
    linear models by making the distribution more normal.
    """
    # tried log transforming rent since the distribution is right-skewed
    # surprisingly made things worse - rent isn't skewed enough to benefit from it
    print(f"\n{'='*60}")
    print("EXPERIMENT: Log-transformed target")
    print(f"{'='*60}")

    X = df[features]
    y_log = np.log1p(df[TARGET])

    cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)

    log_models = {
        "Ridge (log)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10)),
        ]),
        "Gradient Boosting (log)": GradientBoostingRegressor(
            n_estimators=80, max_depth=3, min_samples_leaf=5,
            learning_rate=0.1, random_state=42,
        ),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_log, test_size=0.2, random_state=42
    )
    y_test_actual = np.expm1(y_test)

    print(f"\n{'Model':<30} {'CV R²':>8} {'Test R² (orig)':>14} {'Test RMSE':>10}")
    print("-" * 65)

    for name, model in log_models.items():
        cv_scores = cross_val_score(model, X, y_log, cv=cv, scoring="r2")
        model.fit(X_train, y_train)

        # Predict in log space, convert back
        log_pred = model.predict(X_test)
        pred = np.expm1(log_pred)

        test_r2 = r2_score(y_test_actual, pred)
        test_rmse = np.sqrt(mean_squared_error(y_test_actual, pred))

        print(f"{name:<30} {cv_scores.mean():>7.3f} {test_r2:>13.3f} ${test_rmse:>8,.0f}")


def save_model(model, name, features):
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "rent_model.pkl")
    meta_path = os.path.join(MODEL_DIR, "model_meta.pkl")

    joblib.dump(model, model_path)
    joblib.dump({"features": features, "model_name": name}, meta_path)
    print(f"\nSaved {name} to {model_path}")


if __name__ == "__main__":
    df, features = load_data()

    print(f"\n{'='*60}")
    print("MODEL COMPARISON")
    print(f"{'='*60}")
    results, X_train, X_test, y_train, y_test = evaluate_models(df, features)

    best_name, best_model = analyze_best_model(results, features, X_test, y_test)

    try_log_transform(df, features)

    save_model(best_model, best_name, features)
