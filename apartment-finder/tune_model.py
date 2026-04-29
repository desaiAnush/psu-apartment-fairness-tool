"""Hyperparameter tuning for the best-performing models.

With small datasets, we need to be careful about overfitting.
We use RepeatedKFold to get stable estimates and test multiple
hyperparameter combinations manually (GridSearchCV is overkill here).
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, RepeatedKFold
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "apartments_features.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

FEATURES = [
    "bedrooms", "bathrooms",
    "distance_to_campus", "distance_sq", "near_campus", "far_from_campus",
    "has_parking", "has_laundry", "pets_allowed", "has_gym", "amenity_count",
    "is_complex", "is_house", "is_condo",
    "bed_bath_interaction", "bed_distance",
]


def load_data():
    df = pd.read_csv(DATA_PATH)
    available = [f for f in FEATURES if f in df.columns]
    return df, available


def tune_gradient_boosting(X, y, cv):
    """Try different Gradient Boosting configurations."""
    print("=" * 60)
    print("TUNING: Gradient Boosting")
    print("=" * 60)

    configs = [
        {"n_estimators": 50, "max_depth": 2, "lr": 0.05, "min_leaf": 5},
        {"n_estimators": 80, "max_depth": 2, "lr": 0.1, "min_leaf": 5},
        {"n_estimators": 100, "max_depth": 2, "lr": 0.1, "min_leaf": 5},
        {"n_estimators": 50, "max_depth": 3, "lr": 0.05, "min_leaf": 5},
        {"n_estimators": 80, "max_depth": 3, "lr": 0.05, "min_leaf": 5},
        {"n_estimators": 80, "max_depth": 3, "lr": 0.1, "min_leaf": 5},
        {"n_estimators": 100, "max_depth": 3, "lr": 0.05, "min_leaf": 5},
        {"n_estimators": 100, "max_depth": 3, "lr": 0.1, "min_leaf": 3},
        {"n_estimators": 100, "max_depth": 3, "lr": 0.1, "min_leaf": 5},
        {"n_estimators": 100, "max_depth": 3, "lr": 0.1, "min_leaf": 8},
        {"n_estimators": 120, "max_depth": 3, "lr": 0.05, "min_leaf": 5},
        {"n_estimators": 150, "max_depth": 2, "lr": 0.05, "min_leaf": 5},
        {"n_estimators": 150, "max_depth": 3, "lr": 0.03, "min_leaf": 8},
        {"n_estimators": 200, "max_depth": 2, "lr": 0.03, "min_leaf": 5},
    ]

    print(f"{'n_est':>5} {'depth':>5} {'lr':>5} {'leaf':>5} {'CV R²':>8} {'±':>6}")
    print("-" * 40)

    best_score = -999
    best_config = None
    best_model = None

    for c in configs:
        model = GradientBoostingRegressor(
            n_estimators=c["n_estimators"],
            max_depth=c["max_depth"],
            learning_rate=c["lr"],
            min_samples_leaf=c["min_leaf"],
            random_state=42,
        )
        scores = cross_val_score(model, X, y, cv=cv, scoring="r2")
        mean_score = scores.mean()

        print(f"{c['n_estimators']:>5} {c['max_depth']:>5} {c['lr']:>5.2f} "
              f"{c['min_leaf']:>5} {mean_score:>7.3f} {scores.std():>6.3f}")

        if mean_score > best_score:
            best_score = mean_score
            best_config = c
            best_model = model

    print(f"\nBest: n_est={best_config['n_estimators']} depth={best_config['max_depth']} "
          f"lr={best_config['lr']} leaf={best_config['min_leaf']} → CV R²={best_score:.3f}")

    return best_model, best_score


def tune_random_forest(X, y, cv):
    """Try different Random Forest configurations."""
    print("\n" + "=" * 60)
    print("TUNING: Random Forest")
    print("=" * 60)

    configs = [
        {"n_estimators": 100, "max_depth": 3, "min_leaf": 3},
        {"n_estimators": 100, "max_depth": 3, "min_leaf": 5},
        {"n_estimators": 100, "max_depth": 4, "min_leaf": 3},
        {"n_estimators": 100, "max_depth": 4, "min_leaf": 5},
        {"n_estimators": 100, "max_depth": 5, "min_leaf": 3},
        {"n_estimators": 100, "max_depth": 5, "min_leaf": 5},
        {"n_estimators": 200, "max_depth": 3, "min_leaf": 3},
        {"n_estimators": 200, "max_depth": 4, "min_leaf": 3},
        {"n_estimators": 200, "max_depth": 4, "min_leaf": 5},
        {"n_estimators": 200, "max_depth": 5, "min_leaf": 3},
        {"n_estimators": 200, "max_depth": 5, "min_leaf": 5},
        {"n_estimators": 300, "max_depth": 4, "min_leaf": 3},
    ]

    print(f"{'n_est':>5} {'depth':>5} {'leaf':>5} {'CV R²':>8} {'±':>6}")
    print("-" * 35)

    best_score = -999
    best_config = None
    best_model = None

    for c in configs:
        model = RandomForestRegressor(
            n_estimators=c["n_estimators"],
            max_depth=c["max_depth"],
            min_samples_leaf=c["min_leaf"],
            random_state=42,
        )
        scores = cross_val_score(model, X, y, cv=cv, scoring="r2")
        mean_score = scores.mean()

        print(f"{c['n_estimators']:>5} {c['max_depth']:>5} "
              f"{c['min_leaf']:>5} {mean_score:>7.3f} {scores.std():>6.3f}")

        if mean_score > best_score:
            best_score = mean_score
            best_config = c
            best_model = model

    print(f"\nBest: n_est={best_config['n_estimators']} depth={best_config['max_depth']} "
          f"leaf={best_config['min_leaf']} → CV R²={best_score:.3f}")

    return best_model, best_score


def tune_ridge(X, y, cv):
    """Try different Ridge alpha values."""
    print("\n" + "=" * 60)
    print("TUNING: Ridge Regression")
    print("=" * 60)

    print(f"{'alpha':>8} {'CV R²':>8} {'±':>6}")
    print("-" * 25)

    best_score = -999
    best_model = None
    best_alpha = None

    for alpha in [0.1, 0.5, 1, 5, 10, 25, 50, 100, 200, 500]:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ])
        scores = cross_val_score(model, X, y, cv=cv, scoring="r2")
        mean_score = scores.mean()
        print(f"{alpha:>8} {mean_score:>7.3f} {scores.std():>6.3f}")

        if mean_score > best_score:
            best_score = mean_score
            best_model = model
            best_alpha = alpha

    print(f"\nBest alpha={best_alpha} → CV R²={best_score:.3f}")
    return best_model, best_score


def final_evaluation(model, name, X, y, features):
    """Train on full data, evaluate with proper CV, show detailed results."""
    from sklearn.model_selection import cross_val_predict

    print(f"\n{'='*60}")
    print(f"FINAL MODEL: {name}")
    print(f"{'='*60}")

    cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)

    # Cross-val scores
    r2_scores = cross_val_score(model, X, y, cv=cv, scoring="r2")
    rmse_scores = -cross_val_score(model, X, y, cv=cv, scoring="neg_root_mean_squared_error")
    mae_scores = -cross_val_score(model, X, y, cv=cv, scoring="neg_mean_absolute_error")

    print(f"CV R²:   {r2_scores.mean():.3f} (±{r2_scores.std():.3f})")
    print(f"CV RMSE: ${rmse_scores.mean():,.0f} (±${rmse_scores.std():,.0f})")
    print(f"CV MAE:  ${mae_scores.mean():,.0f} (±${mae_scores.std():,.0f})")

    # Cross-val predictions (each row predicted when it was in the test fold)
    cv_pred = cross_val_predict(model, X, y, cv=RepeatedKFold(n_splits=5, n_repeats=1, random_state=42))
    overall_r2 = r2_score(y, cv_pred)
    overall_rmse = np.sqrt(mean_squared_error(y, cv_pred))
    overall_mae = mean_absolute_error(y, cv_pred)

    print(f"\nCross-val predictions (all rows):")
    print(f"  R²:   {overall_r2:.3f}")
    print(f"  RMSE: ${overall_rmse:,.0f}")
    print(f"  MAE:  ${overall_mae:,.0f}")

    # Error distribution
    errors = np.abs(cv_pred - y.values)
    print(f"\nAccuracy buckets:")
    print(f"  Within $100: {(errors <= 100).sum()}/{len(errors)} ({(errors <= 100).mean()*100:.0f}%)")
    print(f"  Within $200: {(errors <= 200).sum()}/{len(errors)} ({(errors <= 200).mean()*100:.0f}%)")
    print(f"  Within $300: {(errors <= 300).sum()}/{len(errors)} ({(errors <= 300).mean()*100:.0f}%)")
    print(f"  Within $500: {(errors <= 500).sum()}/{len(errors)} ({(errors <= 500).mean()*100:.0f}%)")

    # Train on full data for deployment
    model.fit(X, y)

    return model


if __name__ == "__main__":
    df, features = load_data()
    X = df[features]
    y = df["rent"]

    cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)

    gb_model, gb_score = tune_gradient_boosting(X, y, cv)
    rf_model, rf_score = tune_random_forest(X, y, cv)
    ridge_model, ridge_score = tune_ridge(X, y, cv)

    # Pick the best
    candidates = [
        ("Gradient Boosting", gb_model, gb_score),
        ("Random Forest", rf_model, rf_score),
        ("Ridge", ridge_model, ridge_score),
    ]
    best_name, best_model, best_cv = max(candidates, key=lambda x: x[2])

    print(f"\n{'='*60}")
    print(f"WINNER: {best_name} (CV R² = {best_cv:.3f})")
    print(f"{'='*60}")

    final_model = final_evaluation(best_model, best_name, X, y, features)

    # Save
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(final_model, os.path.join(MODEL_DIR, "rent_model.pkl"))
    joblib.dump({"features": features, "model_name": best_name}, os.path.join(MODEL_DIR, "model_meta.pkl"))
    print(f"\nModel saved!")
