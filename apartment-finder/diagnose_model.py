"""
Model diagnostics: check for overfitting, underfitting, and prediction bias.
Run with: python diagnose_model.py
"""

import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.model_selection import RepeatedKFold, KFold, cross_val_predict, learning_curve

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "data", "apartments_features.csv")
MODEL_KEY = "old_main"

df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["dist_old_main"]).copy()
df["distance_to_campus"] = df["dist_old_main"]
df = df[df["distance_to_campus"] <= 3.0].copy()

model, meta = joblib.load(os.path.join(BASE_DIR, "models", f"rent_model_{MODEL_KEY}.pkl")), \
              joblib.load(os.path.join(BASE_DIR, "models", f"model_meta_{MODEL_KEY}.pkl"))
features = meta["features"]

df = df.dropna(subset=["rent"]).copy()

# Rebuild engineered features the same way feature_engineering.py does
df["distance_sq"] = df["distance_to_campus"] ** 2
df["bed_bath_interaction"] = df["bedrooms"] * df["bathrooms"]
df["bed_distance"] = df["bedrooms"] * df["distance_to_campus"]
df["amenity_count"] = (df["has_parking"].fillna(0) + df["has_laundry"].fillna(0)
                       + df["pets_allowed"].fillna(0) + df["has_gym"].fillna(0))

X = df[[f for f in features if f in df.columns]].copy()
y = df["rent"]

# --- 1. Training R² vs CV R² ---
train_r2 = model.score(X, y)
cv = KFold(n_splits=5, shuffle=True, random_state=42)
cv_preds = cross_val_predict(model, X, y, cv=cv)
ss_res = np.sum((y - cv_preds) ** 2)
ss_tot = np.sum((y - y.mean()) ** 2)
cv_r2 = 1 - ss_res / ss_tot
cv_mae = np.mean(np.abs(y - cv_preds))

print("=" * 50)
print("MODEL DIAGNOSTIC REPORT")
print("=" * 50)
print(f"Training R²:        {train_r2:.3f}  (score on data it was trained on)")
print(f"Cross-val R²:       {cv_r2:.3f}  (score on held-out folds)")
print(f"Gap (train - CV):   {train_r2 - cv_r2:.3f}")
print()
if train_r2 - cv_r2 > 0.15:
    print(">> LIKELY OVERFITTING — training R² is much higher than CV R².")
    print("   The model is memorizing training data instead of generalizing.")
elif cv_r2 < 0.3:
    print(">> LIKELY UNDERFITTING — CV R² is low for both sets.")
    print("   The model doesn't have enough signal to predict rent well.")
else:
    print(">> Fit looks reasonable — train and CV scores are in the same ballpark.")

print()
print(f"Cross-val MAE:      ${cv_mae:.0f}/month  (average prediction error)")
print(f"Training samples:   {len(X)}")

# --- 2. Residuals by bedroom count ---
print()
print("PREDICTION BIAS BY BEDROOM COUNT:")
print("-" * 40)
residuals = y - cv_preds
df_diag = df.copy()
df_diag["predicted"] = cv_preds
df_diag["residual"] = residuals
for beds in sorted(df_diag["bedrooms"].dropna().unique()):
    subset = df_diag[df_diag["bedrooms"] == beds]
    if len(subset) < 3:
        continue
    mean_actual = subset["rent"].mean()
    mean_pred = subset["predicted"].mean()
    mean_err = subset["residual"].mean()
    print(f"  {int(beds)} BR: actual avg=${mean_actual:.0f}  predicted avg=${mean_pred:.0f}  "
          f"bias={mean_err:+.0f}  (n={len(subset)})")

print()
print("Bias interpretation:")
print("  Positive bias = model underpredicts (actual > predicted) → predictions too LOW")
print("  Negative bias = model overpredicts (actual < predicted) → predictions too HIGH")

# --- 3. Plots ---
fig = plt.figure(figsize=(14, 10))
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

# Plot 1: Actual vs Predicted
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(y, cv_preds, alpha=0.6, color="#3498db", edgecolors="white", linewidths=0.5)
min_val, max_val = min(y.min(), cv_preds.min()) - 50, max(y.max(), cv_preds.max()) + 50
ax1.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Perfect prediction")
ax1.set_xlabel("Actual Rent ($)")
ax1.set_ylabel("Predicted Rent ($)")
ax1.set_title("Actual vs Predicted Rent\n(dots close to red line = accurate)")
ax1.legend()
ax1.text(0.05, 0.92, f"CV R² = {cv_r2:.3f}", transform=ax1.transAxes,
         fontsize=10, color="gray")

# Plot 2: Residuals (actual - predicted)
ax2 = fig.add_subplot(gs[0, 1])
ax2.scatter(cv_preds, residuals, alpha=0.6, color="#e74c3c", edgecolors="white", linewidths=0.5)
ax2.axhline(0, color="black", linewidth=1.5, linestyle="--")
ax2.set_xlabel("Predicted Rent ($)")
ax2.set_ylabel("Residual (Actual − Predicted, $)")
ax2.set_title("Residual Plot\n(random scatter around 0 = good)")
ax2.text(0.05, 0.92, f"Mean error: ${residuals.mean():+.0f}", transform=ax2.transAxes,
         fontsize=10, color="gray")

# Plot 3: Residuals distribution
ax3 = fig.add_subplot(gs[1, 0])
ax3.hist(residuals, bins=20, color="#2ecc71", edgecolor="white", alpha=0.8)
ax3.axvline(0, color="black", linewidth=1.5, linestyle="--")
ax3.axvline(residuals.mean(), color="red", linewidth=1.5, linestyle="-", label=f"Mean error: ${residuals.mean():+.0f}")
ax3.set_xlabel("Residual ($)")
ax3.set_ylabel("Count")
ax3.set_title("Distribution of Prediction Errors\n(centered on 0 = unbiased model)")
ax3.legend()

# Plot 4: Learning curve (how R² changes as we add more training data)
ax4 = fig.add_subplot(gs[1, 1])
train_sizes, train_scores, val_scores = learning_curve(
    model, X, y,
    train_sizes=np.linspace(0.2, 1.0, 8),
    cv=RepeatedKFold(n_splits=5, n_repeats=2, random_state=42),
    scoring="r2",
    n_jobs=-1,
)
ax4.plot(train_sizes, train_scores.mean(axis=1), "o-", color="#3498db", label="Training R²")
ax4.plot(train_sizes, val_scores.mean(axis=1), "o-", color="#e74c3c", label="CV R²")
ax4.fill_between(train_sizes, train_scores.mean(axis=1) - train_scores.std(axis=1),
                 train_scores.mean(axis=1) + train_scores.std(axis=1), alpha=0.15, color="#3498db")
ax4.fill_between(train_sizes, val_scores.mean(axis=1) - val_scores.std(axis=1),
                 val_scores.mean(axis=1) + val_scores.std(axis=1), alpha=0.15, color="#e74c3c")
ax4.set_xlabel("Training set size")
ax4.set_ylabel("R²")
ax4.set_title("Learning Curve\n(gap between lines = overfitting)")
ax4.legend()
ax4.axhline(0, color="gray", linewidth=0.8, linestyle=":")

plt.suptitle("Penn State Apartment Model — Diagnostic Report", fontsize=13, fontweight="bold", y=1.01)
out_path = os.path.join(BASE_DIR, "model_diagnostics.png")
plt.savefig(out_path, dpi=130, bbox_inches="tight")
print(f"\nDiagnostic plots saved to: {out_path}")
plt.show()
