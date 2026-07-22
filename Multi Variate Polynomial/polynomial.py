import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import os

OUT = "/mnt/user-data/outputs/polynomial"
os.makedirs(OUT, exist_ok=True)

df = pd.read_excel("merged_output.xlsx")
features = ["strain", "log10(strain_rate)", "Temperature"]
targets = {"Net_GS": "Grain_size", "DRX_GS": "DRX_grain_size", "DRX_fraction": "DRX_fraction"}

X = df[features].values
idx_tr, idx_te = train_test_split(np.arange(len(X)), test_size=0.2, random_state=42)
Xtr, Xte = X[idx_tr], X[idx_te]

for tname, col in targets.items():
    y = df[col].values
    ytr, yte = y[idx_tr], y[idx_te]
    model = make_pipeline(StandardScaler(), PolynomialFeatures(3), LinearRegression())
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    r2 = r2_score(yte, pred); mse = mean_squared_error(yte, pred)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(yte, pred, alpha=0.5, s=22, edgecolor="k", linewidth=0.2, color="#1565c0")
    lo, hi = min(yte.min(), pred.min()), max(yte.max(), pred.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.5)
    ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
    ax.set_title(f"Polynomial Regression (deg 3) — {tname}\nR² = {r2:.4f}   MSE = {mse:.4f}", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/Polynomial_{tname}.png", dpi=150)
    plt.close(fig)
    print(f"{tname}: R2={r2:.4f}  MSE={mse:.4f}")
