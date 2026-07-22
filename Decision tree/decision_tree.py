import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_squared_error

OUT = "/mnt/user-data/outputs/decision_tree"
os.makedirs(OUT, exist_ok=True)

# FIXED: Added 'r' before the string to handle Windows backslashes properly
df = pd.read_excel(r"C:\Users\arunb\Downloads\Project Work\Regression Models\merged_output.xlsx")

features = ["strain", "log10(strain_rate)", "Temperature"]
targets = {"Net_GS": "Grain_size", "DRX_GS": "DRX_grain_size", "DRX_fraction": "DRX_fraction"}

X = df[features].values
idx_tr, idx_te = train_test_split(np.arange(len(X)), test_size=0.2, random_state=42)
Xtr, Xte = X[idx_tr], X[idx_te]

for tname, col in targets.items():
    y = df[col].values
    ytr, yte = y[idx_tr], y[idx_te]
    model = DecisionTreeRegressor(max_depth=12, random_state=42)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    r2 = r2_score(yte, pred)
    mse = mean_squared_error(yte, pred)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(yte, pred, alpha=0.5, s=22, edgecolor="k", linewidth=0.2, color="#6a1b9a")
    lo, hi = min(yte.min(), pred.min()), max(yte.max(), pred.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.5)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(f"Decision Tree — {tname}\nR² = {r2:.4f}    MSE = {mse:.4f}", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/DecisionTree_{tname}.png", dpi=150)
    plt.close(fig)
    print(f"{tname}: R2={r2:.4f}  MSE={mse:.4f}")