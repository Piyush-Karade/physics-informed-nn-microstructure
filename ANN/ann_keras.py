"""
ANN (TensorFlow/Keras) — single network, 3 outputs.
Predicts Net GS, DRX GS, DRX fraction from strain, log10(strain_rate), Temperature.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# FIX 1: Clear out old models from IDE memory to stop the retracing warning
tf.keras.backend.clear_session()

tf.random.set_seed(42)
np.random.seed(42)

OUT = "ANN_outputs"
os.makedirs(OUT, exist_ok=True)

# Note: Update this path if it differs on your machine
df = pd.read_excel(r"C:\Users\piyus\Downloads\Entire Project\NN\NN\merged_output.xlsx")
features = ["strain", "log10(strain_rate)", "Temperature"]
targets  = {"Net_GS": "Grain_size", "DRX_GS": "DRX_grain_size", "DRX_fraction": "DRX_fraction"}
tcols = list(targets.values())

X = df[features].values
Y = df[tcols].values
Xtr, Xte, Ytr, Yte = train_test_split(X, Y, test_size=0.2, random_state=42)

xs = StandardScaler().fit(Xtr)
ys = StandardScaler().fit(Ytr)
Xtr_s, Xte_s = xs.transform(Xtr), xs.transform(Xte)
Ytr_s = ys.transform(Ytr)

# Single ANN with 3 outputs
model = keras.Sequential([
    layers.Input(shape=(3,)),
    layers.Dense(64, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.Dense(3),                     
])

model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=40, restore_best_weights=True)
model.fit(Xtr_s, Ytr_s, validation_split=0.15, epochs=3000, batch_size=64, verbose=0, callbacks=[es])

pred = ys.inverse_transform(model.predict(Xte_s, verbose=0))

colors = {"Net_GS": "#c62828", "DRX_GS": "#ad1457", "DRX_fraction": "#4527a0"}
labels = {"Net_GS": "Net Grain Size", "DRX_GS": "DRX Grain Size", "DRX_fraction": "DRX Fraction"}

for j, (tname, col) in enumerate(targets.items()):
    yte = Yte[:, j]
    p = pred[:, j]
    r2 = r2_score(yte, p)
    mse = mean_squared_error(yte, p)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(yte, p, alpha=0.5, s=22, edgecolor="k", linewidth=0.2, color=colors[tname])
    lo, hi = min(yte.min(), p.min()), max(yte.max(), p.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.5)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(f"ANN (Keras) — {labels[tname]}\nR² = {r2:.4f}   MSE = {mse:.4f}",
                 fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    
    # Save the plot
    fig.savefig(f"{OUT}/ANN_{tname}.png", dpi=150)
    
    print(f"{tname}: R²={r2:.4f}  MSE={mse:.4f}")
    
    # FIX 2: Show the plot (Make sure to restart kernel first!)
    plt.show() 
    
    plt.close(fig)