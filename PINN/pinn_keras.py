"""
PINN (TensorFlow/Keras) — Cleaned & Optimized
Independent gradients for multi-output monotonicity constraints.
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
from tensorflow.keras import layers, regularizers

# Clear old graphs from active memory
tf.keras.backend.clear_session()

tf.random.set_seed(42)
np.random.seed(42)
OUT = "PINN_outputs"
os.makedirs(OUT, exist_ok=True)

df = pd.read_excel(r"C:\Users\arunb\Downloads\Project Work\Regression Models\merged_output.xlsx")
features = ["strain", "log10(strain_rate)", "Temperature"]
targets  = {"Net_GS": "Grain_size", "DRX_GS": "DRX_grain_size", "DRX_fraction": "DRX_fraction"}
tcols = list(targets.values())

X = df[features].values.astype("float32")
Y = df[tcols].values.astype("float32")
Xtr, Xte, Ytr, Yte = train_test_split(X, Y, test_size=0.2, random_state=42)

xs = StandardScaler().fit(Xtr)
ys = StandardScaler().fit(Ytr)
Xtr_s = xs.transform(Xtr).astype("float32")
Xte_s = xs.transform(Xte).astype("float32")
Ytr_s = ys.transform(Ytr).astype("float32")

# ---- FIX 1: Increased capacity (128 units) & relaxed regularization ----
reg = regularizers.l2(1e-5)
model = keras.Sequential([
    layers.Input(shape=(3,)),
    layers.Dense(128, activation="tanh", kernel_regularizer=reg),
    layers.Dense(128, activation="tanh", kernel_regularizer=reg),
    layers.Dense(64, activation="tanh", kernel_regularizer=reg),
    layers.Dense(3),
])
opt = keras.optimizers.Adam(1e-3)

N_COLLOC = 2048
lo = tf.reduce_min(Xtr_s, axis=0)
hi = tf.reduce_max(Xtr_s, axis=0)

def sample_colloc(n):
    return tf.random.uniform((n, 3), minval=lo, maxval=hi)

W_PHYS = tf.constant(2.0, dtype=tf.float32)   # Tuned physics balance weight
SIGN = tf.constant([+1.0, -1.0, +1.0], dtype=tf.float32)

# ---- FIX 2: Persistent Tape to track outputs independently ----
@tf.function
def physics_loss(xc):
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(xc)
        out = model(xc)                 
        gs0 = out[:, 0]  # Net_GS
        gs1 = out[:, 1]  # DRX_GS
        
    # Compute gradients independently to avoid masking violations
    grads0 = tape.gradient(gs0, xc)   
    grads1 = tape.gradient(gs1, xc)   
    del tape  # Safely discard persistent tape memory
    
    pen0 = tf.nn.relu(-SIGN * grads0)
    pen1 = tf.nn.relu(-SIGN * grads1)
    
    return tf.reduce_mean(tf.reduce_sum(pen0 + pen1, axis=1))

@tf.function
def train_step(xb, yb, xc):
    with tf.GradientTape() as tape:
        pred = model(xb)
        data_loss = tf.reduce_mean(tf.square(pred - yb))
        phys = physics_loss(xc)
        loss = data_loss + W_PHYS * phys + tf.add_n(model.losses)
    g = tape.gradient(loss, model.trainable_variables)
    opt.apply_gradients(zip(g, model.trainable_variables))
    return data_loss, phys

EPOCHS, BATCH = 1500, 64
ds = tf.data.Dataset.from_tensor_slices((Xtr_s, Ytr_s)).shuffle(1024).batch(BATCH)
for ep in range(EPOCHS):
    for xb, yb in ds:
        dl, ph = train_step(xb, yb, sample_colloc(N_COLLOC))
    if (ep+1) % 250 == 0:
        print(f"epoch {ep+1}: data_mse={float(dl):.4f}  phys={float(ph):.5f}")

pred = ys.inverse_transform(model.predict(Xte_s, verbose=0))

colors = {"Net_GS": "#00695c", "DRX_GS": "#1565c0", "DRX_fraction": "#6a1b9a"}
labels = {"Net_GS": "Net Grain Size", "DRX_GS": "DRX Grain Size", "DRX_fraction": "DRX Fraction"}

for j, (tname, col) in enumerate(targets.items()):
    yte = Yte[:, j]
    p = pred[:, j]
    r2 = r2_score(yte, p)
    mse = mean_squared_error(yte, p)
    
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(yte, p, alpha=0.5, s=22, edgecolor="k", linewidth=0.2, color=colors[tname])
    a, b = min(yte.min(), p.min()), max(yte.max(), p.max())
    ax.plot([a, b], [a, b], "r--", lw=1.5)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(f"PINN (Keras, tanh) — {labels[tname]}\nR² = {r2:.4f}   MSE = {mse:.4f}",
                 fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    
    fig.savefig(f"{OUT}/PINN_{tname}.png", dpi=150)
    print(f"{tname}: R²={r2:.4f}  MSE={mse:.4f}")
    
    plt.show()
    plt.close(fig)