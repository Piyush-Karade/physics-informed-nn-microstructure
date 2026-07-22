import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
import re

# ================================================================
# 1. USER SETTINGS & HYPERPARAMETERS
# ================================================================
HIDDEN_DIM = 64      # Increased for better capacity
N_BLOCKS = 4  
BATCH_SIZE = 32
EPOCHS = 5000        # Increased to allow the "S-curve" to develop
LR = 5e-4             
VAL_RATIO = 0.2
SEED = 42

# PHYSICS WEIGHTS
W_DATA = 30.0         # High weight to force the model to reach ~582 um
W_MONO_STRAIN = 0.5   # dG/dStrain >= 0
W_MONO_TEMP = 1.0     # dG/dTemp >= 0 (Fixes temperature inversion)
W_MONO_SR = 0.5       # dG/dlnSR <= 0 (Higher speed = Smaller grains)

# ================================================================
# 2. PATHS & DEVICE
# ================================================================
INPUT_FILE = r"C:\Users\piyus\Downloads\drive-download-20260220T132804Z-1-001\data2.csv"
OUTPUT_DIR = r"C:\Users\piyus\Downloads\drive-download-20260220T132804Z-1-001"
os.makedirs(OUTPUT_DIR, exist_ok=True)
MODEL_FILE = os.path.join(OUTPUT_DIR, "best_grain_model_data2.pt")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)

# ================================================================
# 3. MODEL ARCHITECTURE (Residual PINN)
# ================================================================
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim); self.fc2 = nn.Linear(dim, dim)
        self.act = nn.Tanh(); self.ln = nn.LayerNorm(dim)
    def forward(self, x):
        return self.ln(x + self.fc2(self.act(self.fc1(x))))

class GrainResidualMLP(nn.Module):
    def __init__(self, in_dim=3, hidden=64, n_blocks=4):
        super().__init__()
        self.fc_in = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([ResidualBlock(hidden) for _ in range(n_blocks)])
        self.fc_out = nn.Sequential(
            nn.Tanh(), nn.Linear(hidden, hidden // 2),
            nn.Tanh(), nn.Linear(hidden // 2, 1)
        )
    def forward(self, x):
        x = torch.tanh(self.fc_in(x))
        for b in self.blocks: x = b(x)
        return self.fc_out(x)

# ================================================================
# 4. PHYSICS-INFORMED LOSS
# ================================================================
def compute_pinn_loss(model, x, y):
    x.requires_grad_(True)
    y_pred = model(x)
    
    # 1. Data Loss (MSE)
    loss_data = nn.MSELoss()(y_pred, y)
    
    # 2. Calculate Derivatives (For Monotonicity & Continuity)
    grads = torch.autograd.grad(y_pred, x, torch.ones_like(y_pred), create_graph=True)[0]
    g_strain = grads[:, 0:1] # Index 0: Strain
    g_sr     = grads[:, 1:2] # Index 1: lnSR
    g_temp   = grads[:, 2:3] # Index 2: Temp
    
    # Physics Constraints:
    # dG/dStrain >= 0 (Grain growth with deformation)
    loss_m_strain = torch.mean(torch.nn.functional.relu(-g_strain)**2)
    # dG/dTemp >= 0 (Thermal activation)
    loss_m_temp   = torch.mean(torch.nn.functional.relu(-g_temp)**2)
    # dG/dlnSR <= 0 (Grain refinement at high strain rates)
    loss_m_sr     = torch.mean(torch.nn.functional.relu(g_sr)**2) 
    
    total_loss = (W_DATA * loss_data) + \
                 (W_MONO_STRAIN * loss_m_strain) + \
                 (W_MONO_TEMP * loss_m_temp) + \
                 (W_MONO_SR * loss_m_sr)
                 
    return total_loss, loss_data

# ================================================================
# 5. DATA PREPARATION
# ================================================================
def robust_numeric(val):
    if isinstance(val, str):
        match = re.findall(r"[-+]?\d*\.\d+|\d+", val)
        if match:
            num = float(match[-1])
            return np.log(num) if 'ln' in val.lower() else num
    return val

# Load and Clean
df = pd.read_csv(INPUT_FILE) # Using default header=0
df = df.map(robust_numeric)
df = df.apply(pd.to_numeric, errors='coerce').dropna()

# Mapping: [0: Strain, 1: lnSR, 2: Temp] -> [6: GrainSize (Column G)]
X_raw = df.iloc[:, [0, 1, 2]].values.astype(np.float32)
y_raw = df.iloc[:, [6]].values.astype(np.float32)

X_tr, X_va, y_tr, y_va = train_test_split(X_raw, y_raw, test_size=VAL_RATIO, random_state=SEED)
scalerX, scalerY = StandardScaler().fit(X_tr), StandardScaler().fit(y_tr)

train_loader = DataLoader(TensorDataset(torch.tensor(scalerX.transform(X_tr)), 
                                        torch.tensor(scalerY.transform(y_tr))), batch_size=BATCH_SIZE, shuffle=True)

# ================================================================
# 6. TRAINING
# ================================================================
model = GrainResidualMLP(in_dim=3, hidden=HIDDEN_DIM, n_blocks=N_BLOCKS).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

print(f"--- Training with Monotonicity Constraints on {DEVICE} ---")
for epoch in range(EPOCHS + 1):
    model.train()
    total_batch_loss = 0
    
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        loss_total, loss_d = compute_pinn_loss(model, xb, yb)
        
        optimizer.zero_grad()
        loss_total.backward()
        optimizer.step()
        total_batch_loss += loss_total.item()

    if epoch % 1000 == 0:
        # Monitoring physical values
        with torch.no_grad():
            sample_pred = model(xb).cpu().numpy()
            real_max = scalerY.inverse_transform(sample_pred).max()
        print(f"Epoch {epoch:5d} | Total Loss: {total_batch_loss/len(train_loader):.4f} | Prediction Max: {real_max:.1f} um")

# Final Export
torch.save({"model_state_dict": model.state_dict(), "scalerX": scalerX, "scalerY": scalerY}, MODEL_FILE)
print(f"Successfully saved improved model to {MODEL_FILE}")