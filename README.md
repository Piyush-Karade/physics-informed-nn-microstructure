# Physics-Informed Neural Networks for Microstructure Prediction

Predicting recrystallized grain size and recrystallized fraction from three
processing inputs — temperature, strain rate, strain — in a system where no
closed-form governing equation exists.

Standard neural networks fit this data well but produce physically impossible
predictions away from the training points: grain size decreasing as temperature
rises, which never happens in the real material. This repository implements a
physics-informed network that enforces the correct monotonic behaviour as a soft
constraint on the output gradient, keeping the flexibility of an end-to-end model
while guaranteeing physically valid predictions across the entire input domain.

M.Tech thesis, NIT Calicut (2026). Supervisor: Dr. K. Arun Babu.

---

## Results

All models trained on an identical 80/10/10 split; metrics on the held-out 10%
test partition (121 samples).

| Model | R² (DRX fraction) | MSE (DRX fraction) | R² (grain size) | MSE (grain size) |
|---|---|---|---|---|
| Polynomial regression (deg 3) | 0.83 | 0.031 | 0.91 | 659.9 |
| Decision tree | 0.94 | 0.011 | 0.99 | 71.19 |
| Random forest | 0.97 | 0.006 | 0.99 | 54.62 |
| SVR (RBF) | 0.94 | 0.010 | 0.81 | 1351.21 |
| ANN (128-128-64, tanh) | 0.996 | 0.0008 | 0.995 | 36.54 |
| **PINN (ANN + monotonicity)** | **0.996** | **0.0007** | **0.996** | **28.39** |

**The physics term cuts test MSE 22% below the tuned ANN baseline** (28.39 vs
36.54) and 48% below the best classical model (random forest, 54.62) — with no
architecture change. The only difference between the ANN and PINN rows is the
loss function.

Both networks were trained over several random seeds; the spread was small and
the PINN's advantage held across runs, so the improvement isn't an artifact of a
favourable initialization.

![PINN predicted vs actual](figures/pinn_scatter.png)

---

## The physics constraint

Recrystallized grain size increases with temperature, because grain-boundary
mobility rises roughly as exp(−Q/RT) — a grain formed at higher temperature grows
larger before further deformation interrupts it. This is known, reliable, and
easy to state as an inequality:

∂d/∂T ≥ 0


Classical PINNs assume a known governing PDE and penalize its residual. No such
equation exists here, so the penalized quantity is a monotonicity violation
instead — the machinery is identical, only the residual differs.

At each training step, the gradient of the predicted output with respect to the
temperature input is computed by automatic differentiation. Where it's positive,
no penalty. Where it's negative, the squared negative part is added to the data
loss:

L = L_data + λ · Σ max(0, −∂d/∂T)²


### Implementation

`model.fit()` can't express this — the loss depends on the gradient of the output
with respect to the *input*, which the standard training path doesn't expose. The
loop is written explicitly:

```python
with tf.GradientTape() as outer:
    with tf.GradientTape() as inner:
        inner.watch(X)
        y_pred = model(X, training=True)
    dydx = inner.gradient(y_pred, X)          # ∂output/∂input

    loss_data = tf.reduce_mean(tf.square(y_pred - y_true))
    violation  = tf.nn.relu(-dydx[:, TEMP_IDX])   # only negative gradients cost
    loss_phys  = tf.reduce_mean(tf.square(violation))
    loss = loss_data + LAMBDA * loss_phys

grads = outer.gradient(loss, model.trainable_variables)
optimizer.apply_gradients(zip(grads, model.trainable_variables))
```

Nested tapes: the inner one gets ∂output/∂input for the physics term, the outer
one differentiates the whole loss — physics term included — with respect to the
weights.

**tanh, not ReLU.** The physics term differentiates the network output, so the
loss itself depends on the first derivative and its gradient depends on the
second. ReLU's kink makes that ill-behaved. tanh is smooth everywhere.

**λ ≈ 0.1–1**, set empirically. Too high and the constraint flattens the
temperature response early, before the data loss has done its work; too low and
the result is indistinguishable from a plain ANN. The target is both terms
reaching their minima at roughly the same stage of training. Inputs and outputs
are standardized separately, which puts the data MSE and the physics term on
comparable scales and makes λ selection much less sensitive.

---

## Architecture selection

Chosen on the validation partition, not the test set:

| Architecture | Outcome |
|---|---|
| 64-64, 64-32 | Underfit — validation loss stays high |
| **128-128-64** | **Lowest validation loss, smallest model that reaches it** |
| 256-128-64, 256-256-128 | Lower *training* loss, no validation improvement — extra capacity spent on overfitting |

Identical configuration for both networks (Adam at default LR, batch 64, 4000
epochs, seed 42), so the physics term is the only variable between the ANN and
PINN rows in the results table.

---

## What the baselines show

Random forest is a strong regressor here (R² 0.99 on grain size) but isn't
differentiable, so there's no way to attach a physics term to it — which is the
practical reason the pipeline moves to a neural network even though the classical
model is competitive on raw accuracy.

SVR collapses on the grain-size outputs (R² 0.78–0.81) while handling the bounded
fraction output fine. The failure is structural, not a tuning problem: the RBF
kernel over-smooths a sharp near-discontinuous transition, visible as predictions
piling up in a vertical stripe near zero and rolling off below the diagonal at
the high end.

The degree-3 polynomial is the weakest model — 20 coefficients can't represent
the transition at all, so it compresses the range and tracks the diagonal only
near the centre.

---

## Data

Training data was produced by a physics-based cellular automaton simulating
microstructural evolution (2000×2000 grid, GPU-accelerated dislocation update),
run across the full processing window to yield 1,211 samples over
(temperature, log₁₀ strain rate, strain).

The CA was necessary because the underlying experimental measurements exist at
only a single strain value — far too sparse to train on. Running the simulator
across the window turns a handful of measured points into a dense,
strain-resolved surface. Before being used as a training source, its predicted
microstructures were checked against experimental EBSD maps across the no-DRX,
partial and full recrystallization regimes.

**The CA implementation is my supervisor's prior work and is not included in this
repository** — see Babu et al., *Computational Materials Science* 195 (2021)
110482. What's here is the machine learning pipeline built on its output.

Inputs and outputs are standardized with separate `StandardScaler`s; scalers are
retained at prediction time to return outputs to physical units.
