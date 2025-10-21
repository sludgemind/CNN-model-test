import os
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedShuffleSplit
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# -------------------------------
# 1️⃣ Load waveform chunks
# -------------------------------
def load_chunks_from_folder(folder_path="data_for_ML"):
    X, y = [], []
    file_paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith(".npz")]
    for path in file_paths:
        data = np.load(path, allow_pickle=True)
        chunks = data["chunks"]
        vstab = data["Vstab"].item()
        for chunk in chunks:
            X.append(chunk)
            y.append(vstab)
    X = np.array(X)
    y = np.array(y)
    print(f"Loaded {X.shape[0]} chunks of length {X.shape[1]}")
    return X, y

folder_path = "data_for_ML"
X, y = load_chunks_from_folder(folder_path)
chunk_length = X.shape[1]

# -------------------------------
# 2️⃣ Stratified Train/Val/Test split per voltage
# -------------------------------
# Stratify requires discrete labels; convert Vstab to string or int bins if needed
y_str = y.astype(str)  # each unique voltage is its own class for stratification

# First split off test set (10%)
sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
for train_val_idx, test_idx in sss1.split(X, y_str):
    X_temp, X_test = X[train_val_idx], X[test_idx]
    y_temp, y_test = y[train_val_idx], y[test_idx]

y_temp_str = y_temp.astype(str)
# Split remaining 70/20 (train/val)
val_fraction = 0.2222  # ~20% of total, as remaining is 90%
sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=42)
for train_idx, val_idx in sss2.split(X_temp, y_temp_str):
    X_train, X_val = X_temp[train_idx], X_temp[val_idx]
    y_train, y_val = y_temp[train_idx], y_temp[val_idx]

print(f"Train: {X_train.shape[0]}, Validation: {X_val.shape[0]}, Test: {X_test.shape[0]}")

# -------------------------------
# 3️⃣ Global MinMax scaling (flattened)
# -------------------------------
X_scaler = MinMaxScaler(feature_range=(0,1))
X_train_scaled = X_scaler.fit_transform(X_train.reshape(-1,1)).reshape(-1, chunk_length,1)
X_val_scaled = X_scaler.transform(X_val.reshape(-1,1)).reshape(-1, chunk_length,1)
X_test_scaled = X_scaler.transform(X_test.reshape(-1,1)).reshape(-1, chunk_length,1)

# Scale targets
y_scaler = MinMaxScaler()
y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1,1)).flatten()
y_val_scaled = y_scaler.transform(y_val.reshape(-1,1)).flatten()
y_test_scaled = y_scaler.transform(y_test.reshape(-1,1)).flatten()

# -------------------------------
# 4️⃣ Build CNN model
# -------------------------------
model = Sequential([
    Input(shape=(chunk_length,1)),

    Conv1D(32, kernel_size=5, activation='relu'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),

    Conv1D(64, kernel_size=3, activation='relu'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),

    Conv1D(64, kernel_size=3, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='linear')
])

model.compile(optimizer='adam', loss='mse', metrics=['mse'])
model.summary()

# -------------------------------
# 5️⃣ Callbacks: EarlyStopping + ReduceLROnPlateau
# -------------------------------
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-5, verbose=1)

# -------------------------------
# 6️⃣ Train CNN
# -------------------------------
history = model.fit(
    X_train_scaled, y_train_scaled,
    validation_data=(X_val_scaled, y_val_scaled),
    epochs=100,
    batch_size=64,
    callbacks=[early_stop, reduce_lr],
    verbose=2
)

# -------------------------------
# 7️⃣ Save model and scalers
# -------------------------------
model.save("best_cnn_model.keras")
joblib.dump(X_scaler, "X_scaler.save")
joblib.dump(y_scaler, "y_scaler.save")

# -------------------------------
# 8️⃣ Evaluate on test set
# -------------------------------
test_mse = model.evaluate(X_test_scaled, y_test_scaled, verbose=0)[0]
test_rmse = np.sqrt(test_mse)
print(f"Test RMSE (scaled): {test_rmse:.5f}")

y_pred_scaled = model.predict(X_test_scaled).flatten()
y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1,1)).flatten()
y_true = y_test

for i in range(5):
    print(f"True V: {y_true[i]:.5f} V, Predicted V: {y_pred[i]:.5f} V")

from sklearn.metrics import r2_score

# -------------------------------
# 9️⃣ Plot training loss
# -------------------------------
plt.figure(figsize=(8,5))
plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Training Progress")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -------------------------------
# 🔟 Hexbin plot: True vs Predicted
# -------------------------------
plt.figure(figsize=(8,6))
hb = plt.hexbin(y_true, y_pred, gridsize=50, cmap='viridis', bins='log')
cb = plt.colorbar(hb)
cb.set_label('Count')

plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', label='Ideal fit')
plt.xlabel("True Vstab [V]")
plt.ylabel("Predicted Vstab [V]")
plt.title("Predicted vs True Voltages (Hexbin Density)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -------------------------------
# 1️⃣1️⃣ Residuals plot
# -------------------------------
residuals = y_pred - y_true
plt.figure(figsize=(8,5))
plt.scatter(y_true, residuals, alpha=0.6, label='Residuals')
plt.axhline(0, color='r', linestyle='--', label='Zero Error')
plt.xlabel("True Vstab [V]")
plt.ylabel("Residual [V]")
plt.title("Residuals vs True Voltages")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -------------------------------
# 1️⃣2️⃣ Error distribution histogram
# -------------------------------
plt.figure(figsize=(8,5))
plt.hist(residuals, bins=50, alpha=0.7, color='tab:green', density=True, label='Error Distribution')
plt.xlabel("Prediction Error [V]")
plt.ylabel("Density")
plt.title("Error Distribution of Predictions")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -------------------------------
# 1️⃣3️⃣ Validation set evaluation in volts
# -------------------------------
# 1️⃣ Predict in scaled space
y_pred_scaled = model.predict(X_val_scaled).flatten()

# 2️⃣ Inverse-transform to original voltage units
y_pred_volts = y_scaler.inverse_transform(y_pred_scaled.reshape(-1,1)).flatten()
y_true_volts = y_scaler.inverse_transform(y_val_scaled.reshape(-1,1)).flatten()

# 3️⃣ Compute RMSE and R² in volts
rmse_volts = np.sqrt(np.mean((y_pred_volts - y_true_volts)**2))
r2 = r2_score(y_true_volts, y_pred_volts)

print(f"CNN Validation RMSE [V]: {rmse_volts:.5f}")
print(f"CNN Validation R²: {r2:.4f}")

from sklearn.metrics import r2_score

# -------------------------------
# 9️⃣ Plot training loss
# -------------------------------
plt.figure(figsize=(8,5))
plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -------------------------------
# 🔟 Hexbin plot: True vs Predicted
# -------------------------------
plt.figure(figsize=(8,6))
hb = plt.hexbin(y_true, y_pred, gridsize=50, cmap='viridis', bins='log')
cb = plt.colorbar(hb)
cb.set_label('Count')

plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', label='Ideal fit')
plt.xlabel("True Vstab [V]")
plt.ylabel("Predicted Vstab [V]")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -------------------------------
# 1️⃣1️⃣ Residuals plot
# -------------------------------
residuals = y_pred - y_true
plt.figure(figsize=(8,5))
plt.scatter(y_true, residuals, alpha=0.6, label='Residuals')
plt.axhline(0, color='r', linestyle='--', label='Zero Error')
plt.xlabel("True Vstab [V]")
plt.ylabel("Residual [V]")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -------------------------------
# 1️⃣2️⃣ Error distribution histogram
# -------------------------------
plt.figure(figsize=(8,5))
plt.hist(residuals, bins=50, alpha=0.7, color='tab:green', density=True, label='Error Distribution')
plt.xlabel("Prediction Error [V]")
plt.ylabel("Density")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -------------------------------
# 1️⃣3️⃣ Validation set evaluation in volts
# -------------------------------
# 1️⃣ Predict in scaled space
y_pred_scaled = model.predict(X_val_scaled).flatten()

# 2️⃣ Inverse-transform to original voltage units
y_pred_volts = y_scaler.inverse_transform(y_pred_scaled.reshape(-1,1)).flatten()
y_true_volts = y_scaler.inverse_transform(y_val_scaled.reshape(-1,1)).flatten()

# 3️⃣ Compute RMSE and R² in volts
rmse_volts = np.sqrt(np.mean((y_pred_volts - y_true_volts)**2))
r2 = r2_score(y_true_volts, y_pred_volts)

print(f"CNN Validation RMSE [V]: {rmse_volts:.5f}")
print(f"CNN Validation R²: {r2:.4f}")
