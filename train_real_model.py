
import pandas as pd
import numpy as np
import json
import os

# 1. Load the real dataset
df = pd.read_csv(
    "dataset/student_performance.csv",
    sep=";"
)

# 2. Select input features and target
features = [
    "studytime",
    "failures",
    "absences",
    "G1",
    "G2"
]

X = df[features].to_numpy(dtype=float)
y = df["G3"].to_numpy(dtype=float)

# 3. Split data into training and testing sets
np.random.seed(42)

indices = np.random.permutation(len(X))
split_index = int(0.8 * len(X))

train_indices = indices[:split_index]
test_indices = indices[split_index:]

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]

# 4. Add intercept column
X_train_with_intercept = np.column_stack(
    (np.ones(len(X_train)), X_train)
)

X_test_with_intercept = np.column_stack(
    (np.ones(len(X_test)), X_test)
)

# 5. Train multiple linear regression
coefficients, residuals, rank, singular_values = np.linalg.lstsq(
    X_train_with_intercept,
    y_train,
    rcond=None
)

# 6. Predict test data
y_pred = X_test_with_intercept @ coefficients

# 7. Evaluate model
mae = np.mean(np.abs(y_test - y_pred))
mse = np.mean((y_test - y_pred) ** 2)
rmse = np.sqrt(mse)

ss_total = np.sum((y_test - np.mean(y_test)) ** 2)
ss_residual = np.sum((y_test - y_pred) ** 2)

r2 = 1 - (ss_residual / ss_total)

# 8. Display results
print("=" * 50)
print("REAL STUDENT PERFORMANCE MODEL")
print("=" * 50)

print("Total records:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nModel coefficients:")
print("Intercept:", coefficients[0])

for name, value in zip(features, coefficients[1:]):
    print(f"{name}: {value:.4f}")

print("\nMODEL EVALUATION")
print("MAE:", round(mae, 4))
print("MSE:", round(mse, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

# 9. Save model
os.makedirs("models", exist_ok=True)

model_data = {
    "features": features,
    "intercept": float(coefficients[0]),
    "coefficients": coefficients[1:].tolist(),
    "mae": float(mae),
    "mse": float(mse),
    "rmse": float(rmse),
    "r2_score": float(r2)
}

with open("models/real_student_model.json", "w") as file:
    json.dump(model_data, file, indent=4)

print("\nModel saved successfully!")
print("Location: models/real_student_model.json")
