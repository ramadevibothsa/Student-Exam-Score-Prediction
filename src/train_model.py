
import numpy as np
import json
import os

from data_preprocessing import prepare_data

# Load training and testing data
X_train, X_test, y_train, y_test = prepare_data()

# Train Linear Regression using least squares
slope, intercept = np.polyfit(X_train, y_train, 1)

# Predict test scores
y_pred = slope * X_test + intercept

# Calculate evaluation metrics
mae = np.mean(np.abs(y_test - y_pred))
mse = np.mean((y_test - y_pred) ** 2)
rmse = np.sqrt(mse)

ss_total = np.sum((y_test - np.mean(y_test)) ** 2)
ss_residual = np.sum((y_test - y_pred) ** 2)

r2 = 1 - (ss_residual / ss_total)

print("\nMODEL EVALUATION")
print("Slope:", slope)
print("Intercept:", intercept)
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Save the trained model
os.makedirs("models", exist_ok=True)

model_data = {
    "slope": float(slope),
    "intercept": float(intercept)
}

with open("models/student_score_model.json", "w") as file:
    json.dump(model_data, file, indent=4)

print("\nMODEL TRAINED AND SAVED SUCCESSFULLY!")
