# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import joblib

# Load Dataset
data = pd.read_csv("crop_data.csv")

print("Dataset Preview:")
print(data.head())

# Encode Soil Type (Categorical to Numeric)
le = LabelEncoder()
data["Soil_Type"] = le.fit_transform(data["Soil_Type"])

# Features and Target
X = data[["Rainfall", "Temperature", "Soil_Type"]]
y = data["Yield"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("RMSE:", rmse)
print("R2 Score:", r2)

# Save Model
joblib.dump(model, "crop_yield_model.pkl")
print("\nModel saved as crop_yield_model.pkl")

# Feature Importance Plot
importances = model.feature_importances_
features = X.columns

plt.bar(features, importances)
plt.title("Feature Importance")
plt.show()