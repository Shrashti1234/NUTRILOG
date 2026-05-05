import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# Load dataset
files = glob.glob("FINAL FOOD DATASET/*.csv")
df = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)

# Select relevant columns
df = df[[
    "Food Items",
    "Energy kcal",
    "Carbs",
    "Protein(g)",
    "Fat(g)",
    "Freesugar(g)",
    "Fibre(g)",
    "Cholestrol(mg)",
    "Calcium(mg)"
]]

# Handle Missing Values
imputer = SimpleImputer(strategy="median")
numeric_cols = df.select_dtypes(include=np.number).columns
df[numeric_cols] = imputer.fit_transform(df[numeric_cols])

# EDA
plt.figure(figsize=(10,6))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("reports/heatmap.png")
plt.close()

plt.figure(figsize=(8,5))
sns.histplot(df["Energy kcal"], bins=30)
plt.title("Calories Distribution")
plt.savefig("reports/calorie_distribution.png")
plt.close()

# Feature Engineering
df["caloric_density"] = (
    df["Fat(g)"]*9 +
    df["Protein(g)"]*4 +
    df["Carbs"]*4
)

df["fat_ratio"] = df["Fat(g)"] / (
    df["Fat(g)"] + df["Protein(g)"] + df["Carbs"] + 1e-6
)

df["protein_ratio"] = df["Protein(g)"] / (
    df["Fat(g)"] + df["Protein(g)"] + df["Carbs"] + 1e-6
)

# Features / Target
FEATURES = [
    "Carbs",
    "Protein(g)",
    "Fat(g)",
    "Freesugar(g)",
    "Fibre(g)",
    "Cholestrol(mg)",
    "Calcium(mg)",
    "caloric_density",
    "fat_ratio",
    "protein_ratio"
]

X = df[FEATURES]
y = df["Energy kcal"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model Comparison
print("MODEL COMPARISON")

lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
lr_preds = lr.predict(X_test_scaled)

rf = RandomForestRegressor(random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

print("Linear Regression R2:", r2_score(y_test, lr_preds))
print("Random Forest R2:", r2_score(y_test, rf_preds))

# Hyperparameter Tuning
params = {
    "n_estimators": [100, 200],
    "max_depth": [10, 20, None]
}

grid = GridSearchCV(
    RandomForestRegressor(random_state=42),
    params,
    cv=5
)

grid.fit(X_train, y_train)

best_model = grid.best_estimator_

# Final Evaluation
preds = best_model.predict(X_test)

print("\nFINAL METRICS")
print("R2:", r2_score(y_test, preds))
print("MAE:", mean_absolute_error(y_test, preds))
print("RMSE:", np.sqrt(mean_squared_error(y_test, preds)))

# Save Model
joblib.dump(best_model, "models/calorie_model.pkl")

print("\nMODEL SAVED SUCCESSFULLY")