"""
CodeAlpha Data Science Internship - Task 3
Car Price Prediction with Machine Learning

Goal: Predict the selling price of a used car from features such as
brand goodwill (present price / brand tier), horsepower, mileage,
fuel type, transmission and age.

Note on the data: a synthetic-but-realistic dataset is generated below
(car_data.csv) with relationships that mirror real used-car pricing
(price drops with age & km driven, rises with engine power & present
price). This keeps the project self-contained and reproducible.
Swap in a real Kaggle "Car Price" CSV here if you have one -- the rest
of the pipeline works the same way.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set_style("whitegrid")
np.random.seed(42)

# ---------------------------------------------------------
# 1. Build the dataset
# ---------------------------------------------------------
n = 400
brands = ["Toyota", "Honda", "Suzuki", "Hyundai", "Kia", "BMW", "Audi"]
brand_goodwill = {  # rough brand multiplier
    "Toyota": 1.15, "Honda": 1.10, "Suzuki": 0.95, "Hyundai": 1.0,
    "Kia": 1.0, "BMW": 1.45, "Audi": 1.4,
}
fuel_types = ["Petrol", "Diesel", "CNG"]
transmissions = ["Manual", "Automatic"]

brand_col = np.random.choice(brands, n)
year = np.random.randint(2008, 2023, n)
age = 2024 - year
km_driven = np.random.randint(5000, 150000, n)
engine_cc = np.random.randint(800, 3000, n)
horsepower = (engine_cc / 10) + np.random.normal(0, 8, n)
fuel = np.random.choice(fuel_types, n, p=[0.55, 0.35, 0.10])
transmission = np.random.choice(transmissions, n, p=[0.65, 0.35])
owners = np.random.choice([1, 2, 3], n, p=[0.6, 0.3, 0.1])

base_price = 8000 + horsepower * 120 + engine_cc * 3
goodwill_mult = np.array([brand_goodwill[b] for b in brand_col])
auto_bonus = np.where(transmission == "Automatic", 1500, 0)
diesel_bonus = np.where(fuel == "Diesel", 800, 0)

price = (
    base_price * goodwill_mult
    + auto_bonus + diesel_bonus
    - age * 650
    - km_driven * 0.05
    - (owners - 1) * 900
    + np.random.normal(0, 900, n)
)
price = np.clip(price, 2000, None).round(2)

df = pd.DataFrame({
    "brand": brand_col,
    "year": year,
    "age": age,
    "km_driven": km_driven,
    "engine_cc": engine_cc,
    "horsepower": horsepower.round(1),
    "fuel_type": fuel,
    "transmission": transmission,
    "owners": owners,
    "selling_price": price,
})
df.to_csv("car_data.csv", index=False)

print("Sample of the dataset:")
print(df.head())
print("\nShape:", df.shape)
print("\nSummary stats:")
print(df.describe(include="all"))

# ---------------------------------------------------------
# 2. EDA
# ---------------------------------------------------------
plt.figure(figsize=(6, 4))
sns.scatterplot(data=df, x="km_driven", y="selling_price", hue="fuel_type", alpha=0.7)
plt.title("Selling Price vs KM Driven")
plt.savefig("price_vs_km.png", dpi=120, bbox_inches="tight")
plt.close()

plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="brand", y="selling_price")
plt.xticks(rotation=30)
plt.title("Selling Price by Brand")
plt.savefig("price_by_brand.png", dpi=120, bbox_inches="tight")
plt.close()

plt.figure(figsize=(6, 5))
sns.heatmap(df.select_dtypes(include=np.number).corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation heatmap")
plt.savefig("correlation_heatmap.png", dpi=120, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# 3. Preprocessing + train/test split
# ---------------------------------------------------------
X = df.drop(columns=["selling_price", "year"])
y = df["selling_price"]

numeric_features = ["age", "km_driven", "engine_cc", "horsepower", "owners"]
categorical_features = ["brand", "fuel_type", "transmission"]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------------------------------------------------
# 4. Train models
# ---------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
}

results = {}
for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2, "pipeline": pipe}

    print(f"\n{name}")
    print(f"  MAE : {mae:,.2f}")
    print(f"  RMSE: {rmse:,.2f}")
    print(f"  R2  : {r2:.4f}")

best_name = max(results, key=lambda k: results[k]["R2"])
best_pipe = results[best_name]["pipeline"]
print(f"\nBest model: {best_name} (R2 = {results[best_name]['R2']:.4f})")

# ---------------------------------------------------------
# 5. Actual vs predicted plot for the best model
# ---------------------------------------------------------
preds = best_pipe.predict(X_test)
plt.figure(figsize=(6, 6))
plt.scatter(y_test, preds, alpha=0.6)
lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
plt.plot(lims, lims, "r--")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title(f"Actual vs Predicted - {best_name}")
plt.savefig("actual_vs_predicted.png", dpi=120, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# 6. Feature importance (Random Forest only)
# ---------------------------------------------------------
if "Random Forest" in results:
    rf_pipe = results["Random Forest"]["pipeline"]
    feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    importances = rf_pipe.named_steps["model"].feature_importances_
    fi = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(10)

    plt.figure(figsize=(7, 5))
    fi.plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.title("Top Feature Importances (Random Forest)")
    plt.savefig("feature_importance.png", dpi=120, bbox_inches="tight")
    plt.close()

summary = pd.DataFrame({k: {"MAE": v["MAE"], "RMSE": v["RMSE"], "R2": v["R2"]}
                         for k, v in results.items()}).T
summary.to_csv("model_comparison.csv")
print("\nModel comparison saved to model_comparison.csv")
print(summary)
