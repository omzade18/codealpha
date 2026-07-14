"""
CodeAlpha Data Science Internship - Task 4
Sales Prediction using Python

Goal: Predict sales based on advertising spend across TV, Radio and
Newspaper, plus target segment and platform, then draw out marketing
insights (which channel gives the best return on spend).

Note on the data: this recreates the structure of the well-known
"Advertising" dataset (TV / Radio / Newspaper spend -> Sales) and adds
target segment / platform columns, with a synthetic-but-realistic
relationship (diminishing returns on spend, TV & Radio driving most
of the signal, Newspaper contributing very little -- which matches
real-world findings on this dataset).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set_style("whitegrid")
np.random.seed(7)

# ---------------------------------------------------------
# 1. Build the dataset
# ---------------------------------------------------------
n = 300
tv = np.round(np.random.uniform(0, 300, n), 1)
radio = np.round(np.random.uniform(0, 50, n), 1)
newspaper = np.round(np.random.uniform(0, 100, n), 1)
segment = np.random.choice(["Youth", "Adult", "Family"], n, p=[0.35, 0.4, 0.25])
platform = np.random.choice(["Social Media", "TV Network", "Print"], n, p=[0.5, 0.35, 0.15])

segment_bonus = {"Youth": 1.1, "Adult": 1.0, "Family": 1.05}
platform_bonus = {"Social Media": 1.08, "TV Network": 1.0, "Print": 0.9}

sales = (
    4.5
    + 0.045 * tv
    + 0.19 * radio
    + 0.01 * newspaper
    + 0.0009 * tv * radio / 10  # small synergy between TV & radio
    + np.random.normal(0, 1.2, n)
)
sales *= np.array([segment_bonus[s] for s in segment])
sales *= np.array([platform_bonus[p] for p in platform])
sales = np.clip(sales, 1, None).round(2)

df = pd.DataFrame({
    "TV": tv, "Radio": radio, "Newspaper": newspaper,
    "Segment": segment, "Platform": platform, "Sales": sales,
})
df.to_csv("advertising_data.csv", index=False)

print("Sample of the dataset:")
print(df.head())
print("\nShape:", df.shape)
print("\nSummary stats:")
print(df.describe(include="all"))

# ---------------------------------------------------------
# 2. EDA
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ["TV", "Radio", "Newspaper"]):
    sns.scatterplot(data=df, x=col, y="Sales", ax=ax, alpha=0.6)
    ax.set_title(f"Sales vs {col} spend")
plt.tight_layout()
plt.savefig("spend_vs_sales.png", dpi=120, bbox_inches="tight")
plt.close()

plt.figure(figsize=(6, 5))
sns.heatmap(df.select_dtypes(include=np.number).corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation heatmap")
plt.savefig("correlation_heatmap.png", dpi=120, bbox_inches="tight")
plt.close()

plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="Platform", y="Sales")
plt.title("Sales by Platform")
plt.savefig("sales_by_platform.png", dpi=120, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# 3. Preprocessing + split
# ---------------------------------------------------------
X = df.drop(columns="Sales")
y = df["Sales"]

numeric_features = ["TV", "Radio", "Newspaper"]
categorical_features = ["Segment", "Platform"]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=7)

# ---------------------------------------------------------
# 4. Train models
# ---------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=7),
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
    print(f"  MAE : {mae:.3f}")
    print(f"  RMSE: {rmse:.3f}")
    print(f"  R2  : {r2:.4f}")

best_name = max(results, key=lambda k: results[k]["R2"])
best_pipe = results[best_name]["pipeline"]
print(f"\nBest model: {best_name} (R2 = {results[best_name]['R2']:.4f})")

# ---------------------------------------------------------
# 5. Actual vs predicted
# ---------------------------------------------------------
preds = best_pipe.predict(X_test)
plt.figure(figsize=(6, 6))
plt.scatter(y_test, preds, alpha=0.6)
lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
plt.plot(lims, lims, "r--")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title(f"Actual vs Predicted - {best_name}")
plt.savefig("actual_vs_predicted.png", dpi=120, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# 6. Marketing insight: coefficient / importance per channel
# ---------------------------------------------------------
lin_pipe = results["Linear Regression"]["pipeline"]
feature_names = lin_pipe.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(lin_pipe.named_steps["model"].coef_, index=feature_names)
channel_coefs = coefs.loc[["num__TV", "num__Radio", "num__Newspaper"]].sort_values(ascending=False)
print("\nStandardized coefficients (impact per channel, all else equal):")
print(channel_coefs)

plt.figure(figsize=(6, 4))
channel_coefs.plot(kind="bar", color=["#2a9d8f", "#e76f51", "#e9c46a"])
plt.ylabel("Standardized coefficient")
plt.title("Which channel moves Sales the most?")
plt.xticks(rotation=0)
plt.savefig("channel_impact.png", dpi=120, bbox_inches="tight")
plt.close()

summary = pd.DataFrame({k: {"MAE": v["MAE"], "RMSE": v["RMSE"], "R2": v["R2"]}
                         for k, v in results.items()}).T
summary.to_csv("model_comparison.csv")
print("\nModel comparison saved to model_comparison.csv")
print(summary)
