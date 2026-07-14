"""
CodeAlpha Data Science Internship - Task 1
Iris Flower Classification

Goal: Build a model that classifies an Iris flower into setosa, versicolor
or virginica using its sepal/petal measurements.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sns.set_style("whitegrid")

# ---------------------------------------------------------
# 1. Load the data
# ---------------------------------------------------------
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("First 5 rows:")
print(df.head())
print("\nShape:", df.shape)
print("\nClass balance:")
print(df["species"].value_counts())
print("\nAny missing values?", df.isnull().sum().sum())

# ---------------------------------------------------------
# 2. Quick EDA
# ---------------------------------------------------------
plt.figure(figsize=(7, 5))
sns.pairplot(df, hue="species", corner=True)
plt.savefig("pairplot.png", dpi=120, bbox_inches="tight")
plt.close()

plt.figure(figsize=(6, 5))
sns.heatmap(df.drop(columns="species").corr(), annot=True, cmap="Blues")
plt.title("Feature correlation")
plt.savefig("correlation_heatmap.png", dpi=120, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# 3. Train / test split + scaling
# ---------------------------------------------------------
X = df.drop(columns="species")
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# 4. Try a few models and compare
# ---------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM": SVC(kernel="rbf", C=1.0),
}

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)
    results[name] = acc
    print(f"\n{name} accuracy: {acc:.4f}")
    print(classification_report(y_test, preds))

# ---------------------------------------------------------
# 5. Pick the best model and plot its confusion matrix
# ---------------------------------------------------------
best_name = max(results, key=results.get)
best_model = models[best_name]
print(f"\nBest model: {best_name} with accuracy {results[best_name]:.4f}")

preds = best_model.predict(X_test_scaled)
cm = confusion_matrix(y_test, preds, labels=iris.target_names)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix - {best_name}")
plt.savefig("confusion_matrix.png", dpi=120, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# 6. Save a small summary of model comparison
# ---------------------------------------------------------
summary = pd.DataFrame(list(results.items()), columns=["Model", "Accuracy"])
summary = summary.sort_values("Accuracy", ascending=False)
summary.to_csv("model_comparison.csv", index=False)
print("\nModel comparison saved to model_comparison.csv")
print(summary)
