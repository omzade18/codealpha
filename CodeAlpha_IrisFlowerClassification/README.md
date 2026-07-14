# CodeAlpha - Iris Flower Classification

Task 1 of the CodeAlpha Data Science Internship.

## What this does
Classifies an Iris flower as *setosa*, *versicolor* or *virginica* using
sepal/petal length & width.

## Steps
1. Load the classic Iris dataset (`sklearn.datasets.load_iris`)
2. Explore the data - class balance, pairplot, correlation heatmap
3. Split into train/test and scale features
4. Train and compare 4 models: Logistic Regression, Decision Tree,
   Random Forest, SVM
5. Pick the best performer and plot its confusion matrix

## Result
SVM came out on top (~97% test accuracy), with all models scoring
above 90% since the Iris classes are well separated by petal size.

## Files
- `iris_classification.py` - main script
- `pairplot.png`, `correlation_heatmap.png` - EDA plots
- `confusion_matrix.png` - best model's confusion matrix
- `model_comparison.csv` - accuracy of every model tried

## How to run
```
pip install pandas scikit-learn matplotlib seaborn
python iris_classification.py
```
