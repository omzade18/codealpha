# CodeAlpha - Car Price Prediction

Task 3 of the CodeAlpha Data Science Internship.

## What this does
Predicts a used car's selling price from brand, age, km driven, engine
power, fuel type, transmission and number of owners.

## Steps
1. Build `car_data.csv` (400 cars) with realistic pricing relationships:
   price falls with age & mileage, rises with horsepower and brand goodwill
2. EDA - price vs km driven, price by brand, correlation heatmap
3. One-hot encode categoricals, scale numeric features
4. Train Linear Regression and Random Forest, compare with MAE/RMSE/R2
5. Plot actual vs predicted prices, and Random Forest feature importance

## Result
Linear Regression generalized best here (R2 ~0.98) since the underlying
price relationship is close to linear; Random Forest still performed
reasonably (R2 ~0.93). Horsepower, engine size and age turned out to be
the biggest price drivers.

## Files
- `car_price_prediction.py` - main script
- `car_data.csv` - the dataset used
- `price_vs_km.png`, `price_by_brand.png`, `correlation_heatmap.png` - EDA
- `actual_vs_predicted.png`, `feature_importance.png` - model results
- `model_comparison.csv` - MAE/RMSE/R2 for each model

## How to run
```
pip install pandas scikit-learn matplotlib seaborn
python car_price_prediction.py
```

## Note
`car_data.csv` is generated synthetically inside the script so the
project runs end-to-end with no external download. Swap in a real
used-car CSV (e.g. from Kaggle) if you'd rather work with live data -
the preprocessing/training pipeline stays the same.
