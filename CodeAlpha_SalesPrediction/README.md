# CodeAlpha - Sales Prediction using Python

Task 4 of the CodeAlpha Data Science Internship.

## What this does
Predicts product sales from advertising spend on TV, Radio and
Newspaper, plus target segment and platform, and shows which channel
gives the best return on ad spend.

## Steps
1. Build `advertising_data.csv` (300 rows) in the same shape as the
   well-known "Advertising" dataset, with a target segment/platform added
2. EDA - sales vs each channel's spend, correlation heatmap, sales by platform
3. One-hot encode Segment/Platform, scale numeric spend columns
4. Train Linear Regression and Random Forest, compare with MAE/RMSE/R2
5. Read off standardized coefficients to rank channel impact

## Result
Linear Regression fit best (R2 ~0.94). TV and Radio spend drive almost
all of the predictable variation in sales; Newspaper spend barely moves
the needle - a common real-world finding for this kind of data, and a
useful pointer for where to reallocate ad budget.

## Files
- `sales_prediction.py` - main script
- `advertising_data.csv` - dataset used
- `spend_vs_sales.png`, `correlation_heatmap.png`, `sales_by_platform.png` - EDA
- `actual_vs_predicted.png`, `channel_impact.png` - model results
- `model_comparison.csv` - MAE/RMSE/R2 for each model

## How to run
```
pip install pandas scikit-learn matplotlib seaborn
python sales_prediction.py
```
