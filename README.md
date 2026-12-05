# Uber Fare Prediction

Predicting Uber ride fares from trip data using Python, with a full workflow from data cleaning to a baseline regression model.

## Problem
Can we estimate the fare of an Uber trip from its pickup/drop-off locations, time and passenger count?

## Data
- `uber.csv` – about 200,000 Uber trips in New York (2009–2015)
- Fields: fare amount, pickup date/time, pickup and drop-off coordinates, passenger count

## What I did
**1. Data cleaning**
- Removed rows with missing values and duplicates
- Filtered out invalid coordinates
- Removed outliers using the IQR method, leaving about 163,000 clean trips

**2. Feature engineering**
- Calculated trip distance (in metres) between pickup and drop-off using geodesic distance (`geopy`)
- Extracted year and weekday from the pickup time
- Grouped months into quarters and hours into six time-of-day segments
- Dummy-encoded the categorical features

**3. Exploratory analysis**
- Distribution plots for the target and numeric features
- Correlation heatmap to check relationships between features

**4. Modelling**
- 80/20 train–test split and feature standardisation
- Baseline multiple linear regression (OLS, `statsmodels`)

## Results
- The baseline OLS model explains about **46% of the variance in fare (R² = 0.457)** on the training data.
- Next steps: try tree-based models (e.g. Random Forest, XGBoost) and evaluate on the test set with RMSE/MAE.

## Tools
Python · pandas · NumPy · scikit-learn · statsmodels · geopy · Matplotlib · Seaborn · Jupyter

## How to run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels geopy tqdm
jupyter notebook UBER-FARE-PREDICTION.ipynb
```
