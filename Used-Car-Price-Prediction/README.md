# Used Car Price Prediction

Predicts the selling price of a used car in **NPR lakhs**, served through a FastAPI app.

## Overview
Used car prices depend on many things, such as age, mileage, brand and condition. This project treats pricing as a regression problem and estimates a car's selling price from those details. It covers the full workflow, from raw data to a working API.

## Dataset
| Column | Description |
|---|---|
| `brand` | Car manufacturer |
| `year` | Manufacturing year |
| `mileage_km` | Distance driven |
| `fuel_type`, `transmission` | Fuel and gearbox type |
| `engine_cc` | Engine capacity |
| `owner_count`, `seats` | Number of owners and seats |
| `accident_history`, `service_history` | Condition records |
| `selling_price_lakhs` | Target: price in NPR lakhs |

## What we did
- **Data:** `used_car_price_prediction.csv` (about 1,200 rows), target `selling_price_lakhs`
- **Cleaning:** removed duplicates; imputed missing values (median for numbers, most frequent for categories)
- **EDA:** price and feature distributions, correlation heatmap, price vs. year, mileage, brand and fuel type, IQR outlier counts
- **Feature engineering:** `car_age`, `mileage_per_year`
- **Preprocessing:** scaling and one-hot encoding in a scikit-learn `Pipeline`
- **Models:** Linear Regression, Decision Tree, Random Forest
- **Evaluation:** MAE, MSE, RMSE, R², 5-fold cross-validation
- **Tuning:** `GridSearchCV`; the model with the lowest CV RMSE is saved to `used_car_price_model.pkl`
- **Interpretation:** actual vs. predicted plot, permutation feature importance

## How it works
1. `year` is converted to `car_age` (using 2026 as the reference year), and yearly usage is calculated from mileage.
2. The data is split 80/20 into training and test sets.
3. Imputation, scaling and encoding sit inside the pipeline, so they are learned from training data only. This prevents data leakage.
4. Three models are compared: Linear Regression as a baseline, Decision Tree for non-linear patterns, and Random Forest to average many trees.
5. Each model is tuned, and the lowest cross-validation RMSE wins. The test set is then used for the final evaluation.
6. Permutation importance shows which features affect predictions most.

## API
The FastAPI app validates input with Pydantic, computes the engineered features and returns the predicted price in both lakhs and NPR.

## Limitations and future work
- This is a learning project; predictions are estimates, not market valuations.
- The reference year is fixed at 2026 and should be updated, with the model retrained.
- Unfamiliar brands or categories are accepted but may give less reliable predictions.
- Possible additions: more data, more models such as gradient boosting, automated tests and deployment.

## Files
| File | Purpose |
|---|---|
| `Used_car_price_predictions.py` | EDA, training, evaluation, model saving |
| `Used_car_price_API.py` | FastAPI app |
| `used_car_price_prediction.csv` | Dataset |
| `used_car_price_model.pkl` | Trained pipeline |

## Run
```bash
cd Used-Car-Price-Prediction
pip install pandas numpy matplotlib seaborn scikit-learn joblib fastapi uvicorn
python Used_car_price_predictions.py   # optional: retrain
python -m uvicorn Used_car_price_API:app --reload
```
Open http://127.0.0.1:8000/docs

## Endpoints
`GET /`, `GET /model-info`, `POST /predict`

## Example request: `POST /predict`
```json
{
  "brand": "Honda",
  "fuel_type": "Petrol",
  "accident_history": "No",
  "service_history": "Partial",
  "transmission": "Manual",
  "year": 2017,
  "mileage_km": 100824,
  "engine_cc": 2200,
  "owner_count": 2,
  "seats": 5
}
```
