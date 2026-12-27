import pandas as pd
import numpy as np
import joblib
import fastapi

from fastapi import FastAPI
from pydantic import BaseModel, Field

# --- create fastapi application --- 
app = FastAPI(
    title = "Used Car Price Prediction API",
    description = "Predict used car selling prices using a trained Machine Learning model",
    version='1.0'
)

# --- Load the trained model -- 
model = joblib.load('used_car_price_model.pkl')
current_year = 2026


# -- define input using pydantic
class CarDetails(BaseModel):
    brand : str
    fuel_type : str
    accident_history : str
    service_history :  str
    transmission: str
    
    year : int = Field(
        ge = 1900,
        le = current_year
    )
    
    mileage_km: float = Field(
        ge = 0
    )
    
    engine_cc : float = Field(
        gt = 0
    )
    
    owner_count: int = Field(
        ge = 1,
        le = 20
    )
    
    seats: int = Field(
        ge = 1,
        le = 20
    )
    
    
# -- Home Route -- 
@app.get("/")
def home():
    return {
        'message': "Used Car Price Prediction API is running",
        'model': 'Machine learning regresison model',
        'prediction_unit':  'NPR Lakhs'
    }
    
# --- Model information route -- 
@app.get('/model-info')
def model_info():
    return{
        'project': "Used Car Price Prediction",
        'task': 'regression',
        'models': [
            'Linear Rgerssion',
            'Decision Tree',
            'Random forest'
        ],
        'prediction': 'Used car selling price',
        'Unit': 'NPR Lakhs'
    }
    
    
# --- Prediction route -- 
@app.post('/predict')
def predict_car_price(data: CarDetails):
    
    input_data = pd.DataFrame([data.model_dump()])
    
    # --- fetaure engineering --- 
    input_data['car_age'] = (
        current_year - input_data['year']
    )
    
    input_data['mileage_per_year'] = (
        input_data['mileage_km'] / input_data['car_age'].replace(0, np.nan)
    )
    
    input_data = input_data.drop(
        columns=["year"]
    )
 
 
    # -- make predictions -- 
    prediction = model.predict(input_data)[0]
    prediction_npr = prediction * 100000
    
    #-- Return preictions -- 
    return {
        'message':'car price predicted sucessfully...',
        'car_brand': data.brand,
        "manufacturing_year": data.year,
        "predicted_price_lakhs": round(float(prediction), 2),
        "predicted_price_npr": round(float(prediction_npr), 2),
        "currency": "NPR"
    }