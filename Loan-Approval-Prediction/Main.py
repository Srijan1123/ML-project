import pandas as pd
import numpy as np
import joblib

from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(
 title = "Loan Approval Prediction API",
 description="Predict loan approval using a trained ML model",
 version="1.0"
)

model = joblib.load("loan_approval_model.pkl")

class LoanApplication(BaseModel):
 gender: str
 married: str
 dependents: str
 education: str
 self_employed: str
 applicant_income: float = Field(ge=0)
 coapplicant_income: float = Field(ge=0)
 loan_amount: float = Field(ge=0)
 loan_term: float = Field(gt=0)
 credit_history: int = Field(ge=0, le=1)
 property_area: str
 
# -- home route -- 
@app.get("/")
def home():
 return{
  'message': "Loan Approval Prediction API is running"
 }
 
# -- prediction route -- 
@app.post('/predict')
def predict_Loan(data: LoanApplication):
 input_data = pd.DataFrame([data.model_dump()])
 
 # -- Feature engineering --- 
 input_data['total_income'] = (
  input_data['applicant_income'] + 
  input_data['coapplicant_income']
 )
 
 input_data['loan_to_income_ratio'] = (
  input_data['loan_amount'] / input_data['total_income'].replace(0, np.nan)
 )
 
 # -- prediction -- 
 prediction = model.predict(input_data)[0]
 probability = model.predict_proba(input_data)[0][1]
 if prediction == 1:
  result = 'Approved'
 else:
  result = 'Rejected'
  
 return{
 'prediction': result,
 'approval_probability': round(float(probability), 4)
}
