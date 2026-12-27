# Loan Approval Prediction

Predicts whether a loan application is **Approved** or **Rejected**, with an approval probability served through a FastAPI app.

## Overview
Lenders need to judge whether an applicant is likely to qualify for a loan. This project treats that as a binary classification problem: using an applicant's personal, income and loan details, the model predicts approval or rejection. It covers the full workflow, from raw data to a working API.

## Dataset
| Column | Description |
|---|---|
| `gender`, `married`, `dependents` | Personal details |
| `education`, `self_employed` | Education and employment type |
| `applicant_income`, `coapplicant_income` | Incomes |
| `loan_amount`, `loan_term` | Requested loan and repayment term |
| `credit_history` | 1 or 0 |
| `property_area` | Location type of the property |
| `loan_approved` | Target: 1 = approved, 0 = rejected |

## What we did
- **Data:** `loan_approval.csv` (about 1,000 rows), target `loan_approved`
- **Cleaning:** removed duplicates; imputed missing values (median for numbers, most frequent for categories)
- **EDA:** target balance, feature distributions, correlation heatmap, credit history and property area vs. approval, outlier boxplots
- **Feature engineering:** `total_income`, `loan_to_income_ratio`
- **Preprocessing:** scaling and one-hot encoding in a scikit-learn `Pipeline`
- **Models:** Logistic Regression, Decision Tree, Random Forest
- **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC curve, stratified 5-fold cross-validation
- **Tuning:** `GridSearchCV` (F1); the tuned model with the best test F1 is saved to `loan_approval_model.pkl`

## How it works
1. The data is split 80/20, stratified so both sets keep the same approval ratio.
2. Imputation, scaling and encoding sit inside the pipeline, so they are learned from training data only. This prevents data leakage.
3. Three models are compared: Logistic Regression as a simple baseline, Decision Tree for non-linear rules, and Random Forest to reduce the overfitting of a single tree.
4. Each model is tuned, including the option of balanced class weights.
5. The selected pipeline is saved whole, so the API applies the same preprocessing as training.

## API
The FastAPI app validates input with Pydantic, computes the engineered features and returns:
- `prediction`: `Approved` or `Rejected`
- `approval_probability`: a value from 0 to 1

## Limitations and future work
- This is a learning project and should not be used for real lending decisions.
- The model uses personal attributes such as gender and marital status; checking it for bias is an important next step.
- The final model is picked using test-set F1; picking by cross-validation would give a fairer final score.
- Possible additions: input validation for categories, automated tests and deployment.

## Files
| File | Purpose |
|---|---|
| `Loan Approval Prediction.py` | EDA, training, evaluation, model saving |
| `Main.py` | FastAPI app |
| `loan_approval.csv` | Dataset |
| `loan_approval_model.pkl` | Trained pipeline |

## Run
```bash
cd Loan-Approval-Prediction
pip install pandas numpy matplotlib seaborn scikit-learn joblib fastapi uvicorn
python "Loan Approval Prediction.py"   # optional: retrain
python -m uvicorn Main:app --reload
```
Open http://127.0.0.1:8000/docs

## Example request: `POST /predict`
```json
{
  "gender": "Male",
  "married": "Yes",
  "dependents": "1",
  "education": "Graduate",
  "self_employed": "No",
  "applicant_income": 12000,
  "coapplicant_income": 3000,
  "loan_amount": 150,
  "loan_term": 360,
  "credit_history": 1,
  "property_area": "Urban"
}
```
