import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import cross_val_score, KFold,GridSearchCV,cross_validate, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import cross_val_score, KFold,GridSearchCV,cross_validate, StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score,precision_score, confusion_matrix, classification_report, f1_score, roc_auc_score, recall_score, roc_curve

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

plt.style.use('ggplot')
np.random.seed(42)


# --- let's load the datasets --- 
df = pd.read_csv(r"C:\Users\Acer\Desktop\AI.ML\Datasets\loan_approval.csv")
print(df.info())
print(df.describe(include= 'all'))
print(df.head())
print(df.isnull().sum())



# --- Dataset inspection --- 
print("\nMissing values:")
print(df.isnull().sum())

print("\nTotal missing values:")
print(df.isnull().sum().sum())

print("\nDuplicated Rows:")
print(df.duplicated().sum())

print("\nTarget Distribution:")
print(df['loan_approved'].value_counts())

print("\nTarget Distribution percentage:")
print(df['loan_approved'].value_counts(normalize=True) * 100)



# --- Data cleaning -- 
df = df.drop_duplicates()
df = df.reset_index(drop = True)

print("\nMissing values After Duplicate Removal: ")
print(df.isnull().sum())



# ---- EDA ---- 

# -- Target distribution -- 
plt.figure(figsize=(10,8))
sns.countplot(
 data = df,
 x = 'loan_approved',
 hue = 'loan_approved',
 palette='viridis',
 legend=False
)
plt.title('Loan Approval distribution')
plt.xlabel('Loan Approved (0 = No, 1 = yes)')
plt.ylabel('count')
plt.tight_layout()
plt.xticks([0, 1], ["Rejected", "Approved"])
plt.show()


# -- Numerical feature Distribution -- 
numerical_columns = [
 'applicant_income',
 'coapplicant_income',
 'loan_amount',
 'loan_term'
]

df[numerical_columns].hist(
 figsize = (10,8), bins = 20
)

plt.suptitle('Numerical Feature Distribution')
plt.tight_layout()
plt.show()


# --- Categorical feature distribution --- 
categorical_columns = [
 "gender",
 "married",
 "dependents",
 "education",
 "self_employed",
 "property_area"
]
for col in categorical_columns:
 plt.figure(figsize=(10,8))
 sns.countplot(
  data= df,
  x = col,
  hue = col,
  palette='viridis',
  legend= False
 )
 plt.title(f'Distribution of {col}')
 plt.xticks(rotation = 30)
 plt.tight_layout()
 plt.show()
 

# -- correlation heatmap -- 
plt.figure(figsize=(10,8))
sns.heatmap(
 df.select_dtypes(include = np.number).corr(),
 annot= True,
 cmap='gray',
 fmt='.2f'
)
plt.title('correlation heatmap')
plt.show()


# -- Loan approval by cedit history -- 
plt.figure(figsize=(10,8))
sns.countplot(
 data= df,
 x = 'credit_history',
 hue = 'loan_approved',
 palette='viridis'
)

plt.title('Loan approval by credit history')
plt.xlabel('credit history')
plt.legend(
 title = 'loan approved',
 labels = ['Rejected', 'Approved']
)
plt.show()

# -- loan approved by property area -- 
plt.figure(figsize=(10,8))
sns.countplot(
 data = df,
 x= 'property_area',
 hue = 'loan_approved',
 palette='viridis'
)

plt.title('Loan approval by property area')
plt.xlabel('property area')
plt.show()

# --- outliers detections -- 
for col in numerical_columns:
 
 plt.figure(figsize=(10,8))
 sns.boxplot(
  x = df[col]
 )
 plt.title(f'Outliers Detections - {col}')
 plt.tight_layout()
 plt.show()
 

# --  Feature engeneering -- 
df['total_income'] = (
 df['applicant_income'] + df['coapplicant_income']
)

df['loan_to_income_ratio'] = (
 df['loan_amount'] / df['total_income'].replace(0, np.nan)
)
print("\nDataset After Fetaure engeneering")
print(df.head())



# -- Feature and Target -- 
x = df.drop('loan_approved', axis = 1)
y = df['loan_approved']

print("\nFeature shape:", x.shape)
print("\nTarget shape:", y.shape)
print(x.columns)

# -- Train test split -- 
x_train,X_test,y_train,y_test = train_test_split(
 x,
 y,
 test_size= 0.2,
 random_state= 42,
 stratify=y
)


# --- Preprocessing --- 
numerical_features = [
 "applicant_income",
 "coapplicant_income",
 "loan_amount",
 "loan_term",
 "credit_history",
 "total_income",
 "loan_to_income_ratio"
]

categorical_features = [
 "gender",
 "married",
 "dependents",
 "education",
 "self_employed",
 "property_area"
]


numerical_transformer = Pipeline([
 (
  'imputer',
  SimpleImputer(strategy='median')
 ),
 
 (
 'scaler',
 StandardScaler()
 )
])


categorical_transformer = Pipeline([
 (
  'imputer',
  SimpleImputer(strategy='most_frequent')
 ),
 
 (
  'encoder',
  OneHotEncoder(handle_unknown='ignore')
 )
])


preprocessor = ColumnTransformer([
 (
  'numerical',
  numerical_transformer,
  numerical_features
 ),
 
 (
  'categorical',
  categorical_transformer,
  categorical_features
 )
])



print("\n ------- Implementing Models From Here --------- ")
print("\n ====== Logistic Regression ====== ")
lr = Pipeline([
 ('preprocessor', preprocessor),
 (
  'model',
  LogisticRegression(max_iter=1000,random_state= 42)
 )
])

lr.fit(x_train,y_train)
lr_pred = lr.predict(X_test)
lr_prob = lr.predict_proba(X_test)[:,1]


lr_accuracy = accuracy_score(y_test, lr_pred)
lr_precision = precision_score(y_test,lr_pred)
lr_recall = recall_score(y_test, lr_pred)
lr_roc_auc_curve = roc_auc_score(y_test, lr_prob)
lr_f1 = f1_score(y_test,lr_pred)

print("Accuracy:", lr_accuracy)
print("preicsion:", lr_precision)
print("Recall:", lr_recall)
print("Roc_Auc_Curve:", lr_roc_auc_curve)
print("F1:", lr_f1)

plt.figure(figsize=(8,6))
sns.heatmap(
 confusion_matrix(y_test, lr_pred),
 annot= True,
 fmt='d',
 cmap='Blues'
)
plt.title('\nConfusion matrix for Logistic regression')
plt.xlabel('Predcited')
plt.ylabel('Actual')
plt.show()


print("\n ---- Decision Tree Classifiers ---- ")
dt = Pipeline([
 ('preprocessor', preprocessor),
 (
  'model',
  DecisionTreeClassifier(random_state= 42)
 )
])
dt.fit(x_train,y_train)
dt_pred = dt.predict(X_test)
dt_prob = dt.predict_proba(X_test)[:, 1]

dt_accuracy = accuracy_score(y_test, dt_pred)
dt_precision = precision_score(y_test, dt_pred)
dt_recall = recall_score(y_test, dt_pred)
dt_roc_Auc_Curve = roc_auc_score(y_test, dt_prob)
dt_f1 = f1_score(y_test, dt_pred)

print('Accuracy:', dt_accuracy)
print("precision:", dt_precision)
print("Recall:", dt_recall)
print("ROC_AUC_CURVE:", dt_roc_Auc_Curve )
print('F1:', dt_f1)

plt.figure(figsize=(10,8))
sns.heatmap(
 confusion_matrix(y_test, dt_pred),
 annot= True,
 fmt='d',
 cmap='Blues'
)
plt.title('Confusion matrix for Decision tree classifier')
plt.show()


print("\n ---- Random forest classifier ---- ")
rf = Pipeline([
 (
  'preprocessor', preprocessor
 ),
 (
  'model',
  RandomForestClassifier(
   random_state= 42, n_estimators= 100
  )
 )
])
rf.fit(x_train,y_train)
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]

rf_accuracy = accuracy_score(y_test, rf_pred)
rf_precision = precision_score(y_test, rf_pred)
rf_recall = recall_score(y_test, rf_pred)
rf_ROC_AUC = roc_auc_score(y_test, rf_prob)
rf_f1 = f1_score(y_test, rf_pred)

print("Accuracy:", rf_accuracy)
print("precision:", rf_precision)
print("Recall:", rf_recall)
print("Roc_Auc:", rf_ROC_AUC)
print("F1:", rf_f1)

plt.figure(figsize=(10,8))
sns.heatmap(
 confusion_matrix(y_test, rf_pred),
 annot= True,
 fmt='d',
 cmap='Blues'
)
plt.title('Confusion matrix for Random Forest classifiers')
plt.show()


print("\n ====== Classification Report ====== ")
print("------- classification report of Logistic Regression -------- ")
print(classification_report(
 y_test,
 lr_pred,
 target_names= ['Rejected','Approved'],
 zero_division= 0
))

print("------- classification report of Decision tree -------- ")
print(classification_report(
 y_test,
 dt_pred,
 target_names=['Rejected', 'Approved'],
 zero_division= 0
))

print("------- classification report of Random forest classifiers-------- ")
print(classification_report(
 y_test,
 rf_pred,
 target_names=['Rejected','Approved'],
 zero_division= 0
))


print("\n ===== Model Comparision ===== ")
models = {
 'Logistic Regression': {
  'Accuracy': lr_accuracy,
  'Precision': lr_precision,
  'Roc_Auc': lr_roc_auc_curve,
  'Recall': lr_recall,
  'F1': lr_f1
 },
 
 'Decision Tree': {
  'Accuracy': dt_accuracy,
  'Precision': dt_precision,
  'Roc_Auc': dt_roc_Auc_Curve,
  'Recall': dt_recall,
  'F1': dt_f1
 },
   
 'Random forest': {
  'Accuracy': rf_accuracy,
  'Precision': rf_precision,
  'Roc_Auc': rf_ROC_AUC,
  'Recall': rf_recall,
  'F1': rf_f1
 }
}
 
results = pd.DataFrame(models).T
print(results)

best_model_name = results['F1'].idxmax()
print("\nBest model based on F1 score:", best_model_name)


# -- f-fold cross validation --- 
print("\n ---  STRATIFIED K-FOLD CROSS VALIDATION  --- ")

cv = StratifiedKFold(
 n_splits= 5,
 shuffle= True,
 random_state= 42
)

cv_models = {
 'Logistic Regression': lr,
 "Decision tree": dt,
 'Random forest': rf
}

cv_result = {}
for name, model in cv_models.items():
 scores = cross_validate(
  model,
  x_train,
  y_train,
  cv = cv,
  scoring = [
   'accuracy',
   'precision',
   'recall',
   'f1',
   'roc_auc'
  ],
  n_jobs=1
 )
 
 cv_result[name] = {
  'Accuracy': scores['test_accuracy'].mean(),
  'Precision': scores['test_precision'].mean(),
  'Recall': scores['test_recall'].mean(),
  'F1 score': scores['test_f1'].mean(),
  'Roc_AUC': scores['test_roc_auc'].mean()
 }
 
 print(f"\n{name}")
 print("Mean Accuracy:", scores["test_accuracy"].mean())
 print("Mean F1:", scores["test_f1"].mean())
 print("Mean ROC AUC:", scores["test_roc_auc"].mean())
 
cv_df = pd.DataFrame(cv_result).T

print("\nCross Validation Comparison:")
print(cv_df)


# ---  Hyper parameter tuing -- 
print("\n----- Logistic regression Grid search ---- ")
lr_params = {
 "model__C":[0.01,0.1,1,10],
 "model__class_weight": [None,'balanced']
}

lr_grid = GridSearchCV(
 estimator=lr,
 param_grid=lr_params,
 cv = cv,
 scoring='f1',
 n_jobs= -1,
 verbose=1
)

lr_grid.fit(x_train,y_train)
print(lr_grid.best_params_)
print(lr_grid.best_score_)

print("\n ---- Hyper parameter tuing Decision tree --- ")
dt_params = {
 'model__max_depth': [None,3,5,10,15],
 'model__min_samples_leaf': [1,2,4],
 'model__min_samples_split': [2,5,10],
 'model__class_weight': [None, 'balanced']
}

dt_grid = GridSearchCV(
 estimator= dt,
 cv = cv,
 param_grid= dt_params,
 scoring='f1',
 n_jobs=-1,
 verbose=1
)

dt_grid.fit(x_train,y_train)
print(dt_grid.best_params_)
print(dt_grid.best_score_)

print("\n ---- Hyper Parameter tuing Random forest ----")
rf_params = {
 'model__n_estimators':[100,200],
 'model__max_depth': [None,3,5,10,15],
 'model__min_samples_leaf': [1,2,4],
 'model__min_samples_split': [2,5,10],
 'model__class_weight': [None, 'balanced']
}

rf_grid = GridSearchCV(
 estimator=rf,
 param_grid=rf_params,
 cv= cv,
 scoring= 'f1',
 n_jobs=-1,
 verbose=1
)
rf_grid.fit(x_train,y_train)
print(rf_grid.best_params_)
print(rf_grid.best_score_)



# --- Compare tuned models --- 
print("\n ==== Tuned Moldes Comparision ==== ")
tuned_models = {
 'Logistic Regression': lr_grid.best_estimator_,
 'Decision tree':  dt_grid.best_estimator_,
 'Random forest': rf_grid.best_estimator_
}

tuned_results = {}
for name, model in tuned_models.items():
 pred = model.predict(X_test)
 prob = model.predict_proba(X_test)[:,1]
 
 tuned_results[name] = {
  'Accuracy': accuracy_score(y_test, pred),
  'Precision': precision_score(y_test, pred),
  'Recall': recall_score(y_test, pred),
  'F1': f1_score(y_test, pred),
  'Roc_Auc': roc_auc_score(y_test, prob)
 }
 
tuned_df = pd.DataFrame(tuned_results).T
print("\nTuned model results:")
print(tuned_df)

best_tuned_name = tuned_df['F1'].idxmax()
best_model = tuned_models[best_tuned_name]
 
 
# -- Final best model --- 
best_pred = best_model.predict(X_test)
best_prob = best_model.predict_proba(X_test)[:,1]

print("Accuracy:", accuracy_score(y_test, best_pred))
print("Precison:", precision_score(y_test, best_pred))
print('Recall:', recall_score(y_test, best_pred))
print("F1:", f1_score(y_test, best_pred))
print("Roc_Auc:", roc_auc_score(y_test, best_prob))


print("\n ---  Classification Report --- ")
print("\nFinal classification report")
print(classification_report(
 y_test,
 best_pred,
 target_names=['Rejected','Approved'],
 zero_division= 0
))

# -- Final confusion matrix -- 
plt.figure(figsize=(10,8))
sns.heatmap(
 confusion_matrix(y_test, best_pred),
 annot= True,
 cmap='Blues',
 fmt='d',
 xticklabels=['Rejected', 'Approved'],
 yticklabels=['Rejected','Approved']
)

plt.title(f'Final Confusion matrix - {best_tuned_name}')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()


# --- Diagram of ROC curve --- 
fpr, tpr, thresholds = roc_curve(y_test, best_prob)
plt.figure(figsize=(8,6))
plt.plot(
 fpr,
 tpr,
 label = f"{best_tuned_name}"
)

plt.plot(
 [0,1],
 [0,1],
 linestyle = '-'
)
plt.xlabel('False positive rate')
plt.ylabel('True positive rate')
plt.title('Roc curve')
plt.legend()
plt.show()


# --- saving best models -- 
joblib.dump(best_model,'loan_approval_model.pkl')
print("Best model saved succesfully....")

loaded_model = joblib.load('loan_approval_model.pkl')


def predict_loan(
 gender,
 married,
 dependents,
 education,
 self_employed,
 applicant_income,
 coapplicant_income,
 loan_amount,
 loan_term,
 credit_history,
 property_area
):

 input_data = pd.DataFrame({
  "gender": [gender],
  "married": [married],
  "dependents": [dependents],
  "education": [education],
  "self_employed": [self_employed],
  "applicant_income": [applicant_income],
  "coapplicant_income": [coapplicant_income],
  "loan_amount": [loan_amount],
  "loan_term": [loan_term],
  "credit_history": [credit_history],
  "property_area": [property_area],
  "total_income": [
   applicant_income + coapplicant_income
  ],
  "loan_to_income_ratio": [
   loan_amount / (applicant_income + coapplicant_income)
   if applicant_income + coapplicant_income > 0
   else np.nan
  ]
 })

 prediction = loaded_model.predict(input_data)

 probability = loaded_model.predict_proba(input_data)

 if prediction[0] == 1:
  print("\nLoan Prediction: Approved")

 else:
  print("\nLoan Prediction: Rejected")

 print(
  "Approval Probability:",
  round(probability[0][1] * 100, 2),
  "%"
 )


# Example prediction
predict_loan(
 gender="Male",
 married="Yes",
 dependents="1",
 education="Graduate",
 self_employed="No",
 applicant_income=12000,
 coapplicant_income=3000,
 loan_amount=150,
 loan_term=360,
 credit_history=1,
 property_area="Urban"
)