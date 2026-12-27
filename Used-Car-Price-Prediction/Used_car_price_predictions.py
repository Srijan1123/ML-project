import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import  joblib

from sklearn.model_selection import train_test_split,cross_validate, GridSearchCV, KFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error,mean_squared_error,root_mean_squared_error,r2_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.inspection import permutation_importance

import warnings 
warnings.filterwarnings('ignore')
sns.set_style('whitegrid')

df = pd.read_csv(r"C:\Users\Acer\Desktop\AI.ML\Datasets\used_car_price_prediction.csv")
print(df.info())
print(df.describe())
print(df.head())
print(df.isnull().sum())
print(df.isnull().sum().sum())


# --- Data cleaning -- 
print("\n ---- Duplicates before cleaning:", df.duplicated().sum())
df = df.drop_duplicates()
print("\n --- Duplicated after cleaning --- :", df.duplicated().sum())

print(df.shape)


# --- EDA --- 
#--- target distruibution --- 
plt.figure(figsize=(8,6))
sns.histplot(df['selling_price_lakhs'], kde = True)
plt.title('Distribution of used car price')
plt.xlabel('selling price  (NPR Lakhs)')
plt.ylabel('Frequency')
plt.show()

# -- Numerical feature distribution -- 
numeric_columns = [
 'year',
 'mileage_km',
 'engine_cc',
 'owner_count',
 'seats',
 'selling_price_lakhs'
]

df[numeric_columns].hist(
 figsize = (14,10),
 bins = 20,
 edgecolor = 'black'
)
plt.suptitle('Numerical Feature Distribution')
plt.tight_layout()
plt.show()


# -- Categorical feature distribution -- 
categorical_columns = [
'brand',
'fuel_type',
'transmission',
'accident_history',
'service_history'
]

for column in categorical_columns:
 plt.figure(figsize=(14,10))
 sns.countplot(
  data = df,
  x = column,
  order=df[column].value_counts().index
 )
 
 plt.title(f"Distribution of {column}")
 plt.xticks(rotation = 30)
 plt.tight_layout()
 plt.show()
 

# -- correlation heatmap -- 
plt.figure(figsize=(8,6))
correlation = df[numeric_columns].corr()

sns.heatmap(
 correlation,
 annot= True,
 fmt='.2f',
 cmap='coolwarm'
)

plt.title('Corelation heatmap')
plt.show()


# -- sellig price vs year -- 
plt.figure(figsize=(8,6))
sns.scatterplot(
 data = df,
 x = 'year',
 y = 'selling_price_lakhs'
)
plt.title('Car year vs selling price')
plt.show()


# -- selling price vs milage -- 
plt.figure(figsize=(8,6))
sns.scatterplot(
 data = df,
 x = 'mileage_km',
 y  = 'selling_price_lakhs'
)
plt.title('Milegae vs selling price')
plt.show()


# -- selling price vs brand -- 
plt.figure(figsize=(8,6))
sns.boxplot(
 data = df,
 x = 'brand',
 y = 'selling_price_lakhs'
)
plt.title('Selling price by brand')
plt.xticks(rotation = 20)
plt.tight_layout()
plt.show()

# -- selling price vs fuel type -- 
plt.figure(figsize=(8,6))
sns.boxplot(
 data = df,
 x = 'fuel_type',
 y = 'selling_price_lakhs'
)
plt.title('selling price by fuel type')
plt.show()


# --- Outliers detections --- 
outlier_columns = [
 "mileage_km",
 "engine_cc",
 "owner_count",
 "selling_price_lakhs"
]

for column in outlier_columns:
 plt.figure(figsize=(8,6))
 sns.boxplot(x =df[column])
 plt.title(f"Outliers Detections : {column}")
 plt.show()
 
# -- IQR method to count possible outliers -- 
for column in outlier_columns:
 Q1= df[column].quantile(0.25)
 Q3 = df[column].quantile(0.75)
 
 IQR = Q3-Q1
 
 lower_bound = Q1- 1.5 * IQR
 upper_bound = Q3 + 1.5 * IQR
 
 outliers = df[
  (df[column] < lower_bound) |
  (df[column] > upper_bound)
 ]
 
 print(f"\n{column}")
 print('Number of possible outliers: ', len(outliers))
 


# ---  Fetaure engenerring --- 
#-- current refrence year for calcualting  car age 
current_year =  2026
df['car_age'] = current_year - df['year']

# -- Milage per year -- 
df['mileage_per_year'] = (
 df['mileage_km'] / df['car_age'].replace(0, np.nan)
)


# remove the original year beacuse car_age represent iot's information 
df = df.drop(columns = ['year'])
print(df.info())
print(df.head())



# -- Define feature and target -- 
x = df.drop(columns = ['selling_price_lakhs'])
y = df['selling_price_lakhs']



# -- Identify numerical and categorical features --- 
numeric_feature = x.select_dtypes(
 include = ['int64','float64']
).columns.tolist()

categorical_features = x.select_dtypes(
 include = ['object']
).columns.tolist()



# --- Train test split -- 
x_train,x_test,y_train, y_test = train_test_split(
 x,
 y,
 test_size= 0.2,
 random_state= 42
)

# ---  Data preprocessing --- 
numeric_transformer = Pipeline([
 ('imputer', SimpleImputer(strategy='median')),
 ('scaler', StandardScaler())
])

categorical_transformer = Pipeline([
 ('imputer', SimpleImputer(strategy='most_frequent')),
 ('encoder',OneHotEncoder(handle_unknown='ignore'))
])
 
preprocessor = ColumnTransformer(
 transformers=[
  ('numeric', numeric_transformer, numeric_feature),
  ('categorical', categorical_transformer, categorical_features)
 ]
)

print("\n --- Implementing models --- ")

print("\n ---  Linear Regression --- ")
lr = Pipeline([
 ('preprocessor', preprocessor),
 ('model', LinearRegression())
])

lr.fit(x_train,y_train)
lr_pred = lr.predict(x_test)

print("\n --- Linear regression metrics --- ")
lr_mae = mean_absolute_error(y_test, lr_pred)
lr_mse = mean_squared_error(y_test, lr_pred)
lr_rmse = root_mean_squared_error(y_test, lr_pred)
lr_r2 = r2_score(y_test, lr_pred)


print("MAE:", lr_mae)
print("MSE:", lr_mse)
print("Rmse:", lr_rmse)
print("R2_score:", lr_r2)



print("\n ---- Decision tree Regressor ---- ")
dt = Pipeline([
 ('preprocessor', preprocessor),
 ('model', DecisionTreeRegressor(random_state=(42)))
])
dt.fit(x_train,y_train)
dt_pred =dt.predict(x_test)


print("\n --- Decision tree regressor metrics --- ")
dt_mae = mean_absolute_error(y_test, dt_pred)
dt_mse = mean_squared_error(y_test, dt_pred)
dt_rmse = root_mean_squared_error(y_test, dt_pred)
dt_r2 = r2_score(y_test, dt_pred)

print("MAE:", dt_mae)
print("MSE:", dt_mse)
print("Rmse:", dt_rmse)
print("R2_score:", dt_r2)



print("\n ---- Random forest regression ---- ")
rf = Pipeline([
 ('preprocessor', preprocessor),
 ('model', RandomForestRegressor(
  n_estimators=100,
  random_state= 42,
  n_jobs=-1
 ))
])

rf.fit(x_train ,y_train)
rf_pred = rf.predict(x_test)

rf_mae = mean_absolute_error(y_test, rf_pred)
rf_mse = mean_squared_error(y_test, rf_pred)
rf_rmse = root_mean_squared_error(y_test, rf_pred)
rf_r2 = r2_score(y_test, rf_pred)

print("MAE:", rf_mae)
print("MSE:", rf_mse)
print("Rmse:", rf_rmse)
print("R2_score:", rf_r2)



# -- model comparision -- 
model_reuslt = {
 'LinearRegression': {
  'MAE': lr_mae,
  'MSE': lr_mse,
  'RMSE': lr_rmse,
  'R2': lr_r2
 },
 
 'Decision tree': {
  'MAE': dt_mae,
  'MSE': dt_mse,
  'RMSE': dt_rmse,
  'R2': dt_r2
 },
  
 'Random forest': {
  'MAE': rf_mae,
  'MSE': rf_mse,
  'RMSE': rf_rmse,
  'R2': rf_r2
 }
}

results = pd.DataFrame(model_reuslt).T
print(results.sort_values('RMSE'))


# --- Model comaparision visualization -- 
results[['MAE','RMSE']].plot(
 kind = 'bar',
 figsize =(14,10)
)
plt.title('Model comparision MAE and RMSE')
plt.ylabel('Error (NPR Lakhs)')
plt.xticks(rotation = 0)
plt.tight_layout()
plt.show()

results ['R2'].plot(
 kind = 'bar',
 figsize = (14,10)
)

plt.title('Model comparision: R2 score')
plt.ylabel('R2 score')
plt.xticks(rotation = 0)
plt.tight_layout()
plt.show()

# -- K-Fold Cross Validation -- 
k  = KFold(
 n_splits=5,
 shuffle=True,
 random_state=42
)

scoring = {
 'mae': "neg_mean_absolute_error",
 "rmse": "neg_root_mean_squared_error",
 "r2": "r2"
}

models = {
 "Linear Regression": lr,
 'Decision Tree': dt,
 'Random forest': rf
}

cv_results = {}
for name, model in models.items():
 scores = cross_validate(
  model,
  x_train,
  y_train,
  cv = k,
  scoring= scoring,
  n_jobs=-1
 )
 
 cv_results[name] = {
  'CV MAE': -scores['test_mae'].mean(),
  'CV RMSE': -scores['test_rmse'].mean(),
  'CV_R2': scores['test_r2'].mean()
 }
 
 
 print(f" \n ----- {name} Cross Validation ----- ")
 print('CV MAE:', -scores['test_mae'].mean())
 print('CV RMSE:', -scores['test_rmse'].mean())
 print('CV_R2:', scores['test_r2'].mean())


cv_comparision = pd.DataFrame(cv_results).T
print(cv_comparision.sort_values('CV RMSE'))



# --- Hyperparameter tuning --- 
lr_grid = {
 'model__fit_intercept': [True, False]
}

lr_search = GridSearchCV(
 estimator= lr,
 param_grid=lr_grid,
 cv = k,
 scoring= "neg_root_mean_squared_error",
 n_jobs=-1,
 verbose = 1
)

lr_search.fit(x_train,y_train)

print("\n ---  Linear regression grid search --- ")
print('Best paarmeters:', lr_search.best_params_)
print("Best CV RMSE:", -lr_search.best_score_)


# --- Decesion Tree --- 
dt_grid = {
 "model__max_depth": [None,5,10,15,20],
 "model__min_samples_split": [2,5,10],
 "model__min_samples_leaf": [1,2,4]
}

dt_search = GridSearchCV(
 estimator=dt,
 param_grid = dt_grid,
 scoring= "neg_root_mean_squared_error",
 cv = k,
 n_jobs=-1,
 verbose= 1
)

dt_search.fit(x_train,y_train)
print("Best parameters:", dt_search.best_params_)
print("Best CV RMSE:", -dt_search.best_score_)


# -- Random forest -- 
rf_grid = {
 'model__n_estimators': [100,200],
 'model__max_depth': [None,10,20],
 'model__min_samples_split': [2,5],
 'model__min_samples_leaf': [1,2]
}

rf_search = GridSearchCV(
 estimator= rf,
 param_grid= rf_grid,
 scoring="neg_root_mean_squared_error",
 cv = k,
 n_jobs=-1,
 verbose = 1
)

rf_search.fit(x_train,y_train)
print("Best parameters:", rf_search.best_params_)
print("BestCV RMSE: ", -rf_search.best_score_)


# --- Compare tuned models -- 
tuned_models = {
 'Linear Regression':lr_search,
 'Decision tree': dt_search,
 'Random forest': rf_search
}

tuned_comparision = {}

for name, search in tuned_models.items():
 tuned_comparision[name] = {
  'Best CV RMSE': -search.best_score_,
  'Best parameters': search.best_params_
 }
 
print("\n -----  Tuned Model Comparision ----- " )

for name, result in tuned_comparision.items():
 print("\nModel:", name)
 print("'Best CV RMSE:", result['Best CV RMSE'])
 print('Best parameters:', result['Best parameters'])
 
 
# Select the model with the lowest cross-validation RMSE
best_model_name = max(
 tuned_models,
 key = lambda name: tuned_models[name].best_score_
)

best_search = tuned_models[best_model_name]
best_model = best_search.best_estimator_
print("\nBest model name:", best_model_name)

# -- Final model evaluation --- 
final_predictions = best_model.predict(x_test)

final_mae = mean_absolute_error(
 y_test,
 final_predictions
)

final_mse = mean_squared_error(
 y_test,
 final_predictions
)

final_rmse = root_mean_squared_error(
 y_test,
 final_predictions
)

final_r2 = r2_score(
 y_test,
 final_predictions
)

print("\n ====== Final model performance ===== ")
print("Best model:", best_model_name)
print("MAE:", final_mae)
print("MSE:", final_mse)
print('RMSE:', final_rmse)
print("R2:", final_r2)



# -- Actual vs predicted visualization ---- 
plt.figure(figsize=(8,6))
sns.scatterplot(
 x = y_test,
 y = final_predictions
)
min_value = min(y_test.min(), final_predictions.min())
max_value = max(y_test.max(), final_predictions.max())

plt.plot(
 [min_value, max_value],
 [min_value, max_value],
 linestyle = '-',
 color = 'red'
)

plt.xlabel('Actual price (NPR lakhs)')
plt.ylabel('Predcited price (NPR lakhs)')
plt.title(f"Actual vs predicted  - {best_model_name}")
plt.show()


# --- Fetaure importance --- 
importance_result = permutation_importance(
 best_model,
 x_test,
 y_test,
 n_repeats=10,
 random_state= 42,
 scoring="neg_root_mean_squared_error",
 n_jobs=-1
)

importance_df = pd.DataFrame({
 'Fetaures': x.columns,
 'Importance': importance_result.importances_mean
})

importance_df = importance_df.sort_values(
 by = 'Importance',
 ascending= False
)

print("\n ====== Fetaure Importance ==== ")
print(importance_df)

plt.figure(figsize=(10,8))
sns.barplot(
 data= importance_df,
 x = 'Importance',
 y = 'Fetaures'
)
plt.title("Fetaure Importance")
plt.tight_layout()
plt.show()


# -- save best model -- 
joblib.dump(best_model, 'used_car_price_model.pkl')

# ---  Load saved model --- 
loaded_model = joblib.load(
 'used_car_price_model.pkl'
)

print("\n Saved model loaded succesfully....")