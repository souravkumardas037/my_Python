#!/usr/bin/env python
# coding: utf-8

# # Employee Retention Prediction
# 
# Boston Institute of Analytics – Capstone Project
# 
# Objective
# Develop a machine learning model to predict whether a data scientist is likely to look for a new job based on demographic, educational and employment related information.
# Student Name: Sourav Kumar Das
# Tools & Technologies
# - Python
# - Pandas
# - NumPy
# - Matplotlib
# - Seaborn
# - Scikit-learn
# - XGBoost
# - LightGBM
# 


# In[2]:


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, accuracy_score, roc_curve,precision_score, recall_score, f1_score
from sklearn.model_selection import cross_val_score
from sklearn.metrics import RocCurveDisplay
from joblib import dumb


# # Business Problem
# 
# Employee attrition is a major challenge for organizations, losing experienced employees increases recruitment costs, impacts productivity and delays project delivery.
# 
# The objective of this project is to build a predictive machine learning model that identifies employees who are likely to seek a job change. 
# This enables HR teams to take proactive retention measures.

# In[3]:

TRAIN_FILE= 'aug_train.csv'
TEST_FILE= 'aug_test.csv'
dataset_train = pd.read_csv(aug_train.csv')
dataset_test = pd.read_csv(aug_test.csv')


# # Dataset Description
# 
# The dataset contains demographic, educational and professional information of data scientists.
# 
# Important Features:
# 
# - City
# - City Development Index
# - Gender
# - Relevant Experience
# - Education Level
# - Major Discipline
# - Experience
# - Company Size
# - Company Type
# - Last New Job
# - Training Hours
#   
# Target Variable:
# 
# - 0 = Employee is not looking for a job change
# - 1 = Employee is looking for a job change

# ### EDA

# In[4]:


dataset_train.head()


# In[5]:


#Datashape
print("Rows:", dataset_train.shape[0])
print("Columns:", dataset_train.shape[1])


# In[6]:


#Dataset Information
dataset_train.info()


# In[7]:


#Statistical Summary
dataset_train.describe().T


# In[8]:


#Missing Values
missing = pd.DataFrame({'Missing Values': dataset_train.isnull().sum(),'Percentage (%)': round(dataset_train.isnull().mean()*100,2)})

missing = missing[missing['Missing Values']>0].sort_values(by='Missing Values',ascending=False)
missing


# ### Observation
# Several features contain missing values, particularly `education_level`, `experience`, `company_size`, `company_type` and `major_discipline`, which will require appropriate imputation during preprocessing.

# In[9]:


#create a temporary EDA dataframe:
eda_df = dataset_train.drop(columns=['enrollee_id'])


# In[10]:


#Univariate Analysis
#Distribution of Numerical Features
num_cols = eda_df.select_dtypes(include=['int64', 'float64']).columns

if 'target' in num_cols:
    num_cols = num_cols.drop('target')


# In[11]:


eda_df[num_cols].hist(figsize=(10,5),bins=25,edgecolor='black')

plt.suptitle("Distribution of Numerical Features")
plt.tight_layout()
plt.show()


# ### Observation
# 
# The numerical variables exhibit different distributions, with training_hours showing a right-skewed distribution while city_development_index is concentrated around higher values

# In[12]:


#Distribution of Categorical Features
cat_cols = eda_df.select_dtypes(include='object').columns


# In[13]:


for col in cat_cols: plt.figure(figsize=(8,4))
sns.countplot(data=dataset_train,x=col,order=dataset_train[col].value_counts().index)
plt.xticks(rotation=45)
plt.title(f"Distribution of {col}")
plt.show()


# ### Observation
# Most employees are Male, hold a Graduate qualification, work in Private Limited Companies, and have more than 20 years of experience.

# In[14]:


#Target Variable
plt.figure(figsize=(6,4))
sns.countplot(data=dataset_train,x='target')
plt.title("Target Variable Distribution")
plt.show()
dataset_train['target'].value_counts()


# ### Observation
# The target variable is imbalanced, with a larger proportion of employees not looking for a job change.

# In[15]:


#Bivariate Analysis
for col in num_cols:

    if col != 'target': plt.figure(figsize=(6,4))

sns.boxplot(data=dataset_train,x='target',y=col)

plt.title(f'{col} vs Target')

plt.show()


# In[16]:


#Categorical Features vs Target
for col in cat_cols: plt.figure(figsize=(9,4))
sns.countplot(data=dataset_train,x=col,hue='target')
plt.xticks(rotation=45)
plt.title(f'{col} vs Target')
plt.show()


# ### Observation
# The distributions of numerical features differ across the target classes, indicating that these variables may contribute to predicting employee job change.

# In[17]:


#Correlation Analysis
corr = eda_df.select_dtypes(include=['int64', 'float64']).corr()
plt.figure(figsize=(10,8))
sns.heatmap(corr,annot=True,cmap='coolwarm',fmt='.2f',linewidths=0.5)
plt.title("Correlation Heatmap")

plt.show()


# ### Observation
# The numerical features exhibit generally weak to moderate correlations, indicating limited multicollinearity among the predictors.

# In[18]:


#Interactive Histogram
fig = px.histogram(dataset_train,x='training_hours',color='target',title='Training Hours Distribution')


# In[19]:


fig.show()


# ### Observation
# Most employees completed fewer training hours, while only a small proportion received extensive training.

# In[20]:


#Interactive Scatter Plot
fig = px.scatter(dataset_train,x='city_development_index',y='training_hours',color='target',hover_data=['gender','education_level'])


# In[21]:


fig.show()


# ### Observation
# The scatter plot illustrates the relationship between city development index and training hours across the target classes, with some overlap between employees who changed jobs and those who did not.

# In[22]:


#Interactive Boxplot
fig = px.box(dataset_train,x='target',y='city_development_index',color='target')


# In[23]:


fig.show()


# ### Observation
# City development index varies across the target classes, suggesting that geographical development may influence employee job change decisions

# ## Key Insights
# 
# - The dataset contains missing values in several categorical variables that require preprocessing.
# - The target variable is imbalanced, with a greater proportion of employees not seeking a job change.
# - Most employees are experienced professionals working in Private Limited Companies.
# - Training hours are positively skewed, indicating that most employees completed relatively few hours of training.
# - Numerical features show weak to moderate correlations, suggesting low multicollinearity.
# - Categorical variables are expected to contribute more significantly to predicting employee job change than numerical variables.

# # Data Cleaning & Preprocessing
# 
# The following preprocessing steps are performed:
# 
# - Removed unnecessary columns
# - Handled missing values
# - Converted categorical values into numerical form
# - Applied One-Hot Encoding
# - Applied Standard Scaling for Logistic Regression
# - Checked for duplicate records

# In[24]:


pd.DataFrame({'Train_Null_Count': dataset_train.isnull().sum(),'Test_Null_Count':dataset_test.isnull().sum()})


# In[25]:


train_data = dataset_train.select_dtypes(include=['int64', 'float64'])
test_data = dataset_test.select_dtypes(include=['int64', 'float64'])
pd.DataFrame({'Train_skew':train_data.skew(),'Test_skew':test_data.skew()})


# | Feature                          | Interpretation                                                                         |
# | -------------------------------- | -------------------------------------------------------------------------------------- |
# | `city_development_index` (-0.99) | Moderate to highly left-skewed                                                         |
# | `training_hours` (1.82)          | Highly right-skewed                                                                    |
# | `target` (1.16)                  | Right skewed                                                                           |
# | `enrollee_id` (-0.02)            | Nearly symmetric (it's an identifier, shouldn't be used as a predictive feature)       |
# 

# In[26]:


#Filling High-Missing Categorical Columns with "Unknown"


# In[27]:


dataset_train['company_size'] = dataset_train['company_size'].fillna('Unknown')
dataset_test['company_size'] = dataset_test['company_size'].fillna('Unknown')
dataset_train['company_type'] = dataset_train['company_type'].fillna('Unknown')
dataset_test['company_type'] = dataset_test['company_type'].fillna('Unknown')
dataset_train['gender'] = dataset_train['gender'].fillna('Unknown')
dataset_test['gender'] = dataset_test['gender'].fillna('Unknown')
dataset_train['major_discipline'] = dataset_train['major_discipline'].fillna('Unknown')
dataset_test['major_discipline'] = dataset_test['major_discipline'].fillna('Unknown')


# In[28]:


#Filling Low-Missing Columns with Mode


# In[29]:


mode_edu = dataset_train['education_level'].mode()[0]
dataset_train['education_level'] = dataset_train['education_level'].fillna(mode_edu)
dataset_test['education_level'] = dataset_test['education_level'].fillna(mode_edu)
mode_enro = dataset_train['enrolled_university'].mode()[0]
dataset_train['enrolled_university'] = dataset_train['enrolled_university'].fillna(mode_enro)
dataset_test['enrolled_university'] = dataset_test['enrolled_university'].fillna(mode_enro)
mode_exp = dataset_train['experience'].mode()[0]
dataset_train['experience'] = dataset_train['experience'].fillna(mode_exp)
dataset_test['experience'] = dataset_test['experience'].fillna(mode_exp)
mode_last = dataset_train['last_new_job'].mode()[0]
dataset_train['last_new_job'] = dataset_train['last_new_job'].fillna(mode_last)
dataset_test['last_new_job'] = dataset_test['last_new_job'].fillna(mode_last)


# In[30]:


#Verify
pd.DataFrame({'Train_Null_Count': dataset_train.isnull().sum(),'Test_Null_Count':dataset_test.isnull().sum()})


# In[31]:


#Convertrting experience to mumeric


# In[32]:


dataset_train['experience'] = dataset_train['experience'].replace({ '<1' : 0 , '>20' : 21})
dataset_test['experience'] = dataset_test['experience'].replace({ '<1' : 0 ,'>20' : 21})
dataset_train['experience'] = dataset_train['experience'].astype(int)
dataset_test['experience'] = dataset_test['experience'].astype(int)


# In[33]:


#Converting data quality of Company size


# In[34]:


dataset_train['company_size'] = dataset_train['company_size'].replace({ '10/1/1949' : '10-49'})
dataset_test['company_size'] = dataset_test['company_size'].replace({ '10/1/1949' : '10-49'})
dataset_train['company_size'] = dataset_train['company_size'].replace({ '<10' : '1-9'})
dataset_test['company_size'] = dataset_test['company_size'].replace({ '<10' : '1-9'})


# In[35]:


#Convertrting last new job to mumeric


# In[36]:


dataset_train['last_new_job'] = dataset_train['last_new_job'].replace({ '>4' : 5 , 'never' : 0})
dataset_test['last_new_job'] = dataset_test['last_new_job'].replace({ '>4' : 5 ,'never' : 0})
dataset_train['last_new_job'] = dataset_train['last_new_job'].astype(int)
dataset_test['last_new_job'] = dataset_test['last_new_job'].astype(int)


# In[37]:


#Verify datatype
dataset_train.info()


# In[38]:


# Saving the reprocessed data as check poin and refernce for future
dataset_train.to_csv(r'D:\BIA\Project Employee Retention\For Deployment\dataset_train_chk.csv', index= False)
dataset_test.to_csv(r'D:\BIA\Project Employee Retention\For Deployment\dataset_test_chk.csv', index= False)


# In[39]:


#Dropping enrollee_id as this is unique and is not required for precdiction
dataset_train.drop('enrollee_id', axis =1, inplace =True)
dataset_test.drop('enrollee_id', axis =1, inplace =True)


# In[40]:


#Separating features and target
x= dataset_train.drop('target', axis=1)
y= dataset_train['target']


# In[41]:


#One Hot Encoding
full_data = pd.concat([x, dataset_test], axis=0)
full_data = pd.get_dummies(full_data, drop_first=True)
feature_columns = x.columns.tolist()
x = full_data.iloc[:len(x)]
dataset_test = full_data.iloc[len(x):]


# In[42]:


#Train and Test Split
x_train, x_test, y_train, y_test = train_test_split( x,y,  test_size = .20, random_state= 42)


# # Handling Class Imbalance
# 
# The target variable is imbalanced. Hence, SMOTE (Synthetic Minority Oversampling Technique) is applied only to the training dataset to balance both classes. This helps reduce model bias towards the majority class.

# In[43]:


#Handle Imbalance
smote= SMOTE(random_state=42)
x_train_smote, y_train_smote = smote.fit_resample(x_train,y_train)


# In[44]:


# Standardize the features (scaling)
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train_smote)
x_test_scaled = scaler.transform(x_test)


# # Machine Learning Models
# 
# The following classification algorithms were evaluated:
# 
# 1. Logistic Regression
# 2. Random Forest
# 3. XGBoost
# 4. LightGBM
# 
# Each model is evaluated before and after hyperparameter tuning.

# In[45]:


#logistic regression model
model_LR= LogisticRegression (class_weight='balanced', random_state=42)
model_LR.fit(x_train_scaled, y_train_smote)


# In[46]:


#Random Forest model
model_RF= RandomForestClassifier (class_weight='balanced', random_state=42)
model_RF.fit(x_train_smote, y_train_smote)


# In[47]:


#XGBoost
Model_XGB= XGBClassifier(n_estimators=500,learning_rate=0.05,max_depth=6,subsample=0.8,colsample_bytree=0.8,random_state=42)
Model_XGB.fit(x_train_smote, y_train_smote)


# In[48]:


#Light GBM
Model_LGBM= LGBMClassifier(n_estimators=500,learning_rate=0.05,max_depth=6,num_leaves=31,subsample=0.8,colsample_bytree=0.8,random_state=42,class_weight='balanced')
Model_LGBM.fit(x_train_smote, y_train_smote)


# # Performance Evaluation of above models using Accuracy, ROC-AUC and Confusion Matrix

# In[49]:


#LR Evaluation
y_pred= model_LR.predict(x_test_scaled)
LR_accuracy= accuracy_score(y_test, y_pred)
LR_cm= confusion_matrix(y_test, y_pred)
LR_precision = precision_score(y_test, y_pred)
LR_recall = recall_score(y_test, y_pred)
LR_f1 = f1_score(y_test, y_pred)
y_prob = model_LR.predict_proba(x_test_scaled)[:,1]
LR_auc_score = roc_auc_score(y_test, y_prob)


# In[50]:


print(f'LR_accuracy: {LR_accuracy:.2f}')
print(f'LR_cm: \n{LR_cm}')
print(f'LR_precision: {LR_precision:.2f}')
print(f'LR_recall: {LR_recall:.2f}')
print(f'LR_f1_score: {LR_f1:.2f}')
print(f'LR_auc_score: {LR_auc_score:.2f}')


# In[51]:


#RF Evaluation
y_pred= model_RF.predict(x_test)
RF_accuracy= accuracy_score(y_test, y_pred)
RF_cm= confusion_matrix(y_test, y_pred)
RF_precision = precision_score(y_test, y_pred)
RF_recall = recall_score(y_test, y_pred)
RF_f1 = f1_score(y_test, y_pred)
y_prob = model_RF.predict_proba(x_test)[:,1]
RF_auc_score = roc_auc_score(y_test, y_prob)


# In[52]:


print(f'RF_accuracy: {RF_accuracy:.2f}')
print(f'RF_cm: \n{RF_cm}')
print(f'RF_precision: {RF_precision:.2f}')
print(f'RF_recall: {RF_recall:.2f}')
print(f'RF_f1_score: {RF_f1:.2f}')
print(f'RF_auc_score: {RF_auc_score:.2f}')


# In[53]:


#XGBoost Evaluation
y_pred= Model_XGB.predict(x_test)
XG_accuracy= accuracy_score(y_test, y_pred)
XG_cm= confusion_matrix(y_test, y_pred)
XG_precision = precision_score(y_test, y_pred)
XG_recall = recall_score(y_test, y_pred)
XG_f1 = f1_score(y_test, y_pred)
y_prob = Model_XGB.predict_proba(x_test)[:,1]
XG_auc_score = roc_auc_score(y_test, y_prob)


# In[54]:


print(f'XG_accuracy: {XG_accuracy:.2f}')
print(f'XG_cm: \n{XG_cm}')
print(f'XG_precision: {XG_precision:.2f}')
print(f'XG_recall: {XG_recall:.2f}')
print(f'XG_f1_score: {XG_f1:.2f}')
print(f'XG_auc_score: {XG_auc_score:.2f}')


# In[55]:


#Light GBM Evaluation
y_pred= Model_LGBM.predict(x_test)
LGBM_accuracy= accuracy_score(y_test, y_pred)
LGBM_cm= confusion_matrix(y_test, y_pred)
LGBM_precision = precision_score(y_test, y_pred)
LGBM_recall = recall_score(y_test, y_pred)
LGBM_f1 = f1_score(y_test, y_pred)
y_prob = Model_LGBM.predict_proba(x_test)[:,1]
LGBM_auc_score = roc_auc_score(y_test, y_prob)


# In[56]:


print(f'LGBM_accuracy: {LGBM_accuracy:.2f}')
print(f'LGBM_cm: \n{LGBM_cm}')
print(f'LGBM_precision: {LGBM_precision:.2f}')
print(f'LGBM_recall: {LGBM_recall:.2f}')
print(f'LGBM_f1_score: {LGBM_f1:.2f}')
print(f'LGBM_auc_score: {LGBM_auc_score:.2f}')


# # Evaluation comparison of all model the above models

# In[57]:


comparison = pd.DataFrame({'Model': ['Logistic Regression', 'Random Forest', 'XGBoost', 'LightGBM'],
                            'Accuracy': [LR_accuracy, RF_accuracy,XG_accuracy, LGBM_accuracy],
                            'Precision': [LR_precision, RF_precision,XG_precision, LGBM_precision],
                            'Recall': [LR_recall, RF_recall,XG_recall, LGBM_recall],
                            'f1_score': [LR_f1, RF_f1,XG_f1, LGBM_f1],
                'ROC_AUC': [LR_auc_score, RF_auc_score, XG_auc_score, LGBM_auc_score]})


# In[58]:


print (comparison)


# # Hyperparameter Tuning
# 
# Hyperparameter tuning is performed to improve model performance.
# 
# The following techniques are used:
# 
# - GridSearchCV
# - RandomizedSearchCV
# 
# Performance is compared using Accuracy and ROC-AUC.

# In[59]:


#LR_Hyperparameter
param_grid_LR = {
    'C': [0.01, 0.1, 1, 10, 100],
    'solver': ['lbfgs', 'liblinear']
}


# In[60]:


# Perform Grid Search with cross-validation (e.g., K=5)
grid_search= GridSearchCV(estimator= model_LR, param_grid=param_grid_LR, cv=5, scoring='roc_auc', n_jobs=1)
grid_search.fit(x_train_scaled, y_train_smote)


# In[61]:


print("Best Parameters:", grid_search.best_params_)
print("Best CV ROC-AUC:", grid_search.best_score_)


# # Model Evaluation for Logistic Regression

# In[62]:


best_lr = grid_search.best_estimator_


# In[63]:


y_pred= best_lr.predict(x_test_scaled)
y_prob = best_lr.predict_proba(x_test_scaled)[:,1]


# In[64]:


bestlr_accuracy = accuracy_score(y_test, y_pred)
bestlr_auc_score = roc_auc_score(y_test, y_prob)

print(f"Best_LR_Accuracy : {bestlr_accuracy:.2f}")
print(f"Best_LR_ROC_AUC  : {bestlr_auc_score:.2f}")


# In[65]:


#RF_Hyperparameter tuning
param_rf = {
    'n_estimators': [100, 200, 300, 500],
    'max_depth': [5, 10, 15, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}


# In[66]:


# Perform Random Search with cross-validation (e.g., K=5)
random_rf = RandomizedSearchCV(estimator= model_RF, param_distributions=param_rf, n_iter=5, scoring='roc_auc', cv=5, random_state=42, n_jobs=1)
random_rf.fit(x_train_smote, y_train_smote)


# In[67]:


print("Best Parameters:", random_rf.best_params_)
print("Best ROC AUC:", random_rf.best_score_)


# # Model Evaluation for Randome Forest

# In[68]:


best_rf= random_rf.best_estimator_


# In[69]:


y_pred = best_rf.predict(x_test)
y_prob = best_rf.predict_proba(x_test)[:, 1]


# In[70]:


bestRF_accuracy = accuracy_score(y_test, y_pred)
bestRF_auc_score = roc_auc_score(y_test, y_prob)

print(f"Best_RF_Accuracy : {bestRF_accuracy:.2f}")
print(f"Best_RF_ROC_AUC  : {bestRF_auc_score:.2f}")


# In[71]:


#XGB_Hyperparameter tuning
param_xgb = {
    'n_estimators': [100, 200, 300, 500],
    'max_depth': [3, 5, 7, 10],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'subsample': [0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
    'gamma': [0, 0.1, 0.3, 0.5],
    'random_state': [42],
    'eval_metric':['logloss']
}


# In[72]:


# Perform Random Search with cross-validation (e.g., K=5)
xgb = RandomizedSearchCV(estimator= Model_XGB, param_distributions=param_xgb, n_iter=5, scoring='roc_auc', cv=5, random_state= 42, n_jobs=1)
xgb.fit(x_train_smote, y_train_smote)


# In[73]:


print("Best Parameters:", xgb.best_params_)
print("Best ROC AUC:", xgb.best_score_)


# # ModelEvaluation for XGBoost

# In[74]:


best_xgb = xgb.best_estimator_


# In[75]:


y_pred= best_xgb.predict(x_test)
y_prob= best_xgb.predict_proba(x_test)[:,1]


# In[76]:


best_xgb_accuracy = accuracy_score(y_test, y_pred)
best_xgb_auc_score = roc_auc_score(y_test, y_prob)

print(f"Best_XGB_Accuracy : {best_xgb_accuracy:.2f}")
print(f"Best_XGB_ROC_AUC  : {best_xgb_auc_score:.2f}")


# In[77]:


#LightGBM Hyperparameter tuning
param_LGBM = {
    'n_estimators': [100, 200, 300, 500],
    'max_depth': [3, 5, 7, 10],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'num_leaves': [15, 31, 50, 70],
    'subsample': [0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
    'random_state': [42]
}


# In[78]:


# Perform Random Search with cross-validation (e.g., K=5)
LGBM = RandomizedSearchCV (estimator= Model_LGBM, param_distributions=param_LGBM, n_iter=5, scoring='roc_auc', cv=5, random_state= 42, n_jobs=1)
LGBM.fit(x_train_smote, y_train_smote)


# In[79]:


print("Best Parameters:", LGBM.best_params_)
print("Best ROC AUC:", LGBM.best_score_)


# # Model Evaluation for Light GBM

# In[80]:


best_lgbm = LGBM.best_estimator_


# In[81]:


y_pred= best_lgbm.predict(x_test)
y_prob= best_lgbm.predict_proba(x_test)[:,1]


# In[82]:


best_lgbm_accuracy = accuracy_score(y_test, y_pred)
best_lgbm_auc_score = roc_auc_score(y_test, y_prob)

print(f"Best_LGBM_Accuracy : {best_lgbm_accuracy:.2f}")
print(f"Best_LGBM_ROC_AUC  : {best_lgbm_auc_score:.2f}")


# # Evalution Comaparison of Hyperparameter tuning

# In[83]:


comparison_Hyperparameter= pd.DataFrame({'Model':['Logistic Regression', 'Random Forest', 'XGBoost', 'LightGBM'],
                                            'Accuracy':[bestlr_accuracy,bestRF_accuracy,best_xgb_accuracy,best_lgbm_accuracy],
                                            'ROC_AUC':[bestlr_auc_score,bestRF_auc_score,best_xgb_auc_score,best_lgbm_auc_score]})


# In[84]:


print(comparison_Hyperparameter)


# In[85]:


final_comparison = comparison.merge(comparison_Hyperparameter,on='Model',suffixes=('_Before','_After'))


# In[86]:


print(final_comparison.round(2))


# # Graphical representation for Accuracy score of hyperparameter tuning

# In[87]:


plt.figure(figsize=(10,5))

sns.barplot(
    data=final_comparison,
    x='Model',
    y='Accuracy_After'
)

plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0.7,1.0)

for index,value in enumerate(final_comparison['Accuracy_After']):
    plt.text(index,value+0.005,f"{value:.2f}",ha='center')

plt.show()


# # Graphical comparision for ROC_AUC after hypertuning

# In[88]:


plt.figure(figsize=(10,5))

sns.barplot(
    data=final_comparison,
    x='Model',
    y='ROC_AUC_After'
)

plt.title("Model ROC_AUC Comparison")
plt.ylabel("ROC_AUC")
plt.ylim(0.7,1.0)

for index,value in enumerate(final_comparison['ROC_AUC_After']):
    plt.text(index,value+0.005,f"{value:.2f}",ha='center')

plt.show()


# # ROC curve for all models after Hypertuning

# In[89]:


plt.figure(figsize= (8,6))
RocCurveDisplay.from_estimator(best_lr, x_test_scaled, y_test)
RocCurveDisplay.from_estimator(best_rf, x_test, y_test)
RocCurveDisplay.from_estimator(best_xgb, x_test, y_test)
RocCurveDisplay.from_estimator(best_lgbm, x_test, y_test)
plt.title("ROC Curve Comparison")

plt.show()


# # Feature Importance
# 
# Feature importance helps identify which variables contribute most in predicting employee job change.
# 
# Tree based algorithms such as Random Forest, XGBoost and LightGBM provide feature importance scores that improve model interpretability.

# In[90]:


#Random Forest
importance_rf = pd.DataFrame({
    'Feature':x_train.columns,
    'Importance':best_rf.feature_importances_})

importance_rf = importance_rf.sort_values(by='Importance',ascending=False)

plt.figure(figsize=(10,6))

sns.barplot(data=importance_rf.head(20),
    x='Importance',
    y='Feature')

plt.title("Top 20 Features - Random Forest")

plt.show()


# In[91]:


#XGBOOST
importance_xgb = pd.DataFrame({
    'Feature':x_train.columns,
    'Importance':best_xgb.feature_importances_})

importance_xgb = importance_xgb.sort_values(by='Importance',ascending=False)

plt.figure(figsize=(10,6))

sns.barplot(data=importance_xgb.head(20), x='Importance', y='Feature')

plt.title("Top 20 Features - XGBoost")

plt.show()


# In[92]:


#LightGBM
importance_lgbm = pd.DataFrame({'Feature':x_train.columns,'Importance':best_lgbm.feature_importances_})

importance_lgbm = importance_lgbm.sort_values(by='Importance',ascending=False)

plt.figure(figsize=(10,6))

sns.barplot(data=importance_lgbm.head(20),x='Importance', y='Feature')

plt.title("Top 20 Features - LightGBM")

plt.show()


# # Best Model Selection
# 
# After comparing all algorithms before and after hyperparameter tuning, the best performing model is selected based on:
# 
# - Highest ROC-AUC
# - High Accuracy
# - Better Generalization
# 
# The selected model is used to predict outcomes on the unseen test dataset.

# In[93]:


Best_score= final_comparison['ROC_AUC_After'].max()
Best_model= final_comparison[final_comparison['ROC_AUC_After']==Best_score]


# In[94]:


print((Best_model).round(2))


# In[95]:


#Select Best Model
Best_model= random_rf.best_estimator_


joblib.dump(Best_model,"employee_retention_model.pkl")
joblib.dump(x_train.columns.tolist(),"employee_retention_columns.pkl")
print("Model saved successfully.")
print("Feature columns saved successfully.")

# In[96]:


#K-fold cross validation to best fit model
cv_scores = cross_val_score(best_rf, x_train, y_train, cv=5, scoring='roc_auc', n_jobs=1)


# In[97]:


print(cv_scores)
print("Cross Validation ROC-AUC Scores")
print(f"Average ROC-AUC : {cv_scores.mean():.4f}")
print(f"Std Deviation   : {cv_scores.std():.4f}")


# # K-Fold Cross Validation
# 
# To evaluate the stability and generalization ability of the best-performing model (Random Forest), 5-Fold Cross Validation was performed using the ROC-AUC metric.
# 
# In this technique, the training dataset is divided into five equal subsets (folds). During each iteration, four folds are used to train the model while the remaining fold is used for validation. This process is repeated five times so that each fold serves as the validation set exactly once.
# 
# # Interpretation
# 
# - The Random Forest model achieved an average ROC-AUC score of 0.8035 across the five validation folds.
# - The standard deviation of 0.0089 indicates that the model's performance is highly consistent across different subsets of the data.
# - The low variation in ROC-AUC scores demonstrates that the model generalizes well and is not heavily dependent on a specific train test split.
# - These results suggest that the Random Forest model is robust, reliable and suitable for predicting employee job change behavior on unseen data.

# In[98]:


#Preprocessed & one-hot encoded data for prediction
test_data = dataset_test.copy()


# In[99]:


#Importing reprocessed data saved before encoded step as a check point
final_test= pd.read_csv(r'D:\BIA\Project Employee Retention\dataset_test_chk.csv')


# In[100]:


final_test.head()


# In[101]:


#Aligning column with training data
test_data=test_data.reindex(columns=x_train.columns, fill_value = 0)


# In[102]:


#verify
print("Training shape :", x_train.shape)
print("Test shape     :", test_data.shape)


# In[103]:


#Preddict using the best model
test_prediction = Best_model.predict(test_data)
test_probability = Best_model.predict_proba(test_data)[:, 1]


# In[104]:


#Adding the predictions to the original dataset
final_test['prediction']= test_prediction
final_test['probability']= test_probability


# In[105]:


pd.set_option("display.max_columns", None)
final_test.head()


#save the trained model to a file
dump(model, 'random_rf.best_estimator_.joblib')


# In[106]:


final_test.to_csv(r'D:\BIA\Project Employee Retention\Employee_retention_final.csv',index=False)



# # Business Insights
# 
# Key observations from the analysis:
# 
# - Employees with lower experience are more likely to change jobs.
# - Education level influences employee mobility.
# - Employees from certain company sizes exhibit higher attrition probability.
# - City development index plays an important role in job change decisions.
# - Relevant work experience significantly impacts retention.

# # Conclusion
# 
# Four machine learning algorithms were developed and compared.
# 
# Random Forest achieved the best overall performance after hyperparameter tuning.
# 
# The final model accurately predicts employees who are likely to look for a new job.
# 
# The model can help HR departments identify high-risk employees and implement proactive retention strategies.

# # Future Scope
# 
# Possible improvements include:
# 
# - Deploy the model using Streamlit or Flask.
# - Integrate the model into HR systems.
# - Retrain the model periodically using new employee data.
# - Develop an interactive Power BI or Tableau dashboard.

# # Project Outcome
# 
# The developed Employee Retention Prediction model provides a data driven solution for predicting employee job change behavior.
# 
# The model can support:
# 
# - Employee retention planning
# - Recruitment strategy
# - Workforce management
# - HR decision making
# 
# This project demonstrates the complete machine learning workflow, including data preprocessing, feature engineering, handling class imbalance, model development, hyperparameter tuning, evaluation and prediction on unseen data.

# # Project Outcome
# 
# The developed Employee Retention Prediction model provides a data driven solution for predicting employee job change behavior.
# 
# The model can support:
# 
# - Employee retention planning
# - Recruitment strategy
# - Workforce management
# - HR decision-making
# 
# This project demonstrates the complete machine learning workflow, including data preprocessing, feature engineering, handling class imbalance, model development, hyperparameter tuning, evaluation and prediction on unseen data.

# In[ ]:




