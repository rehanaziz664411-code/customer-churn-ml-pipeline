# End-to-End ML Production Pipeline for Telco Customer Churn Prediction

[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Python](https://img.shields.io/badge/python-3.8+-blue.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Stage-Production--Ready-green.svg?style=flat)]()

An enterprise-grade, object-oriented machine learning repository that constructs a robust prediction pipeline to identify at-risk telecom customers. Utilizing Scikit-Learn's `Pipeline` and `ColumnTransformer` APIs, this project enforces strict software engineering best practices, completely eliminates data leakage during validation, and packages the optimized architecture for immediate REST API microservice integration.

---

##  Problem Statement & Objective

Customer churn directly impacts predictable subscription revenue loops. The objective of this project is to ingest highly raw, multi-type customer data (demographics, transactional statistics, and account characteristics), apply deterministic cleaning, perform a cross-validated parameter optimization sweep across multiple algorithm families, and export an isolated, serialized inference graph.

The pipeline is engineered to accept **completely raw payloads** in production, handling imputation and feature scaling dynamically on single rows without dependency on offline historical baselines.

---

##  Architecture & Methodology

The pipeline enforces an explicit separation of concerns between data cleaning and data preprocessing.

Raw Data Ingestion (dataset_churn.csv)
│
▼
Deterministic Cleaning (ID Dropping, String Coercion, Target Mapping)
│
▼
Stratified Train-Test Split (80% Train / 20% Test)
│
┌─────┴────────────────────────────────────────┐
│            Scikit-Learn Pipeline             │
│                                              │
│  ┌────────────────────────────────────────┐  │
│  │      ColumnTransformer Engine          │  │
│  │                                        │  │
│  │  Numeric Features:                     │  │
│  │  SimpleImputer(Median) ➔ StandardScaler│  │
│  │                                        │  │
│  │  Categorical Features:                 │  │
│  │  SimpleImputer(Const)  ➔ OneHotEncoder │  │
│  └───────────────────┬────────────────────┘  │
│                      │                       │
│                      ▼                       │
│         GridSearchCV Search Grid             │
│   (Logistic Regression vs Random Forest)     │
└──────────────────────┬───────────────────────┘
│
▼
Optimal Serialized Graph Export (.joblib)

### 1. Hardened Pre-Split Processing
* **Anomaly Coercion**: Handled silent white-space string anomalies (`" "`) inside the `TotalCharges` metric by converting them to explicit `NaN` values, ensuring they flow safely into downstream statistical imputers.
* **Feature Pruning**: Explicitly removed `customerID` during early ingestion to prevent artificial feature-space inflation.
* **Target Mapping**: Standardized binary structural categories (`Yes` / `No`) into explicit math targets (`1` / `0`).

### 2. State-Isolated Transformer Graph
To prevent data leakage, individual transformers learn statistical parameters (such as mean, median, and variance) **strictly inside individual cross-validation folds**:
* **Numerical Path**: `SimpleImputer(strategy='median')` ➔ `StandardScaler()`
* **Categorical Path**: `SimpleImputer(strategy='constant', fill_value='missing')` ➔ `OneHotEncoder(drop='first', handle_unknown='ignore')`

### 3. Hyperparameter Tuning Strategy
A multi-model hyperparameter grid search (`GridSearchCV`) was implemented using a 5-Fold Stratified Cross-Validation loop, evaluating **20 total candidate architectures** optimized against the Area Under the Receiver Operating Characteristic (`roc_auc`) metric. The search space analyzed L1/L2 regularizations, inverse regularization strengths (`C`), tree limits, and split parameters.

---

##  Key Results & Performance Observations

### Model Selection
 **Winning Model Framework**: `LogisticRegression`
 **Optimal Hyperparameters**: `{'classifier__C': 10.0, 'classifier__penalty': 'l1', 'classifier__solver': 'saga'}`
 **Best Validation Cross-Validation ROC-AUC**: `0.8459`

### Test Evaluation Summary (Unseen Data)
The pipeline achieved highly balanced stability when exposed to the evaluation holdout fold, proving zero mathematical overfitting:

```text
### Classification Metrics ###
              precision    recall  f1-score   support

           0       0.85      0.89      0.87      1035
           1       0.66      0.56      0.60       374

    accuracy                           0.80      1409
   macro avg       0.75      0.73      0.74      1409
weighted avg       0.80      0.80      0.80      1409

Test Set ROC-AUC Score: 0.8412