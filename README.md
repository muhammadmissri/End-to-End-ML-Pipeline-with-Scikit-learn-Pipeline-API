# End-to-End ML Pipeline for Customer Churn Prediction
 Built with `scikit-learn` Pipeline API, `GridSearchCV`, and `joblib` serialisation.

---

## Objective

Build a reusable, production-ready machine learning pipeline that:

- Encapsulates all preprocessing (scaling, encoding, missing-value handling)
- Trains and compares Logistic Regression vs. Random Forest
- Performs hyperparameter tuning via `GridSearchCV` with ROC-AUC as the scoring metric
- Exports the best model as a `joblib` file for deployment
- Produces interpretable visualisations and a clear evaluation summary

---

## Dataset
 **IBM Telco Customer Churn Dataset** (public, 7,043 rows, 21 columns).  
Target variable: `Churn` (Yes/No).  
Known data quality issue: 11 rows have blank `TotalCharges` for customers with tenure = 0.  
*Handling:* Converted to numeric (coerce errors to NaN) and imputed with the median of non-zero tenure customers.

---

## Methodology / Approach

### 1. Data Loading & EDA
- Load CSV, inspect shape, data types, missing values.
- Visualise target distribution → 26.5% churn rate (moderate class imbalance, handled by ROC-AUC scoring).
- Plot numerical distributions and categorical value counts.

### 2. Preprocessing Pipeline
- **Numerical features** (`tenure`, `MonthlyCharges`, `TotalCharges`): StandardScaler
- **Categorical features** (all others, 16 columns): OneHotEncoder (drop first to avoid multicollinearity)
- **Binarisation column** (`SeniorCitizen` is 0/1 but encoded as float; left as numeric)
- All steps concatenated via `ColumnTransformer`, then fed into a classifier step.

### 3. Model Training & Tuning
- Two separate pipelines (Logistic Regression + Random Forest) inside `GridSearchCV`.
- **Grid search parameters:**   - LR: `C` [0.01, 0.1, 1, 10, 100], `solver` ['lbfgs', 'liblinear', 'saga']
  - RF: `n_estimators` [100, 200], `max_depth` [None, 10, 20], `min_samples_split` [2, 5]
- Scoring: `roc_auc` (5-fold CV), stratified split (80/20).
- Best model selected by highest test ROC-AUC.

### 4. Evaluation & Export
- Metrics on test set: Accuracy, Precision, Recall, F1, ROC-AUC.
- Confusion matrices and ROC curves for both models.
- Feature importance plot (RF) and coefficient magnitude bar chart (LR).
- Final pipeline saved as `churn_pipeline.joblib` (includes preprocessing + classifier).
- Validation: reload model and predict on 5 test samples.

---

## Key Results / Observations

| Model | Best CV ROC-AUC | Test Accuracy | Precision | Recall | F1 | Test ROC-AUC |
|-------|----------------|---------------|-----------|--------|----|--------------|
| Logistic Regression | **0.8464** | 0.8048 | 0.6552 | 0.5588 | 0.6032 | **0.8413** |
| Random Forest | 0.8435 | 0.8055 | 0.6667 | 0.5348 | 0.5935 | 0.8385 |

- **Logistic Regression selected as final model** – slightly higher ROC-AUC (0.8413 vs. 0.8385), simpler, faster, and more interpretable.
- **Best LR hyperparameters:** `C=10, solver='lbfgs'`
- **Best RF hyperparameters:** `n_estimators=200, max_depth=10, min_samples_split=5`
- Both models have low recall (~0.55) – churners are harder to detect; further work could explore class weighting or resampling.
- The pipeline is production-ready: split-transform-train-scored in a single `.joblib` artifact.
