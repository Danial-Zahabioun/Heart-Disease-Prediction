# Heart Disease Prediction (Cleveland Dataset, R)

Which patients are likely to have heart disease, and what drives that prediction? This project compares machine learning models on 303 patient records from the [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) and explains the results for decision support.

## Approach
1. **Cleaning:** imputed missing values and capped extreme outliers using training data only, then encoded categorical variables
2. **Validation:** 75/25 stratified train/test split with 5-fold cross-validation
3. **Modeling:** Logistic Regression, KNN, Decision Tree, Random Forest, XGBoost and a weighted ensemble
4. **Explainability:** SHAP values, overall and per patient

## Results (test set, 75 patients)

| Model | ROC AUC |
|---|---|
| Logistic Regression | 0.95 |
| KNN | 0.95 |
| XGBoost | 0.95 |
| Random Forest | 0.94 |
| Weighted Ensemble | 0.94 |
| Decision Tree | 0.82 |

- The XGBoost row is the standalone model; the ensemble uses a simpler XGBoost setup.
- The top models perform very similarly; on a test set this small, the differences are not meaningful.
- The ensemble identified **91% of patients with heart disease** (specificity 80%).

<img src="images/ensemble_roc.png" alt="ROC curves of the ensemble and its three models" width="500">

## What drives the prediction?
The strongest predictors are **asymptomatic chest pain**, a **reversible thalassemia defect**, the **number of major vessels (ca)** and **ST depression (oldpeak)**.

![SHAP feature importance](images/shap_importance.png)

## Explaining one patient
For this test patient with heart disease, the XGBoost model estimated an **87.6%** probability. Red bars raise the risk and blue bars lower it.

![SHAP contributions for one patient](images/patient_explanation.png)

## A simple rule view
In the training data, **92%** of patients with asymptomatic chest pain and oldpeak ≥ 0.7 had heart disease.

![Decision tree](images/decision_tree.png)

## Repository
| File | Content |
|---|---|
| `processed.cleveland.data` | Dataset |
| `preprocess.R` | Data preparation |
| `LogisticRegression.R`, `KNN.R`, `DecisionTree.R`, `RandomForest.R` | Individual models |
| `XGBoost+SHAP.R` | XGBoost and SHAP analysis |
| `Weighted Ensemble.R` | Combines XGBoost, Random Forest and Logistic Regression |

**Tools:** R, caret, xgboost, randomForest, rpart, pROC, SHAPforxgboost

*Two-person university course project. For learning purposes only, not for clinical use.*
