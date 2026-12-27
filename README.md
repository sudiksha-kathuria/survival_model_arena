# Titanic Model Comparison

Trains and compares multiple ML classification algorithms on the Titanic dataset to find which one predicts survival best.

## Goal
Predict whether a passenger survived (`survived`) from features like class, sex, age, family size, fare and port of embarkation, and compare models on the same data and split.

## Models compared
- Logistic Regression
- K-Nearest Neighbours (KNN)
- Naive Bayes
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- Gradient Boosting
- XGBoost

## Workflow
1. Load and inspect the data
2. Handle missing values (age, embarked)
3. Drop unused columns
4. Encode categorical features (label / one-hot encoding)
5. Train/test split and feature scaling
6. Train each model and compare accuracy
7. Evaluate with a confusion matrix and classification report
8. Cross-validate with `cross_val_score`
9. Tune the best models with `GridSearchCV` / `RandomizedSearchCV`

## Tech stack
Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn

## Run it
Open the notebook on Kaggle: `<https://www.kaggle.com/code/sudikshakathuria/titanic>`

## Dataset
Titanic passenger data `/kaggle/input/datasets/heptapod/titanic`
