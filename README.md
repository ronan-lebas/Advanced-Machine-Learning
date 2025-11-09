# Advanced Machine Learning Project 1: Age Prediction from Brain MRI Data

First project for the AML lecture at ETH (HS25).

## Dataset
`kaggle competitions download -c eth-aml-2025-project-1`

## Solution explanation

This solution implements a 3-stage pipeline (Imputation, Feature Selection, and Regression) to predict a person's age. The key finding was that an aggressive, univariate feature selection step was more effective than complex model tuning.

### 1. Subtask 0: Filling Missing Values

The dataset's NaN values were imputed using sklearn.impute.KNNImputer(n_neighbors=5). This method was chosen over a simple mean or median imputation because it provides more realistic estimates by using the values from the 5 most similar subjects (neighbors) in the feature space.

### 2. Subtask 1: Outlier Detection

After initial experimentation, an explicit outlier removal step (e.g., IsolationForest) was not included in the final pipeline. The chosen regression model, RandomForestRegressor, is inherently robust to outliers, and I found that pre-emptively removing data points did not lead to a better validation score.

### 3. Subtask 2: Feature Selection

This was the most critical stage. Instead of using all the features, sklearn.feature_selection.SelectKBest was used to find the features with the highest mutual_info_regression score relative to the target (age).

After testing multiple values for k, k=50 was found to provide the best performance. This suggests that the original dataset contains a large number of noisy or highly redundant features, and that a strong, simple filter is necessary to prevent the model from overfitting on this noise.

### 4. Main Task: Age Prediction

The final model is a sklearn.ensemble.RandomForestRegressor with default hyperparameters (n_estimators=100).

A key insight was that this "default" model, when trained only on the 50 "best" features from the previous step, significantly outperformed more complex models (e.g., tuned MLPRegressor, GradientBoostingRegressor) and more advanced hyperparameter searches (GridSearchCV). The final model was trained on the full set of cleaned-and-selected training data to make the final predictions.