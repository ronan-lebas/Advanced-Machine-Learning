import numpy as np
import pandas as pd
import os
from sklearn.impute import KNNImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# --- Configuration ---
DATA_DIR = './dataset'
X_TRAIN_FILE = os.path.join(DATA_DIR, 'X_train.csv')
Y_TRAIN_FILE = os.path.join(DATA_DIR, 'y_train.csv')
X_TEST_FILE = os.path.join(DATA_DIR, 'X_test.csv')
SUBMISSION_FILE = './submission.csv'

FEATURE_K = 50
RANDOM_STATE = 42

def load_data(x_train_path, y_train_path, x_test_path):
    """
    Load training and test data.
    """
    print(f"Loading data from {DATA_DIR}...")
     
    # We read the first column as 'id' and set it as index
    X_train_df = pd.read_csv(x_train_path, header=None, skiprows=1, index_col=0)
    y_train_df = pd.read_csv(y_train_path, header=None, skiprows=1, index_col=0)
    X_test_df = pd.read_csv(x_test_path, header=None, skiprows=1, index_col=0)

    X_train = X_train_df.values.astype(float)
    y_train = y_train_df.values.astype(float).ravel()
    X_test = X_test_df.values.astype(float)

    print(f"Original shapes: X_train={X_train.shape}, y_train={y_train.shape}, X_test={X_test.shape}")
    return X_train, y_train, X_test

def fill_missing_values(X_train, X_test):
    """
    Fill missing values (NaNs).
    """
    print(f"Imputing missing values...")
    
    imputer = KNNImputer(n_neighbors=5)
    
    imputer.fit(X_train)
    
    X_train_imputed = imputer.transform(X_train)
    X_test_imputed = imputer.transform(X_test)
    
    print("Imputation complete.")
    return X_train_imputed, X_test_imputed

def select_features(X_train, y_train, X_test):
    """
    Perform Feature Selection.
    """
    print(f"Selecting top {FEATURE_K} features...")
    
    selector = SelectKBest(score_func=mutual_info_regression, k=FEATURE_K)
    
    selector.fit(X_train, y_train)
    X_train_selected = selector.transform(X_train)
    X_test_selected = selector.transform(X_test)
    
    print("Feature selection complete.")
    print(f"Selected data shapes: X_train={X_train_selected.shape}, X_test={X_test_selected.shape}")
    return X_train_selected, X_test_selected

def train_and_predict(X_train, y_train, X_test):
    """
    Train a model, evaluate on a validation set, and predict on the test set.
    """
    print("Training model and predicting age...")
    
    X_train_sub, X_val, y_train_sub, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=RANDOM_STATE
    )
    
    model = RandomForestRegressor(n_estimators=100,
                                random_state=RANDOM_STATE,
                                n_jobs=-1)

    print("Training on train split...")
    model.fit(X_train_sub, y_train_sub)
    
    y_val_pred = model.predict(X_val)
    val_score = r2_score(y_val, y_val_pred)
    print(f"--- Validation R2 Score: {val_score:.4f} ---")
    
    print("Re-training on full dataset...")
    final_model = RandomForestRegressor(n_estimators=100,
                                      random_state=RANDOM_STATE,
                                      n_jobs=-1)
    final_model.fit(X_train, y_train)
    
    print("Predicting on test set...")
    y_test_pred = final_model.predict(X_test)
    
    return y_test_pred

def save_submission(y_pred, filename):
    """
    Save the predictions to a CSV file in the required Kaggle format.
    """
    print(f"Saving submission to {filename}...")
    
    submission_df = pd.DataFrame({
        'id': np.arange(len(y_pred)),
        'y': y_pred.flatten()
    })
    
    submission_df.to_csv(filename, index=False)
    print("Submission file created successfully!")

def main():
    """
    Run the full end-to-end pipeline.
    """
    # --- 1. Load Data ---
    X_train, y_train, X_test = load_data(X_TRAIN_FILE, Y_TRAIN_FILE, X_TEST_FILE)
    
    # --- 2. Fill Missing Values ---
    X_train_imp, X_test_imp = fill_missing_values(X_train, X_test)
    
    # --- 3. Feature Selection ---
    X_train_final, X_test_final = select_features(X_train_imp, y_train, X_test_imp)
    
    # --- 4. Train and Predict ---
    y_test_predictions = train_and_predict(X_train_final, y_train, X_test_final)
    
    # --- 5. Save Submission ---
    save_submission(y_test_predictions, SUBMISSION_FILE)

if __name__ == "__main__":
    main()