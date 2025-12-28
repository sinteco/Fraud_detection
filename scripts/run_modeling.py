
import sys
import os
import pandas as pd
import matplotlib.pyplot as plt

# Add src to path
# Assuming running from project root or scripts dir, we need to add src
# We are running from /Users/sintayehuabaynhe/Public/10/week5, so src is at fraud-detection/src
sys.path.append(os.path.abspath('fraud-detection/src'))

from data_preprocessing import load_data, clean_data, merge_fraud_country
from feature_engineering import add_time_features, add_time_since_signup, add_frequency_features, encode_categorical, scale_features, handle_imbalance
from model_building import split_data, train_logistic_regression, train_xgboost, tune_hyperparameters
from model_evaluation import evaluate_model, plot_confusion_matrix, plot_pr_curve, classification_report

def main():
    print("--- 1. Load and Preprocess Data (Fraud Data) ---")
    fraud_df = load_data('fraud-detection/data/raw/Fraud_Data.csv')
    country_df = load_data('fraud-detection/data/raw/IpAddress_to_Country.csv')

    # Clean & Merge
    fraud_df = clean_data(fraud_df)
    # Ensure proper types
    if fraud_df['ip_address'].dtype == 'O':
         fraud_df['ip_address'] = fraud_df['ip_address'].astype(float)
    country_df['lower_bound_ip_address'] = country_df['lower_bound_ip_address'].astype(float)
    country_df['upper_bound_ip_address'] = country_df['upper_bound_ip_address'].astype(float)
    
    df = merge_fraud_country(fraud_df, country_df)

    # Feature Engineering
    df = add_time_features(df)
    df = add_time_since_signup(df)
    df = add_frequency_features(df)

    # Drop non-training cols
    drop_cols = ['user_id', 'signup_time', 'purchase_time', 'device_id', 'ip_address', 'lower_bound_ip_address', 'upper_bound_ip_address', 'country'] 
    
    df = encode_categorical(df, ['source', 'browser', 'sex'])
    df = df.drop(columns=drop_cols, errors='ignore')
    df = df.fillna(0)
    
    print("Final columns:", df.columns.tolist())

    print("\n--- 2. Train-Test Split (Fraud Data) ---")
    X = df.drop('class', axis=1)
    y = df['class']

    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    print("\n--- 3. Baseline Model: Logistic Regression ---")
    num_cols = ['purchase_value', 'age', 'time_since_signup', 'user_trans_count', 'device_trans_count', 'ip_trans_count', 'hour_of_day', 'day_of_week']
    scaler_lr = None

    X_train_lr = X_train.copy()
    X_test_lr = X_test.copy()
    X_train_lr, scaler_lr = scale_features(X_train_lr, num_cols)
    X_test_lr[num_cols] = scaler_lr.transform(X_test_lr[num_cols])

    lr_model = train_logistic_regression(X_train_lr, y_train)
    evaluate_model(lr_model, X_test_lr, y_test, "Logistic Regression")
    
    # We won't show plots in terminal run, but we could save them if needed.

    print("\n--- 4. Ensemble Model: XGBoost ---")
    # Estimate scale_pos_weight
    weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"Estimated scale_pos_weight: {weight:.2f}")

    xgb_model = train_xgboost(X_train, y_train, scale_pos_weight=weight)
    evaluate_model(xgb_model, X_test, y_test, "XGBoost")

    print("\n--- 5. Credit Card Data Analysis ---")
    cc_df = load_data('fraud-detection/data/raw/creditcard.csv')
    if cc_df is not None:
        X_cc = cc_df.drop('Class', axis=1)
        y_cc = cc_df['Class']
        
        # Split (smaller test size to save training time? No, standard 0.2)
        X_train_cc, X_test_cc, y_train_cc, y_test_cc = split_data(X_cc, y_cc)
        
        # XGBoost for Credit Card
        weight_cc = (y_train_cc == 0).sum() / (y_train_cc == 1).sum()
        print(f"CreditCard scale_pos_weight: {weight_cc:.2f}")
        
        xgb_cc = train_xgboost(X_train_cc, y_train_cc, scale_pos_weight=weight_cc)
        evaluate_model(xgb_cc, X_test_cc, y_test_cc, "XGBoost - CreditCard")

if __name__ == "__main__":
    main()
