
import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import xgboost as xgb

# Add src to path
sys.path.append(os.path.abspath('fraud-detection/src'))

from data_preprocessing import load_data, clean_data, merge_fraud_country
from feature_engineering import add_time_features, add_time_since_signup, add_frequency_features, encode_categorical
from model_building import split_data, train_xgboost

def run_analysis():
    print("Loading data...")
    fraud_df = load_data('fraud-detection/data/raw/Fraud_Data.csv')
    country_df = load_data('fraud-detection/data/raw/IpAddress_to_Country.csv')

    fraud_df = clean_data(fraud_df)
    if fraud_df['ip_address'].dtype == 'O':
         fraud_df['ip_address'] = fraud_df['ip_address'].astype(float)
    country_df['lower_bound_ip_address'] = country_df['lower_bound_ip_address'].astype(float)
    country_df['upper_bound_ip_address'] = country_df['upper_bound_ip_address'].astype(float)
    
    df = merge_fraud_country(fraud_df, country_df)
    df = add_time_features(df)
    df = add_time_since_signup(df)
    df = add_frequency_features(df)

    drop_cols = ['user_id', 'signup_time', 'purchase_time', 'device_id', 'ip_address', 'lower_bound_ip_address', 'upper_bound_ip_address', 'country'] 
    df = encode_categorical(df, ['source', 'browser', 'sex'])
    df = df.drop(columns=drop_cols, errors='ignore')
    df = df.fillna(0)

    X = df.drop('class', axis=1)
    y = df['class']

    X_train, X_test, y_train, y_test = split_data(X, y)

    print("Training XGBoost...")
    weight = (y_train == 0).sum() / (y_train == 1).sum()
    model = train_xgboost(X_train, y_train, scale_pos_weight=weight)

    # 1. Built-in Importance
    print("Generating built-in importance plot...")
    plt.figure(figsize=(10, 8))
    xgb.plot_importance(model, max_num_features=10)
    plt.tight_layout()
    plt.savefig('fraud-detection/reports/figures/builtin_importance.png')
    plt.close()

    # 2. SHAP
    print("Calculating SHAP values...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Summary Plot (Bar)
    print("Generating SHAP summary plot (bar)...")
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig('fraud-detection/reports/figures/shap_summary_bar.png')
    plt.close()

    # Summary Plot (Dot)
    print("Generating SHAP summary plot (dot)...")
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig('fraud-detection/reports/figures/shap_summary_dot.png')
    plt.close()

    # 3. Individual Cases
    y_pred = model.predict(X_test)
    tp_indices = np.where((y_pred == 1) & (y_test == 1))[0]
    fp_indices = np.where((y_pred == 1) & (y_test == 0))[0]
    fn_indices = np.where((y_pred == 0) & (y_test == 1))[0]

    def save_force_plot(idx, name):
        if idx is not None:
            print(f"Generating force plot for {name}...")
            # Force plot with matplotlib=True
            plt.figure(figsize=(20, 3))
            shap.force_plot(explainer.expected_value, shap_values[idx, :], X_test.iloc[idx, :], matplotlib=True, show=False)
            plt.title(f'SHAP Force Plot - {name}')
            plt.tight_layout()
            plt.savefig(f'fraud-detection/reports/figures/shap_force_{name.lower().replace(" ", "_")}.png')
            plt.close()

    if len(tp_indices) > 0: save_force_plot(tp_indices[0], "True Positive")
    if len(fp_indices) > 0: save_force_plot(fp_indices[0], "False Positive")
    if len(fn_indices) > 0: save_force_plot(fn_indices[0], "False Negative")

    print("Analysis complete. Figures saved to fraud-detection/reports/figures/")
    print(f"Top Features per Built-in: {model.get_booster().get_score(importance_type='weight')}")

if __name__ == "__main__":
    run_analysis()
