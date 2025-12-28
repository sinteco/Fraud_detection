
import sys
import os
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(os.path.abspath('fraud-detection/src'))

from data_preprocessing import load_data, clean_data, merge_fraud_country, ip_to_int
from feature_engineering import add_time_features, add_time_since_signup, add_frequency_features, scale_features, encode_categorical

def verify_pipeline():
    print("--- Verifying Fraud Data Pipeline ---")
    # Load
    fraud_path = 'fraud-detection/data/raw/Fraud_Data.csv'
    country_path = 'fraud-detection/data/raw/IpAddress_to_Country.csv'
    
    fraud_df = load_data(fraud_path)
    country_df = load_data(country_path)
    
    if fraud_df is None or country_df is None:
        print("Failed to load data")
        return

    print(f"Fraud Data Shape: {fraud_df.shape}")
    print(f"Country Data Shape: {country_df.shape}")
    
    # Clean
    fraud_df = clean_data(fraud_df)
    print("Data cleaned.")
    
    # Geo Merge
    # Ensure numeric types for merge
    # In CSV, IP might be read as float or int or string depending on value
    # The country table seems to be numeric.
    
    print("Converting IPs to float/int if needed and merging...")
    # Typically in this dataset, IPs are floats/ints. 
    # Let's inspect ONE value to be sure
    print(f"Sample IP: {fraud_df['ip_address'].iloc[0]} (Type: {type(fraud_df['ip_address'].iloc[0])})")
    
    # Just force cast to float then int to be safe from scientific notation strings
    # But usually just float is fine for comparison if ranges are float
    
    fraud_df['ip_address'] = fraud_df['ip_address'].astype(float)
    country_df['lower_bound_ip_address'] = country_df['lower_bound_ip_address'].astype(float)
    country_df['upper_bound_ip_address'] = country_df['upper_bound_ip_address'].astype(float)
    
    # Test merge on a sample to save time? Or full? 
    # The dataset might be large (150k rows usually). Full merge is fine.
    fraud_merged = merge_fraud_country(fraud_df, country_df)
    print("Merge complete.")
    print(f"Merged Shape: {fraud_merged.shape}")
    print("Sample countries found:", fraud_merged['country'].value_counts().head())
    
    # Feature Engineering
    print("Adding features...")
    fraud_merged = add_time_features(fraud_merged)
    fraud_merged = add_time_since_signup(fraud_merged)
    fraud_merged = add_frequency_features(fraud_merged)
    
    print(f"Columns after FE: {fraud_merged.columns.tolist()}")
    
    # Check Class Imbalance
    print("Class Distribution:")
    print(fraud_merged['class'].value_counts(normalize=True))
    
    print("--- Verification Checkbox ---")
    # Basic assertions
    assert 'country' in fraud_merged.columns
    assert 'hour_of_day' in fraud_merged.columns
    assert 'user_trans_count' in fraud_merged.columns
    print("All checks passed for Fraud Data.")
    
    # Verify Credit Card Data Load
    print("\n--- Verifying Credit Card Data ---")
    cc_path = 'fraud-detection/data/raw/creditcard.csv'
    cc_df = load_data(cc_path)
    if cc_df is not None:
        print(f"Credit Card Data Shape: {cc_df.shape}")
        print("Class Distribution:")
        print(cc_df['Class'].value_counts(normalize=True))

if __name__ == "__main__":
    verify_pipeline()
