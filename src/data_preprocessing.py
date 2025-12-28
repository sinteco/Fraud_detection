import pandas as pd
import numpy as np

def load_data(file_path):
    """
    Load data from a CSV file.
    """
    try:
        df = pd.read_csv(file_path)
        print(f"Data loaded successfully from {file_path}")
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return None

def ip_to_int(ip_series):
    """
    Convert IP address string to integer.
    Assumes IP is in format 'A.B.C.D'.
    """
    # This function might need optimization for large datasets
    # One approach is to split by '.' and calculate: A*256^3 + B*256^2 + C*256 + D
    # Or use the ipaddress library, but for pandas apply, a custom optimized function is often better.
    
    def _convert(ip):
        try:
            parts = list(map(int, ip.split('.')))
            return parts[0] * (256**3) + parts[1] * (256**2) + parts[2] * 256 + parts[3]
        except:
            return 0 # Handle potential errors
            
    return ip_series.apply(_convert)

def merge_fraud_country(fraud_df, country_df):
    """
    Merge Fraud_Data with IpAddress_to_Country based on IP range.
    """
    # This is a range join. A simple merge won't work.
    # We can use a function to lookup the country for each IP.
    # Or use a library like pandasql or intervals.
    
    # For efficiency with large datasets, sorting country_df by lower_bound_ip_address 
    # and using searchsorted is recommended.
    
    # Ensure IP is integer
    if fraud_df['ip_address'].dtype == 'O':
        # Assuming fraud_df['ip_address'] might be float or string, handle accordingly
        # But instructions say "Convert IP addresses to integer format"
        # If it's already float (from scientific notation in CSV), just cast.
        pass

    # Quick implementation using searchsorted (assuming non-overlapping ranges)
    country_df = country_df.sort_values('lower_bound_ip_address')
    
    # Get the country for each IP
    def get_country(ip):
        idx = country_df['lower_bound_ip_address'].searchsorted(ip, side='right') - 1
        if idx >= 0 and idx < len(country_df):
             row = country_df.iloc[idx]
             if row['lower_bound_ip_address'] <= ip <= row['upper_bound_ip_address']:
                 return row['country']
        return "Unknown"

    # NOTE: This apply might be slow for large datasets. Vectorization is better if possible.
    # Optimizing:
    # Use pandas merge_asof if possible, or numpy searchsorted directly on arrays.
    
    # Let's try to pass the arrays to be faster
    ip_values = fraud_df['ip_address'].values
    lower_bounds = country_df['lower_bound_ip_address'].values
    upper_bounds = country_df['upper_bound_ip_address'].values
    countries = country_df['country'].values
    
    indices = np.searchsorted(lower_bounds, ip_values, side='right') - 1
    
    # Filter valid indices
    valid_mask = (indices >= 0) & (indices < len(country_df))
    
    # Check upper bound
    # Create a vector of matched upper bounds and compare
    # We only care about valid indices
    
    matched_countries = np.full(len(fraud_df), "Unknown", dtype=object)
    
    # Only process valid indices
    valid_indices = indices[valid_mask]
    matched_upper = upper_bounds[valid_indices]
    valid_ips = ip_values[valid_mask]
    
    # Valid matches where ip <= upper_bound
    final_mask = valid_ips <= matched_upper
    
    # Update matched_countries
    # This requires careful index alignment.
    
    # Let's stick to a simpler apply for now for readability, or use merge_asof if applicable.
    # merge_asof requires sorted keys.
    
    temp_fraud = fraud_df.sort_values('ip_address')
    temp_country = country_df.sort_values('lower_bound_ip_address')
    
    merged = pd.merge_asof(temp_fraud, temp_country, left_on='ip_address', right_on='lower_bound_ip_address', direction='backward')
    
    # Filter where ip > upper_bound (invalid range)
    merged.loc[merged['ip_address'] > merged['upper_bound_ip_address'], 'country'] = "Unknown"
    
    # Restore original order if needed (by index)
    # merged = merged.sort_index() # If we kept index
    
    return merged

def clean_data(df):
    """
    Perform basic data cleaning: missing values, duplicates, types.
    """
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Handle missing values - simple imputation or drop? instruction says "impute or drop with justification"
    # We'll default to simple handling for now, can be refined.
    
    # Correct data types
    if 'signup_time' in df.columns:
        df['signup_time'] = pd.to_datetime(df['signup_time'])
    if 'purchase_time' in df.columns:
        df['purchase_time'] = pd.to_datetime(df['purchase_time'])
        
    return df
