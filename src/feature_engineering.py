import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder

def add_time_features(df):
    """
    Add hour_of_day, day_of_week.
    """
    if 'purchase_time' in df.columns:
        df['hour_of_day'] = df['purchase_time'].dt.hour
        df['day_of_week'] = df['purchase_time'].dt.dayofweek
    return df

def add_time_since_signup(df):
    """
    Calculate duration between signup and purchase.
    """
    if 'signup_time' in df.columns and 'purchase_time' in df.columns:
        df['time_since_signup'] = (df['purchase_time'] - df['signup_time']).dt.total_seconds()
    return df

def add_frequency_features(df):
    """
    Add transaction frequency features. 
    Notes: 'velocity' usually means count in last X minutes/hours.
    Without a full time series per user with many transactions, we can just do 
    count per user or count per device.
    """
    # Count of transactions per user
    user_counts = df['user_id'].value_counts().rename('user_trans_count')
    df = df.merge(user_counts, left_on='user_id', right_index=True, how='left')
    
    # Count of transactions per device
    device_counts = df['device_id'].value_counts().rename('device_trans_count')
    df = df.merge(device_counts, left_on='device_id', right_index=True, how='left')
    
    # Count per IP
    ip_counts = df['ip_address'].value_counts().rename('ip_trans_count')
    df = df.merge(ip_counts, left_on='ip_address', right_index=True, how='left')
    
    return df

def scale_features(df, numerical_cols, method='standard'):
    """
    Scale numerical features.
    """
    scaler = StandardScaler() if method == 'standard' else MinMaxScaler()
    df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    return df, scaler


def encode_categorical(df, categorical_cols):
    """
    One-hot encode categorical features.
    """
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    return df

def handle_imbalance(X, y, method='smote', random_state=42):
    """
    Handle class imbalance using SMOTE or Undersampling.
    
    Args:
        X (pd.DataFrame): Features
        y (pd.Series): Target
        method (str): 'smote' or 'undersample'
        random_state (int): Random seed
        
    Returns:
        X_resampled, y_resampled
    """
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    
    if method == 'smote':
        sampler = SMOTE(random_state=random_state)
    elif method == 'undersample':
        sampler = RandomUnderSampler(random_state=random_state)
    else:
        raise ValueError("Method must be 'smote' or 'undersample'")
        
    X_resampled, y_resampled = sampler.fit_resample(X, y)
    return X_resampled, y_resampled
