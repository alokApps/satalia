import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def preprocess_data(df, is_train=True):
    """
    Preprocess the ad break data.
    
    Args:
        df: Input DataFrame
        is_train: Whether this is training data (has VIEWS column)
    
    Returns:
        X: Features DataFrame
        y: Target Series (if is_train=True)
        df_processed: Full processed DataFrame
    """
    df = df.copy()
    
    # Convert datetime
    df['BREAKDATETIMEISO'] = pd.to_datetime(df['BREAKDATETIMEISO'])
    
    # Extract time-based features
    df['hour'] = df['BREAKDATETIMEISO'].dt.hour
    df['dayofweek'] = df['BREAKDATETIMEISO'].dt.dayofweek
    df['day'] = df['BREAKDATETIMEISO'].dt.day
    df['month'] = df['BREAKDATETIMEISO'].dt.month
    df['year'] = df['BREAKDATETIMEISO'].dt.year
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    df['quarter'] = df['BREAKDATETIMEISO'].dt.quarter
    
    # Handle HOLIDAYNAME - fill NaN with 'None'
    df['HOLIDAYNAME'] = df['HOLIDAYNAME'].fillna('None')
    df['is_holiday'] = (df['HOLIDAYNAME'] != 'None').astype(int)
    
    # Handle PRODUCTIONYEAR - fill NaN with median
    if df['PRODUCTIONYEAR'].isnull().sum() > 0:
        median_year = df['PRODUCTIONYEAR'].median()
        df['PRODUCTIONYEAR'] = df['PRODUCTIONYEAR'].fillna(median_year)
    
    # Create program age feature
    df['program_age'] = df['year'] - df['PRODUCTIONYEAR']
    
    # Encode categorical variables
    categorical_cols = ['POSITIONINPROGRAMME', 'TYPE', 'GENRE', 'HOLIDAYNAME']
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
    
    # Feature columns
    feature_cols = [
        'BREAKDURATION', 'hour', 'dayofweek', 'day', 'month', 'year',
        'is_weekend', 'quarter', 'is_holiday', 'program_age',
        'POSITIONINPROGRAMME_encoded', 'TYPE_encoded', 'GENRE_encoded',
        'HOLIDAYNAME_encoded'
    ]
    
    X = df[feature_cols]
    
    if is_train:
        y = df['VIEWS']
        return X, y, df
    else:
        return X, None, df


def create_time_series_features(df):
    """
    Create additional time series features like lags and rolling statistics.
    
    Args:
        df: DataFrame with BREAKDATETIMEISO and VIEWS columns
    
    Returns:
        DataFrame with additional features
    """
    df = df.copy()
    df = df.sort_values('BREAKDATETIMEISO')
    
    # Lag features (if enough data)
    if len(df) > 24:
        df['views_lag_1'] = df['VIEWS'].shift(1)
        df['views_lag_24'] = df['VIEWS'].shift(24)
        df['views_lag_168'] = df['VIEWS'].shift(168)  # 1 week (approx)
    
    # Rolling statistics
    if len(df) > 24:
        df['views_rolling_mean_24'] = df['VIEWS'].rolling(window=24, min_periods=1).mean()
        df['views_rolling_std_24'] = df['VIEWS'].rolling(window=24, min_periods=1).std()
    
    return df
