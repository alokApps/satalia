"""
Data loading utilities for Streamlit dashboard
"""
import streamlit as st
import pandas as pd
import os
from typing import Optional, Tuple


@st.cache_data
def load_training_data(file_path: str = 'training_data.csv') -> pd.DataFrame:
    """
    Load training data with caching
    
    Args:
        file_path: Path to training CSV file
        
    Returns:
        DataFrame with training data
    """
    if not os.path.exists(file_path):
        st.error(f"Training data file not found: {file_path}")
        return pd.DataFrame()
    
    df = pd.read_csv(file_path)
    df['BREAKDATETIMEISO'] = pd.to_datetime(df['BREAKDATETIMEISO'])
    return df


@st.cache_data
def load_testing_data(file_path: str = 'testing_data.csv') -> pd.DataFrame:
    """
    Load testing data with caching
    
    Args:
        file_path: Path to testing CSV file
        
    Returns:
        DataFrame with testing data
    """
    if not os.path.exists(file_path):
        st.error(f"Testing data file not found: {file_path}")
        return pd.DataFrame()
    
    df = pd.read_csv(file_path)
    df['BREAKDATETIMEISO'] = pd.to_datetime(df['BREAKDATETIMEISO'])
    return df


@st.cache_data
def load_predictions(file_path: str = 'predictions.csv') -> pd.DataFrame:
    """
    Load predictions with caching
    
    Args:
        file_path: Path to predictions CSV file
        
    Returns:
        DataFrame with predictions
    """
    if not os.path.exists(file_path):
        st.warning(f"Predictions file not found: {file_path}")
        return pd.DataFrame()
    
    df = pd.read_csv(file_path)
    df['BREAKDATETIMEISO'] = pd.to_datetime(df['BREAKDATETIMEISO'])
    return df


def get_data_summary(df: pd.DataFrame) -> dict:
    """
    Get summary statistics for a dataframe
    
    Args:
        df: Input dataframe
        
    Returns:
        Dictionary with summary statistics
    """
    if df.empty:
        return {}
    
    summary = {
        'total_records': len(df),
        'date_range': (df['BREAKDATETIMEISO'].min(), df['BREAKDATETIMEISO'].max()),
        'unique_genres': df['GENRE'].nunique() if 'GENRE' in df.columns else 0,
        'unique_types': df['TYPE'].nunique() if 'TYPE' in df.columns else 0,
    }
    
    if 'VIEWS' in df.columns:
        summary.update({
            'mean_views': df['VIEWS'].mean(),
            'median_views': df['VIEWS'].median(),
            'min_views': df['VIEWS'].min(),
            'max_views': df['VIEWS'].max(),
            'std_views': df['VIEWS'].std(),
        })
    
    return summary


def filter_data(df: pd.DataFrame, 
                genre: Optional[list] = None,
                program_type: Optional[list] = None,
                date_range: Optional[Tuple] = None,
                position: Optional[list] = None) -> pd.DataFrame:
    """
    Filter dataframe based on various criteria
    
    Args:
        df: Input dataframe
        genre: List of genres to filter
        program_type: List of program types to filter
        date_range: Tuple of (start_date, end_date)
        position: List of positions to filter
        
    Returns:
        Filtered dataframe
    """
    filtered_df = df.copy()
    
    if genre and 'GENRE' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['GENRE'].isin(genre)]
    
    if program_type and 'TYPE' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['TYPE'].isin(program_type)]
    
    if date_range and 'BREAKDATETIMEISO' in filtered_df.columns:
        start_date, end_date = date_range
        filtered_df = filtered_df[
            (filtered_df['BREAKDATETIMEISO'] >= pd.to_datetime(start_date)) &
            (filtered_df['BREAKDATETIMEISO'] <= pd.to_datetime(end_date))
        ]
    
    if position and 'POSITIONINPROGRAMME' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['POSITIONINPROGRAMME'].isin(position)]
    
    return filtered_df


def prepare_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add time-based features to dataframe
    
    Args:
        df: Input dataframe with BREAKDATETIMEISO column
        
    Returns:
        DataFrame with additional time features
    """
    df = df.copy()
    
    if 'BREAKDATETIMEISO' in df.columns:
        df['hour'] = df['BREAKDATETIMEISO'].dt.hour
        df['dayofweek'] = df['BREAKDATETIMEISO'].dt.dayofweek
        df['day_name'] = df['BREAKDATETIMEISO'].dt.day_name()
        df['month'] = df['BREAKDATETIMEISO'].dt.month
        df['month_name'] = df['BREAKDATETIMEISO'].dt.month_name()
        df['year'] = df['BREAKDATETIMEISO'].dt.year
        df['quarter'] = df['BREAKDATETIMEISO'].dt.quarter
        df['is_weekend'] = df['dayofweek'].isin([5, 6])
        df['date'] = df['BREAKDATETIMEISO'].dt.date
    
    return df
