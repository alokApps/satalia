"""
Metrics calculation utilities
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, Tuple


def calculate_regression_metrics(y_true: np.ndarray, 
                                 y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate comprehensive regression metrics
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
        
    Returns:
        Dictionary with metrics
    """
    metrics = {
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAE': mean_absolute_error(y_true, y_pred),
        'R2': r2_score(y_true, y_pred),
        'MAPE': calculate_mape(y_true, y_pred),
        'Mean_Error': np.mean(y_pred - y_true),
        'Std_Error': np.std(y_pred - y_true)
    }
    
    return metrics


def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Absolute Percentage Error
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
        
    Returns:
        MAPE value
    """
    # Avoid division by zero
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def calculate_residuals(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Calculate residuals (errors)
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
        
    Returns:
        Array of residuals
    """
    return y_true - y_pred


def calculate_percentage_errors(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Calculate percentage errors
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
        
    Returns:
        Array of percentage errors
    """
    mask = y_true != 0
    pe = np.zeros_like(y_true, dtype=float)
    pe[mask] = ((y_pred[mask] - y_true[mask]) / y_true[mask]) * 100
    return pe


def calculate_metrics_by_segment(df: pd.DataFrame,
                                 segment_col: str,
                                 actual_col: str = 'actual',
                                 predicted_col: str = 'predicted') -> pd.DataFrame:
    """
    Calculate metrics for each segment
    
    Args:
        df: DataFrame with actual and predicted values
        segment_col: Column to segment by
        actual_col: Column name for actual values
        predicted_col: Column name for predicted values
        
    Returns:
        DataFrame with metrics by segment
    """
    results = []
    
    for segment in df[segment_col].unique():
        segment_df = df[df[segment_col] == segment]
        
        if len(segment_df) > 0:
            metrics = calculate_regression_metrics(
                segment_df[actual_col].values,
                segment_df[predicted_col].values
            )
            metrics['segment'] = segment
            metrics['count'] = len(segment_df)
            results.append(metrics)
    
    return pd.DataFrame(results)


def calculate_confidence_interval(values: np.ndarray, 
                                  confidence: float = 0.95) -> Tuple[float, float]:
    """
    Calculate confidence interval
    
    Args:
        values: Array of values
        confidence: Confidence level (default 0.95 for 95%)
        
    Returns:
        Tuple of (lower_bound, upper_bound)
    """
    mean = np.mean(values)
    std = np.std(values)
    n = len(values)
    
    # Using normal approximation
    z_score = 1.96 if confidence == 0.95 else 2.576  # 95% or 99%
    margin = z_score * (std / np.sqrt(n))
    
    return (mean - margin, mean + margin)


def calculate_feature_statistics(df: pd.DataFrame, feature_col: str) -> Dict:
    """
    Calculate comprehensive statistics for a feature
    
    Args:
        df: Input dataframe
        feature_col: Column to analyze
        
    Returns:
        Dictionary with statistics
    """
    stats = {
        'count': len(df[feature_col]),
        'mean': df[feature_col].mean(),
        'median': df[feature_col].median(),
        'std': df[feature_col].std(),
        'min': df[feature_col].min(),
        'max': df[feature_col].max(),
        'q25': df[feature_col].quantile(0.25),
        'q75': df[feature_col].quantile(0.75),
        'missing': df[feature_col].isnull().sum(),
        'missing_pct': (df[feature_col].isnull().sum() / len(df)) * 100
    }
    
    return stats
