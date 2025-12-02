import pandas as pd
import joblib
import os
from .processing import preprocess_data
from .model import ModelSelector

def training(train_file_path, model_save_path='model.pkl', n_splits=3):
    """
    Train a time series forecasting model for ad break views.
    
    Args:
        train_file_path: Path to training CSV file
        model_save_path: Path to save the trained model
        n_splits: Number of time series CV splits for model selection
    
    Returns:
        Dictionary containing:
            - model: Trained model
            - cv_results: Cross-validation results
            - best_model_name: Name of the best model
    """
    print("=" * 60)
    print("AD BREAK VIEWS FORECASTING - TRAINING")
    print("=" * 60)
    
    # Load data
    print(f"\nLoading training data from: {train_file_path}")
    df = pd.read_csv(train_file_path)
    print(f"Loaded {len(df)} records")
    
    # Preprocess
    print("\nPreprocessing data...")
    X, y, df_processed = preprocess_data(df, is_train=True)
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Model selection
    print("\n" + "=" * 60)
    print("MODEL SELECTION")
    print("=" * 60)
    selector = ModelSelector(n_splits=n_splits)
    best_model = selector.select_best_model(X, y)
    cv_results = selector.get_cv_results()
    
    # Save model
    print(f"\nSaving model to: {model_save_path}")
    model_data = {
        'model': best_model,
        'model_name': selector.best_model_name,
        'cv_results': cv_results,
        'feature_names': X.columns.tolist()
    }
    joblib.dump(model_data, model_save_path)
    print("Model saved successfully!")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    
    return {
        'model': best_model,
        'cv_results': cv_results,
        'best_model_name': selector.best_model_name
    }
