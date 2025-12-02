import pandas as pd
import joblib
import os
from .processing import preprocess_data

def inference(model_path, input_file_path, output_file_path='predictions.csv'):
    """
    Generate predictions for ad break views.
    
    Args:
        model_path: Path to the saved model file
        input_file_path: Path to input CSV file (without VIEWS column)
        output_file_path: Path to save predictions CSV
    
    Returns:
        DataFrame with predictions
    """
    print("=" * 60)
    print("AD BREAK VIEWS FORECASTING - INFERENCE")
    print("=" * 60)
    
    # Load model
    print(f"\nLoading model from: {model_path}")
    model_data = joblib.load(model_path)
    model = model_data['model']
    model_name = model_data['model_name']
    feature_names = model_data['feature_names']
    print(f"Model loaded: {model_name}")
    
    # Load input data
    print(f"\nLoading input data from: {input_file_path}")
    df = pd.read_csv(input_file_path)
    print(f"Loaded {len(df)} records")
    
    # Preprocess
    print("\nPreprocessing data...")
    X, _, df_processed = preprocess_data(df, is_train=False)
    print(f"Features shape: {X.shape}")
    
    # Ensure feature order matches training
    X = X[feature_names]
    
    # Predict
    print("\nGenerating predictions...")
    predictions = model.predict(X)
    
    # Add predictions to original dataframe
    df['VIEWS'] = predictions
    
    # Save predictions
    print(f"\nSaving predictions to: {output_file_path}")
    df.to_csv(output_file_path, index=False)
    print("Predictions saved successfully!")
    
    print("\n" + "=" * 60)
    print("INFERENCE COMPLETE")
    print("=" * 60)
    print(f"\nPrediction Statistics:")
    print(f"  Mean Views: {predictions.mean():.2f}")
    print(f"  Median Views: {pd.Series(predictions).median():.2f}")
    print(f"  Min Views: {predictions.min():.2f}")
    print(f"  Max Views: {predictions.max():.2f}")
    
    return df
