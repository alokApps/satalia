import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
warnings.filterwarnings('ignore')


class SARIMAXWrapper:
    """
    Wrapper for SARIMAX to make it compatible with sklearn-style interface.
    Optimized for faster training on large datasets.
    """
    
    def __init__(self, order=(1, 0, 1), seasonal_order=(0, 0, 0, 0), enforce_stationarity=False, enforce_invertibility=False):
        """
        Initialize SARIMAX wrapper.
        
        Args:
            order: (p, d, q) order of the model (simplified for speed)
            seasonal_order: (P, D, Q, s) seasonal order (disabled for speed)
            enforce_stationarity: Whether to enforce stationarity
            enforce_invertibility: Whether to enforce invertibility
        """
        self.order = order
        self.seasonal_order = seasonal_order
        self.enforce_stationarity = enforce_stationarity
        self.enforce_invertibility = enforce_invertibility
        self.model = None
        self.model_fit = None
        
    def fit(self, X, y):
        """
        Fit SARIMAX model with optimizations for speed.
        
        Args:
            X: Exogenous variables (features)
            y: Target variable
        """
        try:
            # For large datasets, sample for faster training
            max_samples = 10000
            if len(y) > max_samples:
                print(f"    [INFO] Sampling {max_samples} records for SARIMAX (dataset has {len(y)} records)")
                sample_idx = np.random.choice(len(y), max_samples, replace=False)
                sample_idx = np.sort(sample_idx)  # Keep temporal order
                y_sample = y.iloc[sample_idx]
                X_sample = X.iloc[sample_idx]
            else:
                y_sample = y
                X_sample = X
            
            # SARIMAX with simplified order for speed
            self.model = SARIMAX(
                y_sample,
                exog=X_sample,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=self.enforce_stationarity,
                enforce_invertibility=self.enforce_invertibility
            )
            # Faster convergence settings
            self.model_fit = self.model.fit(
                disp=False, 
                maxiter=50,  # Reduced from 100
                method='lbfgs',  # Faster optimization method
                low_memory=True
            )
        except Exception as e:
            # If SARIMAX fails, use even simpler ARIMA
            print(f"    [WARNING] SARIMAX failed, using minimal ARIMA: {str(e)[:80]}")
            try:
                self.order = (1, 0, 0)  # Simplest AR model
                self.seasonal_order = (0, 0, 0, 0)
                
                # Sample even more aggressively
                if len(y) > 5000:
                    sample_idx = np.random.choice(len(y), 5000, replace=False)
                    sample_idx = np.sort(sample_idx)
                    y_sample = y.iloc[sample_idx]
                    X_sample = X.iloc[sample_idx]
                else:
                    y_sample = y
                    X_sample = X
                
                self.model = SARIMAX(
                    y_sample,
                    exog=X_sample,
                    order=self.order,
                    seasonal_order=self.seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False
                )
                self.model_fit = self.model.fit(disp=False, maxiter=30, method='lbfgs')
            except Exception as e2:
                raise Exception(f"SARIMAX failed completely: {str(e2)[:100]}")
        
        return self
    
    def predict(self, X):
        """
        Predict using fitted SARIMAX model.
        
        Args:
            X: Exogenous variables (features)
        
        Returns:
            Predictions
        """
        if self.model_fit is None:
            raise ValueError("Model must be fitted before prediction")
        
        # Get predictions
        predictions = self.model_fit.forecast(steps=len(X), exog=X)
        return predictions.values if hasattr(predictions, 'values') else predictions


class ModelSelector:
    """
    Model selection class to choose the best forecasting model.
    """
    
    def __init__(self, n_splits=3):
        """
        Initialize ModelSelector.
        
        Args:
            n_splits: Number of splits for time series cross-validation
        """
        self.n_splits = n_splits
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.cv_results = {}
        
    def _get_models(self):
        """
        Define candidate models.
        
        Returns:
            Dictionary of model name to model instance
        """
        models = {
            'XGBoost': XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1
            ),
            'RandomForest': RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            ),
            'SARIMAX': SARIMAXWrapper(
                order=(1, 0, 1),  # Simplified: AR(1), no differencing, MA(1)
                seasonal_order=(0, 0, 0, 0),  # No seasonality for speed
                enforce_stationarity=False,
                enforce_invertibility=False
            )
        }
        
        return models
    
    def select_best_model(self, X, y):
        """
        Select the best model using time series cross-validation.
        
        Args:
            X: Features
            y: Target
        
        Returns:
            Best model (trained on full data)
        """
        models = self._get_models()
        tscv = TimeSeriesSplit(n_splits=self.n_splits)
        
        print(f"Evaluating {len(models)} models with {self.n_splits}-fold time series CV...")
        
        for name, model in models.items():
            rmse_scores = []
            mae_scores = []
            
            print(f"  Evaluating {name}...")
            
            for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
                
                try:
                    # Train model
                    model.fit(X_train, y_train)
                    
                    # Predict
                    y_pred = model.predict(X_val)
                    
                    # Calculate metrics
                    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
                    mae = mean_absolute_error(y_val, y_pred)
                    
                    rmse_scores.append(rmse)
                    mae_scores.append(mae)
                    
                except Exception as e:
                    print(f"    [WARNING] Fold {fold+1} failed for {name}: {str(e)[:50]}")
                    # Skip this fold
                    continue
            
            # Average scores (only if we have valid scores)
            if len(rmse_scores) > 0:
                avg_rmse = np.mean(rmse_scores)
                avg_mae = np.mean(mae_scores)
                
                self.cv_results[name] = {
                    'RMSE': avg_rmse,
                    'MAE': avg_mae
                }
                
                print(f"  {name}: RMSE={avg_rmse:.2f}, MAE={avg_mae:.2f}")
            else:
                print(f"  {name}: FAILED (all folds failed)")
                # Assign very high error so it won't be selected
                self.cv_results[name] = {
                    'RMSE': float('inf'),
                    'MAE': float('inf')
                }
        
        # Select best model based on RMSE
        best_name = min(self.cv_results, key=lambda x: self.cv_results[x]['RMSE'])
        self.best_model_name = best_name
        
        print(f"\nBest Model: {best_name}")
        
        # Retrain best model on full data
        self.best_model = self._get_models()[best_name]
        self.best_model.fit(X, y)
        
        return self.best_model
    
    def get_cv_results(self):
        """
        Get cross-validation results.
        
        Returns:
            Dictionary of model results
        """
        return self.cv_results
