"""
Forecasting utilities
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional


class Forecaster:
    """Generate forecasts and prediction intervals"""
    
    def generate_forecast(
        self,
        model,
        steps: int,
        X_future: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Generate forecast using trained model
        
        Args:
            model: Trained model
            steps: Number of steps to forecast
            X_future: Future features (for ML models)
            
        Returns:
            Forecasted values
        """
        if X_future is not None:
            return model.predict(X_future)
        else:
            return model.predict(steps)
    
    def calculate_prediction_intervals(
        self,
        forecast: np.ndarray,
        residuals: np.ndarray,
        confidence: float = 0.95
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate prediction intervals
        
        Args:
            forecast: Forecasted values
            residuals: Historical residuals
            confidence: Confidence level
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        std = np.std(residuals)
        
        # Z-score for confidence level
        if confidence == 0.95:
            z = 1.96
        elif confidence == 0.99:
            z = 2.576
        elif confidence == 0.90:
            z = 1.645
        else:
            z = 1.96
        
        margin = z * std
        
        lower_bound = forecast - margin
        upper_bound = forecast + margin
        
        return lower_bound, upper_bound
    
    def generate_forecast_dataframe(
        self,
        dates: pd.Series,
        forecast: np.ndarray,
        lower_bound: Optional[np.ndarray] = None,
        upper_bound: Optional[np.ndarray] = None
    ) -> pd.DataFrame:
        """
        Create forecast dataframe
        
        Args:
            dates: Forecast dates
            forecast: Forecasted values
            lower_bound: Lower prediction interval
            upper_bound: Upper prediction interval
            
        Returns:
            Forecast DataFrame
        """
        df = pd.DataFrame({
            'date': dates,
            'forecast': forecast
        })
        
        if lower_bound is not None:
            df['lower_bound'] = lower_bound
        
        if upper_bound is not None:
            df['upper_bound'] = upper_bound
        
        return df
    
    def recursive_forecast(
        self,
        model,
        X_last: np.ndarray,
        steps: int,
        feature_updater
    ) -> np.ndarray:
        """
        Generate recursive multi-step forecast for ML models
        
        Args:
            model: Trained ML model
            X_last: Last known feature vector
            steps: Number of steps to forecast
            feature_updater: Function to update features with new prediction
            
        Returns:
            Forecasted values
        """
        forecasts = []
        X_current = X_last.copy()
        
        for _ in range(steps):
            # Predict next value
            pred = model.predict(X_current.reshape(1, -1))[0]
            forecasts.append(pred)
            
            # Update features for next prediction
            X_current = feature_updater(X_current, pred)
        
        return np.array(forecasts)