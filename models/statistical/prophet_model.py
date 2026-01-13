"""
Prophet model implementation
"""

import numpy as np
import pandas as pd
from typing import Optional
from prophet import Prophet
import warnings
warnings.filterwarnings('ignore')


class ProphetModel:
    """Facebook Prophet model for time series forecasting"""
    
    def __init__(
        self,
        yearly_seasonality: bool = True,
        weekly_seasonality: bool = True,
        daily_seasonality: bool = False
    ):
        """
        Initialize Prophet model
        
        Args:
            yearly_seasonality: Enable yearly seasonality
            weekly_seasonality: Enable weekly seasonality
            daily_seasonality: Enable daily seasonality
        """
        self.model = Prophet(
            yearly_seasonality=yearly_seasonality,
            weekly_seasonality=weekly_seasonality,
            daily_seasonality=daily_seasonality
        )
        self.is_trained = False
        self.dates = None
    
    def train(self, y: np.ndarray, dates: pd.Series):
        """
        Train Prophet model
        
        Args:
            y: Time series data
            dates: Datetime index (required for Prophet)
            
        Raises:
            ValueError: If dates is None
        """
        if dates is None:
            raise ValueError("Prophet requires datetime index")
        
        # Prepare data in Prophet format
        df = pd.DataFrame({
            'ds': pd.to_datetime(dates),
            'y': y
        })
        
        self.model.fit(df)
        self.is_trained = True
        self.dates = dates
    
    def predict(self, steps: int) -> np.ndarray:
        """
        Generate forecast
        
        Args:
            steps: Number of steps to forecast
            
        Returns:
            Forecasted values
            
        Raises:
            ValueError: If model is not trained
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        # Create future dataframe
        last_date = pd.to_datetime(self.dates.iloc[-1])
        future_dates = pd.date_range(
            start=last_date,
            periods=steps + 1,
            freq='D'
        )[1:]
        
        future_df = pd.DataFrame({'ds': future_dates})
        
        # Make predictions
        forecast = self.model.predict(future_df)
        
        return forecast['yhat'].values
    
    def get_params(self) -> dict:
        """Get model parameters"""
        if not self.is_trained:
            return {}
        
        return {
            'yearly_seasonality': self.model.yearly_seasonality,
            'weekly_seasonality': self.model.weekly_seasonality,
            'daily_seasonality': self.model.daily_seasonality
        }