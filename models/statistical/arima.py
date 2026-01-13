"""
ARIMA model implementation
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
from statsmodels.tsa.arima.model import ARIMA as StatsARIMA
import warnings
warnings.filterwarnings('ignore')


class ARIMAModel:
    """ARIMA (AutoRegressive Integrated Moving Average) model"""
    
    def __init__(self, order: Tuple[int, int, int] = None):
        """
        Initialize ARIMA model
        
        Args:
            order: ARIMA order (p, d, q). If None, auto-selected
        """
        self.order = order
        self.model = None
        self.fitted_model = None
        self.is_trained = False
    
    def _auto_select_order(self, y: np.ndarray) -> Tuple[int, int, int]:
        """
        Auto-select ARIMA order using AIC
        
        Args:
            y: Time series data
            
        Returns:
            Best (p, d, q) order
        """
        best_aic = np.inf
        best_order = (1, 0, 1)
        
        # Try different combinations
        p_range = range(0, 3)
        d_range = range(0, 2)
        q_range = range(0, 3)
        
        for p in p_range:
            for d in d_range:
                for q in q_range:
                    try:
                        model = StatsARIMA(y, order=(p, d, q))
                        fitted = model.fit()
                        
                        if fitted.aic < best_aic:
                            best_aic = fitted.aic
                            best_order = (p, d, q)
                    except:
                        continue
        
        return best_order
    
    def train(self, y: np.ndarray, dates: Optional[pd.Series] = None):
        """
        Train ARIMA model
        
        Args:
            y: Time series data (1D array)
            dates: Optional datetime index
        """
        if self.order is None:
            self.order = self._auto_select_order(y)
        
        self.model = StatsARIMA(y, order=self.order)
        self.fitted_model = self.model.fit()
        self.is_trained = True
    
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
        
        forecast = self.fitted_model.forecast(steps=steps)
        return np.array(forecast)
    
    def get_params(self) -> dict:
        """Get model parameters"""
        if not self.is_trained:
            return {}
        
        return {
            'order': self.order,
            'aic': self.fitted_model.aic,
            'bic': self.fitted_model.bic
        }