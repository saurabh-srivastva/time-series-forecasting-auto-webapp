"""
SARIMA model implementation
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
warnings.filterwarnings('ignore')


class SARIMAModel:
    """SARIMA (Seasonal ARIMA) model"""
    
    def __init__(
        self,
        order: Tuple[int, int, int] = None,
        seasonal_order: Tuple[int, int, int, int] = None,
        seasonal_period: int = 12
    ):
        """
        Initialize SARIMA model
        
        Args:
            order: ARIMA order (p, d, q)
            seasonal_order: Seasonal order (P, D, Q, s)
            seasonal_period: Seasonal period (s)
        """
        self.order = order
        self.seasonal_period = seasonal_period
        self.seasonal_order = seasonal_order
        self.model = None
        self.fitted_model = None
        self.is_trained = False
    
    def _auto_select_order(self, y: np.ndarray) -> Tuple[Tuple[int, int, int], Tuple[int, int, int, int]]:
        """
        Auto-select SARIMA orders using AIC
        
        Args:
            y: Time series data
            
        Returns:
            Best (p, d, q) and (P, D, Q, s) orders
        """
        best_aic = np.inf
        best_order = (1, 0, 1)
        best_seasonal = (1, 0, 1, self.seasonal_period)
        
        # Try different combinations (simplified search)
        p_range = range(0, 2)
        d_range = range(0, 2)
        q_range = range(0, 2)
        
        for p in p_range:
            for d in d_range:
                for q in q_range:
                    for P in [0, 1]:
                        for D in [0, 1]:
                            for Q in [0, 1]:
                                try:
                                    model = SARIMAX(
                                        y,
                                        order=(p, d, q),
                                        seasonal_order=(P, D, Q, self.seasonal_period)
                                    )
                                    fitted = model.fit(disp=False)
                                    
                                    if fitted.aic < best_aic:
                                        best_aic = fitted.aic
                                        best_order = (p, d, q)
                                        best_seasonal = (P, D, Q, self.seasonal_period)
                                except:
                                    continue
        
        return best_order, best_seasonal
    
    def train(self, y: np.ndarray, dates: Optional[pd.Series] = None):
        """
        Train SARIMA model
        
        Args:
            y: Time series data
            dates: Optional datetime index
        """
        if self.order is None or self.seasonal_order is None:
            self.order, self.seasonal_order = self._auto_select_order(y)
        
        if self.seasonal_order is None:
            self.seasonal_order = (1, 0, 1, self.seasonal_period)
        
        self.model = SARIMAX(
            y,
            order=self.order,
            seasonal_order=self.seasonal_order
        )
        self.fitted_model = self.model.fit(disp=False)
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
            'seasonal_order': self.seasonal_order,
            'aic': self.fitted_model.aic,
            'bic': self.fitted_model.bic
        }