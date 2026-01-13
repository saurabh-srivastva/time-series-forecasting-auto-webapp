"""
Evaluation metrics for time series forecasting
"""

import numpy as np
from typing import Dict


class MetricsCalculator:
    """Calculate evaluation metrics for forecasts"""
    
    def mae(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Mean Absolute Error
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            
        Returns:
            MAE score
        """
        return np.mean(np.abs(y_true - y_pred))
    
    def rmse(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Root Mean Squared Error
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            
        Returns:
            RMSE score
        """
        return np.sqrt(np.mean((y_true - y_pred) ** 2))
    
    def mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Mean Absolute Percentage Error
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            
        Returns:
            MAPE score (in percentage)
        """
        # Avoid division by zero
        mask = y_true != 0
        if not mask.any():
            return 0.0
        
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    def mse(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Mean Squared Error
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            
        Returns:
            MSE score
        """
        return np.mean((y_true - y_pred) ** 2)
    
    def r2_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        R-squared score
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            
        Returns:
            R² score
        """
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        
        if ss_tot == 0:
            return 0.0
        
        return 1 - (ss_res / ss_tot)
    
    def calculate_all_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate all metrics
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            
        Returns:
            Dictionary with all metrics
        """
        return {
            'mae': self.mae(y_true, y_pred),
            'rmse': self.rmse(y_true, y_pred),
            'mape': self.mape(y_true, y_pred),
            'mse': self.mse(y_true, y_pred),
            'r2': self.r2_score(y_true, y_pred)
        }