"""
Linear Regression model for time series
"""

import numpy as np
from sklearn.linear_model import LinearRegression as SklearnLR


class LinearRegressionModel:
    """Linear Regression model wrapper"""
    
    def __init__(self):
        """Initialize Linear Regression model"""
        self.model = SklearnLR()
        self.is_trained = False
    
    def train(self, X: np.ndarray, y: np.ndarray):
        """
        Train Linear Regression model
        
        Args:
            X: Feature matrix (2D array)
            y: Target values (1D array)
        """
        self.model.fit(X, y)
        self.is_trained = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Generate predictions
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted values
            
        Raises:
            ValueError: If model is not trained
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        return self.model.predict(X)
    
    def get_params(self) -> dict:
        """Get model parameters"""
        if not self.is_trained:
            return {}
        
        return {
            'coefficients': self.model.coef_.tolist(),
            'intercept': float(self.model.intercept_),
            'n_features': len(self.model.coef_)
        }