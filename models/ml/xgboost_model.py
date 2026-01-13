"""
XGBoost model for time series
"""

import numpy as np
from xgboost import XGBRegressor


class XGBoostModel:
    """XGBoost Regressor wrapper"""
    
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        random_state: int = 42
    ):
        """
        Initialize XGBoost model
        
        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Learning rate
            random_state: Random seed
        """
        self.model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            n_jobs=-1
        )
        self.is_trained = False
    
    def train(self, X: np.ndarray, y: np.ndarray):
        """
        Train XGBoost model
        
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
            'n_estimators': self.model.n_estimators,
            'max_depth': self.model.max_depth,
            'learning_rate': self.model.learning_rate,
            'n_features': self.model.n_features_in_,
            'feature_importances': self.model.feature_importances_.tolist()
        }