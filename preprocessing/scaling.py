"""
Feature scaling utilities
"""

import numpy as np
from typing import Optional


class Scaler:
    """Handles feature scaling for machine learning models"""
    
    def __init__(self):
        self.methods = ['none', 'standard', 'minmax', 'robust']
        self.mean_ = None
        self.std_ = None
        self.min_ = None
        self.max_ = None
        self.q1_ = None
        self.q3_ = None
        self.method = None
    
    def fit_transform(self, X: np.ndarray, method: str = 'standard') -> np.ndarray:
        """
        Fit scaler and transform data
        
        Args:
            X: Input features (2D array)
            method: Scaling method
            
        Returns:
            Scaled features
            
        Raises:
            ValueError: If method is not supported
        """
        if method not in self.methods:
            raise ValueError(f"Method '{method}' not supported. Choose from {self.methods}")
        
        self.method = method
        
        if method == 'none':
            return X
        
        X = np.array(X)
        
        if method == 'standard':
            self.mean_ = np.mean(X, axis=0)
            self.std_ = np.std(X, axis=0)
            # Avoid division by zero
            self.std_[self.std_ == 0] = 1.0
            return (X - self.mean_) / self.std_
        
        elif method == 'minmax':
            self.min_ = np.min(X, axis=0)
            self.max_ = np.max(X, axis=0)
            # Avoid division by zero
            range_ = self.max_ - self.min_
            range_[range_ == 0] = 1.0
            return (X - self.min_) / range_
        
        elif method == 'robust':
            self.q1_ = np.percentile(X, 25, axis=0)
            self.q3_ = np.percentile(X, 75, axis=0)
            median_ = np.median(X, axis=0)
            iqr_ = self.q3_ - self.q1_
            # Avoid division by zero
            iqr_[iqr_ == 0] = 1.0
            return (X - median_) / iqr_
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data using fitted scaler
        
        Args:
            X: Input features
            
        Returns:
            Scaled features
            
        Raises:
            ValueError: If scaler has not been fitted
        """
        if self.method is None:
            raise ValueError("Scaler has not been fitted yet")
        
        if self.method == 'none':
            return X
        
        X = np.array(X)
        
        if self.method == 'standard':
            return (X - self.mean_) / self.std_
        
        elif self.method == 'minmax':
            range_ = self.max_ - self.min_
            range_[range_ == 0] = 1.0
            return (X - self.min_) / range_
        
        elif self.method == 'robust':
            median_ = (self.q1_ + self.q3_) / 2
            iqr_ = self.q3_ - self.q1_
            iqr_[iqr_ == 0] = 1.0
            return (X - median_) / iqr_
    
    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Inverse transform scaled data back to original scale
        
        Args:
            X: Scaled features
            
        Returns:
            Original scale features
        """
        if self.method is None or self.method == 'none':
            return X
        
        X = np.array(X)
        
        if self.method == 'standard':
            return (X * self.std_) + self.mean_
        
        elif self.method == 'minmax':
            range_ = self.max_ - self.min_
            return (X * range_) + self.min_
        
        elif self.method == 'robust':
            median_ = (self.q1_ + self.q3_) / 2
            iqr_ = self.q3_ - self.q1_
            return (X * iqr_) + median_