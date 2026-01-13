"""
Time series cross-validation utilities
"""

import numpy as np
import pandas as pd
from typing import List, Tuple


class TimeSeriesCV:
    """Time series cross-validation with walk-forward strategy"""
    
    def __init__(
        self,
        n_splits: int = 5,
        test_size: int = None
    ):
        """
        Initialize time series cross-validation
        
        Args:
            n_splits: Number of splits
            test_size: Size of test set (if None, calculated from n_splits)
        """
        self.n_splits = n_splits
        self.test_size = test_size
    
    def split(
        self,
        X: np.ndarray,
        y: np.ndarray = None
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate train/test splits
        
        Args:
            X: Feature matrix
            y: Target values (optional)
            
        Returns:
            List of (train_indices, test_indices) tuples
        """
        n_samples = len(X)
        
        if self.test_size is None:
            self.test_size = n_samples // (self.n_splits + 1)
        
        splits = []
        
        for i in range(self.n_splits):
            test_start = n_samples - self.test_size * (self.n_splits - i)
            test_end = test_start + self.test_size
            
            if test_end > n_samples:
                test_end = n_samples
            
            train_indices = np.arange(0, test_start)
            test_indices = np.arange(test_start, test_end)
            
            if len(train_indices) > 0 and len(test_indices) > 0:
                splits.append((train_indices, test_indices))
        
        return splits
    
    def walk_forward_validation(
        self,
        model,
        X: np.ndarray,
        y: np.ndarray,
        metric_func
    ) -> List[float]:
        """
        Perform walk-forward validation
        
        Args:
            model: Model instance with train() and predict() methods
            X: Feature matrix
            y: Target values
            metric_func: Function to calculate metric
            
        Returns:
            List of metric scores for each split
        """
        scores = []
        
        splits = self.split(X, y)
        
        for train_idx, test_idx in splits:
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Train model
            model.train(X_train, y_train)
            
            # Predict
            y_pred = model.predict(X_test)
            
            # Calculate metric
            score = metric_func(y_test, y_pred)
            scores.append(score)
        
        return scores
    
    def expanding_window_split(
        self,
        X: np.ndarray,
        min_train_size: int = None
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate expanding window splits
        
        Args:
            X: Feature matrix
            min_train_size: Minimum training size
            
        Returns:
            List of (train_indices, test_indices) tuples
        """
        n_samples = len(X)
        
        if min_train_size is None:
            min_train_size = n_samples // 2
        
        if self.test_size is None:
            self.test_size = (n_samples - min_train_size) // self.n_splits
        
        splits = []
        
        for i in range(self.n_splits):
            train_end = min_train_size + i * self.test_size
            test_start = train_end
            test_end = test_start + self.test_size
            
            if test_end > n_samples:
                test_end = n_samples
            
            train_indices = np.arange(0, train_end)
            test_indices = np.arange(test_start, test_end)
            
            if len(train_indices) > 0 and len(test_indices) > 0:
                splits.append((train_indices, test_indices))
        
        return splits