"""
Missing value handling utilities
"""

import pandas as pd
import numpy as np
from typing import Optional


class MissingValueHandler:
    """Handles missing values in time series data"""
    
    def __init__(self):
        self.methods = ['drop', 'forward_fill', 'backward_fill', 'interpolate', 'mean', 'median']
    
    def handle_missing(
        self,
        df: pd.DataFrame,
        method: str = 'forward_fill',
        columns: Optional[list] = None
    ) -> pd.DataFrame:
        """
        Handle missing values using specified method
        
        Args:
            df: Input DataFrame
            method: Method to handle missing values
            columns: Specific columns to process (None = all)
            
        Returns:
            DataFrame with missing values handled
            
        Raises:
            ValueError: If method is not supported
        """
        if method not in self.methods:
            raise ValueError(f"Method '{method}' not supported. Choose from {self.methods}")
        
        df_copy = df.copy()
        cols = columns if columns else df_copy.columns.tolist()
        
        if method == 'drop':
            df_copy = df_copy.dropna(subset=cols)
        
        elif method == 'forward_fill':
            df_copy[cols] = df_copy[cols].fillna(method='ffill')
            # Fill remaining NaNs at the beginning with backward fill
            df_copy[cols] = df_copy[cols].fillna(method='bfill')
        
        elif method == 'backward_fill':
            df_copy[cols] = df_copy[cols].fillna(method='bfill')
            # Fill remaining NaNs at the end with forward fill
            df_copy[cols] = df_copy[cols].fillna(method='ffill')
        
        elif method == 'interpolate':
            df_copy[cols] = df_copy[cols].interpolate(method='linear')
            # Fill remaining edge NaNs
            df_copy[cols] = df_copy[cols].fillna(method='ffill').fillna(method='bfill')
        
        elif method == 'mean':
            for col in cols:
                if pd.api.types.is_numeric_dtype(df_copy[col]):
                    df_copy[col] = df_copy[col].fillna(df_copy[col].mean())
        
        elif method == 'median':
            for col in cols:
                if pd.api.types.is_numeric_dtype(df_copy[col]):
                    df_copy[col] = df_copy[col].fillna(df_copy[col].median())
        
        return df_copy
    
    def detect_missing(self, df: pd.DataFrame) -> dict:
        """
        Detect missing values in DataFrame
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary with missing value statistics
        """
        missing_counts = df.isnull().sum()
        missing_percentages = (missing_counts / len(df)) * 100
        
        return {
            'total_missing': missing_counts.sum(),
            'missing_by_column': missing_counts.to_dict(),
            'percentage_by_column': missing_percentages.to_dict()
        }