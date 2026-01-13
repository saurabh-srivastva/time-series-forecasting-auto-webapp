"""
Rolling window feature generation
"""

import pandas as pd
from typing import List


class RollingFeatureExtractor:
    """Creates rolling window features for time series"""
    
    def create_rolling_features(
        self,
        df: pd.DataFrame,
        target_col: str,
        window_sizes: List[int] = None,
        functions: List[str] = None
    ) -> pd.DataFrame:
        """
        Create rolling window features
        
        Args:
            df: Input DataFrame
            target_col: Name of target column
            window_sizes: List of window sizes
            functions: List of aggregation functions
            
        Returns:
            DataFrame with rolling features
        """
        if window_sizes is None:
            window_sizes = [3, 7, 14]
        
        if functions is None:
            functions = ['mean', 'std']
        
        df_copy = df.copy()
        
        for window in window_sizes:
            for func in functions:
                col_name = f'{target_col}_rolling_{func}_{window}'
                
                if func == 'mean':
                    df_copy[col_name] = df_copy[target_col].rolling(window=window).mean()
                elif func == 'std':
                    df_copy[col_name] = df_copy[target_col].rolling(window=window).std()
                elif func == 'min':
                    df_copy[col_name] = df_copy[target_col].rolling(window=window).min()
                elif func == 'max':
                    df_copy[col_name] = df_copy[target_col].rolling(window=window).max()
                elif func == 'median':
                    df_copy[col_name] = df_copy[target_col].rolling(window=window).median()
        
        return df_copy
    
    def create_expanding_features(
        self,
        df: pd.DataFrame,
        target_col: str,
        functions: List[str] = None
    ) -> pd.DataFrame:
        """
        Create expanding window features
        
        Args:
            df: Input DataFrame
            target_col: Name of target column
            functions: List of aggregation functions
            
        Returns:
            DataFrame with expanding features
        """
        if functions is None:
            functions = ['mean', 'std']
        
        df_copy = df.copy()
        
        for func in functions:
            col_name = f'{target_col}_expanding_{func}'
            
            if func == 'mean':
                df_copy[col_name] = df_copy[target_col].expanding().mean()
            elif func == 'std':
                df_copy[col_name] = df_copy[target_col].expanding().std()
            elif func == 'min':
                df_copy[col_name] = df_copy[target_col].expanding().min()
            elif func == 'max':
                df_copy[col_name] = df_copy[target_col].expanding().max()
        
        return df_copy
    
    def create_ewm_features(
        self,
        df: pd.DataFrame,
        target_col: str,
        spans: List[int] = None
    ) -> pd.DataFrame:
        """
        Create exponentially weighted moving average features
        
        Args:
            df: Input DataFrame
            target_col: Name of target column
            spans: List of span values for EWM
            
        Returns:
            DataFrame with EWM features
        """
        if spans is None:
            spans = [3, 7, 14]
        
        df_copy = df.copy()
        
        for span in spans:
            df_copy[f'{target_col}_ewm_{span}'] = df_copy[target_col].ewm(span=span).mean()
        
        return df_copy