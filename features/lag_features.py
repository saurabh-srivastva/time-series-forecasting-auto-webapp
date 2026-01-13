"""
Lag feature generation
"""

import pandas as pd
from typing import List


class LagFeatureExtractor:
    """Creates lag features for time series forecasting"""
    
    def create_lag_features(
        self,
        df: pd.DataFrame,
        target_col: str,
        n_lags: int = 7,
        lag_list: List[int] = None
    ) -> pd.DataFrame:
        """
        Create lag features
        
        Args:
            df: Input DataFrame
            target_col: Name of target column
            n_lags: Number of consecutive lags to create
            lag_list: Specific lags to create (overrides n_lags)
            
        Returns:
            DataFrame with lag features added
        """
        df_copy = df.copy()
        
        if lag_list is None:
            lag_list = list(range(1, n_lags + 1))
        
        for lag in lag_list:
            df_copy[f'{target_col}_lag_{lag}'] = df_copy[target_col].shift(lag)
        
        return df_copy
    
    def create_seasonal_lag_features(
        self,
        df: pd.DataFrame,
        target_col: str,
        seasonal_periods: List[int] = None
    ) -> pd.DataFrame:
        """
        Create seasonal lag features
        
        Args:
            df: Input DataFrame
            target_col: Name of target column
            seasonal_periods: List of seasonal periods (e.g., [7, 30, 365] for weekly, monthly, yearly)
            
        Returns:
            DataFrame with seasonal lag features
        """
        if seasonal_periods is None:
            seasonal_periods = [7, 30]
        
        df_copy = df.copy()
        
        for period in seasonal_periods:
            df_copy[f'{target_col}_seasonal_lag_{period}'] = df_copy[target_col].shift(period)
        
        return df_copy
    
    def create_diff_features(
        self,
        df: pd.DataFrame,
        target_col: str,
        periods: List[int] = None
    ) -> pd.DataFrame:
        """
        Create differencing features
        
        Args:
            df: Input DataFrame
            target_col: Name of target column
            periods: List of periods for differencing
            
        Returns:
            DataFrame with difference features
        """
        if periods is None:
            periods = [1, 7]
        
        df_copy = df.copy()
        
        for period in periods:
            df_copy[f'{target_col}_diff_{period}'] = df_copy[target_col].diff(period)
        
        return df_copy