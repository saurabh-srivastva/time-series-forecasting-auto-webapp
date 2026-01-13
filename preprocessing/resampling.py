"""
Time series resampling utilities
"""

import pandas as pd
from typing import Optional


class Resampler:
    """Handles time series resampling operations"""
    
    def __init__(self):
        self.frequencies = {
            'H': 'Hourly',
            'D': 'Daily',
            'W': 'Weekly',
            'M': 'Monthly',
            'Q': 'Quarterly',
            'Y': 'Yearly'
        }
    
    def resample_data(
        self,
        df: pd.DataFrame,
        date_col: str,
        target_col: str,
        freq: str = 'D',
        agg_method: str = 'mean'
    ) -> pd.DataFrame:
        """
        Resample time series to specified frequency
        
        Args:
            df: Input DataFrame
            date_col: Name of date column
            target_col: Name of target column
            freq: Resampling frequency (H, D, W, M, Q, Y)
            agg_method: Aggregation method for resampling
            
        Returns:
            Resampled DataFrame
            
        Raises:
            ValueError: If frequency is not supported
        """
        if freq not in self.frequencies:
            raise ValueError(f"Frequency '{freq}' not supported. Choose from {list(self.frequencies.keys())}")
        
        df_copy = df.copy()
        
        # Set date as index
        df_copy = df_copy.set_index(date_col)
        
        # Determine aggregation method for each column
        numeric_cols = df_copy.select_dtypes(include=['number']).columns.tolist()
        
        agg_dict = {}
        for col in df_copy.columns:
            if col in numeric_cols:
                agg_dict[col] = agg_method
            else:
                agg_dict[col] = 'first'
        
        # Resample
        df_resampled = df_copy.resample(freq).agg(agg_dict)
        
        # Reset index
        df_resampled = df_resampled.reset_index()
        
        # Remove rows with NaN target
        df_resampled = df_resampled.dropna(subset=[target_col])
        
        return df_resampled
    
    def infer_frequency(self, df: pd.DataFrame, date_col: str) -> Optional[str]:
        """
        Infer the frequency of time series data
        
        Args:
            df: Input DataFrame
            date_col: Name of date column
            
        Returns:
            Inferred frequency string or None
        """
        try:
            df_sorted = df.sort_values(date_col)
            freq = pd.infer_freq(df_sorted[date_col])
            return freq
        except:
            return None
    
    def check_regular_intervals(self, df: pd.DataFrame, date_col: str) -> dict:
        """
        Check if time series has regular intervals
        
        Args:
            df: Input DataFrame
            date_col: Name of date column
            
        Returns:
            Dictionary with interval statistics
        """
        df_sorted = df.sort_values(date_col)
        intervals = df_sorted[date_col].diff().dropna()
        
        return {
            'is_regular': intervals.nunique() == 1,
            'min_interval': intervals.min(),
            'max_interval': intervals.max(),
            'mean_interval': intervals.mean(),
            'unique_intervals': intervals.nunique()
        }