"""
Duplicate handling utilities
"""

import pandas as pd
from typing import Optional


class DuplicateHandler:
    """Handles duplicate entries in time series data"""
    
    def __init__(self):
        self.methods = ['keep_first', 'keep_last', 'drop_all', 'average']
    
    def handle_duplicates(
        self,
        df: pd.DataFrame,
        date_col: str,
        method: str = 'keep_first'
    ) -> pd.DataFrame:
        """
        Handle duplicate timestamps
        
        Args:
            df: Input DataFrame
            date_col: Name of date column
            method: How to handle duplicates
            
        Returns:
            DataFrame with duplicates handled
            
        Raises:
            ValueError: If method is not supported
        """
        if method not in self.methods:
            raise ValueError(f"Method '{method}' not supported. Choose from {self.methods}")
        
        df_copy = df.copy()
        
        if method == 'keep_first':
            df_copy = df_copy.drop_duplicates(subset=[date_col], keep='first')
        
        elif method == 'keep_last':
            df_copy = df_copy.drop_duplicates(subset=[date_col], keep='last')
        
        elif method == 'drop_all':
            df_copy = df_copy.drop_duplicates(subset=[date_col], keep=False)
        
        elif method == 'average':
            # Group by date and take mean of numeric columns
            numeric_cols = df_copy.select_dtypes(include=['number']).columns.tolist()
            
            # Aggregate: mean for numeric, first for others
            agg_dict = {col: 'mean' if col in numeric_cols else 'first' 
                       for col in df_copy.columns if col != date_col}
            
            df_copy = df_copy.groupby(date_col, as_index=False).agg(agg_dict)
        
        return df_copy.reset_index(drop=True)
    
    def detect_duplicates(self, df: pd.DataFrame, date_col: str) -> dict:
        """
        Detect duplicate timestamps
        
        Args:
            df: Input DataFrame
            date_col: Name of date column
            
        Returns:
            Dictionary with duplicate statistics
        """
        duplicates = df[date_col].duplicated()
        
        return {
            'total_duplicates': duplicates.sum(),
            'duplicate_percentage': (duplicates.sum() / len(df)) * 100,
            'has_duplicates': duplicates.any()
        }