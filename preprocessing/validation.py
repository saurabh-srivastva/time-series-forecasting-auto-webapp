"""
Data validation utilities
"""

import pandas as pd
import numpy as np
from typing import List


class DataValidator:
    """Validates and prepares time series data"""
    
    def detect_datetime_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Detect potential datetime columns
        
        Args:
            df: Input DataFrame
            
        Returns:
            List of column names that could be datetime
        """
        datetime_cols = []
        
        for col in df.columns:
            # Check if already datetime
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                datetime_cols.append(col)
                continue
            
            # Try to parse as datetime
            try:
                pd.to_datetime(df[col], errors='raise')
                datetime_cols.append(col)
            except:
                # Check for common datetime column names
                if any(name in col.lower() for name in ['date', 'time', 'datetime', 'timestamp']):
                    datetime_cols.append(col)
        
        return datetime_cols
    
    def detect_numeric_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Detect numeric columns suitable for forecasting
        
        Args:
            df: Input DataFrame
            
        Returns:
            List of numeric column names
        """
        numeric_cols = []
        
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                # Exclude columns that look like IDs
                if not any(name in col.lower() for name in ['id', 'index', 'key']):
                    numeric_cols.append(col)
        
        return numeric_cols
    
    def validate_and_prepare(
        self,
        df: pd.DataFrame,
        date_col: str,
        target_col: str
    ) -> pd.DataFrame:
        """
        Validate and prepare data for time series analysis
        
        Args:
            df: Input DataFrame
            date_col: Name of datetime column
            target_col: Name of target column
            
        Returns:
            Validated and prepared DataFrame
            
        Raises:
            ValueError: If validation fails
        """
        df_copy = df.copy()
        
        # Validate columns exist
        if date_col not in df_copy.columns:
            raise ValueError(f"Date column '{date_col}' not found")
        
        if target_col not in df_copy.columns:
            raise ValueError(f"Target column '{target_col}' not found")
        
        # Convert date column to datetime
        try:
            df_copy[date_col] = pd.to_datetime(df_copy[date_col])
        except Exception as e:
            raise ValueError(f"Cannot convert '{date_col}' to datetime: {str(e)}")
        
        # Validate target is numeric
        try:
            df_copy[target_col] = pd.to_numeric(df_copy[target_col], errors='raise')
        except Exception as e:
            raise ValueError(f"Target column '{target_col}' must be numeric: {str(e)}")
        
        # Sort by date
        df_copy = df_copy.sort_values(date_col).reset_index(drop=True)
        
        # Check for sufficient data
        if len(df_copy) < 10:
            raise ValueError("Insufficient data (minimum 10 rows required)")
        
        return df_copy
    
    def check_stationarity(self, series: pd.Series) -> dict:
        """
        Check if time series is stationary (simplified check)
        
        Args:
            series: Time series data
            
        Returns:
            Dictionary with stationarity metrics
        """
        # Calculate rolling statistics
        rolling_mean = series.rolling(window=12).mean()
        rolling_std = series.rolling(window=12).std()
        
        # Simple check: if std deviation is relatively constant
        std_of_std = rolling_std.std()
        mean_of_std = rolling_std.mean()
        
        coefficient_of_variation = std_of_std / mean_of_std if mean_of_std != 0 else np.inf
        
        return {
            'is_stationary': coefficient_of_variation < 0.1,
            'coefficient_of_variation': coefficient_of_variation
        }