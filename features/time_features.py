"""
Time-based feature extraction
"""

import pandas as pd
import numpy as np


class TimeFeatureExtractor:
    """Extracts time-based features from datetime column"""
    
    def extract_features(
        self,
        df: pd.DataFrame,
        date_col: str,
        features: list = None
    ) -> pd.DataFrame:
        """
        Extract time-based features
        
        Args:
            df: Input DataFrame
            date_col: Name of datetime column
            features: List of features to extract (None = all)
            
        Returns:
            DataFrame with added time features
        """
        df_copy = df.copy()
        
        # Ensure datetime type
        df_copy[date_col] = pd.to_datetime(df_copy[date_col])
        
        available_features = [
            'year', 'month', 'day', 'dayofweek', 'dayofyear',
            'quarter', 'weekofyear', 'is_weekend', 'is_month_start',
            'is_month_end', 'is_quarter_start', 'is_quarter_end'
        ]
        
        features_to_extract = features if features else available_features
        
        for feature in features_to_extract:
            if feature == 'year':
                df_copy['year'] = df_copy[date_col].dt.year
            
            elif feature == 'month':
                df_copy['month'] = df_copy[date_col].dt.month
            
            elif feature == 'day':
                df_copy['day'] = df_copy[date_col].dt.day
            
            elif feature == 'dayofweek':
                df_copy['dayofweek'] = df_copy[date_col].dt.dayofweek
            
            elif feature == 'dayofyear':
                df_copy['dayofyear'] = df_copy[date_col].dt.dayofyear
            
            elif feature == 'quarter':
                df_copy['quarter'] = df_copy[date_col].dt.quarter
            
            elif feature == 'weekofyear':
                df_copy['weekofyear'] = df_copy[date_col].dt.isocalendar().week
            
            elif feature == 'is_weekend':
                df_copy['is_weekend'] = (df_copy[date_col].dt.dayofweek >= 5).astype(int)
            
            elif feature == 'is_month_start':
                df_copy['is_month_start'] = df_copy[date_col].dt.is_month_start.astype(int)
            
            elif feature == 'is_month_end':
                df_copy['is_month_end'] = df_copy[date_col].dt.is_month_end.astype(int)
            
            elif feature == 'is_quarter_start':
                df_copy['is_quarter_start'] = df_copy[date_col].dt.is_quarter_start.astype(int)
            
            elif feature == 'is_quarter_end':
                df_copy['is_quarter_end'] = df_copy[date_col].dt.is_quarter_end.astype(int)
        
        return df_copy
    
    def extract_cyclical_features(
        self,
        df: pd.DataFrame,
        date_col: str
    ) -> pd.DataFrame:
        """
        Extract cyclical features using sin/cos transformation
        
        Args:
            df: Input DataFrame
            date_col: Name of datetime column
            
        Returns:
            DataFrame with cyclical features
        """
        df_copy = df.copy()
        df_copy[date_col] = pd.to_datetime(df_copy[date_col])
        
        # Month cyclical
        df_copy['month_sin'] = np.sin(2 * np.pi * df_copy[date_col].dt.month / 12)
        df_copy['month_cos'] = np.cos(2 * np.pi * df_copy[date_col].dt.month / 12)
        
        # Day of week cyclical
        df_copy['dayofweek_sin'] = np.sin(2 * np.pi * df_copy[date_col].dt.dayofweek / 7)
        df_copy['dayofweek_cos'] = np.cos(2 * np.pi * df_copy[date_col].dt.dayofweek / 7)
        
        # Day of year cyclical
        df_copy['dayofyear_sin'] = np.sin(2 * np.pi * df_copy[date_col].dt.dayofyear / 365)
        df_copy['dayofyear_cos'] = np.cos(2 * np.pi * df_copy[date_col].dt.dayofyear / 365)
        
        return df_copy