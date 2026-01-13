"""
Data upload and loading utilities
"""

import pandas as pd
import io
from typing import Union


class DataUploader:
    """Handles file upload and loading operations"""
    
    def __init__(self):
        self.supported_formats = ['csv', 'xlsx', 'xls']
    
    def load_file(self, uploaded_file) -> pd.DataFrame:
        """
        Load data from uploaded file
        
        Args:
            uploaded_file: Streamlit UploadedFile object
            
        Returns:
            pd.DataFrame: Loaded data
            
        Raises:
            ValueError: If file format is not supported
        """
        file_extension = uploaded_file.name.split('.')[-1].lower()
        
        if file_extension not in self.supported_formats:
            raise ValueError(f"Unsupported file format: {file_extension}")
        
        if file_extension == 'csv':
            return self._load_csv(uploaded_file)
        elif file_extension in ['xlsx', 'xls']:
            return self._load_excel(uploaded_file)
    
    def _load_csv(self, uploaded_file) -> pd.DataFrame:
        """Load CSV file"""
        try:
            df = pd.read_csv(uploaded_file)
            return df
        except Exception as e:
            raise ValueError(f"Error loading CSV: {str(e)}")
    
    def _load_excel(self, uploaded_file) -> pd.DataFrame:
        """Load Excel file"""
        try:
            df = pd.read_excel(uploaded_file)
            return df
        except Exception as e:
            raise ValueError(f"Error loading Excel: {str(e)}")
    
    def validate_dataframe(self, df: pd.DataFrame) -> bool:
        """
        Validate loaded dataframe
        
        Args:
            df: DataFrame to validate
            
        Returns:
            bool: True if valid
            
        Raises:
            ValueError: If validation fails
        """
        if df.empty:
            raise ValueError("Uploaded file is empty")
        
        if len(df) < 10:
            raise ValueError("Dataset too small (minimum 10 rows required)")
        
        return True         