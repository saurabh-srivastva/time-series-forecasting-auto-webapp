"""
Report generation utilities
"""

import pandas as pd
from datetime import datetime
from typing import Dict, Any


class ReportGenerator:
    """Generate forecast reports"""
    
    def generate_report(self, results: Dict[str, Any]) -> str:
        """
        Generate comprehensive forecast report
        
        Args:
            results: Dictionary containing model results
            
        Returns:
            Report as formatted string
        """
        report_lines = []
        
        # Header
        report_lines.append("=" * 60)
        report_lines.append("TIME SERIES FORECASTING REPORT")
        report_lines.append("=" * 60)
        report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        # Model Information
        report_lines.append("MODEL INFORMATION")
        report_lines.append("-" * 60)
        report_lines.append(f"Model: {results.get('model_name', 'Unknown')}")
        report_lines.append("")
        
        # Performance Metrics
        report_lines.append("PERFORMANCE METRICS")
        report_lines.append("-" * 60)
        metrics = results.get('metrics', {})
        report_lines.append(f"Mean Absolute Error (MAE): {metrics.get('mae', 0):.4f}")
        report_lines.append(f"Root Mean Squared Error (RMSE): {metrics.get('rmse', 0):.4f}")
        report_lines.append(f"Mean Absolute Percentage Error (MAPE): {metrics.get('mape', 0):.2f}%")
        
        if 'r2' in metrics:
            report_lines.append(f"R-squared (R²): {metrics.get('r2', 0):.4f}")
        
        report_lines.append("")
        
        # Forecast Summary
        report_lines.append("FORECAST SUMMARY")
        report_lines.append("-" * 60)
        forecast_df = results.get('forecast_df')
        
        if forecast_df is not None and len(forecast_df) > 0:
            report_lines.append(f"Forecast Horizon: {len(forecast_df)} periods")
            report_lines.append(f"Forecast Start: {forecast_df['date'].iloc[0]}")
            report_lines.append(f"Forecast End: {forecast_df['date'].iloc[-1]}")
            report_lines.append(f"Mean Forecast: {forecast_df['forecast'].mean():.4f}")
            report_lines.append(f"Min Forecast: {forecast_df['forecast'].min():.4f}")
            report_lines.append(f"Max Forecast: {forecast_df['forecast'].max():.4f}")
        
        report_lines.append("")
        
        # Model Parameters
        if hasattr(results.get('model'), 'get_params'):
            params = results['model'].get_params()
            if params:
                report_lines.append("MODEL PARAMETERS")
                report_lines.append("-" * 60)
                for key, value in params.items():
                    if isinstance(value, (list, tuple)) and len(value) > 10:
                        report_lines.append(f"{key}: [... {len(value)} values ...]")
                    else:
                        report_lines.append(f"{key}: {value}")
                report_lines.append("")
        
        # Forecast Data Preview
        report_lines.append("FORECAST DATA (First 10 Rows)")
        report_lines.append("-" * 60)
        
        if forecast_df is not None:
            preview = forecast_df.head(10).to_string(index=False)
            report_lines.append(preview)
        
        report_lines.append("")
        report_lines.append("=" * 60)
        report_lines.append("END OF REPORT")
        report_lines.append("=" * 60)
        
        return "\n".join(report_lines)
    
    def generate_summary(self, results: Dict[str, Any]) -> str:
        """
        Generate brief summary
        
        Args:
            results: Dictionary containing model results
            
        Returns:
            Summary string
        """
        metrics = results.get('metrics', {})
        model_name = results.get('model_name', 'Unknown')
        
        summary = f"""
Model: {model_name}
MAE: {metrics.get('mae', 0):.4f}
RMSE: {metrics.get('rmse', 0):.4f}
MAPE: {metrics.get('mape', 0):.2f}%
"""
        return summary.strip()