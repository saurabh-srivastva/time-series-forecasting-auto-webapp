"""
Helper utilities for visualization and data manipulation
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_forecast(
    train_df: pd.DataFrame,
    test_dates: np.ndarray,
    test_actual: np.ndarray,
    forecast_df: pd.DataFrame,
    title: str = "Time Series Forecast"
) -> go.Figure:
    """
    Create forecast visualization
    
    Args:
        train_df: Training data
        test_dates: Test dates
        test_actual: Actual test values
        forecast_df: Forecast dataframe
        title: Plot title
        
    Returns:
        Plotly figure
    """
    fig = go.Figure()
    
    # Training data
    date_col = train_df.columns[0]
    target_col = [col for col in train_df.columns if col != date_col][0]
    
    fig.add_trace(go.Scatter(
        x=train_df[date_col],
        y=train_df[target_col],
        mode='lines',
        name='Training Data',
        line=dict(color='blue')
    ))
    
    # Test data
    fig.add_trace(go.Scatter(
        x=test_dates,
        y=test_actual,
        mode='lines',
        name='Test Data',
        line=dict(color='green')
    ))
    
    # Forecast
    fig.add_trace(go.Scatter(
        x=forecast_df['date'],
        y=forecast_df['forecast'],
        mode='lines',
        name='Forecast',
        line=dict(color='red', dash='dash')
    ))
    
    # Confidence intervals if available
    if 'lower_bound' in forecast_df.columns and 'upper_bound' in forecast_df.columns:
        fig.add_trace(go.Scatter(
            x=forecast_df['date'],
            y=forecast_df['upper_bound'],
            mode='lines',
            line=dict(width=0),
            showlegend=False
        ))
        
        fig.add_trace(go.Scatter(
            x=forecast_df['date'],
            y=forecast_df['lower_bound'],
            mode='lines',
            line=dict(width=0),
            fillcolor='rgba(255, 0, 0, 0.2)',
            fill='tonexty',
            name='Confidence Interval'
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Date',
        yaxis_title='Value',
        hovermode='x unified',
        template='plotly_white'
    )
    
    return fig


def plot_actual_vs_predicted(
    actual: np.ndarray,
    predicted: np.ndarray,
    dates: np.ndarray = None,
    title: str = "Actual vs Predicted"
) -> go.Figure:
    """
    Create actual vs predicted visualization
    
    Args:
        actual: Actual values
        predicted: Predicted values
        dates: Optional dates
        title: Plot title
        
    Returns:
        Plotly figure
    """
    if dates is None:
        dates = np.arange(len(actual))
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=actual,
        mode='lines+markers',
        name='Actual',
        line=dict(color='blue')
    ))
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=predicted,
        mode='lines+markers',
        name='Predicted',
        line=dict(color='red')
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Date',
        yaxis_title='Value',
        hovermode='x unified',
        template='plotly_white'
    )
    
    return fig


def plot_residuals(
    residuals: np.ndarray,
    dates: np.ndarray = None
) -> go.Figure:
    """
    Create residuals plot
    
    Args:
        residuals: Residual values
        dates: Optional dates
        
    Returns:
        Plotly figure
    """
    if dates is None:
        dates = np.arange(len(residuals))
    
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Residuals Over Time', 'Residuals Distribution')
    )
    
    # Residuals over time
    fig.add_trace(
        go.Scatter(x=dates, y=residuals, mode='lines+markers', name='Residuals'),
        row=1, col=1
    )
    
    fig.add_hline(y=0, line_dash='dash', line_color='red', row=1, col=1)
    
    # Histogram
    fig.add_trace(
        go.Histogram(x=residuals, name='Distribution'),
        row=2, col=1
    )
    
    fig.update_layout(
        height=600,
        showlegend=False,
        template='plotly_white'
    )
    
    return fig


def create_feature_importance_plot(
    feature_names: list,
    importances: np.ndarray,
    top_n: int = 10
) -> go.Figure:
    """
    Create feature importance plot
    
    Args:
        feature_names: List of feature names
        importances: Feature importance values
        top_n: Number of top features to show
        
    Returns:
        Plotly figure
    """
    # Sort by importance
    indices = np.argsort(importances)[::-1][:top_n]
    
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]
    
    fig = go.Figure(go.Bar(
        x=top_importances,
        y=top_features,
        orientation='h'
    ))
    
    fig.update_layout(
        title=f'Top {top_n} Feature Importances',
        xaxis_title='Importance',
        yaxis_title='Feature',
        template='plotly_white'
    )
    
    return fig