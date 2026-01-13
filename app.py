"""
Time Series Forecasting Auto WebApp - Main Application
Streamlit UI orchestration layer
"""

import streamlit as st
import pandas as pd
import pickle
from pathlib import Path
from typing import Optional, Dict, Any

from data.uploaded_data import DataUploader
from preprocessing.validation import DataValidator
from preprocessing.missing_values import MissingValueHandler
from preprocessing.duplicates import DuplicateHandler
from preprocessing.resampling import Resampler
from preprocessing.scaling import Scaler
from features.time_features import TimeFeatureExtractor
from features.lag_features import LagFeatureExtractor
from features.rolling_features import RollingFeatureExtractor
from models.statistical.arima import ARIMAModel
from models.statistical.sarima import SARIMAModel
from models.statistical.prophet_model import ProphetModel
from models.ml.linear_regression import LinearRegressionModel
from models.ml.random_forest import RandomForestModel
from models.ml.xgboost_model import XGBoostModel
from evaluation.metrics import MetricsCalculator
from evaluation.cross_validation import TimeSeriesCV
from forecasting.forecast import Forecaster
from reports.report_generator import ReportGenerator
from utils.logger import setup_logger
from utils.helpers import plot_forecast, plot_actual_vs_predicted

# Initialize logger
logger = setup_logger()

# Page configuration
st.set_page_config(
    page_title="Time Series Forecasting App",
    page_icon="📈",
    layout="wide"
)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'preprocessed_data' not in st.session_state:
    st.session_state.preprocessed_data = None
if 'trained_model' not in st.session_state:
    st.session_state.trained_model = None
if 'forecast_results' not in st.session_state:
    st.session_state.forecast_results = None

def main():
    st.title("📈 Time Series Forecasting Auto WebApp")
    st.markdown("Upload your data, configure preprocessing, train models, and generate forecasts")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # File Upload
        st.subheader("1. Upload Data")
        uploaded_file = st.file_uploader(
            "Choose CSV or Excel file",
            type=['csv', 'xlsx', 'xls']
        )
        
        if uploaded_file:
            try:
                uploader = DataUploader()
                df = uploader.load_file(uploaded_file)
                st.session_state.data = df
                st.success(f"✅ Loaded {len(df)} rows")
            except Exception as e:
                st.error(f"❌ Error loading file: {str(e)}")
                logger.error(f"File upload error: {str(e)}")
                return
        
        if st.session_state.data is not None:
            df = st.session_state.data
            
            # Column Selection
            st.subheader("2. Select Columns")
            
            validator = DataValidator()
            datetime_candidates = validator.detect_datetime_columns(df)
            numeric_candidates = validator.detect_numeric_columns(df)
            
            date_col = st.selectbox(
                "Date Column",
                options=datetime_candidates if datetime_candidates else df.columns.tolist(),
                help="Select the datetime column"
            )
            
            target_col = st.selectbox(
                "Target Column",
                options=numeric_candidates if numeric_candidates else df.columns.tolist(),
                help="Select the variable to forecast"
            )
            
            available_features = [col for col in df.columns if col not in [date_col, target_col]]
            feature_cols = st.multiselect(
                "Feature Columns (Optional)",
                options=available_features,
                help="Select additional features for ML models"
            )
            
            # Preprocessing Options
            st.subheader("3. Preprocessing")
            
            missing_method = st.selectbox(
                "Missing Value Handling",
                options=['drop', 'forward_fill', 'backward_fill', 'interpolate', 'mean', 'median']
            )
            
            duplicate_method = st.selectbox(
                "Duplicate Handling",
                options=['keep_first', 'keep_last', 'drop_all', 'average']
            )
            
            resample_freq = st.selectbox(
                "Resampling Frequency",
                options=['None', 'D', 'W', 'M', 'Q', 'Y', 'H'],
                help="D=Daily, W=Weekly, M=Monthly, Q=Quarterly, Y=Yearly, H=Hourly"
            )
            
            scaling_method = st.selectbox(
                "Scaling Method",
                options=['none', 'standard', 'minmax', 'robust']
            )
            
            # Model Selection
            st.subheader("4. Model Selection")
            
            model_type = st.radio(
                "Model Type",
                options=['Statistical', 'Machine Learning']
            )
            
            if model_type == 'Statistical':
                model_name = st.selectbox(
                    "Select Model",
                    options=['Naive', 'Moving Average', 'ARIMA', 'SARIMA', 'Prophet']
                )
                
                if model_name == 'Moving Average':
                    window_size = st.slider("Window Size", 2, 30, 7)
                elif model_name == 'ARIMA':
                    st.info("ARIMA parameters will be auto-selected")
                elif model_name == 'SARIMA':
                    seasonal_period = st.number_input("Seasonal Period", 1, 365, 12)
                    
            else:  # Machine Learning
                model_name = st.selectbox(
                    "Select Model",
                    options=['Linear Regression', 'Random Forest', 'XGBoost']
                )
                
                st.subheader("Feature Engineering")
                add_time_features = st.checkbox("Add Time Features", value=True)
                add_lag_features = st.checkbox("Add Lag Features", value=True)
                add_rolling_features = st.checkbox("Add Rolling Features", value=True)
                
                if add_lag_features:
                    n_lags = st.slider("Number of Lags", 1, 30, 7)
                if add_rolling_features:
                    window_sizes = st.multiselect("Rolling Window Sizes", [3, 7, 14, 30], default=[7])
            
            # Forecast Horizon
            st.subheader("5. Forecast Settings")
            forecast_horizon = st.number_input(
                "Forecast Horizon (periods)",
                min_value=1,
                max_value=365,
                value=30,
                help="Number of periods to forecast into the future"
            )
            
            test_size = st.slider(
                "Test Set Size (%)",
                min_value=10,
                max_value=50,
                value=20,
                help="Percentage of data for testing"
            ) / 100
            
            # Process Button
            if st.button("🚀 Train & Forecast", type="primary"):
                process_pipeline(
                    df=df,
                    date_col=date_col,
                    target_col=target_col,
                    feature_cols=feature_cols,
                    missing_method=missing_method,
                    duplicate_method=duplicate_method,
                    resample_freq=resample_freq if resample_freq != 'None' else None,
                    scaling_method=scaling_method,
                    model_type=model_type,
                    model_name=model_name,
                    forecast_horizon=forecast_horizon,
                    test_size=test_size,
                    **locals()
                )
    
    # Main Content Area
    if st.session_state.data is not None:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("📊 Data Preview")
            st.dataframe(st.session_state.data.head(20), use_container_width=True)
        
        with col2:
            st.subheader("📈 Data Statistics")
            st.write(st.session_state.data.describe())
    
    if st.session_state.forecast_results is not None:
        display_results()

def process_pipeline(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    feature_cols: list,
    missing_method: str,
    duplicate_method: str,
    resample_freq: Optional[str],
    scaling_method: str,
    model_type: str,
    model_name: str,
    forecast_horizon: int,
    test_size: float,
    **kwargs
):
    """Execute the complete ML pipeline"""
    
    try:
        with st.spinner("🔄 Processing data..."):
            # Validation
            validator = DataValidator()
            df_validated = validator.validate_and_prepare(df, date_col, target_col)
            
            # Missing Values
            missing_handler = MissingValueHandler()
            df_clean = missing_handler.handle_missing(df_validated, method=missing_method)
            
            # Duplicates
            duplicate_handler = DuplicateHandler()
            df_clean = duplicate_handler.handle_duplicates(df_clean, date_col, method=duplicate_method)
            
            # Resampling
            if resample_freq:
                resampler = Resampler()
                df_clean = resampler.resample_data(df_clean, date_col, target_col, freq=resample_freq)
            
            # Feature Engineering for ML models
            if model_type == 'Machine Learning':
                if kwargs.get('add_time_features'):
                    time_extractor = TimeFeatureExtractor()
                    df_clean = time_extractor.extract_features(df_clean, date_col)
                
                if kwargs.get('add_lag_features'):
                    lag_extractor = LagFeatureExtractor()
                    n_lags = kwargs.get('n_lags', 7)
                    df_clean = lag_extractor.create_lag_features(df_clean, target_col, n_lags)
                
                if kwargs.get('add_rolling_features'):
                    rolling_extractor = RollingFeatureExtractor()
                    window_sizes = kwargs.get('window_sizes', [7])
                    df_clean = rolling_extractor.create_rolling_features(df_clean, target_col, window_sizes)
            
            # Remove rows with NaN after feature engineering
            df_clean = df_clean.dropna()
            
            st.session_state.preprocessed_data = df_clean
            
        with st.spinner(f"🤖 Training {model_name} model..."):
            # Split data
            split_idx = int(len(df_clean) * (1 - test_size))
            train_df = df_clean.iloc[:split_idx]
            test_df = df_clean.iloc[split_idx:]
            
            # Initialize model
            model = get_model(model_name, model_type, **kwargs)
            
            # Train
            if model_type == 'Statistical':
                model.train(train_df[target_col].values, train_df[date_col])
                predictions = model.predict(len(test_df))
                test_predictions = predictions[:len(test_df)]
            else:
                feature_columns = [col for col in df_clean.columns if col not in [date_col, target_col]]
                X_train = train_df[feature_columns].values
                y_train = train_df[target_col].values
                X_test = test_df[feature_columns].values
                
                # Scaling
                scaler = None
                if scaling_method != 'none':
                    scaler = Scaler()
                    X_train = scaler.fit_transform(X_train, method=scaling_method)
                    X_test = scaler.transform(X_test)
                
                model.train(X_train, y_train)
                test_predictions = model.predict(X_test)
            
            st.session_state.trained_model = model
            
        with st.spinner("📊 Evaluating model..."):
            # Calculate metrics
            metrics_calc = MetricsCalculator()
            metrics = metrics_calc.calculate_all_metrics(
                test_df[target_col].values,
                test_predictions
            )
            
        with st.spinner("🔮 Generating forecast..."):
            # Generate forecast
            forecaster = Forecaster()
            
            if model_type == 'Statistical':
                forecast_values = model.predict(forecast_horizon)
                forecast_dates = pd.date_range(
                    start=df_clean[date_col].iloc[-1],
                    periods=forecast_horizon + 1,
                    freq='D'
                )[1:]
            else:
                # For ML models, create future features
                last_row = df_clean.iloc[-1:].copy()
                forecast_values = []
                forecast_dates = []
                
                for i in range(forecast_horizon):
                    next_date = last_row[date_col].iloc[0] + pd.Timedelta(days=1)
                    forecast_dates.append(next_date)
                    
                    # Predict
                    X_future = last_row[feature_columns].values
                    if scaler:
                        X_future = scaler.transform(X_future)
                    
                    pred = model.predict(X_future)[0]
                    forecast_values.append(pred)
                    
                    # Update for next iteration (simplified)
                    last_row[date_col] = next_date
                    last_row[target_col] = pred
            
            forecast_df = pd.DataFrame({
                'date': forecast_dates,
                'forecast': forecast_values
            })
            
            # Store results
            st.session_state.forecast_results = {
                'model': model,
                'model_name': model_name,
                'metrics': metrics,
                'test_actual': test_df[target_col].values,
                'test_predicted': test_predictions,
                'test_dates': test_df[date_col].values,
                'forecast_df': forecast_df,
                'train_df': train_df,
                'scaler': scaler if model_type == 'Machine Learning' else None
            }
        
        st.success("✅ Pipeline completed successfully!")
        st.rerun()
        
    except Exception as e:
        st.error(f"❌ Error in pipeline: {str(e)}")
        logger.error(f"Pipeline error: {str(e)}")

def get_model(model_name: str, model_type: str, **kwargs):
    """Initialize the selected model"""
    
    if model_type == 'Statistical':
        if model_name == 'ARIMA':
            return ARIMAModel()
        elif model_name == 'SARIMA':
            seasonal_period = kwargs.get('seasonal_period', 12)
            return SARIMAModel(seasonal_period=seasonal_period)
        elif model_name == 'Prophet':
            return ProphetModel()
        elif model_name == 'Moving Average':
            window_size = kwargs.get('window_size', 7)
            return ARIMAModel(order=(0, 0, window_size))
        else:  # Naive
            return ARIMAModel(order=(0, 0, 1))
    else:
        if model_name == 'Linear Regression':
            return LinearRegressionModel()
        elif model_name == 'Random Forest':
            return RandomForestModel()
        else:  # XGBoost
            return XGBoostModel()

def display_results():
    """Display forecast results and visualizations"""
    
    results = st.session_state.forecast_results
    
    st.header("📊 Results")
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("MAE", f"{results['metrics']['mae']:.4f}")
    with col2:
        st.metric("RMSE", f"{results['metrics']['rmse']:.4f}")
    with col3:
        st.metric("MAPE", f"{results['metrics']['mape']:.2f}%")
    
    # Plots
    st.subheader("📈 Actual vs Predicted (Test Set)")
    fig1 = plot_actual_vs_predicted(
        results['test_actual'],
        results['test_predicted'],
        results['test_dates']
    )
    st.plotly_chart(fig1, use_container_width=True)
    
    st.subheader("🔮 Forecast")
    fig2 = plot_forecast(
        results['train_df'],
        results['test_dates'],
        results['test_actual'],
        results['forecast_df']
    )
    st.plotly_chart(fig2, use_container_width=True)
    
    # Download Section
    st.subheader("💾 Downloads")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        forecast_csv = results['forecast_df'].to_csv(index=False)
        st.download_button(
            label="📥 Download Forecast CSV",
            data=forecast_csv,
            file_name="forecast.csv",
            mime="text/csv"
        )
    
    with col2:
        model_bytes = pickle.dumps(results['model'])
        st.download_button(
            label="📥 Download Model (.pkl)",
            data=model_bytes,
            file_name="trained_model.pkl",
            mime="application/octet-stream"
        )
    
    with col3:
        report_gen = ReportGenerator()
        report = report_gen.generate_report(results)
        st.download_button(
            label="📥 Download Report",
            data=report,
            file_name="forecast_report.txt",
            mime="text/plain"
        )

if __name__ == "__main__":
    main()