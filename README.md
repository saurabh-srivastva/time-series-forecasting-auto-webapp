# Time Series Forecasting Auto WebApp

An automated, configurable web application for time series forecasting using statistical and machine learning models.

## Features

### 📊 Data Handling
- Support for CSV and Excel files
- Automatic datetime and numeric column detection
- Data validation and preprocessing

### 🔧 Preprocessing
- Missing value handling (drop, forward fill, backward fill, interpolate, mean, median)
- Duplicate removal (keep first/last, drop all, average)
- Time series resampling (hourly, daily, weekly, monthly, quarterly, yearly)
- Feature scaling (standard, minmax, robust)

### 🤖 Models

**Statistical Models:**
- Naive Forecast
- Moving Average
- ARIMA (with auto parameter selection)
- SARIMA (Seasonal ARIMA)
- Prophet (Facebook's time series forecasting)

**Machine Learning Models:**
- Linear Regression
- Random Forest
- XGBoost

### 📈 Features Engineering
- Time-based features (year, month, day, day of week, etc.)
- Lag features (configurable lags)
- Rolling window features (mean, std, min, max)
- Exponentially weighted moving averages

### 📉 Evaluation
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- MAPE (Mean Absolute Percentage Error)
- R² Score
- Time series cross-validation support

### 📥 Downloads
- Forecast results (CSV)
- Trained models (.pkl)
- Auto-generated reports

## Requirements

- Python 3.8 or higher
- See `requirements.txt` for package dependencies

## Installation

### 1. Clone or Download

Download all files maintaining the exact folder structure:

```
time_series_app/
├── app.py
├── data/
│   └── uploaded_data.py
├── preprocessing/
│   ├── validation.py
│   ├── missing_values.py
│   ├── duplicates.py
│   ├── resampling.py
│   └── scaling.py
├── features/
│   ├── time_features.py
│   ├── lag_features.py
│   └── rolling_features.py
├── models/
│   ├── statistical/
│   │   ├── arima.py
│   │   ├── sarima.py
│   │   └── prophet_model.py
│   └── ml/
│       ├── linear_regression.py
│       ├── random_forest.py
│       └── xgboost_model.py
├── evaluation/
│   ├── metrics.py
│   └── cross_validation.py
├── forecasting/
│   └── forecast.py
├── reports/
│   └── report_generator.py
├── utils/
│   ├── logger.py
│   └── helpers.py
├── requirements.txt
└── README.md
```

### 2. Create Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note:** Prophet installation may take several minutes and requires additional system dependencies:
- **Windows:** Install C++ Build Tools
- **macOS:** Install Xcode Command Line Tools
- **Linux:** Install `python3-dev` and `build-essential`

## Running the Application

1. Ensure virtual environment is activated
2. Navigate to the `time_series_app` directory
3. Run the Streamlit app:

```bash
streamlit run app.py
```

4. The application will open in your default web browser at `http://localhost:8501`

## Usage Guide

### Step 1: Upload Data
- Click "Choose CSV or Excel file"
- Upload your time series data
- Data should have at least:
  - One datetime column
  - One numeric target column
  - Minimum 10 rows

### Step 2: Select Columns
- **Date Column:** Select the column containing timestamps
- **Target Column:** Select the variable you want to forecast
- **Feature Columns:** (Optional) Select additional features for ML models

### Step 3: Configure Preprocessing
- **Missing Values:** Choose how to handle missing data
- **Duplicates:** Choose how to handle duplicate timestamps
- **Resampling:** Optionally resample to a different frequency
- **Scaling:** Choose scaling method (for ML models)

### Step 4: Select Model
- Choose between **Statistical** or **Machine Learning** models
- For ML models, configure feature engineering options:
  - Time features (year, month, day, etc.)
  - Lag features (past values)
  - Rolling features (moving averages)

### Step 5: Configure Forecast
- **Forecast Horizon:** Number of periods to forecast
- **Test Set Size:** Percentage of data for validation

### Step 6: Train & Forecast
- Click "🚀 Train & Forecast"
- Wait for model training and evaluation
- View results, metrics, and visualizations

### Step 7: Download Results
- **Forecast CSV:** Download predictions
- **Model (.pkl):** Download trained model for reuse
- **Report:** Download comprehensive report

## Example Dataset Format

Your CSV/Excel should look like this:

```csv
date,sales,temperature,promotion
2023-01-01,1500,20,0
2023-01-02,1600,22,1
2023-01-03,1550,21,0
...
```

Requirements:
- **Date column:** Any parseable datetime format
- **Target column:** Numeric values (integers or floats)
- **Feature columns:** (Optional) Additional numeric or categorical data

## Troubleshooting

### Prophet Installation Issues

If Prophet installation fails:

**Option 1: Install via conda (recommended)**
```bash
conda install -c conda-forge prophet
pip install -r requirements.txt --no-deps
```

**Option 2: Skip Prophet**
Remove `prophet==1.1.5` from `requirements.txt` and use other models

### Memory Issues

For large datasets (>100,000 rows):
- Use simpler models (Linear Regression, ARIMA)
- Reduce feature engineering (fewer lags, rolling windows)
- Resample to lower frequency

### Import Errors

Ensure you're running from the `time_series_app` directory:
```bash
cd time_series_app
streamlit run app.py
```

## Model Selection Guide

### When to Use Statistical Models:
- **ARIMA/SARIMA:** Univariate time series with trends/seasonality
- **Prophet:** Time series with strong seasonality and holidays
- **Naive/Moving Average:** Baseline models, simple patterns

### When to Use ML Models:
- **Linear Regression:** Multiple features, linear relationships
- **Random Forest:** Non-linear patterns, feature interactions
- **XGBoost:** Complex patterns, high accuracy requirements

## Performance Tips

1. **Start Simple:** Begin with statistical models for baseline
2. **Feature Engineering:** Add lag and rolling features for ML models
3. **Validation:** Use adequate test set size (20-30%)
4. **Preprocessing:** Handle missing values and duplicates properly
5. **Scaling:** Always scale features for ML models

## Technical Details

### Architecture
- **UI Layer:** Streamlit (app.py)
- **Data Layer:** Pandas operations (data/, preprocessing/)
- **Feature Layer:** Time series feature engineering (features/)
- **Model Layer:** Statistical and ML models (models/)
- **Evaluation Layer:** Metrics and cross-validation (evaluation/)
- **Utility Layer:** Logging, plotting, helpers (utils/)

### Design Principles
- Modular architecture with clear separation of concerns
- Type hints and docstrings for all functions
- Comprehensive error handling
- Production-ready code structure

## License

MIT License - Free to use and modify

## Support

For issues or questions:
1. Check this README
2. Review code comments and docstrings
3. Verify dataset format and requirements
4. Ensure all dependencies are installed

## Version

**v1.0.0** - Initial Release

---

Built with ❤️ using Streamlit, scikit-learn, XGBoost, Prophet, and statsmodels