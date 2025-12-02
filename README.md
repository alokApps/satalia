# Ad Break Views Forecasting - Streamlit Dashboard

A comprehensive, interactive dashboard for analyzing and forecasting TV ad break viewership.

## 📋 Overview

This dashboard provides powerful analytics and forecasting capabilities for TV ad break data, including:

- 📊 **Data Explorer**: Interactive data exploration with filtering and export
- 📈 **Time Series Analysis**: Temporal patterns, trends, and seasonality
- 🎯 **Pattern Discovery**: Hourly, weekly, and genre insights with heatmaps
- 🤖 **Model Training**: Train forecasting models with automated selection
- 🔮 **Predictions**: Generate and analyze forecasts
- 📉 **Performance Analytics**: Model evaluation and feature importance
- 💡 **Insights**: Business recommendations and revenue optimization

## 🚀 Quick Start

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Install the ad_forecast package:**
   ```bash
   pip install -e .
   ```

### Running the Dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`

## 📁 Project Structure

```
streamlit_dashboard/
├── app.py                      # Main application entry point
├── requirements.txt            # Python dependencies
├── setup.py                    # Package setup file
├── README.md                   # This file
├── utils/                      # Utility modules
│   ├── __init__.py
│   ├── data_loader.py         # Data loading and caching
│   ├── visualizations.py      # Chart creation functions
│   └── metrics.py             # Performance metrics
├── pages/                      # Dashboard pages
│   ├── 1_📊_Data_Explorer.py
│   ├── 2_📈_Time_Series.py
│   ├── 3_🎯_Patterns.py
│   ├── 4_🤖_Training.py
│   ├── 5_🔮_Predictions.py
│   ├── 6_📉_Performance.py
│   └── 7_💡_Insights.py
└── ad_forecast/                # Forecasting package
    ├── __init__.py
    ├── config.py
    ├── processing.py
    ├── model.py
    ├── training.py
    └── inference.py
```

## 📊 Data Requirements

The dashboard expects the following CSV files in the same directory:

- `training_data.csv`: Historical ad break data for training
- `testing_data.csv`: Data for generating predictions (optional)
- `predictions.csv`: Generated predictions (created by the app)

### Data Format

Your CSV files should contain these columns:

- `BREAKDATETIMEISO`: Timestamp of ad break (ISO format)
- `BREAKDURATION`: Duration in seconds
- `POSITIONINPROGRAMME`: Position (e.g., CENTRE, END)
- `TYPE`: Program type (e.g., EPISODE, FILM)
- `GENRE`: Program genre (e.g., DRAMA, SPORT)
- `PRODUCTIONYEAR`: Year program was produced
- `PROGRAMMETITLE`: Program title
- `HOLIDAYDATE`: Holiday date (if applicable)
- `HOLIDAYNAME`: Holiday name (if applicable)
- `VIEWS`: Number of views (required for training data)

## 🎯 Features

### Data Explorer
- Multi-filter sidebar (genre, type, position, date range)
- Paginated data table with column selection
- Statistical summaries and distributions
- CSV export with customizable columns

### Time Series Analysis
- Multiple aggregation levels (hourly, daily, weekly, monthly)
- Seasonal pattern analysis
- Trend analysis with moving averages
- Year-over-year comparisons

### Pattern Discovery
- Hourly and weekly viewing patterns
- Genre performance analysis
- Interactive heatmaps
- Correlation analysis

### Model Training
- Interactive training interface
- Automated model selection (XGBoost, Random Forest, SARIMAX)
- Cross-validation with time series split
- Model comparison and saving

### Predictions
- Load saved models
- Generate batch predictions
- Analyze prediction quality
- Export results

### Performance Analytics
- Comprehensive metrics (RMSE, MAE, R²)
- Feature importance visualization
- Error analysis
- Model comparison

### Insights & Recommendations
- Automated insights generation
- Revenue optimization calculator
- Timing and targeting recommendations
- Exportable reports

## 🔧 Configuration

### Customization

You can customize the dashboard by modifying:

- **app.py**: Main page layout and styling
- **utils/visualizations.py**: Chart styles and colors
- **pages/*.py**: Individual page features

### Data Paths

By default, the dashboard looks for data files in the current directory. You can modify the file paths in the sidebar of each page.

## 📖 Usage Guide

### 1. Data Exploration

Navigate to **Data Explorer** to:
- Filter data by genre, type, date range
- View statistical summaries
- Export filtered datasets

### 2. Analyze Patterns

Use **Time Series** and **Patterns** pages to:
- Identify peak viewing times
- Discover seasonal trends
- Analyze genre performance

### 3. Train Models

Go to **Model Training** to:
- Configure training parameters
- Train multiple models
- Compare performance
- Save best model

### 4. Generate Predictions

Use **Predictions** page to:
- Select trained model
- Generate forecasts
- Analyze results
- Export predictions

### 5. Evaluate Performance

Check **Performance Analytics** for:
- Detailed metrics
- Feature importance
- Error analysis

### 6. Get Insights

Visit **Insights** page for:
- Business recommendations
- Revenue calculations
- Optimization strategies

## 🐛 Troubleshooting

### Common Issues

**Dashboard won't start:**
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Check Python version: `python --version` (should be 3.7+)

**Data not loading:**
- Verify CSV files are in the correct directory
- Check file names match expected names
- Ensure CSV files have required columns

**Model training fails:**
- Check training data has sufficient records
- Verify VIEWS column exists in training data
- Ensure no missing values in critical columns

**Predictions not generating:**
- Verify a model has been trained and saved
- Check test data format matches training data
- Ensure model file (.pkl) exists

## 🤝 Contributing

To extend the dashboard:

1. Add new pages in the `pages/` directory
2. Create utility functions in `utils/`
3. Update this README with new features

## 📝 License

MIT License

## 🆘 Support

For issues or questions:
- Check the troubleshooting section above
- Review the code comments in each file
- Refer to Streamlit documentation: https://docs.streamlit.io

## 🎉 Acknowledgments

Built with:
- [Streamlit](https://streamlit.io/) - Dashboard framework
- [Plotly](https://plotly.com/) - Interactive visualizations
- [XGBoost](https://xgboost.readthedocs.io/) - Machine learning
- [scikit-learn](https://scikit-learn.org/) - ML utilities

---

**Version:** 1.0.0  
**Last Updated:** December 2025
