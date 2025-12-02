# Sample Data Files

This directory should contain your data files:

- `training_data.csv` - Historical ad break data for training models
- `testing_data.csv` - Data for generating predictions
- `predictions.csv` - Generated predictions (created by the app)

## Data Format

Your CSV files should include these columns:

### Required Columns
- BREAKDATETIMEISO (datetime)
- BREAKDURATION (numeric)
- POSITIONINPROGRAMME (categorical)
- TYPE (categorical)
- GENRE (categorical)
- PRODUCTIONYEAR (numeric)
- PROGRAMMETITLE (text)

### Optional Columns
- HOLIDAYDATE (date)
- HOLIDAYNAME (text)

### Target Column (training data only)
- VIEWS (numeric)

## Getting Started

1. Place your `training_data.csv` file here
2. Optionally add `testing_data.csv` for predictions
3. Run the dashboard: `streamlit run app.py`
4. The app will automatically load data from this directory
