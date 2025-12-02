# Streamlit Dashboard - Quick Start Guide

## 📦 What's Included

This folder contains a complete, standalone Streamlit dashboard for Ad Break Views Forecasting.

## 🚀 Quick Start (3 Steps)

### Windows Users:

1. **Double-click `install.bat`** to install dependencies
2. **Double-click `run.bat`** to start the dashboard
3. **Open your browser** to http://localhost:8501

### Linux/Mac Users:

1. **Make scripts executable:**
   ```bash
   chmod +x install.sh run.sh
   ```

2. **Run installation:**
   ```bash
   ./install.sh
   ```

3. **Start dashboard:**
   ```bash
   ./run.sh
   ```

## 📁 Folder Contents

```
streamlit_dashboard/
├── app.py                      # Main dashboard app
├── requirements.txt            # Python dependencies
├── setup.py                    # Package setup
├── README.md                   # Full documentation
├── DATA_README.md              # Data format guide
├── QUICK_START.md              # This file
├── install.bat / install.sh    # Installation scripts
├── run.bat / run.sh            # Run scripts
├── training_data.csv           # Sample training data
├── testing_data.csv            # Sample testing data
├── utils/                      # Utility modules
│   ├── data_loader.py
│   ├── visualizations.py
│   └── metrics.py
├── pages/                      # Dashboard pages (7 pages)
│   ├── 1_📊_Data_Explorer.py
│   ├── 2_📈_Time_Series.py
│   ├── 3_🎯_Patterns.py
│   ├── 4_🤖_Training.py
│   ├── 5_🔮_Predictions.py
│   ├── 6_📉_Performance.py
│   └── 7_💡_Insights.py
└── ad_forecast/                # Forecasting package
    ├── config.py
    ├── processing.py
    ├── model.py
    ├── training.py
    └── inference.py
```

## 🎯 Dashboard Features

- **📊 Data Explorer**: Filter, analyze, and export data
- **📈 Time Series**: Temporal patterns and trends
- **🎯 Patterns**: Hourly/weekly/genre insights
- **🤖 Training**: Train ML models interactively
- **🔮 Predictions**: Generate forecasts
- **📉 Performance**: Model evaluation
- **💡 Insights**: Business recommendations

## 💡 Tips

- **First time?** Check out the Data Explorer page first
- **Want to train a model?** Go to the Training page
- **Need predictions?** Use the Predictions page after training
- **Looking for insights?** Visit the Insights page

## 🆘 Troubleshooting

**Dashboard won't start?**
- Make sure Python 3.7+ is installed
- Run the install script again

**No data showing?**
- Ensure `training_data.csv` is in this folder
- Check the DATA_README.md for format requirements

**Need help?**
- Read the full README.md
- Check the code comments in each file

## 📚 Learn More

- **Full Documentation**: See README.md
- **Data Format**: See DATA_README.md
- **Streamlit Docs**: https://docs.streamlit.io

---

**Enjoy exploring your data! 🎉**
