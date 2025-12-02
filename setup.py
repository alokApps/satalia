from setuptools import setup, find_packages

setup(
    name="ad_forecast",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "pandas",
        "numpy",
        "scikit-learn",
        "xgboost",
        "statsmodels",
        "joblib",
    ],
    author="Antigravity",
    description="A package for forecasting ad break views.",
)
