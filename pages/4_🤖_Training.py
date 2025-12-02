"""
Model Training Page
Interactive model training interface
"""
import streamlit as st
import pandas as pd
import sys
import os
import joblib
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ad_forecast.training import training
from utils.data_loader import load_training_data

st.set_page_config(page_title="Model Training", page_icon="🤖", layout="wide")

st.title("🤖 Model Training")
st.markdown("Train forecasting models with custom parameters and compare performance")

# Training configuration
st.sidebar.header("⚙️ Training Configuration")

# File selection
train_file = st.sidebar.text_input("Training Data File", value="training_data.csv")

# Model parameters
st.sidebar.subheader("Model Parameters")

n_splits = st.sidebar.slider("Cross-Validation Splits", 2, 5, 3,
                             help="Number of time series CV splits for model selection")

# Advanced options
with st.sidebar.expander("🔧 Advanced Options"):
    save_model_name = st.text_input("Model Save Name", value="model_trained.pkl")
    show_detailed_logs = st.checkbox("Show Detailed Logs", value=True)

# Main content
tab1, tab2, tab3 = st.tabs(["🎯 Train Model", "📊 Training History", "ℹ️ About"])

with tab1:
    st.subheader("Train New Model")
    
    # Check if training file exists
    if not os.path.exists(train_file):
        st.error(f"❌ Training file not found: {train_file}")
        st.info("Please ensure the training data file exists in the project directory.")
        st.stop()
    
    # Display data info
    df = load_training_data(train_file)
    
    if not df.empty:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("📊 Records", f"{len(df):,}")
        
        with col2:
            st.metric("📅 Date Range", f"{(df['BREAKDATETIMEISO'].max() - df['BREAKDATETIMEISO'].min()).days} days")
        
        with col3:
            st.metric("🎬 Genres", df['GENRE'].nunique())
        
        with col4:
            st.metric("📺 Avg Views", f"{df['VIEWS'].mean():,.0f}")
    
    st.markdown("---")
    
    # Training button
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        if st.button("🚀 Start Training", type="primary", use_container_width=True):
            # Training process
            with st.spinner("Training models... This may take a few minutes."):
                try:
                    # Progress tracking
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    status_text.text("Loading data...")
                    progress_bar.progress(10)
                    
                    status_text.text("Preprocessing features...")
                    progress_bar.progress(20)
                    
                    status_text.text("Training models with cross-validation...")
                    progress_bar.progress(30)
                    
                    # Run training
                    result = training(
                        train_file_path=train_file,
                        model_save_path=save_model_name,
                        n_splits=n_splits
                    )
                    
                    progress_bar.progress(100)
                    status_text.text("Training complete!")
                    
                    # Store results in session state
                    st.session_state['training_result'] = result
                    st.session_state['training_timestamp'] = datetime.now()
                    
                    st.success("✅ Model training completed successfully!")
                    
                    # Display results
                    st.markdown("---")
                    st.subheader("📊 Training Results")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("🏆 Best Model", result['best_model_name'])
                        
                        best_metrics = result['cv_results'][result['best_model_name']]
                        st.metric("RMSE", f"{best_metrics['RMSE']:,.2f}")
                        st.metric("MAE", f"{best_metrics['MAE']:,.2f}")
                    
                    with col2:
                        st.markdown("**Cross-Validation Results**")
                        
                        cv_df = pd.DataFrame(result['cv_results']).T
                        cv_df['Model'] = cv_df.index
                        cv_df = cv_df[['Model', 'RMSE', 'MAE']]
                        cv_df['Selected'] = cv_df['Model'] == result['best_model_name']
                        
                        st.dataframe(
                            cv_df.style.highlight_max(subset=['Selected'], color='lightgreen'),
                            use_container_width=True,
                            hide_index=True
                        )
                    
                    # Model comparison chart
                    import plotly.graph_objects as go
                    
                    fig = go.Figure()
                    
                    models = list(result['cv_results'].keys())
                    rmse_values = [result['cv_results'][m]['RMSE'] for m in models]
                    mae_values = [result['cv_results'][m]['MAE'] for m in models]
                    
                    fig.add_trace(go.Bar(
                        name='RMSE',
                        x=models,
                        y=rmse_values,
                        marker_color='indianred'
                    ))
                    
                    fig.add_trace(go.Bar(
                        name='MAE',
                        x=models,
                        y=mae_values,
                        marker_color='lightsalmon'
                    ))
                    
                    fig.update_layout(
                        title='Model Performance Comparison',
                        xaxis_title='Model',
                        yaxis_title='Error',
                        barmode='group',
                        template='plotly_white'
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.info(f"💾 Model saved as: {save_model_name}")
                    
                except Exception as e:
                    st.error(f"❌ Training failed: {str(e)}")
                    import traceback
                    if show_detailed_logs:
                        st.code(traceback.format_exc())

with tab2:
    st.subheader("📊 Training History")
    
    if 'training_result' in st.session_state:
        st.success(f"Last training: {st.session_state['training_timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
        
        result = st.session_state['training_result']
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Best Model Performance**")
            st.metric("Model", result['best_model_name'])
            
            best_metrics = result['cv_results'][result['best_model_name']]
            
            metric_df = pd.DataFrame({
                'Metric': ['RMSE', 'MAE'],
                'Value': [f"{best_metrics['RMSE']:,.2f}", f"{best_metrics['MAE']:,.2f}"]
            })
            st.dataframe(metric_df, use_container_width=True, hide_index=True)
        
        with col2:
            st.markdown("**All Models Comparison**")
            
            cv_df = pd.DataFrame(result['cv_results']).T.reset_index()
            cv_df.columns = ['Model', 'RMSE', 'MAE']
            cv_df = cv_df.sort_values('RMSE')
            
            st.dataframe(cv_df, use_container_width=True, hide_index=True)
    else:
        st.info("No training history available. Train a model to see results here.")

with tab3:
    st.subheader("ℹ️ About Model Training")
    
    st.markdown("""
    ### How It Works
    
    This page allows you to train forecasting models using your data with the following process:
    
    1. **Data Loading**: Loads the training data from the specified CSV file
    2. **Feature Engineering**: Extracts temporal features (hour, day, month, etc.)
    3. **Model Selection**: Trains multiple models (XGBoost, Random Forest, SARIMAX)
    4. **Cross-Validation**: Uses Time Series Split to prevent data leakage
    5. **Best Model Selection**: Chooses the model with lowest RMSE
    6. **Model Saving**: Saves the trained model for future predictions
    
    ### Models Evaluated
    
    - **XGBoost**: Gradient boosting algorithm, excellent for tabular data
    - **Random Forest**: Ensemble of decision trees, robust and stable
    - **SARIMAX**: Classical time series model with exogenous variables
    
    ### Metrics Explained
    
    - **RMSE (Root Mean Squared Error)**: Measures average prediction error, penalizes large errors
    - **MAE (Mean Absolute Error)**: Average absolute difference between predictions and actuals
    
    ### Best Practices
    
    - Use at least 3 CV splits for reliable performance estimates
    - Ensure training data covers multiple seasons/patterns
    - Monitor both RMSE and MAE for comprehensive evaluation
    - Save models with descriptive names for easy identification
    
    ### Tips
    
    - Training may take 2-5 minutes depending on data size
    - Larger datasets provide better model performance
    - More CV splits = more reliable estimates but longer training time
    """)

# Footer
st.markdown("---")
st.caption("Model Training | Train custom forecasting models with automated selection")
