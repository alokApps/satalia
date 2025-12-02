"""
Performance Analytics Page
Deep-dive into model performance metrics
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys
import os
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import load_training_data, load_predictions
from utils.metrics import calculate_regression_metrics, calculate_residuals
from utils.visualizations import create_actual_vs_predicted_plot

st.set_page_config(page_title="Performance Analytics", page_icon="📉", layout="wide")

st.title("📉 Performance Analytics")
st.markdown("Deep-dive into model performance, errors, and feature importance")

# Load model
model_files = [f for f in os.listdir('.') if f.endswith('.pkl')]

if not model_files:
    st.warning("⚠️ No trained models found.")
    st.stop()

selected_model = st.sidebar.selectbox("Select Model", model_files)

try:
    model_data = joblib.load(selected_model)
    model_name = model_data.get('model_name', 'Unknown')
    
    st.sidebar.success(f"✅ Loaded: {model_name}")
    
    if 'cv_results' in model_data:
        cv_results = model_data['cv_results']
        
        if model_name in cv_results:
            metrics = cv_results[model_name]
            
            st.sidebar.metric("Training RMSE", f"{metrics.get('RMSE', 0):,.2f}")
            st.sidebar.metric("Training MAE", f"{metrics.get('MAE', 0):,.2f}")

except Exception as e:
    st.error(f"Error loading model: {str(e)}")
    st.stop()

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📊 Metrics Overview", "📈 Error Analysis", "🎯 Feature Importance", "📉 Residuals"])

with tab1:
    st.subheader("📊 Performance Metrics Overview")
    
    if 'cv_results' in model_data:
        st.markdown("### Cross-Validation Results")
        
        cv_df = pd.DataFrame(model_data['cv_results']).T.reset_index()
        cv_df.columns = ['Model', 'RMSE', 'MAE']
        cv_df = cv_df.sort_values('RMSE')
        
        # Highlight best model
        def highlight_best(row):
            if row['Model'] == model_name:
                return ['background-color: lightgreen'] * len(row)
            return [''] * len(row)
        
        st.dataframe(
            cv_df.style.apply(highlight_best, axis=1),
            use_container_width=True,
            hide_index=True
        )
        
        # Visualize comparison
        col1, col2 = st.columns(2)
        
        with col1:
            fig_rmse = px.bar(cv_df, x='Model', y='RMSE',
                             title='RMSE Comparison',
                             color='RMSE',
                             color_continuous_scale='Reds_r')
            fig_rmse.update_layout(template='plotly_white')
            st.plotly_chart(fig_rmse, use_container_width=True)
        
        with col2:
            fig_mae = px.bar(cv_df, x='Model', y='MAE',
                            title='MAE Comparison',
                            color='MAE',
                            color_continuous_scale='Blues_r')
            fig_mae.update_layout(template='plotly_white')
            st.plotly_chart(fig_mae, use_container_width=True)
    
    # Model details
    st.markdown("---")
    st.subheader("Model Details")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Model Type", model_name)
    
    with col2:
        if 'feature_names' in model_data:
            st.metric("Features Used", len(model_data['feature_names']))
    
    with col3:
        st.metric("Model File", selected_model)
    
    # Feature list
    if 'feature_names' in model_data:
        with st.expander("📋 View Feature List"):
            features_df = pd.DataFrame({
                'Feature': model_data['feature_names'],
                'Index': range(len(model_data['feature_names']))
            })
            st.dataframe(features_df, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("📈 Error Analysis")
    
    # Check if we have actual vs predicted data
    pred_df = load_predictions()
    
    if pred_df.empty:
        st.info("Generate predictions first to see error analysis.")
    else:
        # If we have training data with actuals for comparison
        train_df = load_training_data()
        
        if not train_df.empty and 'VIEWS' in train_df.columns:
            st.markdown("### Training Data Error Distribution")
            
            # Simulate errors for demonstration (in practice, use validation set)
            st.info("💡 For detailed error analysis, use a validation set with actual values.")
        
        # Prediction statistics
        st.markdown("### Prediction Statistics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Mean Prediction", f"{pred_df['VIEWS'].mean():,.0f}")
        
        with col2:
            st.metric("Std Dev", f"{pred_df['VIEWS'].std():,.0f}")
        
        with col3:
            st.metric("Min Prediction", f"{pred_df['VIEWS'].min():,.0f}")
        
        with col4:
            st.metric("Max Prediction", f"{pred_df['VIEWS'].max():,.0f}")
        
        # Prediction distribution
        fig_pred_dist = px.histogram(pred_df, x='VIEWS', nbins=50,
                                     title='Distribution of Predictions')
        fig_pred_dist.update_layout(template='plotly_white')
        st.plotly_chart(fig_pred_dist, use_container_width=True)
        
        # Error by segment
        st.markdown("---")
        st.subheader("Predictions by Segment")
        
        if 'GENRE' in pred_df.columns:
            genre_stats = pred_df.groupby('GENRE')['VIEWS'].agg(['mean', 'std', 'count']).reset_index()
            genre_stats = genre_stats.sort_values('mean', ascending=False)
            
            st.dataframe(
                genre_stats.rename(columns={
                    'GENRE': 'Genre',
                    'mean': 'Mean Prediction',
                    'std': 'Std Dev',
                    'count': 'Count'
                }).round(0),
                use_container_width=True,
                hide_index=True
            )

with tab3:
    st.subheader("🎯 Feature Importance")
    
    model = model_data.get('model')
    
    if model is None:
        st.warning("Model object not available for feature importance analysis.")
    else:
        # Try to get feature importance
        try:
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                feature_names = model_data.get('feature_names', [f'Feature_{i}' for i in range(len(importances))])
                
                # Create dataframe
                importance_df = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': importances
                }).sort_values('Importance', ascending=False)
                
                # Plot
                fig_importance = px.bar(
                    importance_df.head(15),
                    x='Importance',
                    y='Feature',
                    orientation='h',
                    title='Top 15 Feature Importances',
                    color='Importance',
                    color_continuous_scale='Viridis'
                )
                fig_importance.update_layout(
                    template='plotly_white',
                    height=500,
                    yaxis={'categoryorder': 'total ascending'}
                )
                st.plotly_chart(fig_importance, use_container_width=True)
                
                # Show table
                st.markdown("### All Features")
                st.dataframe(
                    importance_df.round(4),
                    use_container_width=True,
                    hide_index=True
                )
                
                # Insights
                st.markdown("---")
                st.subheader("💡 Feature Insights")
                
                top_feature = importance_df.iloc[0]['Feature']
                top_importance = importance_df.iloc[0]['Importance']
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Most Important Feature", top_feature)
                
                with col2:
                    st.metric("Importance Score", f"{top_importance:.4f}")
                
                with col3:
                    total_importance = importance_df['Importance'].sum()
                    top_5_importance = importance_df.head(5)['Importance'].sum()
                    st.metric("Top 5 Features Coverage", f"{(top_5_importance/total_importance*100):.1f}%")
            
            else:
                st.info("Feature importance not available for this model type.")
        
        except Exception as e:
            st.error(f"Error calculating feature importance: {str(e)}")

with tab4:
    st.subheader("📉 Residual Analysis")
    
    st.info("""
    **Residual Analysis** helps identify patterns in prediction errors.
    
    - **Good model**: Residuals should be randomly distributed around zero
    - **Problematic patterns**: Systematic over/under-prediction indicates model bias
    - **Outliers**: Large residuals may indicate special cases or data quality issues
    """)
    
    # For demonstration, show what residual plots would look like
    st.markdown("### Residual Plot Example")
    
    st.code("""
# To perform residual analysis, you need:
# 1. Actual values (y_true)
# 2. Predicted values (y_pred)

residuals = y_true - y_pred

# Plot residuals vs predicted values
# Good model: residuals scattered randomly around 0
# Bad model: systematic patterns visible
    """)
    
    st.markdown("""
    **How to interpret residual plots:**
    
    1. **Random scatter**: Good - model captures the pattern well
    2. **Funnel shape**: Heteroscedasticity - variance increases with predictions
    3. **Curved pattern**: Non-linearity - model missing important patterns
    4. **Clusters**: Different subgroups may need separate models
    """)

# Performance summary
st.markdown("---")
st.subheader("📋 Performance Summary")

if 'cv_results' in model_data and model_name in model_data['cv_results']:
    metrics = model_data['cv_results'][model_name]
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Model", model_name)
    
    with col2:
        st.metric("RMSE", f"{metrics.get('RMSE', 0):,.2f}")
    
    with col3:
        st.metric("MAE", f"{metrics.get('MAE', 0):,.2f}")
    
    with col4:
        # Calculate MAPE if possible
        if 'MAPE' in metrics:
            st.metric("MAPE", f"{metrics.get('MAPE', 0):.2f}%")
        else:
            st.metric("Status", "✅ Trained")

# Footer
st.markdown("---")
st.caption("Performance Analytics | Comprehensive model evaluation")
