"""
Predictions Page
Generate and analyze predictions
"""
import streamlit as st
import pandas as pd
import sys
import os
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ad_forecast.inference import inference
from utils.data_loader import load_testing_data, load_predictions
from utils.visualizations import create_distribution_plot, create_time_series_plot
from utils.metrics import calculate_regression_metrics

st.set_page_config(page_title="Predictions", page_icon="🔮", layout="wide")

st.title("🔮 Predictions")
st.markdown("Generate forecasts and analyze prediction results")

# Sidebar configuration
st.sidebar.header("⚙️ Prediction Configuration")

# Model selection
model_files = [f for f in os.listdir('.') if f.endswith('.pkl')]

if not model_files:
    st.error("❌ No trained models found. Please train a model first.")
    st.stop()

selected_model = st.sidebar.selectbox("Select Model", model_files, index=0)

# Input file
test_file = st.sidebar.text_input("Test Data File", value="testing_data.csv")

# Output file
output_file = st.sidebar.text_input("Output File", value="predictions_new.csv")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["🎯 Generate Predictions", "📊 Analyze Predictions", "📈 Visualizations", "💾 Export"])

with tab1:
    st.subheader("Generate New Predictions")
    
    # Check files
    if not os.path.exists(test_file):
        st.error(f"❌ Test file not found: {test_file}")
        st.info("Please ensure the test data file exists.")
    else:
        # Display test data info
        test_df = load_testing_data(test_file)
        
        if not test_df.empty:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("📊 Test Records", f"{len(test_df):,}")
            
            with col2:
                st.metric("📅 Date Range", 
                         f"{(test_df['BREAKDATETIMEISO'].max() - test_df['BREAKDATETIMEISO'].min()).days} days")
            
            with col3:
                st.metric("🎬 Genres", test_df['GENRE'].nunique())
            
            st.markdown("---")
            
            # Model info
            try:
                model_data = joblib.load(selected_model)
                st.info(f"**Selected Model:** {model_data.get('model_name', 'Unknown')}")
                
                if 'cv_results' in model_data:
                    best_model_name = model_data.get('model_name', '')
                    if best_model_name in model_data['cv_results']:
                        metrics = model_data['cv_results'][best_model_name]
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Training RMSE", f"{metrics.get('RMSE', 0):,.2f}")
                        with col2:
                            st.metric("Training MAE", f"{metrics.get('MAE', 0):,.2f}")
            except Exception as e:
                st.warning(f"Could not load model info: {str(e)}")
            
            st.markdown("---")
            
            # Generate predictions button
            col1, col2, col3 = st.columns([1, 2, 1])
            
            with col2:
                if st.button("🚀 Generate Predictions", type="primary", use_container_width=True):
                    with st.spinner("Generating predictions..."):
                        try:
                            # Run inference
                            predictions_df = inference(
                                model_path=selected_model,
                                input_file_path=test_file,
                                output_file_path=output_file
                            )
                            
                            st.success(f"✅ Predictions generated successfully!")
                            st.success(f"💾 Saved to: {output_file}")
                            
                            # Store in session state
                            st.session_state['latest_predictions'] = predictions_df
                            
                            # Display summary
                            st.markdown("---")
                            st.subheader("📊 Prediction Summary")
                            
                            col1, col2, col3, col4 = st.columns(4)
                            
                            with col1:
                                st.metric("Total Predictions", f"{len(predictions_df):,}")
                            
                            with col2:
                                st.metric("Mean Predicted", f"{predictions_df['VIEWS'].mean():,.0f}")
                            
                            with col3:
                                st.metric("Median Predicted", f"{predictions_df['VIEWS'].median():,.0f}")
                            
                            with col4:
                                st.metric("Max Predicted", f"{predictions_df['VIEWS'].max():,.0f}")
                            
                            # Check for issues
                            negative_count = (predictions_df['VIEWS'] < 0).sum()
                            if negative_count > 0:
                                st.warning(f"⚠️ {negative_count} negative predictions detected ({negative_count/len(predictions_df)*100:.2f}%)")
                            
                        except Exception as e:
                            st.error(f"❌ Prediction failed: {str(e)}")

with tab2:
    st.subheader("📊 Prediction Analysis")
    
    # Load predictions
    pred_df = load_predictions(output_file)
    
    if pred_df.empty:
        st.info("No predictions available. Generate predictions first.")
    else:
        # Statistics
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("Count", f"{len(pred_df):,}")
        
        with col2:
            st.metric("Mean", f"{pred_df['VIEWS'].mean():,.0f}")
        
        with col3:
            st.metric("Median", f"{pred_df['VIEWS'].median():,.0f}")
        
        with col4:
            st.metric("Std Dev", f"{pred_df['VIEWS'].std():,.0f}")
        
        with col5:
            st.metric("Range", f"{pred_df['VIEWS'].max() - pred_df['VIEWS'].min():,.0f}")
        
        st.markdown("---")
        
        # Detailed statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Distribution Statistics**")
            
            stats_df = pred_df['VIEWS'].describe().to_frame()
            stats_df.columns = ['Value']
            stats_df['Value'] = stats_df['Value'].apply(lambda x: f"{x:,.2f}")
            st.dataframe(stats_df, use_container_width=True)
        
        with col2:
            st.markdown("**Prediction Quality Checks**")
            
            quality_checks = {
                'Total Predictions': len(pred_df),
                'Negative Predictions': (pred_df['VIEWS'] < 0).sum(),
                'Zero Predictions': (pred_df['VIEWS'] == 0).sum(),
                'Very High (>200k)': (pred_df['VIEWS'] > 200000).sum(),
                'Missing Values': pred_df['VIEWS'].isnull().sum()
            }
            
            quality_df = pd.DataFrame(list(quality_checks.items()), columns=['Check', 'Count'])
            st.dataframe(quality_df, use_container_width=True, hide_index=True)
        
        # Predictions by category
        st.markdown("---")
        st.subheader("Predictions by Category")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if 'GENRE' in pred_df.columns:
                genre_pred = pred_df.groupby('GENRE')['VIEWS'].agg(['mean', 'median', 'count']).reset_index()
                genre_pred = genre_pred.sort_values('mean', ascending=False).head(10)
                
                st.markdown("**Top 10 Genres by Predicted Views**")
                st.dataframe(
                    genre_pred.rename(columns={
                        'GENRE': 'Genre',
                        'mean': 'Avg Predicted',
                        'median': 'Median Predicted',
                        'count': 'Count'
                    }).round(0),
                    use_container_width=True,
                    hide_index=True
                )
        
        with col2:
            if 'TYPE' in pred_df.columns:
                type_pred = pred_df.groupby('TYPE')['VIEWS'].agg(['mean', 'median', 'count']).reset_index()
                type_pred = type_pred.sort_values('mean', ascending=False)
                
                st.markdown("**Predictions by Program Type**")
                st.dataframe(
                    type_pred.rename(columns={
                        'TYPE': 'Type',
                        'mean': 'Avg Predicted',
                        'median': 'Median Predicted',
                        'count': 'Count'
                    }).round(0),
                    use_container_width=True,
                    hide_index=True
                )

with tab3:
    st.subheader("📈 Prediction Visualizations")
    
    pred_df = load_predictions(output_file)
    
    if pred_df.empty:
        st.info("No predictions available for visualization.")
    else:
        # Distribution plot
        fig_dist = create_distribution_plot(pred_df, 'VIEWS', 'Distribution of Predicted Views')
        st.plotly_chart(fig_dist, use_container_width=True)
        
        # Time series of predictions
        if 'BREAKDATETIMEISO' in pred_df.columns:
            st.markdown("---")
            
            # Aggregate by day
            pred_df['date'] = pred_df['BREAKDATETIMEISO'].dt.date
            daily_pred = pred_df.groupby('date')['VIEWS'].mean().reset_index()
            daily_pred['date'] = pd.to_datetime(daily_pred['date'])
            
            fig_ts = create_time_series_plot(daily_pred, 'date', 'VIEWS', 
                                            'Daily Average Predicted Views')
            st.plotly_chart(fig_ts, use_container_width=True)
        
        # Predictions by hour
        if 'BREAKDATETIMEISO' in pred_df.columns:
            st.markdown("---")
            
            pred_df['hour'] = pred_df['BREAKDATETIMEISO'].dt.hour
            hourly_pred = pred_df.groupby('hour')['VIEWS'].mean().reset_index()
            
            import plotly.express as px
            fig_hourly = px.bar(hourly_pred, x='hour', y='VIEWS',
                               title='Average Predicted Views by Hour')
            fig_hourly.update_layout(
                xaxis=dict(tickmode='linear', tick0=0, dtick=1),
                xaxis_title='Hour of Day',
                yaxis_title='Average Predicted Views',
                template='plotly_white'
            )
            st.plotly_chart(fig_hourly, use_container_width=True)

with tab4:
    st.subheader("💾 Export Predictions")
    
    pred_df = load_predictions(output_file)
    
    if pred_df.empty:
        st.info("No predictions available to export.")
    else:
        st.markdown(f"**Current predictions:** {len(pred_df):,} records")
        
        # Export options
        col1, col2 = st.columns(2)
        
        with col1:
            export_format = st.radio("Export Format", ["CSV", "Excel"])
        
        with col2:
            include_all_cols = st.checkbox("Include all columns", value=True)
        
        if not include_all_cols:
            export_cols = st.multiselect(
                "Select columns to export",
                options=pred_df.columns.tolist(),
                default=['BREAKDATETIMEISO', 'GENRE', 'TYPE', 'VIEWS']
            )
        else:
            export_cols = pred_df.columns.tolist()
        
        # Generate export
        if export_format == "CSV":
            csv = pred_df[export_cols].to_csv(index=False)
            
            st.download_button(
                label="📥 Download CSV",
                data=csv,
                file_name=f"predictions_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        else:
            # Excel export would require openpyxl
            st.info("Excel export requires openpyxl. Use CSV export for now.")
        
        st.success(f"✅ Ready to export {len(pred_df):,} predictions")

# Footer
st.markdown("---")
st.caption("Predictions | Generate and analyze forecasts")
