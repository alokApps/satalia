"""
Ad Break Views Forecasting - Streamlit Dashboard
Main Application Entry Point
"""
import streamlit as st
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Page configuration
st.set_page_config(
    page_title="Ad Break Forecasting Dashboard",
    page_icon="📺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stMetric {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Main page content
def main():
    # Header
    st.markdown('<div class="main-header">📺 Ad Break Views Forecasting</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Interactive Dashboard for TV Ad Break Analytics & Predictions</div>', unsafe_allow_html=True)
    
    # Welcome message
    st.markdown("---")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("""
        ### Welcome to the Ad Break Forecasting Dashboard! 👋
        
        This comprehensive dashboard provides:
        
        - 📊 **Data Exploration**: Interactive data analysis and filtering
        - 📈 **Time Series Analysis**: Temporal patterns and trends
        - 🎯 **Pattern Discovery**: Hourly, weekly, and genre insights
        - 🤖 **Model Training**: Train forecasting models with custom parameters
        - 🔮 **Predictions**: Generate and analyze forecasts
        - 📉 **Performance Analytics**: Deep-dive into model performance
        - 💡 **Insights**: Business recommendations and actionable insights
        
        **Get Started:** Use the sidebar to navigate between different pages.
        """)
    
    st.markdown("---")
    
    # Quick stats section
    st.subheader("📌 Quick Overview")
    
    try:
        from utils.data_loader import load_training_data, load_predictions, get_data_summary
        
        # Load data
        train_df = load_training_data()
        pred_df = load_predictions()
        
        if not train_df.empty:
            train_summary = get_data_summary(train_df)
            
            # Display metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    label="📊 Total Records",
                    value=f"{train_summary.get('total_records', 0):,}"
                )
            
            with col2:
                st.metric(
                    label="📅 Date Range",
                    value=f"{(train_summary.get('date_range', ('N/A', 'N/A'))[1] - train_summary.get('date_range', ('N/A', 'N/A'))[0]).days} days"
                )
            
            with col3:
                st.metric(
                    label="📺 Avg Views",
                    value=f"{train_summary.get('mean_views', 0):,.0f}"
                )
            
            with col4:
                st.metric(
                    label="🎬 Unique Genres",
                    value=f"{train_summary.get('unique_genres', 0)}"
                )
            
            # Additional info
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.info(f"""
                **Training Data Period:**  
                {train_summary.get('date_range', ('N/A', 'N/A'))[0].strftime('%B %d, %Y')} to {train_summary.get('date_range', ('N/A', 'N/A'))[1].strftime('%B %d, %Y')}
                """)
            
            with col2:
                if not pred_df.empty:
                    pred_summary = get_data_summary(pred_df)
                    st.success(f"""
                    **Predictions Available:**  
                    {pred_summary.get('total_records', 0):,} predictions generated
                    """)
                else:
                    st.warning("No predictions available yet. Visit the Predictions page to generate forecasts.")
        
        else:
            st.warning("⚠️ Training data not found. Please ensure `training_data.csv` is in the project directory.")
    
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
    
    # Navigation guide
    st.markdown("---")
    st.subheader("🧭 Navigation Guide")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        **📊 Data Explorer**  
        Explore and filter the dataset interactively
        """)
    
    with col2:
        st.markdown("""
        **📈 Time Series**  
        Analyze temporal patterns and trends
        """)
    
    with col3:
        st.markdown("""
        **🎯 Patterns**  
        Discover hourly, weekly, and genre patterns
        """)
    
    with col4:
        st.markdown("""
        **🤖 Training**  
        Train custom forecasting models
        """)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        **🔮 Predictions**  
        Generate and analyze forecasts
        """)
    
    with col2:
        st.markdown("""
        **📉 Performance**  
        Evaluate model performance metrics
        """)
    
    with col3:
        st.markdown("""
        **💡 Insights**  
        Get business recommendations
        """)
    
    with col4:
        st.markdown("""
        **ℹ️ About**  
        Learn about the project
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem 0;'>
        <p>Ad Break Views Forecasting Dashboard | Built with Streamlit 🎈</p>
        <p style='font-size: 0.9rem;'>Time Series Forecasting using Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)


# Sidebar
with st.sidebar:
    st.image("https://via.placeholder.com/300x100/1f77b4/ffffff?text=Ad+Forecast", use_container_width=True)
    
    st.markdown("---")
    
    st.markdown("""
    ### 📋 Dashboard Pages
    
    Use the navigation above to explore different sections of the dashboard.
    
    ### ⚙️ Settings
    """)
    
    # Global filters (will be used across pages via session state)
    if st.checkbox("Enable Global Filters", value=False):
        st.session_state['use_global_filters'] = True
        
        st.markdown("**Filter Options:**")
        
        # Date range filter
        st.date_input("Date Range", value=[], key='global_date_range')
        
        # These will be populated when data is loaded
        st.multiselect("Genre", [], key='global_genre_filter')
        st.multiselect("Program Type", [], key='global_type_filter')
    else:
        st.session_state['use_global_filters'] = False
    
    st.markdown("---")
    
    st.markdown("""
    ### 📚 Resources
    
    - [README](README.md)
    - [Documentation](COMPREHENSIVE_SOLUTION_DOCUMENTATION.docx)
    - [GitHub Repository](#)
    
    ### 💬 Feedback
    
    Have suggestions? Let us know!
    """)


if __name__ == "__main__":
    main()
