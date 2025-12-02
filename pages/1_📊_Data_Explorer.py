"""
Data Explorer Page
Interactive data exploration and filtering
"""
import streamlit as st
import pandas as pd
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import load_training_data, filter_data, prepare_time_features
from utils.visualizations import create_distribution_plot, create_pie_chart

st.set_page_config(page_title="Data Explorer", page_icon="📊", layout="wide")

st.title("📊 Data Explorer")
st.markdown("Explore and analyze the ad break dataset with interactive filters")

# Load data
@st.cache_data
def load_and_prepare_data():
    df = load_training_data()
    if not df.empty:
        df = prepare_time_features(df)
    return df

df = load_and_prepare_data()

if df.empty:
    st.error("❌ No data available. Please ensure training_data.csv is in the project directory.")
    st.stop()

# Sidebar filters
st.sidebar.header("🔍 Filters")

# Genre filter
genres = ['All'] + sorted(df['GENRE'].unique().tolist())
selected_genres = st.sidebar.multiselect(
    "Select Genres",
    options=genres,
    default=['All']
)

# Program type filter
types = ['All'] + sorted(df['TYPE'].unique().tolist())
selected_types = st.sidebar.multiselect(
    "Select Program Types",
    options=types,
    default=['All']
)

# Position filter
positions = ['All'] + sorted(df['POSITIONINPROGRAMME'].unique().tolist())
selected_positions = st.sidebar.multiselect(
    "Select Position",
    options=positions,
    default=['All']
)

# Date range filter
min_date = df['BREAKDATETIMEISO'].min().date()
max_date = df['BREAKDATETIMEISO'].max().date()

date_range = st.sidebar.date_input(
    "Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

# Apply filters
filtered_df = df.copy()

if 'All' not in selected_genres:
    filtered_df = filtered_df[filtered_df['GENRE'].isin(selected_genres)]

if 'All' not in selected_types:
    filtered_df = filtered_df[filtered_df['TYPE'].isin(selected_types)]

if 'All' not in selected_positions:
    filtered_df = filtered_df[filtered_df['POSITIONINPROGRAMME'].isin(selected_positions)]

if len(date_range) == 2:
    start_date, end_date = date_range
    filtered_df = filtered_df[
        (filtered_df['BREAKDATETIMEISO'].dt.date >= start_date) &
        (filtered_df['BREAKDATETIMEISO'].dt.date <= end_date)
    ]

# Display summary
st.markdown("---")
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric("📊 Total Records", f"{len(filtered_df):,}")

with col2:
    st.metric("📺 Avg Views", f"{filtered_df['VIEWS'].mean():,.0f}")

with col3:
    st.metric("📈 Max Views", f"{filtered_df['VIEWS'].max():,.0f}")

with col4:
    st.metric("📉 Min Views", f"{filtered_df['VIEWS'].min():,.0f}")

with col5:
    st.metric("🎬 Genres", f"{filtered_df['GENRE'].nunique()}")

# Tabs for different views
tab1, tab2, tab3, tab4 = st.tabs(["📋 Data Table", "📊 Statistics", "📈 Distributions", "💾 Export"])

with tab1:
    st.subheader("Data Table")
    
    # Column selector
    all_columns = filtered_df.columns.tolist()
    default_columns = ['BREAKDATETIMEISO', 'GENRE', 'TYPE', 'POSITIONINPROGRAMME', 
                      'BREAKDURATION', 'VIEWS', 'hour', 'day_name']
    
    selected_columns = st.multiselect(
        "Select columns to display",
        options=all_columns,
        default=[col for col in default_columns if col in all_columns]
    )
    
    if selected_columns:
        # Pagination
        rows_per_page = st.selectbox("Rows per page", [10, 25, 50, 100], index=1)
        
        total_pages = len(filtered_df) // rows_per_page + (1 if len(filtered_df) % rows_per_page > 0 else 0)
        page = st.number_input("Page", min_value=1, max_value=max(1, total_pages), value=1)
        
        start_idx = (page - 1) * rows_per_page
        end_idx = start_idx + rows_per_page
        
        st.dataframe(
            filtered_df[selected_columns].iloc[start_idx:end_idx],
            use_container_width=True,
            height=400
        )
        
        st.caption(f"Showing {start_idx + 1} to {min(end_idx, len(filtered_df))} of {len(filtered_df)} records")

with tab2:
    st.subheader("Statistical Summary")
    
    # Numeric columns
    numeric_cols = filtered_df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    if numeric_cols:
        selected_stat_col = st.selectbox("Select column for detailed statistics", numeric_cols)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Descriptive Statistics**")
            stats_df = filtered_df[selected_stat_col].describe().to_frame()
            stats_df.columns = [selected_stat_col]
            st.dataframe(stats_df, use_container_width=True)
        
        with col2:
            st.markdown("**Additional Metrics**")
            additional_stats = pd.DataFrame({
                'Metric': ['Variance', 'Skewness', 'Kurtosis', 'Missing Values', 'Unique Values'],
                'Value': [
                    f"{filtered_df[selected_stat_col].var():.2f}",
                    f"{filtered_df[selected_stat_col].skew():.2f}",
                    f"{filtered_df[selected_stat_col].kurtosis():.2f}",
                    f"{filtered_df[selected_stat_col].isnull().sum()}",
                    f"{filtered_df[selected_stat_col].nunique()}"
                ]
            })
            st.dataframe(additional_stats, use_container_width=True, hide_index=True)
    
    # Categorical summary
    st.markdown("---")
    st.markdown("**Categorical Variables Summary**")
    
    cat_cols = ['GENRE', 'TYPE', 'POSITIONINPROGRAMME']
    
    for col in cat_cols:
        if col in filtered_df.columns:
            with st.expander(f"📊 {col} Distribution"):
                value_counts = filtered_df[col].value_counts()
                st.dataframe(
                    pd.DataFrame({
                        col: value_counts.index,
                        'Count': value_counts.values,
                        'Percentage': (value_counts.values / len(filtered_df) * 100).round(2)
                    }),
                    use_container_width=True,
                    hide_index=True
                )

with tab3:
    st.subheader("Data Distributions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Views distribution
        fig_dist = create_distribution_plot(filtered_df, 'VIEWS', 'Distribution of Views')
        st.plotly_chart(fig_dist, use_container_width=True)
    
    with col2:
        # Genre distribution
        fig_genre = create_pie_chart(filtered_df, 'GENRE', title='Distribution by Genre')
        st.plotly_chart(fig_genre, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Type distribution
        fig_type = create_pie_chart(filtered_df, 'TYPE', title='Distribution by Program Type')
        st.plotly_chart(fig_type, use_container_width=True)
    
    with col2:
        # Break duration distribution
        fig_duration = create_distribution_plot(filtered_df, 'BREAKDURATION', 
                                               'Distribution of Break Duration', bins=30)
        st.plotly_chart(fig_duration, use_container_width=True)

with tab4:
    st.subheader("Export Data")
    
    st.markdown("""
    Download the filtered dataset in CSV format.
    """)
    
    # Export options
    col1, col2 = st.columns(2)
    
    with col1:
        export_all_cols = st.checkbox("Export all columns", value=True)
        
        if not export_all_cols:
            export_columns = st.multiselect(
                "Select columns to export",
                options=filtered_df.columns.tolist(),
                default=default_columns
            )
        else:
            export_columns = filtered_df.columns.tolist()
    
    with col2:
        include_index = st.checkbox("Include index", value=False)
    
    # Generate CSV
    if export_columns:
        csv = filtered_df[export_columns].to_csv(index=include_index)
        
        st.download_button(
            label="📥 Download CSV",
            data=csv,
            file_name=f"filtered_data_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
        
        st.success(f"✅ Ready to download {len(filtered_df):,} records with {len(export_columns)} columns")

# Footer
st.markdown("---")
st.caption(f"Data Explorer | Showing {len(filtered_df):,} of {len(df):,} total records")
