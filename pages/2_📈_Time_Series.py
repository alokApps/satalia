"""
Time Series Analysis Page
Analyze temporal patterns and trends
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import load_training_data, prepare_time_features
from utils.visualizations import create_time_series_plot

st.set_page_config(page_title="Time Series Analysis", page_icon="📈", layout="wide")

st.title("📈 Time Series Analysis")
st.markdown("Explore temporal patterns, trends, and seasonality in ad break views")

# Load data
@st.cache_data
def load_and_prepare_data():
    df = load_training_data()
    if not df.empty:
        df = prepare_time_features(df)
    return df

df = load_and_prepare_data()

if df.empty:
    st.error("❌ No data available")
    st.stop()

# Sidebar options
st.sidebar.header("⚙️ Analysis Options")

# Aggregation level
agg_level = st.sidebar.selectbox(
    "Aggregation Level",
    ["Hourly", "Daily", "Weekly", "Monthly"]
)

# Genre filter
genres = ['All'] + sorted(df['GENRE'].unique().tolist())
selected_genre = st.sidebar.selectbox("Filter by Genre", genres)

# Apply genre filter
plot_df = df.copy()
if selected_genre != 'All':
    plot_df = plot_df[plot_df['GENRE'] == selected_genre]

# Aggregate data based on selection
if agg_level == "Hourly":
    agg_df = plot_df.groupby(plot_df['BREAKDATETIMEISO'].dt.floor('H'))['VIEWS'].mean().reset_index()
    agg_df.columns = ['datetime', 'avg_views']
elif agg_level == "Daily":
    agg_df = plot_df.groupby(plot_df['BREAKDATETIMEISO'].dt.date)['VIEWS'].mean().reset_index()
    agg_df.columns = ['datetime', 'avg_views']
    agg_df['datetime'] = pd.to_datetime(agg_df['datetime'])
elif agg_level == "Weekly":
    plot_df['week'] = plot_df['BREAKDATETIMEISO'].dt.to_period('W').dt.start_time
    agg_df = plot_df.groupby('week')['VIEWS'].mean().reset_index()
    agg_df.columns = ['datetime', 'avg_views']
elif agg_level == "Monthly":
    plot_df['month'] = plot_df['BREAKDATETIMEISO'].dt.to_period('M').dt.start_time
    agg_df = plot_df.groupby('month')['VIEWS'].mean().reset_index()
    agg_df.columns = ['datetime', 'avg_views']

# Main time series plot
st.subheader(f"📊 {agg_level} Average Views Over Time")

fig = px.line(agg_df, x='datetime', y='avg_views',
             title=f'{agg_level} Average Views' + (f' - {selected_genre}' if selected_genre != 'All' else ''))

fig.update_layout(
    xaxis_title='Date/Time',
    yaxis_title='Average Views',
    hovermode='x unified',
    template='plotly_white',
    height=500
)

st.plotly_chart(fig, use_container_width=True)

# Tabs for different analyses
tab1, tab2, tab3, tab4 = st.tabs(["📅 Seasonal Patterns", "📊 Trend Analysis", "🔄 Year-over-Year", "📈 Moving Averages"])

with tab1:
    st.subheader("Seasonal Patterns")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Monthly pattern
        monthly_avg = plot_df.groupby('month_name')['VIEWS'].mean().reset_index()
        month_order = ['January', 'February', 'March', 'April', 'May', 'June',
                      'July', 'August', 'September', 'October', 'November', 'December']
        monthly_avg['month_name'] = pd.Categorical(monthly_avg['month_name'], 
                                                   categories=month_order, ordered=True)
        monthly_avg = monthly_avg.sort_values('month_name')
        
        fig_monthly = px.bar(monthly_avg, x='month_name', y='VIEWS',
                            title='Average Views by Month')
        fig_monthly.update_layout(xaxis_title='Month', yaxis_title='Average Views',
                                 template='plotly_white')
        st.plotly_chart(fig_monthly, use_container_width=True)
    
    with col2:
        # Quarterly pattern
        quarterly_avg = plot_df.groupby('quarter')['VIEWS'].mean().reset_index()
        
        fig_quarterly = px.bar(quarterly_avg, x='quarter', y='VIEWS',
                              title='Average Views by Quarter')
        fig_quarterly.update_layout(xaxis_title='Quarter', yaxis_title='Average Views',
                                   template='plotly_white')
        st.plotly_chart(fig_quarterly, use_container_width=True)

with tab2:
    st.subheader("Trend Analysis")
    
    # Calculate rolling average
    window_size = st.slider("Moving Average Window (days)", 7, 90, 30)
    
    daily_df = plot_df.groupby(plot_df['BREAKDATETIMEISO'].dt.date)['VIEWS'].mean().reset_index()
    daily_df.columns = ['date', 'views']
    daily_df['date'] = pd.to_datetime(daily_df['date'])
    daily_df = daily_df.sort_values('date')
    
    daily_df['rolling_avg'] = daily_df['views'].rolling(window=window_size, min_periods=1).mean()
    
    fig_trend = go.Figure()
    
    fig_trend.add_trace(go.Scatter(
        x=daily_df['date'],
        y=daily_df['views'],
        mode='lines',
        name='Daily Average',
        line=dict(color='lightblue', width=1),
        opacity=0.5
    ))
    
    fig_trend.add_trace(go.Scatter(
        x=daily_df['date'],
        y=daily_df['rolling_avg'],
        mode='lines',
        name=f'{window_size}-Day Moving Average',
        line=dict(color='darkblue', width=3)
    ))
    
    fig_trend.update_layout(
        title=f'Daily Views with {window_size}-Day Moving Average',
        xaxis_title='Date',
        yaxis_title='Average Views',
        hovermode='x unified',
        template='plotly_white',
        height=500
    )
    
    st.plotly_chart(fig_trend, use_container_width=True)
    
    # Trend statistics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        overall_trend = (daily_df['rolling_avg'].iloc[-1] - daily_df['rolling_avg'].iloc[0]) / daily_df['rolling_avg'].iloc[0] * 100
        st.metric("Overall Trend", f"{overall_trend:+.2f}%")
    
    with col2:
        recent_avg = daily_df['views'].tail(30).mean()
        st.metric("Last 30 Days Avg", f"{recent_avg:,.0f}")
    
    with col3:
        volatility = daily_df['views'].std()
        st.metric("Volatility (Std Dev)", f"{volatility:,.0f}")

with tab3:
    st.subheader("Year-over-Year Comparison")
    
    # Prepare year-over-year data
    plot_df['year_month'] = plot_df['BREAKDATETIMEISO'].dt.to_period('M')
    yoy_df = plot_df.groupby(['year', 'month'])['VIEWS'].mean().reset_index()
    
    fig_yoy = px.line(yoy_df, x='month', y='VIEWS', color='year',
                     title='Year-over-Year Monthly Comparison',
                     labels={'month': 'Month', 'VIEWS': 'Average Views', 'year': 'Year'})
    
    fig_yoy.update_layout(
        xaxis=dict(tickmode='linear', tick0=1, dtick=1),
        template='plotly_white',
        height=500
    )
    
    st.plotly_chart(fig_yoy, use_container_width=True)
    
    # YoY growth rates
    if len(yoy_df['year'].unique()) > 1:
        st.markdown("**Year-over-Year Growth Rates**")
        
        years = sorted(yoy_df['year'].unique())
        growth_data = []
        
        for i in range(1, len(years)):
            prev_year = years[i-1]
            curr_year = years[i]
            
            prev_avg = yoy_df[yoy_df['year'] == prev_year]['VIEWS'].mean()
            curr_avg = yoy_df[yoy_df['year'] == curr_year]['VIEWS'].mean()
            
            growth = ((curr_avg - prev_avg) / prev_avg) * 100
            
            growth_data.append({
                'Period': f'{prev_year} → {curr_year}',
                'Growth Rate': f'{growth:+.2f}%',
                'Previous Year Avg': f'{prev_avg:,.0f}',
                'Current Year Avg': f'{curr_avg:,.0f}'
            })
        
        st.dataframe(pd.DataFrame(growth_data), use_container_width=True, hide_index=True)

with tab4:
    st.subheader("Moving Averages")
    
    col1, col2 = st.columns(2)
    
    with col1:
        ma_window_1 = st.number_input("Short-term MA (days)", 7, 60, 7)
    
    with col2:
        ma_window_2 = st.number_input("Long-term MA (days)", 14, 180, 30)
    
    # Calculate moving averages
    daily_df = plot_df.groupby(plot_df['BREAKDATETIMEISO'].dt.date)['VIEWS'].mean().reset_index()
    daily_df.columns = ['date', 'views']
    daily_df['date'] = pd.to_datetime(daily_df['date'])
    daily_df = daily_df.sort_values('date')
    
    daily_df[f'MA_{ma_window_1}'] = daily_df['views'].rolling(window=ma_window_1, min_periods=1).mean()
    daily_df[f'MA_{ma_window_2}'] = daily_df['views'].rolling(window=ma_window_2, min_periods=1).mean()
    
    fig_ma = go.Figure()
    
    fig_ma.add_trace(go.Scatter(
        x=daily_df['date'],
        y=daily_df['views'],
        mode='lines',
        name='Daily Average',
        line=dict(color='lightgray', width=1),
        opacity=0.3
    ))
    
    fig_ma.add_trace(go.Scatter(
        x=daily_df['date'],
        y=daily_df[f'MA_{ma_window_1}'],
        mode='lines',
        name=f'{ma_window_1}-Day MA',
        line=dict(color='blue', width=2)
    ))
    
    fig_ma.add_trace(go.Scatter(
        x=daily_df['date'],
        y=daily_df[f'MA_{ma_window_2}'],
        mode='lines',
        name=f'{ma_window_2}-Day MA',
        line=dict(color='red', width=2)
    ))
    
    fig_ma.update_layout(
        title='Multiple Moving Averages',
        xaxis_title='Date',
        yaxis_title='Average Views',
        hovermode='x unified',
        template='plotly_white',
        height=500
    )
    
    st.plotly_chart(fig_ma, use_container_width=True)
    
    st.info("""
    **Moving Average Crossovers:**
    - When the short-term MA crosses above the long-term MA, it may indicate an upward trend
    - When the short-term MA crosses below the long-term MA, it may indicate a downward trend
    """)

# Footer
st.markdown("---")
st.caption("Time Series Analysis | Interactive temporal pattern exploration")
