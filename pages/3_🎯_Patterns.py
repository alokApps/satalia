"""
Pattern Discovery Page
Discover hourly, weekly, and genre patterns
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import load_training_data, prepare_time_features
from utils.visualizations import (create_hourly_pattern_plot, create_weekly_pattern_plot,
                                  create_genre_comparison_plot, create_heatmap, create_box_plot)

st.set_page_config(page_title="Pattern Discovery", page_icon="🎯", layout="wide")

st.title("🎯 Pattern Discovery")
st.markdown("Uncover hidden patterns in viewing behavior across time, genres, and program types")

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

# Tabs for different pattern analyses
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "⏰ Hourly Patterns", 
    "📅 Weekly Patterns", 
    "🎬 Genre Analysis",
    "🔥 Heatmaps",
    "📊 Correlations"
])

with tab1:
    st.subheader("⏰ Hourly Viewing Patterns")
    
    # Hourly pattern
    fig_hourly = create_hourly_pattern_plot(df)
    st.plotly_chart(fig_hourly, use_container_width=True)
    
    # Peak hours analysis
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**📈 Peak Viewing Hours**")
        hourly_avg = df.groupby('hour')['VIEWS'].mean().sort_values(ascending=False)
        top_hours = hourly_avg.head(5)
        
        peak_data = pd.DataFrame({
            'Hour': [f"{int(h)}:00" for h in top_hours.index],
            'Avg Views': [f"{v:,.0f}" for v in top_hours.values],
            'Rank': range(1, 6)
        })
        st.dataframe(peak_data, use_container_width=True, hide_index=True)
    
    with col2:
        st.markdown("**📉 Low Viewing Hours**")
        bottom_hours = hourly_avg.tail(5).sort_values()
        
        low_data = pd.DataFrame({
            'Hour': [f"{int(h)}:00" for h in bottom_hours.index],
            'Avg Views': [f"{v:,.0f}" for v in bottom_hours.values]
        })
        st.dataframe(low_data, use_container_width=True, hide_index=True)
    
    # Hour by genre
    st.markdown("---")
    st.subheader("Hourly Patterns by Genre")
    
    selected_genres = st.multiselect(
        "Select genres to compare",
        options=sorted(df['GENRE'].unique()),
        default=sorted(df['GENRE'].unique())[:5]
    )
    
    if selected_genres:
        genre_hourly = df[df['GENRE'].isin(selected_genres)].groupby(['hour', 'GENRE'])['VIEWS'].mean().reset_index()
        
        fig_genre_hourly = px.line(genre_hourly, x='hour', y='VIEWS', color='GENRE',
                                   title='Average Views by Hour and Genre')
        fig_genre_hourly.update_layout(
            xaxis=dict(tickmode='linear', tick0=0, dtick=1),
            xaxis_title='Hour of Day',
            yaxis_title='Average Views',
            template='plotly_white',
            height=500
        )
        st.plotly_chart(fig_genre_hourly, use_container_width=True)

with tab2:
    st.subheader("📅 Weekly Viewing Patterns")
    
    # Weekly pattern
    fig_weekly = create_weekly_pattern_plot(df)
    st.plotly_chart(fig_weekly, use_container_width=True)
    
    # Weekend vs Weekday
    col1, col2 = st.columns(2)
    
    with col1:
        weekend_avg = df[df['is_weekend'] == True]['VIEWS'].mean()
        weekday_avg = df[df['is_weekend'] == False]['VIEWS'].mean()
        
        st.metric("Weekend Average", f"{weekend_avg:,.0f}")
        st.metric("Weekday Average", f"{weekday_avg:,.0f}")
        
        diff_pct = ((weekend_avg - weekday_avg) / weekday_avg) * 100
        st.metric("Weekend vs Weekday", f"{diff_pct:+.1f}%")
    
    with col2:
        # Day of week distribution
        day_stats = df.groupby('day_name')['VIEWS'].agg(['mean', 'median', 'std']).reset_index()
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        day_stats['day_name'] = pd.Categorical(day_stats['day_name'], categories=day_order, ordered=True)
        day_stats = day_stats.sort_values('day_name')
        
        st.dataframe(
            day_stats.rename(columns={
                'day_name': 'Day',
                'mean': 'Mean Views',
                'median': 'Median Views',
                'std': 'Std Dev'
            }).round(0),
            use_container_width=True,
            hide_index=True
        )
    
    # Hour × Day heatmap
    st.markdown("---")
    st.subheader("Hour × Day of Week Heatmap")
    
    fig_heatmap_day = create_heatmap(df, 'hour', 'day_name', 'VIEWS',
                                     title='Average Views by Hour and Day of Week')
    st.plotly_chart(fig_heatmap_day, use_container_width=True)

with tab3:
    st.subheader("🎬 Genre Analysis")
    
    # Top genres
    col1, col2 = st.columns([2, 1])
    
    with col1:
        top_n = st.slider("Number of top genres to display", 5, 20, 10)
        fig_genre = create_genre_comparison_plot(df, top_n=top_n)
        st.plotly_chart(fig_genre, use_container_width=True)
    
    with col2:
        st.markdown("**Genre Statistics**")
        genre_stats = df.groupby('GENRE')['VIEWS'].agg(['count', 'mean', 'median']).reset_index()
        genre_stats = genre_stats.sort_values('mean', ascending=False).head(10)
        
        st.dataframe(
            genre_stats.rename(columns={
                'GENRE': 'Genre',
                'count': 'Count',
                'mean': 'Avg Views',
                'median': 'Median Views'
            }).round(0),
            use_container_width=True,
            hide_index=True
        )
    
    # Genre box plot
    st.markdown("---")
    st.subheader("Genre Distribution Comparison")
    
    selected_genres_box = st.multiselect(
        "Select genres for box plot comparison",
        options=sorted(df['GENRE'].unique()),
        default=sorted(df['GENRE'].value_counts().head(8).index.tolist())
    )
    
    if selected_genres_box:
        fig_box = create_box_plot(
            df[df['GENRE'].isin(selected_genres_box)],
            'GENRE', 'VIEWS',
            'Views Distribution by Genre'
        )
        st.plotly_chart(fig_box, use_container_width=True)
    
    # Program type analysis
    st.markdown("---")
    st.subheader("Program Type Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        type_avg = df.groupby('TYPE')['VIEWS'].mean().sort_values(ascending=False)
        
        fig_type = px.bar(
            x=type_avg.values,
            y=type_avg.index,
            orientation='h',
            title='Average Views by Program Type',
            labels={'x': 'Average Views', 'y': 'Program Type'}
        )
        fig_type.update_layout(template='plotly_white')
        st.plotly_chart(fig_type, use_container_width=True)
    
    with col2:
        position_avg = df.groupby('POSITIONINPROGRAMME')['VIEWS'].mean().sort_values(ascending=False)
        
        fig_position = px.bar(
            x=position_avg.values,
            y=position_avg.index,
            orientation='h',
            title='Average Views by Ad Position',
            labels={'x': 'Average Views', 'y': 'Position'}
        )
        fig_position.update_layout(template='plotly_white')
        st.plotly_chart(fig_position, use_container_width=True)

with tab4:
    st.subheader("🔥 Pattern Heatmaps")
    
    heatmap_type = st.selectbox(
        "Select heatmap type",
        ["Hour × Day of Week", "Hour × Month", "Day × Month", "Genre × Hour"]
    )
    
    if heatmap_type == "Hour × Day of Week":
        fig = create_heatmap(df, 'hour', 'day_name', 'VIEWS',
                            'Average Views: Hour × Day of Week')
    elif heatmap_type == "Hour × Month":
        fig = create_heatmap(df, 'hour', 'month_name', 'VIEWS',
                            'Average Views: Hour × Month')
    elif heatmap_type == "Day × Month":
        df_temp = df.copy()
        df_temp['day'] = df_temp['BREAKDATETIMEISO'].dt.day
        fig = create_heatmap(df_temp, 'day', 'month_name', 'VIEWS',
                            'Average Views: Day × Month')
    else:  # Genre × Hour
        # Limit to top genres for readability
        top_genres = df['GENRE'].value_counts().head(15).index.tolist()
        df_temp = df[df['GENRE'].isin(top_genres)]
        fig = create_heatmap(df_temp, 'hour', 'GENRE', 'VIEWS',
                            'Average Views: Genre × Hour')
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.info("""
    **How to read heatmaps:**
    - Darker colors indicate higher average views
    - Lighter colors indicate lower average views
    - Use these patterns to identify optimal ad placement times
    """)

with tab5:
    st.subheader("📊 Feature Correlations")
    
    # Numeric features for correlation
    numeric_features = ['VIEWS', 'BREAKDURATION', 'hour', 'dayofweek', 'month', 'quarter']
    
    if 'PRODUCTIONYEAR' in df.columns:
        df_corr = df[numeric_features + ['PRODUCTIONYEAR']].copy()
        df_corr['program_age'] = df_corr['PRODUCTIONYEAR'].max() - df_corr['PRODUCTIONYEAR']
        numeric_features.append('program_age')
    else:
        df_corr = df[numeric_features].copy()
    
    # Calculate correlation matrix
    corr_matrix = df_corr[numeric_features].corr()
    
    # Correlation heatmap
    fig_corr = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdBu',
        zmid=0,
        text=corr_matrix.values.round(2),
        texttemplate='%{text}',
        textfont={"size": 10},
        colorbar=dict(title="Correlation")
    ))
    
    fig_corr.update_layout(
        title='Feature Correlation Matrix',
        template='plotly_white',
        height=600
    )
    
    st.plotly_chart(fig_corr, use_container_width=True)
    
    # Top correlations with VIEWS
    st.markdown("**Strongest Correlations with VIEWS**")
    
    views_corr = corr_matrix['VIEWS'].drop('VIEWS').sort_values(ascending=False)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Positive Correlations**")
        positive_corr = views_corr[views_corr > 0].head(5)
        if len(positive_corr) > 0:
            st.dataframe(
                pd.DataFrame({
                    'Feature': positive_corr.index,
                    'Correlation': positive_corr.values.round(3)
                }),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No positive correlations found")
    
    with col2:
        st.markdown("**Negative Correlations**")
        negative_corr = views_corr[views_corr < 0].tail(5).sort_values()
        if len(negative_corr) > 0:
            st.dataframe(
                pd.DataFrame({
                    'Feature': negative_corr.index,
                    'Correlation': negative_corr.values.round(3)
                }),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No negative correlations found")

# Key insights
st.markdown("---")
st.subheader("💡 Key Pattern Insights")

col1, col2, col3 = st.columns(3)

with col1:
    peak_hour = df.groupby('hour')['VIEWS'].mean().idxmax()
    st.success(f"**Peak Hour:** {int(peak_hour)}:00")

with col2:
    peak_day = df.groupby('day_name')['VIEWS'].mean().idxmax()
    st.success(f"**Peak Day:** {peak_day}")

with col3:
    top_genre = df.groupby('GENRE')['VIEWS'].mean().idxmax()
    st.success(f"**Top Genre:** {top_genre}")

# Footer
st.markdown("---")
st.caption("Pattern Discovery | Uncover viewing behavior patterns")
