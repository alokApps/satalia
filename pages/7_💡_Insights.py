"""
Insights & Recommendations Page
Business insights and actionable recommendations
"""
import streamlit as st
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import load_training_data, prepare_time_features

st.set_page_config(page_title="Insights", page_icon="💡", layout="wide")

st.title("💡 Insights & Recommendations")
st.markdown("Automated insights and actionable business recommendations")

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

# Generate insights
st.subheader("🔍 Automated Insights")

# Peak viewing insights
peak_hour = df.groupby('hour')['VIEWS'].mean().idxmax()
peak_day = df.groupby('day_name')['VIEWS'].mean().idxmax()
top_genre = df.groupby('GENRE')['VIEWS'].mean().idxmax()

col1, col2, col3 = st.columns(3)

with col1:
    st.info(f"""
    **⏰ Peak Viewing Time**
    
    {int(peak_hour)}:00 is the optimal hour for ad placement, with the highest average viewership.
    """)

with col2:
    st.info(f"""
    **📅 Best Day**
    
    {peak_day} shows the highest average viewership across all programs.
    """)

with col3:
    st.info(f"""
    **🎬 Top Genre**
    
    {top_genre} attracts the most viewers on average.
    """)

# Detailed insights
st.markdown("---")
st.subheader("📊 Detailed Analysis")

tab1, tab2, tab3, tab4 = st.tabs(["⏰ Timing", "🎯 Targeting", "💰 Revenue", "🚀 Optimization"])

with tab1:
    st.markdown("### Timing Recommendations")
    
    # Best hours
    hourly_avg = df.groupby('hour')['VIEWS'].mean().sort_values(ascending=False)
    
    st.markdown("**🌟 Prime Time Slots (Top 5 Hours)**")
    
    for i, (hour, views) in enumerate(hourly_avg.head(5).items(), 1):
        st.success(f"#{i}: **{int(hour)}:00** - Avg {views:,.0f} views")
    
    st.markdown("---")
    
    # Weekend vs Weekday
    weekend_avg = df[df['is_weekend'] == True]['VIEWS'].mean()
    weekday_avg = df[df['is_weekend'] == False]['VIEWS'].mean()
    
    if weekend_avg > weekday_avg:
        diff_pct = ((weekend_avg - weekday_avg) / weekday_avg) * 100
        st.info(f"""
        **📈 Weekend Opportunity**
        
        Weekend viewership is {diff_pct:.1f}% higher than weekdays. Consider increasing ad inventory on weekends.
        """)
    else:
        diff_pct = ((weekday_avg - weekend_avg) / weekend_avg) * 100
        st.info(f"""
        **📈 Weekday Strength**
        
        Weekday viewership is {diff_pct:.1f}% higher than weekends. Focus on weekday programming.
        """)

with tab2:
    st.markdown("### Targeting Recommendations")
    
    # Genre analysis
    genre_stats = df.groupby('GENRE')['VIEWS'].agg(['mean', 'count']).reset_index()
    genre_stats = genre_stats.sort_values('mean', ascending=False)
    
    st.markdown("**🎯 High-Value Genres**")
    
    top_genres = genre_stats.head(5)
    
    for i, row in top_genres.iterrows():
        st.success(f"""
        **{row['GENRE']}**
        - Avg Views: {row['mean']:,.0f}
        - Ad Breaks: {int(row['count']):,}
        - Recommendation: Premium pricing tier
        """)
    
    st.markdown("---")
    
    # Program type insights
    type_avg = df.groupby('TYPE')['VIEWS'].mean().sort_values(ascending=False)
    
    st.markdown("**📺 Program Type Performance**")
    
    for program_type, avg_views in type_avg.head(3).items():
        st.info(f"**{program_type}**: {avg_views:,.0f} avg views")

with tab3:
    st.markdown("### Revenue Optimization")
    
    st.markdown("**💰 Revenue Impact Calculator**")
    
    # Simple revenue calculator
    col1, col2 = st.columns(2)
    
    with col1:
        cpm = st.number_input("CPM (Cost per 1000 views)", value=10.0, min_value=0.1, step=0.5)
    
    with col2:
        total_ad_breaks = st.number_input("Projected Ad Breaks", value=1000, min_value=1, step=100)
    
    # Calculate potential revenue
    avg_views = df['VIEWS'].mean()
    total_views = avg_views * total_ad_breaks
    revenue = (total_views / 1000) * cpm
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Projected Total Views", f"{total_views:,.0f}")
    
    with col2:
        st.metric("Estimated Revenue", f"${revenue:,.2f}")
    
    with col3:
        st.metric("Revenue per Ad Break", f"${revenue/total_ad_breaks:,.2f}")
    
    # Optimization suggestions
    st.markdown("---")
    st.markdown("**💡 Revenue Optimization Strategies**")
    
    st.success("""
    **1. Dynamic Pricing**
    - Charge premium rates during peak hours ({int(peak_hour)}:00)
    - Offer discounts during low-viewership hours to fill inventory
    """.format(peak_hour=peak_hour))
    
    st.success(f"""
    **2. Genre-Based Pricing**
    - Premium tier: {top_genre} and other high-performing genres
    - Standard tier: Mid-range genres
    - Value tier: Lower-viewership genres
    """)
    
    st.success("""
    **3. Day-Part Optimization**
    - Prime time (18:00-22:00): Premium inventory
    - Daytime (09:00-17:00): Standard rates
    - Late night/Early morning: Discounted rates
    """)

with tab4:
    st.markdown("### Optimization Recommendations")
    
    st.markdown("**🚀 Actionable Recommendations**")
    
    # Calculate some metrics for recommendations
    low_hour = df.groupby('hour')['VIEWS'].mean().idxmin()
    low_genre = df.groupby('GENRE')['VIEWS'].mean().idxmin()
    
    recommendations = [
        {
            "priority": "🔴 High",
            "category": "Inventory Management",
            "recommendation": f"Increase ad slots during peak hour ({int(peak_hour)}:00) to maximize revenue",
            "impact": "High revenue increase"
        },
        {
            "priority": "🔴 High",
            "category": "Pricing Strategy",
            "recommendation": f"Implement premium pricing for {top_genre} content",
            "impact": "15-25% revenue uplift"
        },
        {
            "priority": "🟡 Medium",
            "category": "Content Strategy",
            "recommendation": f"Consider reducing {low_genre} programming during low-viewership hours",
            "impact": "Cost optimization"
        },
        {
            "priority": "🟡 Medium",
            "category": "Ad Placement",
            "recommendation": "Optimize ad break positioning - 'CENTRE' vs 'END' based on performance",
            "impact": "Improved viewer retention"
        },
        {
            "priority": "🟢 Low",
            "category": "Forecasting",
            "recommendation": "Implement real-time forecasting for dynamic ad pricing",
            "impact": "Long-term revenue optimization"
        },
        {
            "priority": "🟢 Low",
            "category": "Analytics",
            "recommendation": "Set up automated alerts for viewership anomalies",
            "impact": "Proactive inventory management"
        }
    ]
    
    for rec in recommendations:
        with st.expander(f"{rec['priority']} - {rec['category']}"):
            st.markdown(f"**Recommendation:** {rec['recommendation']}")
            st.markdown(f"**Expected Impact:** {rec['impact']}")

# Key metrics summary
st.markdown("---")
st.subheader("📈 Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Avg Viewership", f"{df['VIEWS'].mean():,.0f}")

with col2:
    st.metric("Peak Hour", f"{int(peak_hour)}:00")

with col3:
    st.metric("Best Day", peak_day)

with col4:
    st.metric("Top Genre", top_genre)

# Export insights
st.markdown("---")
st.subheader("💾 Export Insights Report")

if st.button("📥 Generate Insights Report"):
    # Create insights report
    report = f"""
# Ad Break Views Forecasting - Insights Report
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

## Key Findings

### Timing Insights
- **Peak Hour**: {int(peak_hour)}:00
- **Best Day**: {peak_day}
- **Weekend vs Weekday**: {'Weekend' if weekend_avg > weekday_avg else 'Weekday'} performs better

### Content Insights
- **Top Genre**: {top_genre}
- **Average Views**: {df['VIEWS'].mean():,.0f}
- **Total Ad Breaks Analyzed**: {len(df):,}

### Recommendations
1. Optimize ad inventory during peak hours
2. Implement genre-based pricing strategy
3. Focus on high-performing content types
4. Consider dynamic pricing based on forecasts

## Detailed Statistics
- Mean Views: {df['VIEWS'].mean():,.0f}
- Median Views: {df['VIEWS'].median():,.0f}
- Std Dev: {df['VIEWS'].std():,.0f}
- Date Range: {df['BREAKDATETIMEISO'].min().date()} to {df['BREAKDATETIMEISO'].max().date()}
"""
    
    st.download_button(
        label="📥 Download Report (Markdown)",
        data=report,
        file_name=f"insights_report_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.md",
        mime="text/markdown"
    )
    
    st.success("✅ Report ready for download!")

# Footer
st.markdown("---")
st.caption("Insights & Recommendations | Data-driven business intelligence")
