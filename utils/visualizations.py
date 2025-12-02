"""
Visualization utilities for Streamlit dashboard
"""
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from typing import Optional


def create_time_series_plot(df: pd.DataFrame, 
                            x_col: str = 'BREAKDATETIMEISO',
                            y_col: str = 'VIEWS',
                            title: str = 'Time Series of Views',
                            color_col: Optional[str] = None) -> go.Figure:
    """
    Create interactive time series plot
    
    Args:
        df: Input dataframe
        x_col: Column for x-axis (datetime)
        y_col: Column for y-axis
        title: Plot title
        color_col: Optional column for color grouping
        
    Returns:
        Plotly figure
    """
    if color_col:
        fig = px.line(df, x=x_col, y=y_col, color=color_col, title=title)
    else:
        fig = px.line(df, x=x_col, y=y_col, title=title)
    
    fig.update_layout(
        xaxis_title='Date/Time',
        yaxis_title=y_col,
        hovermode='x unified',
        template='plotly_white'
    )
    
    return fig


def create_distribution_plot(df: pd.DataFrame,
                             col: str = 'VIEWS',
                             title: str = 'Distribution of Views',
                             bins: int = 50) -> go.Figure:
    """
    Create distribution histogram
    
    Args:
        df: Input dataframe
        col: Column to plot
        title: Plot title
        bins: Number of bins
        
    Returns:
        Plotly figure
    """
    fig = px.histogram(df, x=col, nbins=bins, title=title,
                      labels={col: col})
    
    fig.update_layout(
        xaxis_title=col,
        yaxis_title='Frequency',
        template='plotly_white',
        showlegend=False
    )
    
    # Add mean and median lines
    mean_val = df[col].mean()
    median_val = df[col].median()
    
    fig.add_vline(x=mean_val, line_dash="dash", line_color="red",
                  annotation_text=f"Mean: {mean_val:,.0f}")
    fig.add_vline(x=median_val, line_dash="dash", line_color="green",
                  annotation_text=f"Median: {median_val:,.0f}")
    
    return fig


def create_hourly_pattern_plot(df: pd.DataFrame,
                               hour_col: str = 'hour',
                               value_col: str = 'VIEWS',
                               title: str = 'Average Views by Hour') -> go.Figure:
    """
    Create hourly pattern bar chart
    
    Args:
        df: Input dataframe
        hour_col: Column with hour values
        value_col: Column with values to aggregate
        title: Plot title
        
    Returns:
        Plotly figure
    """
    hourly_avg = df.groupby(hour_col)[value_col].mean().reset_index()
    
    fig = px.bar(hourly_avg, x=hour_col, y=value_col, title=title,
                labels={hour_col: 'Hour of Day', value_col: 'Average Views'})
    
    fig.update_layout(
        xaxis=dict(tickmode='linear', tick0=0, dtick=1),
        template='plotly_white'
    )
    
    return fig


def create_weekly_pattern_plot(df: pd.DataFrame,
                               day_col: str = 'day_name',
                               value_col: str = 'VIEWS',
                               title: str = 'Average Views by Day of Week') -> go.Figure:
    """
    Create weekly pattern bar chart
    
    Args:
        df: Input dataframe
        day_col: Column with day names
        value_col: Column with values to aggregate
        title: Plot title
        
    Returns:
        Plotly figure
    """
    # Define day order
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    weekly_avg = df.groupby(day_col)[value_col].mean().reset_index()
    weekly_avg[day_col] = pd.Categorical(weekly_avg[day_col], categories=day_order, ordered=True)
    weekly_avg = weekly_avg.sort_values(day_col)
    
    fig = px.bar(weekly_avg, x=day_col, y=value_col, title=title,
                labels={day_col: 'Day of Week', value_col: 'Average Views'})
    
    fig.update_layout(template='plotly_white')
    
    return fig


def create_genre_comparison_plot(df: pd.DataFrame,
                                 genre_col: str = 'GENRE',
                                 value_col: str = 'VIEWS',
                                 title: str = 'Average Views by Genre',
                                 top_n: int = 10) -> go.Figure:
    """
    Create genre comparison bar chart
    
    Args:
        df: Input dataframe
        genre_col: Column with genre values
        value_col: Column with values to aggregate
        title: Plot title
        top_n: Number of top genres to show
        
    Returns:
        Plotly figure
    """
    genre_avg = df.groupby(genre_col)[value_col].mean().reset_index()
    genre_avg = genre_avg.nlargest(top_n, value_col)
    genre_avg = genre_avg.sort_values(value_col, ascending=True)
    
    fig = px.bar(genre_avg, x=value_col, y=genre_col, orientation='h',
                title=title,
                labels={genre_col: 'Genre', value_col: 'Average Views'})
    
    fig.update_layout(template='plotly_white', height=400)
    
    return fig


def create_heatmap(df: pd.DataFrame,
                  x_col: str,
                  y_col: str,
                  value_col: str,
                  title: str = 'Heatmap',
                  aggfunc: str = 'mean') -> go.Figure:
    """
    Create heatmap visualization
    
    Args:
        df: Input dataframe
        x_col: Column for x-axis
        y_col: Column for y-axis
        value_col: Column for values
        title: Plot title
        aggfunc: Aggregation function ('mean', 'sum', 'count')
        
    Returns:
        Plotly figure
    """
    pivot_table = df.pivot_table(
        values=value_col,
        index=y_col,
        columns=x_col,
        aggfunc=aggfunc
    )
    
    fig = go.Figure(data=go.Heatmap(
        z=pivot_table.values,
        x=pivot_table.columns,
        y=pivot_table.index,
        colorscale='Viridis',
        hoverongaps=False
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title=x_col,
        yaxis_title=y_col,
        template='plotly_white'
    )
    
    return fig


def create_scatter_plot(df: pd.DataFrame,
                       x_col: str,
                       y_col: str,
                       title: str = 'Scatter Plot',
                       color_col: Optional[str] = None,
                       size_col: Optional[str] = None) -> go.Figure:
    """
    Create scatter plot
    
    Args:
        df: Input dataframe
        x_col: Column for x-axis
        y_col: Column for y-axis
        title: Plot title
        color_col: Optional column for color
        size_col: Optional column for size
        
    Returns:
        Plotly figure
    """
    fig = px.scatter(df, x=x_col, y=y_col, color=color_col, size=size_col,
                    title=title, template='plotly_white')
    
    fig.update_layout(
        xaxis_title=x_col,
        yaxis_title=y_col
    )
    
    return fig


def create_box_plot(df: pd.DataFrame,
                   x_col: str,
                   y_col: str,
                   title: str = 'Box Plot') -> go.Figure:
    """
    Create box plot for distribution comparison
    
    Args:
        df: Input dataframe
        x_col: Column for categories (x-axis)
        y_col: Column for values (y-axis)
        title: Plot title
        
    Returns:
        Plotly figure
    """
    fig = px.box(df, x=x_col, y=y_col, title=title,
                template='plotly_white')
    
    fig.update_layout(
        xaxis_title=x_col,
        yaxis_title=y_col
    )
    
    return fig


def create_pie_chart(df: pd.DataFrame,
                    names_col: str,
                    values_col: Optional[str] = None,
                    title: str = 'Distribution') -> go.Figure:
    """
    Create pie chart
    
    Args:
        df: Input dataframe
        names_col: Column for pie slice names
        values_col: Optional column for values (if None, counts occurrences)
        title: Plot title
        
    Returns:
        Plotly figure
    """
    if values_col is None:
        # Count occurrences
        pie_data = df[names_col].value_counts().reset_index()
        pie_data.columns = [names_col, 'count']
        values_col = 'count'
    else:
        pie_data = df.groupby(names_col)[values_col].sum().reset_index()
    
    fig = px.pie(pie_data, names=names_col, values=values_col, title=title)
    
    fig.update_layout(template='plotly_white')
    
    return fig


def create_actual_vs_predicted_plot(actual: pd.Series,
                                   predicted: pd.Series,
                                   title: str = 'Actual vs Predicted') -> go.Figure:
    """
    Create actual vs predicted scatter plot
    
    Args:
        actual: Actual values
        predicted: Predicted values
        title: Plot title
        
    Returns:
        Plotly figure
    """
    df_plot = pd.DataFrame({
        'Actual': actual,
        'Predicted': predicted
    })
    
    fig = px.scatter(df_plot, x='Actual', y='Predicted', title=title,
                    template='plotly_white')
    
    # Add diagonal line (perfect prediction)
    min_val = min(actual.min(), predicted.min())
    max_val = max(actual.max(), predicted.max())
    
    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode='lines',
        name='Perfect Prediction',
        line=dict(color='red', dash='dash')
    ))
    
    fig.update_layout(
        xaxis_title='Actual Views',
        yaxis_title='Predicted Views'
    )
    
    return fig
