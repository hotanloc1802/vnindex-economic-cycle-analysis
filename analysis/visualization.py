"""
Visualization functions for quantitative research analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm
from config.settings import (
    PLOT_FIGSIZE_STANDARD,
    PLOT_FIGSIZE_WIDE,
    PLOT_FIGSIZE_LARGE,
    PLOT_FIGSIZE_MATRIX,
    HISTOGRAM_BINS,
)


def plot_price_distribution(df: pd.DataFrame, price_col: str = 'Close', figsize: tuple = None):
    """
    Plot histogram and boxplot of price distribution.
    
    Replicates the visualization from the original notebook (Cell 5).
    
    Args:
        df: DataFrame with price column
        price_col: Name of price column
        figsize: Figure size. If None, uses default from config.
    """
    if figsize is None:
        figsize = PLOT_FIGSIZE_WIDE
    
    fig, axs = plt.subplots(1, 2, figsize=figsize)
    data = df[price_col]
    
    # Histogram with normal curve
    axs[0].hist(data, bins=HISTOGRAM_BINS, color='skyblue', edgecolor='black', density=True)
    axs[0].set_title('Histogram of Close Prices with Normal Curve')
    axs[0].set_xlabel('Close Price')
    axs[0].set_ylabel('Density')
    axs[0].grid(axis='y')
    
    # Add normal distribution curve
    mu, std = norm.fit(data)
    xmin, xmax = axs[0].get_xlim()
    x = np.linspace(xmin, xmax, 100)
    p = norm.pdf(x, mu, std)
    axs[0].plot(x, p, 'r', linewidth=2)
    
    # Boxplot
    sns.boxplot(x=data, ax=axs[1], color='lightgreen')
    axs[1].set_title('Boxplot of Close Prices')
    axs[1].set_xlabel('Close Price')
    axs[1].grid(True)
    
    plt.tight_layout()
    plt.show()


def plot_correlation_matrix(df: pd.DataFrame, figsize: tuple = None, title: str = 'Correlation Matrix'):
    """
    Plot correlation matrix heatmap.
    
    Args:
        df: DataFrame with numeric columns
        figsize: Figure size. If None, uses default from config.
        title: Plot title
    """
    if figsize is None:
        figsize = PLOT_FIGSIZE_MATRIX
    
    correlation_matrix = df.corr()
    
    plt.figure(figsize=figsize)
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title(title)
    plt.show()


def plot_time_series(df: pd.DataFrame, y_col: str, x_col: str = None, figsize: tuple = None, title: str = None):
    """
    Plot time series data.
    
    Args:
        df: DataFrame with time series data
        y_col: Name of y-axis column
        x_col: Name of x-axis column. If None, uses index.
        figsize: Figure size. If None, uses default from config.
        title: Plot title
    """
    if figsize is None:
        figsize = PLOT_FIGSIZE_STANDARD
    
    plt.figure(figsize=figsize)
    
    if x_col is None:
        plt.plot(df.index, df[y_col], label=y_col, color='b')
    else:
        plt.plot(df[x_col], df[y_col], label=y_col, color='b')
    
    if title:
        plt.title(title)
    plt.xlabel(x_col if x_col else 'Date')
    plt.ylabel(y_col)
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.show()


def plot_actual_vs_predicted(
    actual: np.ndarray,
    predicted: np.ndarray,
    figsize: tuple = None,
    title: str = 'Actual vs Predicted'
):
    """
    Plot actual vs predicted values.
    
    Args:
        actual: Array of actual values
        predicted: Array of predicted values
        figsize: Figure size. If None, uses default from config.
        title: Plot title
    """
    if figsize is None:
        figsize = PLOT_FIGSIZE_STANDARD
    
    plt.figure(figsize=figsize)
    plt.plot(actual, color='blue', label='Actual')
    plt.plot(predicted, color='red', label='Predicted', linestyle='--')
    plt.title(title)
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_stage_comparison(df: pd.DataFrame, value_col: str, stage_col: str = 'Stage', figsize: tuple = None):
    """
    Plot boxplots comparing values across economic stages.
    
    Args:
        df: DataFrame with value and stage columns
        value_col: Name of value column to plot
        stage_col: Name of stage column
        figsize: Figure size. If None, uses default from config.
    """
    if figsize is None:
        figsize = PLOT_FIGSIZE_WIDE
    
    plt.figure(figsize=figsize)
    sns.boxplot(x=stage_col, y=value_col, data=df, palette='Set2')
    plt.title(f'{value_col} by Economic Stage')
    plt.ylabel(value_col)
    plt.xlabel('Economic Stage')
    plt.grid(True)
    plt.show()




