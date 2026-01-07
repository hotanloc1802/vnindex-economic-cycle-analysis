"""
Economic cycle analysis using clustering and statistical tests.
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy import stats
from config.settings import (
    KMEANS_N_CLUSTERS,
    KMEANS_RANDOM_STATE,
    KMEANS_ELBOW_MAX_K,
    ECONOMIC_STAGES,
    ANOVA_ALPHA,
    YEAR_CUTOFF,
)


def identify_economic_stages(
    df: pd.DataFrame,
    macro_columns: list = None,
    n_clusters: int = None,
    random_state: int = None
) -> pd.DataFrame:
    """
    Identify economic stages using K-Means clustering.
    
    This replicates the exact clustering logic from the original notebook (Cell 18).
    
    Args:
        df: DataFrame with macroeconomic indicators (GDP, Inflation, Unemployment_rate)
        macro_columns: List of column names to use for clustering. If None, uses ['GDP', 'Inflation', 'Unemployment_rate']
        n_clusters: Number of clusters. If None, uses default from config.
        random_state: Random state for reproducibility. If None, uses default from config.
    
    Returns:
        DataFrame with 'Cluster' column added
    """
    if macro_columns is None:
        macro_columns = ['GDP', 'Inflation', 'Unemployment_rate']
    
    # Filter to only use columns that exist in the DataFrame
    available_macro_columns = [col for col in macro_columns if col in df.columns]
    
    if len(available_macro_columns) == 0:
        raise ValueError(
            f"No macroeconomic columns found for clustering. "
            f"Available columns: {list(df.columns)}. "
            f"Expected: {macro_columns}"
        )
    
    if len(available_macro_columns) < len(macro_columns):
        missing = [col for col in macro_columns if col not in df.columns]
        print(f"Note: Using available columns {available_macro_columns}. Missing: {missing}")
    
    if n_clusters is None:
        n_clusters = KMEANS_N_CLUSTERS
    if random_state is None:
        random_state = KMEANS_RANDOM_STATE
    
    df = df.copy()
    
    # Filter data before cutoff year
    df_filtered = df[df.index < YEAR_CUTOFF] if isinstance(df.index, pd.DatetimeIndex) else df[df.index < YEAR_CUTOFF]
    
    # Standardize using Z-score
    scaler = StandardScaler()
    df_scaled = pd.DataFrame(
        scaler.fit_transform(df_filtered[available_macro_columns]),
        columns=available_macro_columns,
        index=df_filtered.index
    )
    
    # Apply KMeans clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    df_scaled['Cluster'] = kmeans.fit_predict(df_scaled[available_macro_columns])
    
    # Map clusters back to original DataFrame
    df['Cluster'] = df_scaled['Cluster']
    
    return df, kmeans, scaler


def evaluate_clustering(df_scaled: pd.DataFrame, kmeans: KMeans, macro_columns: list = None) -> dict:
    """
    Evaluate clustering quality using multiple metrics.
    
    Args:
        df_scaled: Scaled DataFrame with Cluster column
        kmeans: Fitted KMeans model
        macro_columns: List of column names used for clustering. If None, uses all numeric columns except 'Cluster'
    
    Returns:
        Dictionary with evaluation metrics
    """
    if macro_columns is None:
        # Use all numeric columns except Cluster
        macro_columns = [col for col in df_scaled.columns 
                        if col != 'Cluster' and pd.api.types.is_numeric_dtype(df_scaled[col])]
    
    if len(macro_columns) == 0:
        raise ValueError("No columns available for clustering evaluation")
    
    sil_score = silhouette_score(df_scaled[macro_columns], kmeans.labels_)
    db_index = davies_bouldin_score(df_scaled[macro_columns], kmeans.labels_)
    inertia = kmeans.inertia_
    
    return {
        'silhouette_score': sil_score,
        'davies_bouldin_index': db_index,
        'inertia': inertia
    }


def label_economic_stages(df: pd.DataFrame, stage_mapping: dict = None) -> pd.DataFrame:
    """
    Label clusters with economic stage names.
    
    Args:
        df: DataFrame with Cluster column
        stage_mapping: Dictionary mapping cluster numbers to stage names. If None, uses default.
    
    Returns:
        DataFrame with 'Stage' column added and 'Cluster' column removed
    """
    if stage_mapping is None:
        stage_mapping = ECONOMIC_STAGES
    
    df = df.copy()
    df['Stage'] = df['Cluster'].map(stage_mapping)
    df.drop(['Cluster'], axis=1, inplace=True)
    
    return df


def perform_anova_test(df: pd.DataFrame, value_col: str = 'Close', stage_col: str = 'Stage') -> dict:
    """
    Perform ANOVA test to determine if there are significant differences between economic stages.
    
    This replicates the exact ANOVA logic from the original notebook (Cell 23).
    
    Args:
        df: DataFrame with Stage and value columns
        value_col: Name of column to test (default: 'Close')
        stage_col: Name of stage column (default: 'Stage')
    
    Returns:
        Dictionary with F-statistic, p-value, and conclusion
    """
    stages = df[stage_col].unique()
    groups = [df[df[stage_col] == stage][value_col] for stage in stages]
    
    f_stat, p_value = stats.f_oneway(*groups)
    
    alpha = ANOVA_ALPHA
    reject_null = p_value < alpha
    
    conclusion = (
        "Reject the null hypothesis (H0): There is a difference between the stages."
        if reject_null
        else "Fail to reject the null hypothesis (H0): No difference between the stages."
    )
    
    return {
        'f_statistic': f_stat,
        'p_value': p_value,
        'alpha': alpha,
        'reject_null': reject_null,
        'conclusion': conclusion
    }


def compute_stage_statistics(df: pd.DataFrame, value_cols: list = None, stage_col: str = 'Stage') -> pd.DataFrame:
    """
    Compute summary statistics grouped by economic stage.
    
    Args:
        df: DataFrame with Stage column
        value_cols: List of columns to compute statistics for. If None, uses numeric columns.
        stage_col: Name of stage column
    
    Returns:
        DataFrame with mean and std for each stage
    """
    if value_cols is None:
        value_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if stage_col in value_cols:
            value_cols.remove(stage_col)
    
    grouped = df.groupby(stage_col)[value_cols]
    summary_stats = grouped.agg(['mean', 'std'])
    
    return summary_stats



