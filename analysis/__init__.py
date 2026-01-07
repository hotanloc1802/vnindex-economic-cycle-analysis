"""Analysis package for economic cycle analysis, performance metrics, and visualization."""

from analysis.economic_cycle import (
    identify_economic_stages,
    evaluate_clustering,
    label_economic_stages,
    perform_anova_test,
    compute_stage_statistics,
)
from analysis.performance import (
    compute_returns,
    compute_volatility,
    compute_drawdown,
    compute_sharpe_ratio,
    compute_max_drawdown,
    evaluate_model_predictions,
    compute_performance_by_stage,
)

# Import diagnostics if available
try:
    from models.diagnostics import (
        compute_feature_importance_rf,
        compute_directional_accuracy,
        compute_mape,
        analyze_residuals,
        plot_residual_diagnostics,
        analyze_error_correlation,
        compute_enhanced_metrics,
    )
    DIAGNOSTICS_AVAILABLE = True
except ImportError:
    DIAGNOSTICS_AVAILABLE = False
from analysis.visualization import (
    plot_price_distribution,
    plot_correlation_matrix,
    plot_time_series,
    plot_actual_vs_predicted,
    plot_stage_comparison,
)

__all__ = [
    "identify_economic_stages",
    "evaluate_clustering",
    "label_economic_stages",
    "perform_anova_test",
    "compute_stage_statistics",
    "compute_returns",
    "compute_volatility",
    "compute_drawdown",
    "compute_sharpe_ratio",
    "compute_max_drawdown",
    "evaluate_model_predictions",
    "compute_performance_by_stage",
    "plot_price_distribution",
    "plot_correlation_matrix",
    "plot_time_series",
    "plot_actual_vs_predicted",
    "plot_stage_comparison",
]



