"""Data pipeline package for loading, cleaning, and merging financial data."""

from data_pipeline.loader import (
    load_vnindex_data,
    load_stock_data,
    load_macroeconomic_data,
    load_interest_rate_data,
)
from data_pipeline.cleaner import (
    clean_stock_data,
    clean_macroeconomic_data,
    clean_interest_rate_data,
    prepare_vcb_data,
    convert_volume_to_number,
    inspect_macroeconomic_structure,
)
from data_pipeline.merger import (
    merge_stock_with_macroeconomic,
    merge_interest_rate,
    aggregate_vnindex_by_year,
)

__all__ = [
    "load_vnindex_data",
    "load_stock_data",
    "load_macroeconomic_data",
    "load_interest_rate_data",
    "clean_stock_data",
    "clean_macroeconomic_data",
    "clean_interest_rate_data",
    "prepare_vcb_data",
    "convert_volume_to_number",
    "inspect_macroeconomic_structure",
    "merge_stock_with_macroeconomic",
    "merge_interest_rate",
    "aggregate_vnindex_by_year",
]



