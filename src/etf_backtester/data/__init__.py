"""Data layer: download, pulizia, cache Parquet e lettura dei prezzi."""

from etf_backtester.data.cleaning import (
    DataQualityError,
    clean_prices,
    suspicious_returns,
    validate_prices,
)
from etf_backtester.data.loader import load_prices, save_prices, update_prices
from etf_backtester.data.sources import PriceSource, YFinanceSource

__all__ = [
    "DataQualityError",
    "PriceSource",
    "YFinanceSource",
    "clean_prices",
    "load_prices",
    "save_prices",
    "suspicious_returns",
    "update_prices",
    "validate_prices",
]
