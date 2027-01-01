"""Forecast accuracy metrics. Missing values are left out of every metric."""

import numpy as np


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Total absolute error as a share of total sales."""
    ok = ~np.isnan(actual) & ~np.isnan(forecast)
    return float(np.abs(actual - forecast)[ok].sum() / actual[ok].sum())


def bias(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Net error as a share of total sales. Positive means over-forecasting."""
    ok = ~np.isnan(actual) & ~np.isnan(forecast)
    return float((forecast - actual)[ok].sum() / actual[ok].sum())


def seasonal_scale(train: np.ndarray, season: int = 7) -> np.ndarray:
    """Mean same-weekday change in training, per series. `train` is days x series."""
    return np.nanmean(np.abs(train[season:] - train[:-season]), axis=0)


def mase(actual: np.ndarray, forecast: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Error relative to `scale`, per series (last axis). Below 1 beats the scale."""
    return np.nanmean(np.abs(actual - forecast), axis=tuple(range(actual.ndim - 1))) / scale
