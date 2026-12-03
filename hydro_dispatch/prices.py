"""Hourly price inputs: synthetic scenarios or CSV files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def simulate_prices(
    hours: int = 168,
    n_scenarios: int = 1,
    base_eur_mwh: float = 80.0,
    daily_amp: float = 25.0,
    weekend_drop: float = 15.0,
    mean_reversion: float = 0.15,
    vol: float = 8.0,
    spike_prob: float = 0.01,
    spike_size: float = 120.0,
    seed: int | None = 0,
) -> np.ndarray:
    """Simulate hourly prices: daily and weekly shape plus mean-reverting noise and spikes.

    Returns an array of shape (n_scenarios, hours).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(hours)
    hour_of_day = t % 24
    day_of_week = (t // 24) % 7
    # Two daily peaks (morning and evening), lower at night and on weekends.
    shape = (
        base_eur_mwh
        + daily_amp * (0.6 * np.exp(-((hour_of_day - 8) ** 2) / 8)
                       + 1.0 * np.exp(-((hour_of_day - 19) ** 2) / 8)
                       - 0.5 * np.exp(-((hour_of_day - 3) ** 2) / 10))
        - weekend_drop * (day_of_week >= 5)
    )
    noise = np.zeros((n_scenarios, hours))
    for k in range(1, hours):
        noise[:, k] = (1 - mean_reversion) * noise[:, k - 1] + vol * rng.standard_normal(n_scenarios)
    spikes = (rng.random((n_scenarios, hours)) < spike_prob) * rng.exponential(spike_size, (n_scenarios, hours))
    return shape + noise + spikes


def load_prices_csv(path: str | Path, column: str = "price_eur_mwh") -> np.ndarray:
    """Load hourly prices from a CSV with a price column (e.g. a day-ahead export)."""
    df = pd.read_csv(path)
    if column not in df.columns:
        raise KeyError(f"column '{column}' not found; available: {list(df.columns)}")
    prices = df[column].to_numpy(dtype=float)
    if np.isnan(prices).any():
        raise ValueError("price series contains missing values")
    return prices
