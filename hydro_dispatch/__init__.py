"""Pumped-storage hydropower dispatch optimisation against hourly power prices."""

from .model import DispatchResult, Plant, optimise_dispatch
from .prices import load_prices_csv, simulate_prices
from .risk import RiskReport, evaluate_risk

__all__ = [
    "DispatchResult",
    "Plant",
    "RiskReport",
    "evaluate_risk",
    "load_prices_csv",
    "optimise_dispatch",
    "simulate_prices",
]
__version__ = "0.1.0"
