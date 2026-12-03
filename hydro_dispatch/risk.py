"""Revenue risk of a schedule fixed on a forecast and settled on price scenarios."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import DispatchResult, Plant, optimise_dispatch


@dataclass
class RiskReport:
    revenues_eur: np.ndarray  # realised revenue of the fixed schedule per scenario
    perfect_foresight_eur: np.ndarray  # best possible revenue per scenario
    expected_eur: float
    var_eur: float  # Value at Risk: loss vs expected at the given confidence
    cvar_eur: float  # Expected shortfall beyond VaR
    value_of_information_eur: float  # mean gap to perfect foresight
    alpha: float


def evaluate_risk(
    schedule: DispatchResult,
    scenarios_eur_mwh: np.ndarray,
    plant: Plant,
    inflow_mwh: np.ndarray | None = None,
    alpha: float = 0.95,
    with_perfect_foresight: bool = True,
) -> RiskReport:
    scen = np.atleast_2d(np.asarray(scenarios_eur_mwh, dtype=float))
    if scen.shape[1] != schedule.turbine_mw.size:
        raise ValueError("scenario length must match schedule length")
    net = schedule.net_mw() * plant.dt_h
    revenues = scen @ net

    expected = float(revenues.mean())
    losses = expected - revenues
    var = float(np.quantile(losses, alpha))
    tail = losses[losses >= var]
    cvar = float(tail.mean()) if tail.size else var

    if with_perfect_foresight:
        pf = np.array([optimise_dispatch(p, plant, inflow_mwh).revenue_eur for p in scen])
        voi = float(np.mean(pf - revenues))
    else:
        pf = np.full_like(revenues, np.nan)
        voi = float("nan")

    return RiskReport(revenues, pf, expected, var, cvar, voi, alpha)
