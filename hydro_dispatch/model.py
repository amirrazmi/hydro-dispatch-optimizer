"""Linear programme for pumped-storage hydro dispatch.

Storage is modelled in energy units (MWh of stored potential energy), a common
simplification for short-term scheduling. For each hour t:

    level[t] = level[t-1] + inflow[t] + eta_pump * pump[t] - turbine[t] - spill[t]

Objective (maximised):

    sum_t price[t] * (turbine[t] - pump[t]) * dt + water_value * level[T]

The terminal water value prices the water left in the reservoir, so the model
does not empty it just because the horizon ends.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix


@dataclass(frozen=True)
class Plant:
    """Technical parameters of a pumped-storage plant (energy units)."""

    turbine_max_mw: float = 100.0
    pump_max_mw: float = 80.0
    pump_efficiency: float = 0.80  # MWh stored per MWh consumed
    storage_min_mwh: float = 200.0
    storage_max_mwh: float = 2000.0
    storage_init_mwh: float = 1000.0
    water_value_eur_mwh: float = 40.0  # value of stored energy at horizon end
    dt_h: float = 1.0

    def validate(self) -> None:
        if not 0 < self.pump_efficiency <= 1:
            raise ValueError("pump_efficiency must be in (0, 1]")
        if not self.storage_min_mwh <= self.storage_init_mwh <= self.storage_max_mwh:
            raise ValueError("initial storage must lie within [min, max]")
        if min(self.turbine_max_mw, self.pump_max_mw, self.dt_h) < 0:
            raise ValueError("capacities and time step must be non-negative")


@dataclass
class DispatchResult:
    turbine_mw: np.ndarray
    pump_mw: np.ndarray
    spill_mwh: np.ndarray
    storage_mwh: np.ndarray
    revenue_eur: float  # market revenue only
    objective_eur: float  # revenue + terminal water value

    def net_mw(self) -> np.ndarray:
        return self.turbine_mw - self.pump_mw


def optimise_dispatch(
    prices_eur_mwh: np.ndarray,
    plant: Plant,
    inflow_mwh: np.ndarray | None = None,
) -> DispatchResult:
    """Return the revenue-maximising schedule for a known price path."""
    plant.validate()
    prices = np.asarray(prices_eur_mwh, dtype=float)
    n = prices.size
    if n == 0:
        raise ValueError("prices must not be empty")
    inflow = np.zeros(n) if inflow_mwh is None else np.asarray(inflow_mwh, dtype=float)
    if inflow.shape != prices.shape:
        raise ValueError("inflow must have the same length as prices")

    dt = plant.dt_h
    # Variable blocks: turbine | pump | spill | storage, each of length n.
    it, ip, isp, ie = (np.arange(n) + k * n for k in range(4))
    nvar = 4 * n

    c = np.zeros(nvar)
    c[it] = -prices * dt
    c[ip] = prices * dt
    c[ie[-1]] = -plant.water_value_eur_mwh

    a_eq = lil_matrix((n, nvar))
    b_eq = inflow.copy()
    for t in range(n):
        a_eq[t, ie[t]] = 1.0
        if t > 0:
            a_eq[t, ie[t - 1]] = -1.0
        a_eq[t, it[t]] = dt
        a_eq[t, ip[t]] = -plant.pump_efficiency * dt
        a_eq[t, isp[t]] = 1.0
    b_eq[0] += plant.storage_init_mwh

    bounds = (
        [(0, plant.turbine_max_mw)] * n
        + [(0, plant.pump_max_mw)] * n
        + [(0, None)] * n
        + [(plant.storage_min_mwh, plant.storage_max_mwh)] * n
    )

    res = linprog(c, A_eq=a_eq.tocsr(), b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"optimisation failed: {res.message}")

    x = res.x
    turbine, pump = x[it], x[ip]
    revenue = float(np.sum(prices * (turbine - pump) * dt))
    return DispatchResult(
        turbine_mw=turbine,
        pump_mw=pump,
        spill_mwh=x[isp],
        storage_mwh=x[ie],
        revenue_eur=revenue,
        objective_eur=float(-res.fun),
    )
