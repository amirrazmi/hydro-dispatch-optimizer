import numpy as np
import pytest

from hydro_dispatch import Plant, evaluate_risk, optimise_dispatch, simulate_prices


def test_storage_balance_and_bounds():
    plant = Plant()
    prices = simulate_prices(72, seed=3)[0]
    inflow = np.full(72, 4.0)
    r = optimise_dispatch(prices, plant, inflow)
    prev = np.concatenate([[plant.storage_init_mwh], r.storage_mwh[:-1]])
    balance = prev + inflow + plant.pump_efficiency * r.pump_mw - r.turbine_mw - r.spill_mwh
    assert np.allclose(balance, r.storage_mwh, atol=1e-6)
    assert r.storage_mwh.min() >= plant.storage_min_mwh - 1e-6
    assert r.storage_mwh.max() <= plant.storage_max_mwh + 1e-6
    assert r.turbine_mw.max() <= plant.turbine_max_mw + 1e-6
    assert r.pump_mw.max() <= plant.pump_max_mw + 1e-6


def test_flat_prices_no_arbitrage():
    # With flat prices and losses in pumping, pumping can never pay off.
    plant = Plant(water_value_eur_mwh=50.0)
    r = optimise_dispatch(np.full(48, 50.0), plant)
    assert r.pump_mw.sum() == pytest.approx(0.0, abs=1e-6)


def test_spread_creates_arbitrage():
    plant = Plant(water_value_eur_mwh=60.0)
    prices = np.tile(np.r_[np.full(12, 20.0), np.full(12, 150.0)], 2)
    r = optimise_dispatch(prices, plant)
    assert r.pump_mw[:12].sum() > 0  # pump when cheap
    assert r.turbine_mw[12:24].sum() > 0  # generate when expensive
    assert r.revenue_eur > 0


def test_higher_water_value_keeps_more_water():
    prices = simulate_prices(48, seed=4)[0]
    low = optimise_dispatch(prices, Plant(water_value_eur_mwh=10.0))
    high = optimise_dispatch(prices, Plant(water_value_eur_mwh=200.0))
    assert high.storage_mwh[-1] >= low.storage_mwh[-1]


def test_perfect_foresight_beats_fixed_schedule():
    plant = Plant()
    forecast = simulate_prices(48, vol=0.0, spike_prob=0.0, seed=5)[0]
    scenarios = simulate_prices(48, n_scenarios=20, seed=6)
    sched = optimise_dispatch(forecast, plant)
    rep = evaluate_risk(sched, scenarios, plant)
    assert np.all(rep.perfect_foresight_eur >= rep.revenues_eur - 1e-6)
    assert rep.cvar_eur >= rep.var_eur - 1e-9


def test_invalid_inputs():
    with pytest.raises(ValueError):
        optimise_dispatch(np.array([]), Plant())
    with pytest.raises(ValueError):
        optimise_dispatch(np.ones(5), Plant(pump_efficiency=1.5))
    with pytest.raises(ValueError):
        optimise_dispatch(np.ones(5), Plant(), inflow_mwh=np.ones(4))
