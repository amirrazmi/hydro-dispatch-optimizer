# Hydro Dispatch Optimizer

Revenue-maximising dispatch of a **pumped-storage hydropower plant** against hourly
power prices, plus a **Monte Carlo risk analysis** of the resulting schedule.

A reservoir behaves like a real option on power prices: pump when energy is cheap,
generate when it is expensive, and keep water when its future value is higher than
today's price. This project turns that idea into a small, tested optimisation tool.

![Dispatch example](docs/dispatch.png)

## What it does

- **Optimal dispatch (LP):** chooses hourly turbine and pump power, spill and
  reservoir level to maximise market revenue plus the value of water left at the
  end of the horizon. Solved with SciPy's HiGHS solver.
- **Physical constraints:** turbine and pump capacity, pump efficiency (round-trip
  losses), reservoir minimum and maximum, natural inflow.
- **Price inputs:** synthetic hourly prices with daily and weekly shape,
  mean-reverting noise and price spikes, or your own CSV (for example a day-ahead
  export).
- **Risk analysis:** fixes the schedule on a forecast, settles it on many price
  scenarios, and reports expected revenue, **VaR** and **CVaR** (expected
  shortfall), and the **value of perfect information** versus re-optimising with
  hindsight.
- **Engineering practice:** unit tests, linting and GitHub Actions CI on two Python
  versions.

## Model

Storage is modelled in energy units (MWh of stored potential energy). For each hour `t`:

```
level[t] = level[t-1] + inflow[t] + eta_pump * pump[t] - turbine[t] - spill[t]
```

Objective (maximised):

```
sum_t price[t] * (turbine[t] - pump[t]) * dt  +  water_value * level[T]
```

The terminal **water value** prevents the optimiser from emptying the reservoir just
because the horizon ends. In practice it comes from a longer-term model (for example
stochastic dual dynamic programming over seasons).

## Quick start

```bash
pip install -e ".[dev]"
pytest -q
python examples/run_example.py
```

Example output for one week, 200 price scenarios:

```
Forecast revenue:               185,811 EUR
Expected realised revenue:      187,105 EUR
VaR 95%:                         33,654 EUR
CVaR 95%:                        43,572 EUR
Value of perfect info:           76,970 EUR
```

![Revenue distribution](docs/revenue_distribution.png)

Use your own prices:

```python
from hydro_dispatch import Plant, load_prices_csv, optimise_dispatch

prices = load_prices_csv("day_ahead.csv", column="price_eur_mwh")
result = optimise_dispatch(prices, Plant(turbine_max_mw=250, pump_max_mw=200))
print(result.revenue_eur)
```

## Limitations and next steps

- Linear model: no head-dependent efficiency, no start-up costs, no minimum
  stable generation. These need a mixed-integer formulation.
- At negative prices the LP may pump and generate in the same hour to absorb
  energy; a binary mode variable would prevent this.
- Single reservoir; cascaded plants need a network of reservoirs with travel times.
- Deterministic schedule on a forecast; next step is a stochastic or rolling
  re-optimisation with intraday updates.
- Ancillary services (balancing reserves) are not yet co-optimised.

## License

MIT, Amir Razmi
