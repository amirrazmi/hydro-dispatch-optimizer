"""One-week example: optimise on a forecast, then stress-test on 200 price scenarios."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hydro_dispatch import Plant, evaluate_risk, optimise_dispatch, simulate_prices

OUT = Path(__file__).resolve().parent.parent / "out"
OUT.mkdir(exist_ok=True)

plant = Plant()
hours = 168
inflow = np.full(hours, 5.0)  # MWh per hour of natural inflow

forecast = simulate_prices(hours, n_scenarios=1, vol=0.0, spike_prob=0.0, seed=1)[0]
scenarios = simulate_prices(hours, n_scenarios=200, seed=2)

schedule = optimise_dispatch(forecast, plant, inflow)
report = evaluate_risk(schedule, scenarios, plant, inflow, alpha=0.95)

print(f"Forecast revenue:          {schedule.revenue_eur:12,.0f} EUR")
print(f"Expected realised revenue: {report.expected_eur:12,.0f} EUR")
print(f"VaR 95%:                   {report.var_eur:12,.0f} EUR")
print(f"CVaR 95%:                  {report.cvar_eur:12,.0f} EUR")
print(f"Value of perfect info:     {report.value_of_information_eur:12,.0f} EUR")

fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
t = np.arange(hours)
ax[0].plot(t, forecast, color="#1F3A5F")
ax[0].set_ylabel("Price [EUR/MWh]")
ax[1].bar(t, schedule.turbine_mw, color="#2E8B57", label="Generate")
ax[1].bar(t, -schedule.pump_mw, color="#C0504D", label="Pump")
ax[1].set_ylabel("Power [MW]")
ax[1].legend(loc="upper right")
ax[2].plot(t, schedule.storage_mwh, color="#1F3A5F")
ax[2].axhline(plant.storage_min_mwh, ls="--", color="grey")
ax[2].axhline(plant.storage_max_mwh, ls="--", color="grey")
ax[2].set_ylabel("Storage [MWh]")
ax[2].set_xlabel("Hour")
fig.suptitle("Pumped-storage dispatch, one week")
fig.tight_layout()
fig.savefig(OUT / "dispatch.png", dpi=120)

fig2, ax2 = plt.subplots(figsize=(8, 4))
ax2.hist(report.revenues_eur / 1e3, bins=30, color="#1F3A5F", alpha=0.8)
ax2.axvline((report.expected_eur - report.var_eur) / 1e3, color="#C0504D", ls="--", label="VaR 95%")
ax2.set_xlabel("Realised weekly revenue [kEUR]")
ax2.set_ylabel("Scenarios")
ax2.legend()
fig2.tight_layout()
fig2.savefig(OUT / "revenue_distribution.png", dpi=120)
print(f"Plots saved to {OUT}")
