"""
Checks the pool and arbitrage maths against theory. Needs no market data.

Theory (Milionis, Moallemi, Roughgarden and Zhang) says a constant product pool with
no fee loses value to arbitrage at a yearly rate of volatility squared divided by 8.
This holds with no fee, no gas and no price jumps.

The volatility values below are test inputs. They are not market estimates.
This script was added for the public copy. It calls the same run_lvr_path function
that pool_sim.py uses.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "simulator"))
from pool_sim import run_lvr_path  # noqa: E402

TRADING_DAYS = 252
STEPS_PER_DAY = 20      # same grid as the check inside pool_sim.py
N_DAYS = 40_000
SEED = 7

rng = np.random.default_rng(SEED)
print(f"{'volatility':>10} {'theory':>10} {'simulated':>10} {'error %':>8}")
for annual_vol in (0.20, 0.40, 0.80):
    step_sd = annual_vol / np.sqrt(TRADING_DAYS * STEPS_PER_DAY)
    log_moves = step_sd * rng.standard_normal(N_DAYS * STEPS_PER_DAY)
    prices = 100.0 * np.exp(np.concatenate(([0.0], np.cumsum(log_moves))))
    simulated = run_lvr_path(prices, STEPS_PER_DAY)["lvr_annual_realised"]
    theory = annual_vol ** 2 / 8.0
    error = 100.0 * (simulated - theory) / theory
    print(f"{annual_vol:>10.2f} {theory:>10.6f} {simulated:>10.6f} {error:>+8.2f}")
