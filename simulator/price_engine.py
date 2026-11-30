"""
Regime-switching jump-diffusion PRICE ENGINE, dissertation simulator, Layer 2, step 2.

This produces the EXTERNAL "true" price path that the AMM pool tracks. It is the
reference price an arbitrageur trades against. Three ingredients, all standard:

  1. Geometric Brownian Motion (GBM): the smooth diffusion part
  2. Merton (1976) Poisson jumps: the sudden shocks / fat tails
  3. A 3-state Markov chain over regimes, calm / volatile / extreme

Every parameter (sigma, mu, jump frequency, jump size) is read from
calibration_table.csv, which was fitted to real CRSP data in Layer 1. Nothing
here is invented: the engine only *replays* the calibrated dynamics.

Time convention: everything is in TRADING DAYS. 252 trading days = 1 year.
A "step" can be a full day (steps_per_day=1) or a fraction of a day
(steps_per_day=100 gives fine intraday steps, which we need for the LVR gate).
"""

import numpy as np
import pandas as pd
from pathlib import Path

TRADING_DAYS = 252
REGIMES = ["calm", "volatile", "extreme"]

# Default location of the calibration file (one folder up from /simulator).
DEFAULT_CSV = Path(__file__).resolve().parent.parent / "calibration_table.csv"


class PriceEngine:
    def __init__(self, ticker, csv_path=DEFAULT_CSV, steps_per_day=1,
                 transition_stay=None, seed=None, drift_scale=1.0):
        """
        ticker          : e.g. "AAPL", picks that ticker's 3 regime rows.
        steps_per_day   : how finely we chop each trading day (1 = daily).
        transition_stay : optional legacy override for a symmetric transition
                          matrix. If omitted and the calibration file contains
                          p_to_* columns, the empirical row-specific matrix is
                          used. Legacy files fall back to 0.95 on the diagonal.
        drift_scale     : multiply the estimated conditional drift. The validated
                          stress tests use 0 because daily mean returns are noisy
                          and are not the object of the experiment, historical
                          replay retains the actual realised drift.
        seed            : fix it for reproducibility (this is what makes the whole
                          Monte Carlo a *paired* / common-random-number design).
        """
        self.ticker = ticker
        self.steps_per_day = int(steps_per_day)
        self.dt = 1.0 / self.steps_per_day          # step length, in DAYS
        self.rng = np.random.default_rng(seed)

        # ---- load this ticker's calibration and index it by regime -----------
        table = pd.read_csv(csv_path)
        rows = table[table["ticker"] == ticker]
        if rows.empty:
            raise ValueError(f"ticker {ticker!r} not found in {csv_path}")
        self.params = {r["regime"]: r for _, r in rows.iterrows()}

        # Pre-compute per-regime PER-DAY parameters, so simulate() is just arithmetic.
        # MERTON DECOMPOSITION (fixes double-counting): the calibrated sigma_ann and
        # mu_ann are TOTAL (they already include jump days). A compound-Poisson jump
        # ~ N(jump_mean, jump_size) contributes  E[J]=mean  to drift and
        # E[J^2]=mean^2+sd^2  to variance, at rate lambda. We SUBTRACT those so that
        # diffusion + jumps together reproduce the calibrated total, not exceed it.
        self.sigma_day = {}    # DIFFUSION daily vol (jump variance removed)
        self.mu_day = {}       # DIFFUSION daily drift (jump drift removed)
        self.jump_lambda = {}  # Poisson rate: expected NUMBER of jumps per day
        self.jump_mean = {}    # signed mean of ONE jump (negative = crash-skewed)
        self.jump_sd = {}      # SD of ONE jump, in log-return units
        for reg in REGIMES:
            p = self.params[reg]
            lam, mj, sj = p["jump_freq"], p["jump_mean"], p["jump_size"]
            total_var_day = (p["sigma_ann"] ** 2) / TRADING_DAYS
            total_drift_day = drift_scale * p["mu_ann"] / TRADING_DAYS
            jump_var_day = lam * (mj ** 2 + sj ** 2)
            jump_drift_day = drift_scale * lam * mj
            # max(.,0) is a safety floor, verified positive for all 18 rows.
            self.sigma_day[reg] = np.sqrt(max(total_var_day - jump_var_day, 0.0))
            self.mu_day[reg] = total_drift_day - jump_drift_day
            self.jump_lambda[reg] = lam
            self.jump_mean[reg] = mj
            self.jump_sd[reg] = sj

        # ---- build the 3x3 Markov transition matrix (per DAY) ----------------
        transition_cols = [f"p_to_{r}" for r in REGIMES]
        if transition_stay is None and all(c in rows.columns for c in transition_cols):
            self.P = np.array([
                [float(self.params[r][c]) for c in transition_cols]
                for r in REGIMES
            ])
            self.P = np.clip(self.P, 0.0, 1.0)
            self.P = self.P / self.P.sum(axis=1, keepdims=True)
        else:
            stay = 0.95 if transition_stay is None else float(transition_stay)
            off = (1.0 - stay) / (len(REGIMES) - 1)
            self.P = np.full((3, 3), off)
            np.fill_diagonal(self.P, stay)

    # ------------------------------------------------------------------------
    def _next_regime(self, current_idx):
        """Draw tomorrow's regime index from row `current_idx` of P."""
        return self.rng.choice(3, p=self.P[current_idx])

    def simulate(self, n_days, start_price=100.0, start_regime="calm",
                 force_regime=None, jumps=True):
        """
        Roll the engine forward for `n_days` trading days.

        force_regime : if set (e.g. "calm"), the regime never switches. Used by
                       the Step-2 self-check to measure vol in one clean regime.
        jumps        : set False to get pure GBM (also for the self-check).

        Returns
        -------
        prices  : np.ndarray, length n_steps+1  (includes the starting price)
        regimes : np.ndarray of regime indices, one per step
        """
        n_steps = int(round(n_days * self.steps_per_day))
        prices = np.empty(n_steps + 1)
        regimes = np.empty(n_steps, dtype=int)
        prices[0] = start_price

        reg_idx = REGIMES.index(start_regime if force_regime is None else force_regime)
        steps_left_in_day = self.steps_per_day   # regime only *switches* between days

        log_p = np.log(start_price)
        for t in range(n_steps):
            reg = REGIMES[reg_idx]
            sig = self.sigma_day[reg]
            mu = self.mu_day[reg]

            # --- diffusion increment over one step of length dt (in days) -----
            # `mu` is already the mean daily log return of the DIFFUSION part
            # (calibrated on log returns, jump drift removed), so we do NOT apply a
            # -0.5*sigma^2 Ito term, that would subtract the drag a second time.
            z = self.rng.standard_normal()
            dlog = mu * self.dt + sig * np.sqrt(self.dt) * z

            # --- Merton jump component (asymmetric) ---------------------------
            # Number of jumps this step ~ Poisson(lambda * dt). Each jump adds a
            # N(jump_mean, jump_sd) shock to the LOG price. A negative jump_mean
            # makes crashes dominate, reproducing skewed fat tails.
            if jumps:
                n_j = self.rng.poisson(self.jump_lambda[reg] * self.dt)
                if n_j > 0:
                    dlog += self.rng.normal(self.jump_mean[reg],
                                            self.jump_sd[reg], size=n_j).sum()

            log_p += dlog
            prices[t + 1] = np.exp(log_p)
            regimes[t] = reg_idx

            # --- regime transition, but only at day boundaries ----------------
            steps_left_in_day -= 1
            if steps_left_in_day == 0:
                steps_left_in_day = self.steps_per_day
                if force_regime is None:
                    reg_idx = self._next_regime(reg_idx)

        return prices, regimes


# ---------------------------------------------------------------------------
# STEP-2 SELF-CHECK (a mini-gate): if the engine is correct, a long path in a
# single regime with NO jumps must have realised annual vol ~ the input sigma_ann.
# Run:  python3 price_engine.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    eng = PriceEngine("AAPL", steps_per_day=1, seed=0)

    print(f"Calibration loaded for {eng.ticker}  (diffusion vs jump split):")
    for reg in REGIMES:
        print(f"  {reg:8s}  total sigma={eng.params[reg]['sigma_ann']:.4f}"
              f"  -> diffusion sigma={eng.sigma_day[reg]*np.sqrt(TRADING_DAYS):.4f}"
              f"  | jump/yr={eng.jump_lambda[reg]*TRADING_DAYS:.2f}"
              f"  jump_mean={eng.jump_mean[reg]:+.4f}  jump_sd={eng.jump_sd[reg]:.4f}")

    print("\nSelf-check: with JUMPS ON, realised total vol & drift must match the")
    print("calibrated sigma_ann / mu_ann (this is the double-counting fix working):\n")
    print(f"  {'regime':8s} {'sigma_ann in':>13s} {'sigma_ann out':>14s} "
          f"{'mu_ann in':>11s} {'mu_ann out':>12s} {'kurt out':>10s}")
    for reg in REGIMES:
        prices, _ = eng.simulate(n_days=400_000, force_regime=reg, jumps=True)
        r = np.diff(np.log(prices))
        sig_out = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
        mu_out = r.mean() * TRADING_DAYS
        kurt_out = float(((r - r.mean())**4).mean() / r.std()**4 - 3.0)
        print(f"  {reg:8s} {eng.params[reg]['sigma_ann']:13.4f} {sig_out:14.4f} "
              f"{eng.params[reg]['mu_ann']:11.4f} {mu_out:12.4f} {kurt_out:10.1f}")

    print("\nIf sigma_ann out ~ in AND mu_ann out ~ in, the engine is correct.")
    print("(kurt out > 0 confirms the asymmetric jumps produce fat tails.)")
