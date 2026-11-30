"""
Arbitrage + LVR machinery, dissertation simulator, Layer 2, steps 3 & 4.

STEP 3  (the mechanism):
    An arbitrageur watches the gap between the POOL price (y/x) and the EXTERNAL
    true price from the price engine. When the gap is worth more than the input
    fee, the arbitrageur submits the exact profit-maximising trade. The validated
    study applies no pool-specific price-impact cap. The arbitrageur's gross
    profit is the LP's realised adverse-selection transfer for that step.

STEP 4  (the gate: proof the whole thing is correct):
    Milionis, Moallemi, Roughgarden & Zhang (2024) prove that for a 50/50
    constant-product pool, the LVR rate equals  sigma^2 / 8  per unit time,
    as a fraction of pool value. So if we run the pool with ZERO fee against a
    pure-GBM price and let the arb rebalance every step, the *measured* annual
    LVR must land on sigma^2/8. The calibration table's `lvr_annual` column is
    literally sigma_ann^2/8, so that column is our target.
    If the simulation hits it, the price engine + pool + arbitrage are all correct.
"""

import numpy as np

from amm import AMM
from price_engine import PriceEngine, REGIMES, TRADING_DAYS


def _make_balanced_pool(price, value):
    """Create a pool whose spot price = `price` and whose value (marked at that
    price) = `value`, split 50/50.  value = x*price + y, with y = x*price
    => x = value/(2*price),  y = value/2."""
    x = value / (2.0 * price)
    y = value / 2.0
    return AMM(x, y)


def _positive_quadratic_root(a, b, c):
    """Positive root of a*x^2 + b*x + c = 0 for a > 0."""
    disc = max(b * b - 4.0 * a * c, 0.0)
    return max(0.0, (-b + np.sqrt(disc)) / (2.0 * a))


def arbitrage(pool, true_price, fee=0.0, luld=None, participation=1.0, gas=0.0,
              max_buy_notional=None, max_sell_notional=None):
    """
    Execute the profit-maximising constant-product arbitrage after the input fee.

    ``luld`` is retained as an optional numerical price-impact cap for legacy
    experiments.  It is *not* the SEC Limit Up-Limit Down mechanism and the
    validated dissertation pipeline leaves it as ``None``.  A real market-wide
    halt must be applied from the external reference path, identically to every
    fee arm.

    `gas` (numeraire units, e.g. dollars) is the fixed cost the arbitrageur pays
    to land one transaction on-chain. It is size-independent (Barbon and Ranaldo,
    2024) and turns the fee's no-arbitrage band into a wider no-arbitrage band:
    the arb trades only when the GROSS profit exceeds gas, so small mispricings
    are left uncorrected and the pool stays stale within a band of width set by
    the fee AND the gas. gas=0.0 reproduces the frictionless baseline exactly.

    `participation` in (0, 1] is the fraction of the (fee- and LULD-adjusted)
    gap the arbitrageur closes THIS step. participation=1.0 is the lump-sum
    baseline. participation<1 models Kyle-style order-slicing: the arb spreads
    execution across time, so his volume lands in more volume-buckets diluted by
    balanced noise, which is what weakens volume-clock VPIN (Section 3.5, H4).

    Returns (profit, notional, is_buy):
      profit   : arbitrageur's gain marked at true_price (the LP's LVR for the step)
      notional : cash size of the arb trade (0.0 if none), feeds the VPIN tracker,
                 which must see traded VOLUME, not profit
      is_buy   : True if the arb bought X from the pool, None if no trade
    """
    if true_price <= 0.0 or not (0.0 <= fee < 1.0):
        raise ValueError("true_price must be positive and fee must lie in [0,1)")
    if not (0.0 < participation <= 1.0):
        raise ValueError("participation must lie in (0,1]")

    p0 = pool.price
    k = pool.k
    a = 1.0 - fee

    # Buy X from the pool.  The first-order condition for cash input dy is
    # y + (1-f)dy = sqrt(true_price * k * (1-f)).
    buy_q = np.sqrt(true_price * k * a)
    if buy_q > pool.y:
        dy = (buy_q - pool.y) / a
        if luld is not None and np.isfinite(luld):
            target = p0 * (1.0 + float(luld))
            cap = _positive_quadratic_root(
                a, pool.y * (1.0 + a), pool.y * pool.y - k * target)
            dy = min(dy, cap)
        dy *= participation
        # RULE 611 (opt-in, 24 Aug 2026). When the caller supplies a cap, the arbitrageur's
        # fill is limited so its AVERAGE execution price stays inside the protected quote.
        # Rule 611 binds the TRADING CENTRE and applies to every execution, not only to
        # customer orders seeking best execution (that is FINRA 5310, a separate duty), so
        # a venue claiming trade-through compliance must cap principal flow too. None
        # reproduces the uncapped behaviour byte-for-byte.
        if max_buy_notional is not None:
            dy = min(dy, float(max_buy_notional))
        if dy <= 0.0:
            return 0.0, 0.0, None
        new_x = k / (pool.y + a * dy)
        dx_out = pool.x - new_x
        profit = dx_out * true_price - dy
        if profit <= max(gas, 0.0):
            return 0.0, 0.0, None
        pool.swap_y_for_x(dy, fee=fee)
        return profit, dy, True

    # Sell X into the pool.  The exact no-arbitrage condition is
    # pool_price*(1-f) > true_price, not the first-order 1+f approximation.
    sell_q = np.sqrt(k * a / true_price)
    if sell_q > pool.x:
        dx = (sell_q - pool.x) / a
        if luld is not None and np.isfinite(luld):
            target = p0 * (1.0 - float(luld))
            cap = _positive_quadratic_root(
                a, pool.x * (1.0 + a), pool.x * pool.x - k / target)
            dx = min(dx, cap)
        dx *= participation
        if max_sell_notional is not None and true_price > 0.0:
            dx = min(dx, float(max_sell_notional) / true_price)
        if dx <= 0.0:
            return 0.0, 0.0, None
        new_y = k / (pool.x + a * dx)
        dy_out = pool.y - new_y
        profit = dy_out - dx * true_price
        if profit <= max(gas, 0.0):
            return 0.0, 0.0, None
        pool.swap_x_for_y(dx, fee=fee)
        return profit, dx * true_price, False

    return 0.0, 0.0, None


def run_lvr_path(prices, steps_per_day, start_value=1_000_000.0, fee=0.0, luld=None):
    """
    Run one price path through a zero-info pool with only arbitrage acting.
    Returns the realised annual LVR rate (as a fraction of pool value).

    We accumulate:
      total_arb_profit  = sum of arb profits          (numerator: the LVR $)
      total_value_years = sum of V(t) * dt_in_years   (denominator: exposure)
    LVR rate = total_arb_profit / total_value_years  ->  sigma^2/8 in theory.
    """
    n_steps = len(prices) - 1
    dt_years = 1.0 / (TRADING_DAYS * steps_per_day)   # one step, in years
    pool = _make_balanced_pool(prices[0], start_value)

    total_arb_profit = 0.0
    total_value_years = 0.0
    for t in range(1, n_steps + 1):
        true_price = prices[t]
        # value BEFORE this step's arbitrage, marked at the new true price
        v = pool.x * true_price + pool.y
        total_value_years += v * dt_years
        profit, _, _ = arbitrage(pool, true_price, fee=fee, luld=luld)
        total_arb_profit += profit

    lvr_rate = total_arb_profit / total_value_years
    return {"lvr_annual_realised": lvr_rate,
            "total_arb_profit": total_arb_profit,
            "final_pool_value": pool.x * prices[-1] + pool.y}


# ---------------------------------------------------------------------------
# STEP-4 GATE:  measured annual LVR must match sigma^2/8 from the calibration.
# Run:  python3 pool_sim.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    STEPS_PER_DAY = 20
    N_DAYS = 40_000

    print("LVR GATE  --  measured annual LVR vs theory (sigma^2 / 8)")
    print(f"(zero fee, arb every step, PURE DIFFUSION, {STEPS_PER_DAY} steps/day, {N_DAYS:,} days)")
    print("Milionis et al.'s sigma^2/8 is a DIFFUSION result, so the target uses the")
    print("diffusion sigma (jump variance removed), not the total sigma.\n")
    print(f"  {'regime':8s} {'diffusion sig':>13s} {'target sig^2/8':>15s} {'measured LVR':>14s} {'error %':>9s}")

    for reg in REGIMES:
        eng = PriceEngine("AAPL", steps_per_day=STEPS_PER_DAY, seed=7)
        prices, _ = eng.simulate(n_days=N_DAYS, force_regime=reg, jumps=False)

        out = run_lvr_path(prices, steps_per_day=STEPS_PER_DAY, fee=0.0, luld=0.05)

        diff_sig = eng.sigma_day[reg] * np.sqrt(TRADING_DAYS)   # diffusion sigma_ann
        target = diff_sig ** 2 / 8.0
        measured = out["lvr_annual_realised"]
        err = 100.0 * (measured - target) / target
        print(f"  {reg:8s} {diff_sig:13.4f} {target:15.6f} {measured:14.6f} {err:+9.2f}")

    print("\nIf error is within a couple of %, the engine+pool+arbitrage are correct.")
