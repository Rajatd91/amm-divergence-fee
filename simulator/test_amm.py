"""
Invariant tests for the constant-product AMM, the "prove it works" step.

This is milestone 1 of the simulator: show the pool mechanic is correct
BEFORE any fee logic, price process, or traders are added on top.

Run it either way:
    python3 test_amm.py     # plain, no extra install needed
    pytest test_amm.py      # if you install pytest later (the pro tool)
"""

import math
import random
from amm import AMM


def test_zero_fee_keeps_k_constant():
    """The core invariant: with NO fee, k = x*y must never change,
    no matter what sequence of trades goes through the pool."""
    pool = AMM(1000.0, 1000.0)
    k0 = pool.k
    rng = random.Random(42)          # fixed seed => the test is reproducible
    for _ in range(100):             # a hundred random trades
        if rng.random() < 0.5:
            pool.swap_x_for_y(rng.uniform(0.1, 50.0), fee=0.0)
        else:
            pool.swap_y_for_x(rng.uniform(0.1, 50.0), fee=0.0)
        # rel_tol=1e-9 allows only floating-point dust, nothing more
        assert math.isclose(pool.k, k0, rel_tol=1e-9), \
            f"invariant broken: k={pool.k}, expected {k0}"


def test_fee_grows_k():
    """With a positive fee, the skimmed slice stays in the pool,
    so k must GROW (that growth is the LP's fee income)."""
    pool = AMM(1000.0, 1000.0)
    k0 = pool.k
    pool.swap_x_for_y(100.0, fee=0.003)   # 30 basis-point fee
    assert pool.k > k0


def test_buying_x_raises_price():
    """Buying the share (cash in, shares out) must push its price UP."""
    pool = AMM(1000.0, 1000.0)
    p0 = pool.price
    pool.swap_y_for_x(100.0, fee=0.0)
    assert pool.price > p0


def test_selling_x_lowers_price():
    """Selling the share (shares in, cash out) must push its price DOWN."""
    pool = AMM(1000.0, 1000.0)
    p0 = pool.price
    pool.swap_x_for_y(100.0, fee=0.0)
    assert pool.price < p0


def test_round_trip_gives_no_free_money():
    """Buy shares then immediately sell them back in a zero-fee pool:
    price impact means you can never come out ahead."""
    pool = AMM(1000.0, 1000.0)
    shares = pool.swap_y_for_x(50.0, fee=0.0)      # spend 50 cash, get shares
    cash_back = pool.swap_x_for_y(shares, fee=0.0)  # sell those shares back
    assert cash_back <= 50.0 + 1e-6                 # never more than you put in


if __name__ == "__main__":
    # A tiny test runner so `python3 test_amm.py` works with no extra tools.
    tests = [v for name, v in sorted(globals().items())
             if name.startswith("test_") and callable(v)]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{passed}/{len(tests)} tests passed")
