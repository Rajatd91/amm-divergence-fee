"""
NBBO wrapper: dissertation simulator, Layer 2 (the "NBBO-compatible" part).

The pool does not get to charge whatever it likes: its executable quote must
compete with the National Best Bid and Offer (NBBO), built here from the true
price and the real LSEG quoted spread for the regime in force:

    nbbo_ask = ref * (1 + s/2)          nbbo_bid = ref * (1 - s/2)

Routing is BEST EXECUTION, side by side, using the pool's actual executable
price (its possibly-stale mid, shaded by the fee):

    pool_ask = pool_mid * (1 + fee)     pool_bid = pool_mid * (1 - fee)

A noise buyer trades at the pool only if the average executable price for the
protected size is no worse than the NBBO ask, a seller only if the corresponding
average price is no worse than the NBBO bid. Two consequences, both realistic:
  * a fee above the lit half-spread prices the pool out of the flow, fee
    revenue is capped at competitive levels (no 162bp fantasy fees), and
  * a STALE pool wins exactly the side that picks it off (a pool quoting below
    the market attracts buyers who are getting a bargain at the LP's expense),
    so staleness leaks money through noise routing too, one more channel the
    divergence fee is there to price.
"""


def half_spread(spread_bp):
    """Half the quoted spread, as a fraction (the lit market's one-way cost).
    spread_bp is in basis points (e.g. 2.28) -> returns 0.000114."""
    return spread_bp / 2.0 / 1.0e4


def pool_wins_buy(pool_mid, fee, ref, hspread):
    """Does a noise BUYER route to the pool? Pool's executable ask vs NBBO ask.
    `fee` may be float('inf') when the quote is suppressed -> never wins."""
    return pool_mid * (1.0 + fee) <= ref * (1.0 + hspread)


def pool_wins_sell(pool_mid, fee, ref, hspread):
    """Does a noise SELLER route to the pool? Pool's executable bid vs NBBO bid."""
    return pool_mid * (1.0 - fee) >= ref * (1.0 - hspread)


def max_nbbo_buy_notional(pool, fee, ref, hspread):
    """Maximum cash input that a buyer can execute without trading through.

    For a constant-product pool with cash input ``dy`` and input fee ``f``,
    the average execution price is

        p_avg = pool.price / (1 - f) + dy / pool.x.

    Solving ``p_avg <= NBBO ask`` gives the protected cash size below.  A
    non-positive result means that even an infinitesimal order is outside the
    NBBO and the wrapper should display no buy size.
    """
    if not (0.0 <= fee < 1.0):
        return 0.0
    ask = ref * (1.0 + hspread)
    capacity = pool.x * (ask - pool.price / (1.0 - fee))
    return max(0.0, float(capacity))


def max_nbbo_sell_notional(pool, fee, ref, hspread):
    """Maximum reference-value input a seller can execute without trade-through.

    If the trader sells ``dx`` risky-asset units, the average cash price is

        p_avg = pool.y * (1 - f) / (pool.x + (1 - f) * dx).

    The returned protected size is ``dx * ref`` and satisfies
    ``p_avg >= NBBO bid``.  The unfilled remainder is assumed to route to the
    lit book and is not included in the pool's execution statistics.
    """
    if not (0.0 <= fee < 1.0):
        return 0.0
    bid = ref * (1.0 - hspread)
    if bid <= 0.0:
        return 0.0
    a = 1.0 - fee
    shares = (pool.y * a / bid - pool.x) / a
    return max(0.0, float(shares * ref))


def preview_buy_average_price(pool, cash_in, fee):
    """Average price for a cash-in buy, without mutating the pool."""
    if cash_in <= 0.0 or not (0.0 <= fee < 1.0):
        return float("inf")
    return pool.price / (1.0 - fee) + cash_in / pool.x


def preview_sell_average_price(pool, notional_at_ref, fee, ref):
    """Average cash price for a risky-asset sale, without mutating the pool."""
    if notional_at_ref <= 0.0 or ref <= 0.0 or not (0.0 <= fee < 1.0):
        return 0.0
    dx = notional_at_ref / ref
    a = 1.0 - fee
    return pool.y * a / (pool.x + a * dx)
