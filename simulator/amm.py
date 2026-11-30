"""
Constant-product Automated Market Maker (AMM), dissertation simulator, Layer 2, step 1.

The pool holds two assets:
    x  =  reserve of the RISKY asset   (think: the tokenised share)
    y  =  reserve of the NUMERAIRE     (think: cash / USDC)

The one rule that defines everything is the CONSTANT-PRODUCT INVARIANT:

    x * y = k          (k is a constant)

Every trade must move x and y along this curve so that k stays the same
(before any fee). That single rule is what sets the price and the price impact.
This file is deliberately tiny: correctness first, features later.
"""


class AMM:
    def __init__(self, x, y):
        # __init__ runs once, when you write AMM(1000, 1000).
        # `self` is THIS particular pool. We store its two reserves on it.
        self.x = float(x)   # units of the risky asset held by the pool
        self.y = float(y)   # units of cash held by the pool

    @property
    def k(self):
        """The invariant, k = x * y. A 'property' lets you read pool.k
        like a value, but it is recomputed from the live reserves each time."""
        return self.x * self.y

    @property
    def price(self):
        """Marginal (spot) price of ONE unit of X, quoted in units of Y.
        The curve is y = k / x, its slope gives price = y / x.
        So price = cash-per-share right now."""
        return self.y / self.x

    def swap_x_for_y(self, dx, fee=0.0):
        """
        Trader SELLS dx units of X into the pool and receives dy units of Y.
        (Selling the share for cash.)

        How the amount out is found:
          old:  x * y = k
          new: (x + dx_eff) * (y - dy) = k      # k unchanged when fee = 0
          =>    dy = y - k / (x + dx_eff)

        `fee` is a fraction (0.003 = 30 basis points). The fee slice is left
        in the pool as LP revenue, so it does NOT push the curve, that is
        why a positive fee makes k grow.
        """
        if dx <= 0:
            raise ValueError("dx must be positive")
        dx_eff = dx * (1.0 - fee)          # part of the input that actually trades
        new_y = (self.x * self.y) / (self.x + dx_eff)
        dy = self.y - new_y               # amount of cash paid out to the trader
        self.x = self.x + dx              # FULL input enters the pool (fee stays in)
        self.y = new_y
        return dy

    def swap_y_for_x(self, dy, fee=0.0):
        """
        Trader SELLS dy units of Y into the pool and receives dx units of X.
        (Buying the share with cash.) Mirror image of swap_x_for_y.
        """
        if dy <= 0:
            raise ValueError("dy must be positive")
        dy_eff = dy * (1.0 - fee)
        new_x = (self.x * self.y) / (self.y + dy_eff)
        dx = self.x - new_x               # amount of shares paid out to the trader
        self.y = self.y + dy
        self.x = new_x
        return dx

    def __repr__(self):
        # A friendly print: AMM(x=..., y=..., price=..., k=...)
        return f"AMM(x={self.x:.4f}, y={self.y:.4f}, price={self.price:.6f}, k={self.k:.2f})"
