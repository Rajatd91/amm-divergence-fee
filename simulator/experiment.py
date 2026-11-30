"""
Traders + Fee rules + NBBO wrapper + delta-hedged P&L + CRN harness
                                   : dissertation simulator, Layer 2, steps 5-7.

Post-review corrections (v3 of this file):
  * VPIN BUG FIX: the tracker now sees the arbitrageur's traded NOTIONAL, not his
    profit (profit is ~50x smaller, the old code left VPIN nearly blind to the
    exact toxic flow it exists to detect).
  * VPIN alpha re-tuned to spread scale: alpha = 5 x base, so the fee spans
    [base, base + 5*base], basis points, not the old 40bp.
  * Suppression threshold = 5%, the LULD Tier-1 band, exactly as the proposal
    anchors it (was 3%).
  * Hedge cost baseline = FULL quoted spread per rebalance (Table 3 baseline.
    was half). Swept via hedge_spread_mult in {0, 0.5, 1}.
  * Best-execution routing: noise traders compare the pool's executable price
    (stale mid +/- fee) with the NBBO side by side. A stale pool now attracts
    the picking-off side of noise flow, realistic, and detectable by VPIN.
  * Effective spread of pool-executed noise trades is measured per path
    (trade-weighted), because H2 and H4 are judged on execution quality too.
  * informed_intensity dial (probability the arb acts each step) for the H4
    mechanism check (PIN-anchored calibration of this dial is future work).

Standing assumptions (documented, not hidden): gas = 0 (regulated-equity venue).
slippage is the AMM curve itself, never double-counted, the reference price is
clean and synchronous (latency swept in Table 3).
"""

from collections import deque
import os as _os
_NO_BENIGN_CAP = bool(_os.environ.get("AMM_NO_BENIGN_CAP"))
import math
import numpy as np

from amm import AMM
from pool_sim import arbitrage, _make_balanced_pool
from price_engine import PriceEngine, REGIMES, TRADING_DAYS
from nbbo import (half_spread, max_nbbo_buy_notional,
                  max_nbbo_sell_notional, preview_buy_average_price,
                  preview_sell_average_price, pool_wins_buy, pool_wins_sell)

INF = float("inf")


# ===========================================================================
# STEP 6: FEE RULES.  Called as fee = rule(pool_price, ref_price, vpin, divergence).
# Returning INF means "suppress the quote entirely" (do not trade this step).
# ===========================================================================
class StaticFee:
    """A single flat fee, anchored to the calm half-spread. Benchmark."""
    name = "static"
    def __init__(self, base):
        self.base = base
    def __call__(self, pool_price, ref_price, vpin, divergence):
        return self.base


class DivergenceFee:
    """fee = base + KAPPA * max(0, divergence - threshold).

    NAMING. The slope is `kappa`, NOT alpha. `alpha` is accepted as a deprecated
    alias so the ~99 existing call sites keep working, but new code should pass
    `kappa=`. The rename exists because "alpha" is dangerously overloaded here:
      * VPINFee.alpha, a slope on VPIN in [0,1], on the SPREAD scale (5 x base)
      * Alexander & Fritz, alpha is the PRICE RATIO p_CEX/p_AMM, not a slope
      * arXiv 2606.21769, alpha = 400, a demand semielasticity, not a slope
    Matching this coefficient to any of those would be a units error.

    CALIBRATION. STALE REFERENCE REMOVED 23 Aug 2026: this cited SPD=1560 figures
    (`alpha_calibrated_spd1560.csv`, now in _archive/wrong_clock_2026-08-23/). Divergence
    scales as sqrt(step length), so those numbers do NOT apply at SPD=4680, quoting them
    at this clock produced an incorrect kappa-feasibility claim. Recompute the ceiling from
    threshold_calibrated_spd4680.csv. For reference only, at SPD=1560 the ceiling
    is kappa <= headroom / (div_p99 - threshold), giving 0.004-0.104 across the twelve
    stress cells (median 0.041). Alexander & Fritz (2024) give the UNCONSTRAINED
    revenue-optimal slope as 1/2 (their f_opt = delta_alpha / 2), the protected-quote
    constraint binds below that in 12 of 12 stress cells.

    Suppresses (returns INF) once divergence reaches the LULD Tier-1 5% band."""
    name = "divergence"
    def __init__(self, base, kappa=None, threshold=None, suppress_threshold=float("inf"),
                 max_fee=float("inf"), alpha=None):
        if kappa is None and alpha is None:
            raise TypeError("DivergenceFee requires kappa (or the deprecated alias alpha)")
        if kappa is not None and alpha is not None and kappa != alpha:
            raise ValueError("pass kappa OR alpha, not both with different values")
        if threshold is None:
            raise TypeError("DivergenceFee requires threshold")
        self.base = base
        self.kappa = kappa if kappa is not None else alpha
        self.alpha = self.kappa          # deprecated alias, kept for old call sites
        self.threshold = threshold
        self.suppress_threshold = suppress_threshold
        self.max_fee = max_fee
    def __call__(self, pool_price, ref_price, vpin, divergence):
        if divergence >= self.suppress_threshold:
            return INF
        raw = self.base + self.kappa * max(0.0, divergence - self.threshold)
        return min(raw, self.max_fee)


class ScrambledDivergenceFee:
    """PLACEBO for H4 genuineness check 2. Identical to DivergenceFee in every respect,
    same base, same kappa, same threshold, same functional form, except that the
    divergence it prices is a SHUFFLED copy of the real divergence path rather than the
    divergence in force at that step.

    WHY. The proposal pre-registers: "a placebo version driven by a scrambled copy of the
    divergence signal must FAIL to reproduce the advantage." If the scrambled rule
    performs as well as the real one, the advantage comes from the SHAPE of the fee
    schedule: charging a variable fee with a dead zone, and not from the TIMING, i.e.
    not from the signal carrying information about when the pool is stale. That is a
    shuffle test, standard practice for separating signal from structure.

    The fee rule is called exactly once per step in run_arm, so an internal counter
    indexes the shuffled series deterministically. MemoryDivergenceFee already carries
    per-call state, so this follows an existing pattern rather than introducing one.
    reset() must be called between arms, run_arm does not call it, so each instance is
    single-use by construction."""
    name = "scrambled_divergence"
    def __init__(self, base, kappa, threshold, shuffled, suppress_threshold=float("inf"),
                 max_fee=float("inf")):
        self.base = base; self.kappa = kappa; self.threshold = threshold
        self.shuffled = np.asarray(shuffled, float)
        self.suppress_threshold = suppress_threshold
        self.max_fee = max_fee
        self.i = 0
    def reset(self):
        self.i = 0
    def __call__(self, pool_price, ref_price, vpin, divergence):
        # suppression still keys on the TRUE divergence, so the halt behaviour is
        # identical across arms and only the SURCHARGE signal is scrambled.
        if divergence >= self.suppress_threshold:
            self.i += 1
            return INF
        d = self.shuffled[self.i % len(self.shuffled)] if len(self.shuffled) else 0.0
        self.i += 1
        return min(self.base + self.kappa * max(0.0, d - self.threshold), self.max_fee)


class MemoryDivergenceFee:
    """Divergence fee WITH MEMORY (Path B). The signal that sets the fee persists
    through a sustained dislocation instead of resetting to zero every step, which
    is the one structural property the windowed order-flow (VPIN) signal has and the
    plain divergence fee lacks. This tests whether a persistent price-staleness
    signal can match VPIN's extreme-regime allocation at a matched average fee.

    mode='ewma': signal = RiskMetrics-style EWMA of |divergence|,
                 lambda = 0.5 ** (1/halflife_steps).
    mode='peak': signal = decaying peak-hold, held = max(div, held*lambda).
    threshold defaults to 0 so the fee is base + alpha * signal, the exact analogue
    of VPINFee (base + alpha * VPIN). Suppression stays on the RAW divergence so a
    genuine LULD-scale move still pauses quoting immediately, without EWMA lag."""
    name = "memory_divergence"
    def __init__(self, base, alpha, threshold=0.0, halflife_steps=5.0,
                 mode="ewma", suppress_threshold=0.05):
        self.base = base
        self.alpha = alpha
        self.threshold = threshold
        self.lam = 0.5 ** (1.0 / halflife_steps)
        self.mode = mode
        self.suppress_threshold = suppress_threshold
        self.signal = 0.0
    def reset(self):
        self.signal = 0.0
    def __call__(self, pool_price, ref_price, vpin, divergence):
        if self.mode == "peak":
            self.signal = max(divergence, self.signal * self.lam)
        else:                                   # ewma
            self.signal = self.lam * self.signal + (1.0 - self.lam) * divergence
        if divergence >= self.suppress_threshold:
            return INF
        return self.base + self.alpha * max(0.0, self.signal - self.threshold)


class VPINFee:
    """fee = base + alpha * VPIN, with alpha on the SPREAD scale (basis points),
    so moderate toxicity prices the pool at/near the lit spread rather than 40bp.

    Suppression: by default the pool halts when VPIN >= suppress_vpin (the rule's
    own toxicity halt). Set suppress_divergence to instead (or also) halt on a
    price move >= that level, the LULD regulatory band. Sharing the divergence
    rule's LULD halt makes the H4 surcharge-signal comparison fair, because a raw
    VPIN halt fires almost every step in a sustained single-name trend and 'wins'
    only by closing the venue (near-zero fill), which is a halt artifact, not a
    pricing effect."""
    name = "vpin"
    def __init__(self, base, alpha, suppress_vpin=0.9, suppress_divergence=None,
                 max_fee=float("inf"), vpin_threshold=0.0):
        self.base = base
        self.alpha = alpha
        self.suppress_vpin = suppress_vpin
        self.suppress_divergence = suppress_divergence
        self.max_fee = max_fee
        self.vpin_threshold = vpin_threshold      # "off switch": no surcharge until VPIN exceeds this
    def __call__(self, pool_price, ref_price, vpin, divergence):
        if self.suppress_divergence is not None:
            if divergence >= self.suppress_divergence:
                return INF
        elif vpin >= self.suppress_vpin:
            return INF
        return min(self.base + self.alpha * max(0.0, vpin - self.vpin_threshold), self.max_fee)


class RealizedVolFee:
    """fee = base + beta * max(0, realized_vol - vol_threshold). The signal is the ROLLING
    realized volatility of the reference price (a smoother, less noisy signal than the
    instantaneous pool-vs-true gap), motivated by the optimal AMM fee being a 'pointwise
    volatility feedback' (Baggiani-Herdegen-Sanchez-Betancourt 2025, arXiv:2606.21769).
    realized_vol is the per-step std of the last `window` reference-price log-returns."""
    name = "realvol"
    def __init__(self, base, beta, vol_threshold, window=20, suppress_threshold=float("inf")):
        self.base = base; self.beta = beta; self.vt = vol_threshold
        self.window = window; self.suppress_threshold = suppress_threshold
        self._p = []
    def reset(self):
        self._p = []
    def __call__(self, pool_price, ref_price, vpin, divergence):
        if divergence >= self.suppress_threshold:
            return INF
        self._p.append(ref_price)
        if len(self._p) > self.window + 1:
            self._p.pop(0)
        if len(self._p) < 5:
            return self.base
        r = np.diff(np.log(np.asarray(self._p)))
        rv = float(np.std(r))                       # per-step realized vol
        return self.base + self.beta * max(0.0, rv - self.vt)


def _phi(x):
    """Standard normal CDF via erf (fast)."""
    return 0.5 * (1.0 + math.erf(x / 1.4142135623730951))


class BVCVpinFee:
    """FAITHFUL VPIN via Bulk-Volume Classification (Easley-Lopez de Prado-O'Hara 2012).
    The real-world method: trade direction is INFERRED, not observed. For each bar, the
    buy-volume fraction is Phi(dP / sigma), where dP is the bar's log price change and sigma
    is the ROLLING std of price changes (self-estimated from the price path, no external
    data). VPIN = mean over the last `window` bars of |buy - sell|/total = mean|2*Phi(dP/sigma)-1|.
    fee = base + alpha * VPIN. This carries VPIN's real classification error (Andersen-Bondarenko
    2014 show BVC makes VPIN behave like a volatility proxy), unlike using the true trade side.

    RETIRED: 26 August 2026. DO NOT USE IN ANY REPORTED RESULT.

    Rajat's instruction after the BVC arm of vpin_measured.py was audited on real data:
    keep BVC-VPIN out of the model entirely. The reason is that its LEVEL is an artefact
    of the sigma convention, not a measurement of order flow. Measured on 525 days of
    Databento XNAS.ITCH TBBO for all six instruments, changing nothing but how sigma is
    estimated (raw dollar price changes with a full-sample sigma -> bucket RETURNS with a
    causal rolling sigma) moved BVC-VPIN by up to 0.10, while true-side VPIN was identical
    to four decimal places because it estimates nothing.

    The mechanism is arithmetic. If sigma is well calibrated to the returns then r/sigma is
    ~N(0,1), so Phi(r/sigma) is ~U(0,1), so |2*Phi-1| is ~U(0,1) with mean 0.50, carrying
    NO order-flow information at all. Measured BVC-VPIN sat at 0.46-0.48 against that 0.50
    null, while true-side VPIN sat at 0.147-0.238. BVC-VPIN only departs from 0.50 when
    sigma is STALE, i.e. when volatility has changed: it is a stale-volatility detector, not
    a toxicity measure.

    THIS MATCHES ANDERSEN & BONDARENKO, BUT CHECK THE WORDING BEFORE QUOTING THEM. An
    earlier version of this docstring attributed to them the sentence that VPIN "predicts
    volatility solely because increasing volatility induces systematic classification errors
    in the BVC procedure". That sentence could not be located in either source obtainable
    here: it does not appear in "Reflecting on the VPIN Dispute" (CREATES RP 2013-42, full
    text checked) nor in the published abstract of "VPIN and the flash crash" (JFM 17(1),
    2014, 1-46), which is paywalled. Treat it as unverified and do not quote it.

    What IS verifiable, verbatim from CREATES RP 2013-42: "the BV errors are highly
    correlated with the volatility level, thus inflating the misclassification rate when
    markets grow turbulent. Hence, the induced toxicity measure is severely upward biased
    when markets are volatile." Their headline finding, from the same abstract, is broader
    than classification alone: VPIN "by construction, will be correlated with trading volume
    and return volatility (innovations)", and controlling for both leaves "no evidence of
    incremental predictive power of VPIN for future volatility".

    Measured BVC classification accuracy was 77-84%, bracketing Chakrabarty, Pascual &
    Shkilko's published 79.7%, so the implementation was faithful, the method is the
    problem, not the code. Carrion & Kolay (2020) reach the same conclusion independently:
    BVC order imbalances "underperform conventional order imbalance measures that are based
    on aggressor flags".

    The live H4 uses VPINBuckets with TRUE trade direction and is unaffected. No file that
    writes a reported artefact ever imported this class, conformance.py now enforces that.
    Instantiating it raises unless allow_retired=True is passed explicitly.
    """
    name = "bvc_vpin"
    def __init__(self, base, alpha, window=50, sigma_window=50, suppress_threshold=float("inf"),
                 vpin_threshold=0.0, sigma_fixed=None, allow_retired=False):
        if not allow_retired:
            raise RuntimeError(
                "BVCVpinFee is RETIRED (26 Aug 2026) and must not appear in any reported "
                "result: its level is an artefact of the sigma convention (moved 0.10 on "
                "real data when only sigma changed; true-side VPIN moved 0.0000). Use "
                "VPINBuckets with true direction. Pass allow_retired=True only for a "
                "deliberate methodological demonstration that will be labelled as such.")
        self.base = base; self.alpha = alpha; self.window = window
        self.sw = sigma_window; self.suppress_threshold = suppress_threshold
        self.vpin_threshold = vpin_threshold      # "off switch": no surcharge until VPIN exceeds this
        # sigma_fixed: FIXED per-step sigma estimated from a CALM reference window.
        # With a ROLLING sigma the normalisation dP/sigma is ~N(0,1) in EVERY regime, so
        # Phi(dP/sigma)~U(0,1) and E|2Phi-1| = 0.5 identically, the signal carries no
        # regime information (verified: 0.49-0.50 in calm, volatile AND extreme). Fixing
        # sigma to the calm level restores discrimination: in stress dP/sigma_calm is large,
        # the inferred split becomes one-sided, and VPIN rises as EHO intend.
        self.sigma_fixed = sigma_fixed
        self._p = []; self._imb = deque(maxlen=window)
    def reset(self):
        self._p = []; self._imb = deque(maxlen=self.window)
    def __call__(self, pool_price, ref_price, vpin, divergence):
        if divergence >= self.suppress_threshold:
            return INF
        self._p.append(ref_price)
        if len(self._p) < 3:
            return self.base
        if len(self._p) > self.sw + 2:
            self._p.pop(0)
        lr = np.diff(np.log(np.asarray(self._p)))
        dp = lr[-1]
        if self.sigma_fixed is not None and self.sigma_fixed > 0:
            sig = float(self.sigma_fixed)          # FIXED calm reference (non-degenerate)
        else:
            sig = float(np.std(lr)) if len(lr) >= 2 else abs(dp)   # legacy rolling (degenerate)
        if sig <= 1e-12:
            sig = 1e-12
        z = _phi(dp / sig)                       # BVC inferred buy fraction
        self._imb.append(abs(2.0 * z - 1.0))     # |buy - sell| / total for this bar
        vpin_est = sum(self._imb) / len(self._imb)
        return self.base + self.alpha * max(0.0, vpin_est - self.vpin_threshold)


class HybridFee:
    """Combine the price-staleness (divergence) and order-flow (VPIN) surcharges
    into one fee. Motivated by forecast-combination theory: two signals built from
    DIFFERENT information (price vs flow) with partly-uncorrelated errors combine to
    a lower-error signal than either alone (Bates & Granger 1969. Timmermann 2006).
    The combination weights are FIXED and equal, not tuned, the forecast-
    combination puzzle finds equal weights are the robust choice, and fixing them
    avoids tuning the hybrid to win. alpha and beta are the divergence and VPIN
    coefficients at their own solo-matched levels, a single external scalar (applied
    by the caller when fee-matching) scales both, so the SHAPE is fixed.

    mode='max': surcharge = max(div_term, vpin_term), charge whichever signal is
                more alarmed (conservative, belt-and-suspenders).
    mode='sum': surcharge = div_term + vpin_term, equal-weight average
                (after the caller's scalar), the classic combination rule.
    Shared LULD halt on the divergence input, exactly as the fair VPIN arm, so the
    comparison isolates the surcharge signal."""
    def __init__(self, base, alpha, beta, threshold=0.01, mode="max",
                 suppress_threshold=0.05):
        self.base = base
        self.alpha = alpha
        self.beta = beta
        self.threshold = threshold
        self.mode = mode
        self.suppress_threshold = suppress_threshold
        self.name = "hybrid_" + mode
    def __call__(self, pool_price, ref_price, vpin, divergence):
        if divergence >= self.suppress_threshold:
            return INF
        d = self.alpha * max(0.0, divergence - self.threshold)
        v = self.beta * vpin
        surcharge = max(d, v) if self.mode == "max" else (d + v)
        return self.base + surcharge


# ===========================================================================
# VPIN tracker: rolling volume-synchronised probability of informed trading.
# ===========================================================================
class VPINTracker:
    """Rolling TRADE-window VPIN (simple construction. Table 3 baseline)."""
    def __init__(self, window=50):
        self.buys = deque(maxlen=window)
        self.sells = deque(maxlen=window)
    def update(self, notional, is_buy):
        self.buys.append(notional if is_buy else 0.0)
        self.sells.append(0.0 if is_buy else notional)
    @property
    def vpin(self):
        b, s = sum(self.buys), sum(self.sells)
        tot = b + s
        return abs(b - s) / tot if tot > 0 else 0.0


class VPINBuckets:
    """VOLUME-CLOCK VPIN, the Easley-Lopez de Prado-O'Hara (2012) construction
    the proposal specifies: volume is poured into equal-size buckets (~50 per
    day). VPIN = sum over the last `window` buckets of |buy - sell| volume,
    divided by total bucket volume. Table 3 sweeps this vs the trade-window."""
    def __init__(self, bucket_size, window=50):
        self.bucket_size = bucket_size
        self.imb = deque(maxlen=window)          # completed buckets' |B - S|
        self.cur_buy = 0.0
        self.cur_vol = 0.0
    def update(self, notional, is_buy):
        remaining = notional
        while remaining > 0:
            take = min(self.bucket_size - self.cur_vol, remaining)
            self.cur_vol += take
            if is_buy:
                self.cur_buy += take
            remaining -= take
            if self.cur_vol >= self.bucket_size - 1e-12:
                self.imb.append(abs(2.0 * self.cur_buy - self.cur_vol))
                self.cur_buy = 0.0
                self.cur_vol = 0.0
    @property
    def vpin(self):
        if not self.imb:
            return 0.0
        return sum(self.imb) / (len(self.imb) * self.bucket_size)


# ===========================================================================
# STEP 5 + 7, ONE shared bundle (price path + noise flow) per seed (CRN).
# ===========================================================================

# ===========================================================================
# WITHIN-CLASS TRADE-SIZE SHAPE (maximum entropy).
# MIDAS publishes daily aggregates, so it pins each class's MEAN and the class
# WEIGHTS, but never the spread of sizes inside a class. Treating a class as a point
# mass makes every odd lot exactly its class mean, e.g. every SPY odd lot is 33
# shares, $9,370, when real odd lots run 1 to 99 shares, i.e. $279 to $27,600.
#
# The least-assuming distribution consistent with a known support and a known mean is
# the maximum-entropy one (Jaynes 1957): a truncated exponential on a bounded support,
# a shifted exponential on a half-line. That adds a shape without smuggling in
# information MIDAS did not measure. Set shape="point" to recover the old behaviour.
# ===========================================================================
def _maxent_rate(mean, a, b):
    """Rate r of the max-entropy density on [a,b] with the given mean."""
    if not np.isfinite(b):
        return 1.0 / max(mean - a, 1e-9)          # half-line: shifted exponential
    w = b - a
    m = (mean - a) / w                             # target mean, as a fraction of width
    if not (1e-6 < m < 1 - 1e-6):
        return 0.0                                 # degenerate -> uniform
    if abs(m - 0.5) < 1e-9:
        return 0.0                                 # exactly uniform
    from scipy.optimize import brentq
    def g(z):                                      # z = r*w, mean fraction of a
        if abs(z) < 1e-9: return 0.5 - m           # truncated exponential
        return (1.0/z - np.exp(-z)/(1.0 - np.exp(-z))) - m
    lo, hi = -700.0, 700.0
    try:
        z = brentq(g, lo, hi, xtol=1e-10)
    except ValueError:
        return 0.0
    return z / w


def _maxent_draw(rng, n, mean, a, b):
    """n draws from the max-entropy density on [a,b] with the given mean."""
    r = _maxent_rate(mean, a, b)
    u = rng.random(n)
    if not np.isfinite(b):
        return a + (mean - a) * (-np.log1p(-u))    # shifted exponential
    w = b - a
    if abs(r) < 1e-12:
        return a + w * u                            # uniform
    z = r * w
    return a - np.log1p(-u * (1.0 - np.exp(-z))) / r


# ENGINE BEHAVIOUR VERSION.  The provenance table must not flag an artefact merely
# because this FILE was touched: comments, guards and opt-in parameters change nothing a
# default run does. Bump this ONLY when DEFAULT behaviour changes, and say what changed.
#
# 2026-08-25 08:32  flow conservation: benign flow carved OUT of noise so the two no longer
#                   double-count. This DID change every default run, artefacts older than
#                   this timestamp are genuinely stale.
# 2026-08-26 07:50  NOT a behaviour change, despite the file mtime:
#                     * sign_persistence added to make_bundle, DEFAULT 0.5. Verified
#                       byte-identical to the previous `rng.random() < 0.5` draw: same
#                       stream, same order, same count, 3,924 trades matched exactly.
#                     * BVCVpinFee raises unless allow_retired=True. No file that writes a
#                       reported artefact ever instantiated it (conformance enforces this).
BEHAVIOUR_CHANGED_AT = "2026-08-25 08:32"

def make_bundle(ticker, seed, n_days, steps_per_day, force_regime=None,
                base_noise_per_day=60.0, noise_frac_median=0.0008,
                depth=1_000_000.0, calibration_csv=None, drift_scale=1.0,
                size_spec=None, sign_persistence=0.5):
    # `depth` sizes the noise trades as a fraction of pool depth, so a trade's
    # PERCENTAGE price impact is scale-invariant (square-root-law convention).
    # The volume-to-depth ratio, the true driver of LP viability, is then set
    # by noise_frac_median x base_noise_per_day, independent of absolute depth.
    #
    # size_spec: OPTIONAL measured trade-size distribution (SEC MIDAS).
    #   None (default)  -> legacy multiplier exp(N(0, 0.5)), MEDIAN 1. Note its MEAN is
    #                      exp(0.5^2/2) = 1.1331, so realised turnover overshoots the
    #                      intended n x frac by 13.3%. Kept as the default only so every
    #                      pre-existing script stays byte-identical.
    #   dict            -> two-class odd-lot / round-lot mixture measured from MIDAS,
    #                      normalised to MEAN 1, so realised turnover equals
    #                      base_noise_per_day x noise_frac_median EXACTLY and
    #                      noise_frac_median is read as a MEAN, not a median.
    #                      keys: w_small (odd-lot share of trade COUNT),
    #                            m_small, m_large (class mean sizes, any common unit),
    #                            sigma_within (within-class log dispersion, 0 = none).
    # noise_frac_median and size_spec may each be a SCALAR (one value for every
    # regime, the legacy form) or a {regime: value} MAPPING. The mapping form exists
    # because MIDAS measures trade size FALLING in stress while the count RISES, with
    # a single scalar size the model can reproduce the count or the dollar volume by
    # regime, but not both.
    def _per_regime(v):
        return (lambda reg: v[reg]) if isinstance(v, dict) else (lambda reg: v)
    _frac_of = _per_regime(noise_frac_median)

    def _make_mult(spec):
        if spec is None:
            def f(rng, n=None):
                """Legacy median-1 lognormal multiplier (mean 1.1331)."""
                return np.exp(rng.normal(0.0, 0.5) if n is None
                              else rng.normal(0.0, 0.5, n))
            return f
        _w  = float(spec["w_small"])
        _ms = float(spec["m_small"]); _ml = float(spec["m_large"])
        _sw = float(spec.get("sigma_within", 0.0))
        _shape = spec.get("shape", "point")
        _lot = float(spec.get("round_lot", 100.0))
        _mean_raw = _w * _ms + (1.0 - _w) * _ml

        def _classes(rng, n):
            """Raw share sizes: odd lots on [1, lot), round lots on [lot, inf)."""
            small = rng.random(n) < _w
            out = np.empty(n)
            k = int(small.sum())
            if k:
                out[small] = (_maxent_draw(rng, k, _ms, 1.0, _lot)
                              if _shape == "maxent" else _ms)
            if n - k:
                out[~small] = (_maxent_draw(rng, n - k, _ml, _lot, np.inf)
                               if _shape == "maxent" else _ml)
            return out

        def f(rng, n=None):
            """Mean-1 draw from the measured two-class mixture."""
            one = n is None
            m = 1 if one else n
            raw = _classes(rng, m)
            z = (rng.normal(0.0, _sw, m) - 0.5 * _sw ** 2) if _sw > 0 else np.zeros(m)
            v = raw / _mean_raw * np.exp(z)
            return float(v[0]) if one else v
        return f

    if isinstance(size_spec, dict) and set(size_spec) <= set(REGIMES):
        _mult_by_reg = {r: _make_mult(size_spec.get(r)) for r in REGIMES}
        _mult_of = lambda reg: _mult_by_reg[reg]
    else:
        _one = _make_mult(size_spec)
        _mult_of = lambda reg: _one
    engine_kw = dict(steps_per_day=steps_per_day, seed=seed,
                     drift_scale=drift_scale)
    if calibration_csv is not None:
        engine_kw["csv_path"] = calibration_csv
    eng = PriceEngine(ticker, **engine_kw)
    prices, regimes = eng.simulate(n_days=n_days, start_price=100.0,
                                   start_regime="calm", force_regime=force_regime,
                                   jumps=True)
    n_steps = len(prices) - 1
    rng = np.random.default_rng(seed + 10_000_000)   # independent noise stream

    hspread = np.array([half_spread(eng.params[REGIMES[regimes[t]]]["spread_bp"])
                        for t in range(n_steps)])

    v0 = depth
    flow = []
    # TRADE DIRECTION.  sign_persistence q = P(this trade has the SAME side as the
    # previous one), carried across trades AND across steps, i.e. a two-state Markov
    # chain on the sign. q = 0.5 is an independent coin flip and reproduces the
    # original `rng.random() < 0.5` draw EXACTLY, same stream, same order, same
    # number of draws: so every existing result is byte-identical at the default.
    #
    # WHY IT IS A PARAMETER AT ALL.  The i.i.d. assumption is empirically false.
    # Order signs have long memory from order splitting (Lillo & Farmer 2004), and
    # measured on the raw Nasdaq ITCH feed (2019-12-30) P(same sign as previous) is
    # 0.818 SPY, 0.801 IWM, 0.851 GLD, 0.860 XLE, 0.851 AAPL, 0.839 NVDA, not 0.50.
    # Persistent flow pushes pool inventory one way for longer between arbitrage
    # corrections, so it bears directly on LVR and hence on D* and break-even.
    _q = float(sign_persistence)
    _prev_buy = None
    for t in range(n_steps):
        reg = REGIMES[regimes[t]]
        lam_step = base_noise_per_day * eng.params[reg]["arrival_lambda_rel"] / steps_per_day
        n_trades = rng.poisson(lam_step)
        _f, _m = _frac_of(reg), _mult_of(reg)
        trades = []
        for _ in range(n_trades):
            u = rng.random()
            if _q == 0.5 or _prev_buy is None:
                is_buy = u < 0.5              # unconditional draw, identical to the old line
            else:
                is_buy = _prev_buy if u < _q else (not _prev_buy)
            _prev_buy = is_buy
            trades.append((is_buy, v0 * _f * _m(rng)))
        flow.append(trades)

    # one uniform draw per step for the informed-intensity dial (shared across arms)
    arb_draws = rng.random(n_steps)
    # standardised oracle-noise stream (shared across arms via CRN). run_arm scales
    # it by oracle_sigma to model a noisy external reference the FEE reads, the true
    # price (arb + P&L) is untouched. Drawn last so existing streams are unchanged.
    oracle_z = rng.standard_normal(n_steps)
    # INFORMED traders (Glosten-Milgrom 1985. Kyle 1985): agents with a PRIVATE signal about
    # the FUTURE price who trade AHEAD of the move. Direction is set in run_arm from the future
    # price, here we draw only the arrival uniforms and the trade sizes (shared across arms via
    # CRN). Drawn LAST so all existing streams are byte-identical when informed flow is off.
    informed_draws = rng.random(n_steps)
    _reg_seq = [REGIMES[regimes[t]] for t in range(n_steps)]
    informed_size = v0 * np.array([_frac_of(r) for r in _reg_seq]) * \
        _mult_of(REGIMES[regimes[0]])(rng, n_steps)

    return {"prices": prices, "regimes": regimes, "flow": flow,
            "hspread": hspread, "arb_draws": arb_draws, "oracle_z": oracle_z,
            "informed_draws": informed_draws, "informed_size": informed_size,
            "steps_per_day": steps_per_day, "engine": eng}


# ===========================================================================
# PIN calibration (Easley, Hvidkjaer & O'Hara 2002).
# PIN = probability a given trade arrival is informed = lam_I / (lam_I + lam_U).
# EHO's cross-sectional mean over NYSE stocks 1983-1998 is ~0.19. PIN falls
# with size (largest-decile stocks ~0.13), so 0.19 is the anchor and Table 3
# sweeps {0, low, high}. We invert: lam_I = PIN/(1-PIN) * lam_U, and because
# one informed arrival per step is enough to close the gap, the dial the sim
# needs is P(at least one informed arrival in a step) = 1 - exp(-lam_I).
# The realised informed-fill share is reported by run_arm as a diagnostic,
# it sits BELOW the arrival-based PIN because the arbitrageur passes when the
# gap does not beat the fee (the endogenous filter).
# ===========================================================================
def pin_to_intensity(pin, noise_per_step):
    if pin <= 0.0:
        return 0.0
    lam_i = pin / (1.0 - pin) * noise_per_step
    return 1.0 - float(np.exp(-lam_i))


# ===========================================================================
# Run ONE fee rule over ONE shared bundle.
# ===========================================================================
def run_arm(bundle, fee_rule, luld=None, start_value=1_000_000.0, vpin_window=50,
            hedge_spread_mult=1.0, informed_intensity=1.0, return_series=False,
            signal_lag=0, hedge_interval=1, hedge_trigger=0.05, vpin_impl=None,
            arb_participation=1.0, oracle_sigma=0.0, halt_true_luld=None,
            oracle_ref=None, gas=0.0, halt_reopen_steps=None, halt_reopen_fee=0.0,
            balanced_notional=0.0, balanced_mode="inelastic",
            balanced_elasticity=0.0, informed_prob=0.0, informed_lookahead=1,
            arb_first=False, asset_tolerance=None, nbbo_cap_principal=False):
    """signal_lag (steps): the WRAPPER observes the reference price with a lag
    (a consolidated feed is never instantaneous), so the fee signal reads
    prices[t - lag]. Execution marks, routing and the arbitrageur stay at the
    current price: the arb's informational edge IS his fresher feed. This is
    the Table 3 'reference-price latency' sweep.

    hedge_interval / hedge_trigger (Table 3): the hedge position h rebalances
    to the pool delta every `hedge_interval` steps, PLUS whenever the ratio
    drifts beyond `hedge_trigger` (the proposal's five-per-cent band). The
    default (interval=1) reproduces per-step rebalancing exactly.

    vpin_impl: alternative VPIN tracker (e.g. volume-bucket construction).
    default is the rolling trade-window tracker."""
    prices = bundle["prices"]
    flow = bundle["flow"]
    hspread = bundle["hspread"]
    arb_draws = bundle["arb_draws"]
    regimes = bundle["regimes"]
    oracle_z = bundle.get("oracle_z")      # None for old bundles -> no oracle noise
    informed_draws = bundle.get("informed_draws")   # None -> no informed traders
    informed_size = bundle.get("informed_size")
    n_steps = len(prices) - 1

    pool = _make_balanced_pool(prices[0], start_value)
    x0, y0 = pool.x, pool.y
    vpin = vpin_impl if vpin_impl is not None else VPINTracker(window=vpin_window)
    if hasattr(fee_rule, "reset"):
        fee_rule.reset()                     # clear any per-path state (memory fee)
    h = x0                                   # the hedge position (shares short)
    ref_at_hedge = None                      # price when h was last set (asset-tolerance policy)

    fees_collected = 0.0
    noise_fees = 0.0              # fees paid by benign/noise flow (participant split)
    arb_fees = 0.0               # fees paid by the arbitrageur (participant split)
    balanced_offered = 0.0       # balanced notional the venue was OFFERED (before routing)
    balanced_routed = 0.0        # balanced notional that actually executed at the pool
    balanced_fees = 0.0          # fee income from BALANCED (two-sided, uninformed) retail flow
    # DIAGNOSTIC ACCUMULATORS, 2 Sep 2026. ADDITIVE: recorders only, no behaviour change.
    # The benign leg passes a MARGINAL price test (pool_wins_*) and then executes its full
    # half-quantity, while the noise leg is TRUNCATED to max_nbbo_*_notional so its AVERAGE
    # execution price stays inside the protected quote. Both are the same uninformed
    # population after the carve. These record what the benign leg executed against what
    # that same size cap would have permitted, so the gap can be measured before deciding
    # whether to close it.
    benign_exec_total = 0.0
    benign_cap_total = 0.0
    benign_zero_cap_steps = 0
    benign_pass_steps = 0
                                 # (Malinova-Park): pays the fee, nets ~zero price impact, no adverse selection
    informed_fees = 0.0          # fees paid by PRIVATE-INFO informed traders (front-run the move)
    informed_trades = 0
    noise_adverse = 0.0          # LP's mark-to-true P&L on NOISE trades (negative = picked off).
                                 # This is the SECOND adverse-selection channel, alongside the
                                 # arbitrageur's lvr_paid. Reporting only lvr_paid understates
                                 # the LP's true adverse-selection cost.
    noise_notional_total = 0.0    # participated noise volume (for avg fee rate)
    fee_charged_sum = 0.0         # sum of the fee the rule QUOTES each live step
    fee_charged_n = 0             # count of non-suppressed steps (fee-match target)
    lvr_paid = 0.0
    hedge_cost_total = 0.0
    hedged_pnl = 0.0
    noise_seen = 0
    noise_done = 0
    noise_notional_seen = 0.0
    noise_notional_done = 0.0
    # D7: notional that ACTUALLY EXECUTED at the pool, summed over every participant
    # class that pays a fee. fees_collected / total_notional_traded is the only
    # realised average fee the pool charges, and the only correct fee-match target.
    # The pre-existing avg_fee_bp divides ALL fees by the NOISE notional alone, and
    # mean_fee_bp_charged is an UNWEIGHTED mean of the QUOTED fee, neither can
    # fee-match. Control test: a CONSTANT fee gives realised_fee_bp == that constant.
    total_notional_traded = 0.0
    arb_fills = 0
    suppressed_steps = 0
    consec_suppressed = 0        # consecutive halted steps, for the LULD reopening auction
    es_wsum = 0.0            # trade-weighted effective spread accumulator
    es_wtot = 0.0
    es_reg = {r: [0.0, 0.0] for r in REGIMES}  # per-regime [wsum, wtot]
    fee_by_regime = {r: [] for r in REGIMES}   # finite fees only, for reporting
    pnl_series = np.zeros(n_steps) if return_series else None
    fee_series = np.zeros(n_steps) if return_series else None
    unhedged_series = np.zeros(n_steps) if return_series else None  # passive LP reserve-value change (no hedge)
    div_series = np.zeros(n_steps) if return_series else None        # TRUE pool-vs-true divergence each step
    # VPIN observed by the fee rule each step. ADDITIVE, 1 Sep 2026: purely a recorder, it
    # changes no behaviour and no existing key. Added because a comparator cannot be given
    # its OWN dead zone without knowing its own distribution, setting VPIN's threshold at
    # its 90th percentile, the way the divergence rule's is set, requires the series.
    vpin_series = np.zeros(n_steps) if return_series else None
    min_x_frac = 1.0                            # pool-drain diagnostics
    min_y_frac = 1.0

    for t in range(1, n_steps + 1):
        ref = prices[t]
        p_prev = prices[t - 1]
        x_prev, y_prev = pool.x, pool.y
        v_prev = x_prev * p_prev + y_prev
        hs = hspread[t - 1]
        reg = REGIMES[regimes[t - 1]]
        # gas may be a scalar OR a {regime: $} mapping, because real blockchain gas
        # rises with congestion during volatile periods (calm < volatile < extreme).
        gas_t = gas.get(reg, 0.0) if isinstance(gas, dict) else gas

        ref_sig = prices[t - signal_lag] if t > signal_lag else prices[0]
        # the FEE reads the reference through an external oracle. Three modes, all
        # touching ONLY the fee's divergence signal (arb + P&L below use TRUE `ref`.
        # VPIN is untouched): a structured oracle series (oracle_ref: a frozen value
        # models a STALENESS burst, NaN models a MANIPULATION that blinds the signal
        # by pinning the oracle to the pool price -> divergence 0), or iid noise
        # (oracle_sigma), or the clean lagged reference.
        if oracle_ref is not None:
            o = oracle_ref[t - 1]
            ref_used = pool.price if o != o else o        # o!=o is a NaN test
        elif oracle_sigma > 0.0 and oracle_z is not None:
            ref_used = ref_sig * (1.0 + oracle_sigma * oracle_z[t - 1])
        else:
            ref_used = ref_sig
        divergence = abs(pool.price / ref_used - 1.0)
        fee = fee_rule(pool.price, ref_used, vpin.vpin, divergence)
        # optional exchange-style LULD halt on the TRUE price (oracle-independent),
        # so the halt is identical and clean across arms while only the SURCHARGE
        # signal differs. Lets an oracle-free rule (VPIN) keep a clean halt.
        if halt_true_luld is not None and abs(pool.price / ref - 1.0) >= halt_true_luld:
            fee = INF
        # RULE 611 caps for PRINCIPAL flow (opt-in, default False reproduces every
        # existing result byte-for-byte). Rule 611 binds the trading centre and applies to
        # ALL executions, not only customer orders, that is FINRA 5310, a separate duty.
        # With the flag on, the arbitrageur and the informed trader face the same
        # trade-through test the noise flow already faces.
        # STALENESS FIX 24 Aug 2026. These were computed ONCE here, before any trading in
        # the step, and then reused by the informed trader and the arb-last branch, both
        # of which act AFTER the pool has already moved, so they were applying a cap
        # derived from a pool state that no longer existed. The noise loop always
        # recomputed per order, principal flow now does the same via _caps(), evaluated at
        # the moment of execution.
        def _caps():
            if not nbbo_cap_principal or fee == INF:
                return None, None
            return (max_nbbo_buy_notional(pool, fee, ref, hs),
                    max_nbbo_sell_notional(pool, fee, ref, hs))
        suppressed = (fee == INF)
        if suppressed:
            suppressed_steps += 1
        else:
            fee_by_regime[reg].append(fee)
            fee_charged_sum += fee
            fee_charged_n += 1

        # --- ARB-FIRST (arb_first=True): the arbitrageur is FASTER than retail. -----
        # Real arbitrageurs re-anchor a stale pool within milliseconds of a price move,
        # BEFORE retail flow arrives. The legacy order (noise first, arb last) lets noise
        # trade against a pool stale by a full step's price move, which mechanically
        # manufactures noise adverse selection proportional to the step size. Setting
        # arb_first=True restores the realistic sequencing. Default False = legacy.
        if arb_first and not suppressed and arb_draws[t - 1] < informed_intensity:
            _cb, _cs = _caps()
            profit, arb_notional, arb_is_buy = arbitrage(
                pool, ref, fee=fee, luld=luld, participation=arb_participation, gas=gas_t,
                max_buy_notional=_cb, max_sell_notional=_cs)
            if profit > 0:
                lvr_paid += profit
                fees_collected += fee * arb_notional
                arb_fees += fee * arb_notional
                total_notional_traded += arb_notional
                arb_fills += 1
                vpin.update(arb_notional, arb_is_buy)

        # --- noise traders: best-execution routing, side by side ------------
        for is_buy, notional in flow[t - 1]:
            noise_seen += 1
            noise_notional_seen += notional
            if suppressed:
                continue                     # pool shows no quote -> lit book
            if is_buy:
                fill = min(notional, max_nbbo_buy_notional(pool, fee, ref, hs))
                if fill <= 1e-12:
                    continue
                preview_px = preview_buy_average_price(pool, fill, fee)
                # gas gate: an on-chain buyer only routes to the pool if the price
                # saving over the NBBO covers the fixed blockchain gas. Small trades
                # cannot amortise gas and stay on the lit book (Barbon-Ranaldo 2024).
                if gas_t > 0.0 and (ref * (1.0 + hs) - preview_px) / preview_px * fill < gas_t:
                    continue
                dx_out = pool.swap_y_for_x(fill, fee=fee)
                exec_px = fill / dx_out                       # cash per share paid
                es = 2.0 * (exec_px / ref - 1.0)              # signed, 2x one-way cost
            else:
                fill = min(notional, max_nbbo_sell_notional(pool, fee, ref, hs))
                if fill <= 1e-12:
                    continue
                preview_px = preview_sell_average_price(pool, fill, fee, ref)
                if gas_t > 0.0 and (preview_px - ref * (1.0 - hs)) / (ref * (1.0 - hs)) * fill < gas_t:
                    continue
                shares_in = fill / ref
                dy_out = pool.swap_x_for_y(shares_in, fee=fee)
                exec_px = dy_out / shares_in                  # cash per share received
                es = 2.0 * (1.0 - exec_px / ref)
            noise_done += 1
            noise_notional_done += fill
            # LP's mark-to-true P&L on this trade: what the LP gave up vs true value.
            if is_buy:
                noise_adverse += fill - dx_out * ref          # cash in minus shares out at true
            else:
                noise_adverse += shares_in * ref - dy_out     # shares in at true minus cash out
            fees_collected += fee * fill
            noise_fees += fee * fill
            total_notional_traded += fill
            noise_notional_total += fill
            es_wsum += es * fill
            es_wtot += fill
            es_reg[reg][0] += es * fill
            es_reg[reg][1] += fill
            vpin.update(fill, is_buy)

        # --- PRIVATE-INFORMATION informed traders (front-run the future move) ---
        # An informed agent (Glosten-Milgrom 1985. Kyle 1985) receives a private signal about
        # the price `informed_lookahead` steps ahead and trades in that direction NOW, before the
        # move. This is order-flow toxicity a FLOW signal (VPIN) can detect from the imbalance,
        # but a PRICE signal (divergence) cannot, the gap has not opened yet. Feeds VPIN.
        if (informed_prob > 0.0 and not suppressed and informed_draws is not None
                and informed_draws[t - 1] < informed_prob):
            # OFF-BY-ONE FIX 23 Aug 2026. ref is prices[t] (see above), so the future
            # price must be prices[t + lookahead]. The old index prices[t-1+lookahead]
            # made fut == ref at lookahead=1, THE DEFAULT, so `fut > ref` was always
            # False and the "informed" trader was an unconditional SELLER carrying no
            # information at all. Measured buy-share was 0.00% at lookahead=1 against
            # ~49% at lookahead>=2. Informed traders must be able to buy AND sell.
            # SIZING FIX 24 Aug 2026. The previous version traded a FIXED clip
            # (informed_size) in a direction set by `fut > ref`. Two errors followed.
            #   (a) Direction was judged against the REFERENCE, not against the quote the
            #       trader actually faces, so an informed trader could trade the wrong way
            #       relative to the pool.
            #   (b) Size was unlinked from the edge. In Glosten-Milgrom an informed trader
            #       trades until the marginal gain is zero, extracting the information
            #       value from the maker. Trading a fixed clip instead left that value
            #       behind: the trader pushed the pool TOWARD the future price and paid a
            #       fee for doing it, so the arbitrageur arriving next step found the pool
            #       already re-anchored and extracted nothing. Measured consequence: LP
            #       profit on informed steps was +7.6x the informed trader's own edge
            #       (7.55/7.62/7.65 across three independent paths) when adverse selection
            #       requires roughly -1x.
            # The trade is now sized by the same first-order condition arbitrage() uses,
            # targeting the informed trader's price rather than the reference, and capped
            # at informed_size so the MIDAS-calibrated clip still bounds it.
            fut = prices[min(t + informed_lookahead, n_steps)]
            cap_notional = float(informed_size[t - 1])
            a_inf = 1.0 - fee
            k_inf = pool.k
            inf_buy = fut > pool.price
            inf_notional = 0.0
            if inf_buy:
                buy_q = np.sqrt(fut * k_inf * a_inf)
                if buy_q > pool.y:
                    dy = min((buy_q - pool.y) / a_inf, cap_notional)
                    _cb, _cs = _caps()
                    if _cb is not None:
                        dy = min(dy, _cb)
                    if dy > 0.0:
                        pool.swap_y_for_x(dy, fee=fee)
                        inf_notional = dy
            else:
                sell_q = np.sqrt(k_inf * a_inf / fut)
                if sell_q > pool.x:
                    dx = min((sell_q - pool.x) / a_inf, cap_notional / ref)
                    _cb, _cs = _caps()
                    if _cs is not None and ref > 0.0:
                        dx = min(dx, _cs / ref)
                    if dx > 0.0:
                        pool.swap_x_for_y(dx, fee=fee)
                        inf_notional = dx * ref
            if inf_notional > 0.0:
                fees_collected += fee * inf_notional
                informed_fees += fee * inf_notional
                total_notional_traded += inf_notional
                informed_trades += 1
                vpin.update(inf_notional, inf_buy)  # informed flow feeds the true-direction VPIN

        # --- informed arbitrage (suppression blocks it, intensity dial) -----
        # Skipped when arb_first=True, because the arb already traded above this step.
        if (not arb_first) and not suppressed and arb_draws[t - 1] < informed_intensity:
            _cb, _cs = _caps()
            profit, arb_notional, arb_is_buy = arbitrage(
                pool, ref, fee=fee, luld=luld, participation=arb_participation, gas=gas_t,
                max_buy_notional=_cb, max_sell_notional=_cs)
            if profit > 0:
                lvr_paid += profit
                fees_collected += fee * arb_notional
                arb_fees += fee * arb_notional
                total_notional_traded += arb_notional
                arb_fills += 1
                vpin.update(arb_notional, arb_is_buy)   # VOLUME, not profit (bug fix)
        # LULD reopening auction (halt_reopen_steps): a real Limit Up-Limit Down
        # pause lasts 5 min, max 10 (LULD Plan / SEC), then REOPENS via auction, so
        # at daily resolution a halt cannot persist past the step. After
        # `halt_reopen_steps` consecutive suppressed steps the pool re-anchors to the
        # true price (price discovery resumes, no band), realising the LVR it cannot
        # dodge. Default None = old behaviour (halt persists), so other scripts are
        # byte-identical.
        consec_suppressed = consec_suppressed + 1 if suppressed else 0
        if suppressed and halt_reopen_steps is not None and consec_suppressed >= halt_reopen_steps:
            rprof, rnot, ris = arbitrage(pool, ref, fee=halt_reopen_fee, luld=None,
                                         participation=1.0, gas=0.0)
            if rprof > 0:
                lvr_paid += rprof
                fees_collected += halt_reopen_fee * rnot
                total_notional_traded += rnot
            consec_suppressed = 0

        # --- delta-hedged P&L increment --------------------------------------
        # The short hedge of h shares earns -h*(ref - p_prev) against the pool's
        # value change. h re-syncs to the pool delta every `hedge_interval`
        # steps, plus whenever it drifts beyond the `hedge_trigger` band.
        x_now, y_now = pool.x, pool.y
        v_now = x_now * ref + y_now
        step_pnl = (v_now - v_prev) - h * (ref - p_prev)
        # BALANCED retail flow: uninformed two-sided volume. Being balanced (equal
        # buy/sell) it nets ~zero inventory and price impact, so it is fee income to
        # the LP (Malinova-Park benign-volume compensation). How MUCH of it shows up
        # is a modelling choice, and it is load-bearing, so it is explicit:
        #
        #   balanced_mode="inelastic"  retail pays whatever the pool quotes (legacy
        #                              default, keeps every existing script identical).
        #                              This is an UPPER bound: it credits fee income at
        #                              fee levels that would price the pool out of the
        #                              market, so break-even market share falls without
        #                              limit as the fee rises.
        #   balanced_mode="bestex"     each side is routed by BEST EXECUTION against the
        #                              NBBO, using the same test as the noise flow
        #                              (pool_wins_buy / pool_wins_sell). A side that
        #                              loses the price comparison goes to the lit book
        #                              and pays the LP nothing. This is a LOWER bound.
        #   balanced_mode="elastic"    constant-elasticity demand in the pool's fee
        #                              relative to the lit half-spread benchmark:
        #                              volume = notional * min(1, (hs/fee)**eps).
        #                              eps=0 reproduces "inelastic", eps=1 halves the
        #                              volume when the pool charges twice the lit cost.
        if balanced_notional > 0.0 and not suppressed:
            if balanced_mode == "inelastic":
                q = balanced_notional
            elif balanced_mode == "bestex":
                # SIZE CAP APPLIED TO BENIGN FLOW, 2 Sep 2026.
                #
                # Until now the benign leg passed a MARGINAL price test (pool_wins_*) and
                # then executed its full half-quantity, while the noise leg was truncated
                # to max_nbbo_*_notional so its AVERAGE execution price stayed inside the
                # protected quote. Both legs are the same uninformed population after the
                # 25 Aug carve, so holding them to different standards had no
                # justification: Rule 611 constrains the EXECUTION, not the trader's type.
                #
                # A marginal price better than the NBBO does not imply the whole order can
                # execute inside it. On a constant-product curve the average price of a
                # size-q order is worse than its marginal price, so an order that starts
                # inside the quote can finish outside it. The size cap is exactly the
                # solution of "average execution price <= NBBO" (nbbo.py:44), which is the
                # test the noise loop already applies.
                #
                # MEASURED EFFECT BEFORE THE CHANGE (benign_cap_check.py, 12 cells): the
                # cap refuses 1.0% to 11.4% of benign volume, largest where the retail
                # share is largest (NVDA 11.4%, AAPL 11.3%). It is never binding at zero:
                # in 0.0% of price-passing steps was the admissible size zero, because
                # pool_wins_* and the cap test the same inequality at the margin.
                #
                # Set AMM_NO_BENIGN_CAP=1 to reproduce the previous uncapped behaviour.
                half_q = 0.5 * balanced_notional        # equal buy and sell halves
                q = 0.0
                if pool_wins_buy(pool.price, fee, ref, hs):
                    _c = max_nbbo_buy_notional(pool, fee, ref, hs)
                    _fill = half_q if _NO_BENIGN_CAP else min(half_q, max(_c, 0.0))
                    q += _fill
                    benign_exec_total += half_q
                    benign_cap_total += min(half_q, max(_c, 0.0))
                    benign_pass_steps += 1
                    if _c <= 1e-12:
                        benign_zero_cap_steps += 1
                if pool_wins_sell(pool.price, fee, ref, hs):
                    _c = max_nbbo_sell_notional(pool, fee, ref, hs)
                    _fill = half_q if _NO_BENIGN_CAP else min(half_q, max(_c, 0.0))
                    q += _fill
                    benign_exec_total += half_q
                    benign_cap_total += min(half_q, max(_c, 0.0))
                    benign_pass_steps += 1
                    if _c <= 1e-12:
                        benign_zero_cap_steps += 1
            elif balanced_mode == "elastic":
                q = balanced_notional
                if balanced_elasticity > 0.0 and fee > 0.0:
                    q *= min(1.0, (hs / fee) ** balanced_elasticity)
            else:
                raise ValueError("balanced_mode must be inelastic, bestex or elastic")
            balanced_offered += balanced_notional
            balanced_routed += q
            total_notional_traded += q
            bal = fee * q
            balanced_fees += bal
            step_pnl += bal
        # THREE hedging policies, any combination. Set a trigger to a huge value
        # (or asset_tolerance=None) to disable it.
        #   hedge_interval   fixed TIME interval, Leland (1985)
        #   hedge_trigger    DELTA tolerance band, Hodges-Neuberger (1989)
        #   asset_tolerance  ASSET-PRICE tolerance band, Henrotte (1993)
        #
        # WHICH IS BEST IS DISPUTED. Zakamouline (2006) found asset tolerance beat both
        # delta tolerance and time-based. Luoma (2010) found the opposite: delta
        # BANDWIDTH strategies best, and asset tolerance "shows worse results for most
        # risk levels and with poorer results than the Black-Scholes model". Both agree
        # band methods beat time-based, and both stress that "no strategy is optimal for
        # all levels of risk", the ranking moves with risk aversion, which this model
        # does not carry (it reports CVaR instead. Rockafellar-Uryasev 2000).
        #
        # UNITS TRAP: hedge_trigger is a band on the SHARE COUNT, not the price. For a
        # constant-product pool x = sqrt(k/p), so d(ln x) = -0.5 d(ln p): a D% delta
        # band needs a 2D% PRICE move to fire. hedge_trigger=0.05 therefore needs a ~10%
        # price move, which is why it never fires when a timer is also active.
        # Read the LIVE pool delta rather than reusing the x_now snapshot taken above.
        # AUDITED 23 Aug 2026: today these are ALWAYS EQUAL, because the balanced/benign
        # block between them never calls pool.swap_*, benign flow is modelled as
        # two-sided and inventory-neutral (see its docstring: "BALANCED (two-sided,
        # uninformed) retail flow"), so it contributes fee income only and leaves the
        # reserves untouched. Verified: this change moves hedged P&L and hedge cost by
        # EXACTLY 0 on SPY calm, SPY extreme and NVDA extreme. Kept because it is the
        # correct thing to read, and it stays correct if benign flow is ever given a real
        # inventory effect.
        x_hedge = pool.x
        rebalance = (t % hedge_interval == 0) or \
                    (h != 0 and abs(x_hedge - h) / abs(h) > hedge_trigger)
        if asset_tolerance is not None:
            if ref_at_hedge is None:
                ref_at_hedge = ref
            elif abs(ref / ref_at_hedge - 1.0) > asset_tolerance:
                rebalance = True
        if rebalance and x_hedge != h:
            # cost at hedge_spread_mult x the FULL quoted spread on the traded
            # size (Table 3 baseline = full spread, hs is the half-spread)
            hedge_cost = hedge_spread_mult * (2.0 * hs) * abs(x_hedge - h) * ref
            hedge_cost_total += hedge_cost
            step_pnl -= hedge_cost
            h = x_hedge
            ref_at_hedge = ref
        hedged_pnl += step_pnl
        min_x_frac = min(min_x_frac, x_now / x0)
        min_y_frac = min(min_y_frac, y_now / y0)
        if return_series:
            pnl_series[t - 1] = step_pnl
            fee_series[t - 1] = fee            # INF preserved on suppressed steps
            unhedged_series[t - 1] = v_now - v_prev  # passive LP: reserves marked at ref, no hedge
            div_series[t - 1] = divergence           # true |pool/true - 1| this step
            vpin_series[t - 1] = vpin.vpin           # the toxicity the rule saw this step

    out = {
        "rule": fee_rule.name,
        "hedged_pnl": hedged_pnl,
        "lp_edge": pool.x * prices[-1] + pool.y - (x0 * prices[-1] + y0),
        "fees_collected": fees_collected,
        "noise_fees": noise_fees,
        "arb_fees": arb_fees,
        "balanced_fees": balanced_fees,
        "benign_exec_total": benign_exec_total,
        "benign_cap_total": benign_cap_total,
        "benign_zero_cap_steps": benign_zero_cap_steps,
        "benign_pass_steps": benign_pass_steps,
        "balanced_route_frac": (balanced_routed / balanced_offered
                                if balanced_offered > 0 else 0.0),
        "informed_fees": informed_fees,
        "informed_trades": informed_trades,
        "lvr_paid": lvr_paid,          # ARBITRAGEUR's gross profit only (NOT the full LVR)
        "arb_profit": lvr_paid,        # explicit alias, this is the arb slice
        "noise_adverse": noise_adverse,          # LP loss to picked-off NOISE flow
        "adverse_total": lvr_paid - noise_adverse,  # TOTAL adverse selection (arb + noise)
        "hedge_cost": hedge_cost_total,
        "noise_fill_rate": noise_done / noise_seen if noise_seen else 0.0,
        "noise_notional_fill_rate": (noise_notional_done / noise_notional_seen
                                     if noise_notional_seen else 0.0),
        "noise_trades_seen": noise_seen,
        "noise_trades_done": noise_done,
        "noise_notional_seen": noise_notional_seen,
        "noise_notional_done": noise_notional_done,
        "avg_fee_bp": (1e4 * fees_collected / noise_notional_total
                       if noise_notional_total > 0 else 0.0),
        "total_notional_traded": total_notional_traded,
        # CAUTION: `fees_collected` EXCLUDES benign/balanced fees, those go straight to
        # step_pnl and balanced_fees and are never added to it. With benign flow on,
        # benign is 50-58% of flow, so fees_collected understates income badly. Use
        # total_fees for anything that means "what the pool earned".
        "total_fees": fees_collected + balanced_fees,
        # THE fee-match target: realised fees over realised notional, all participants.
        # Control test: a CONSTANT fee gives realised_fee_bp == that constant exactly.
        "realised_fee_bp": (1e4 * (fees_collected + balanced_fees) / total_notional_traded
                            if total_notional_traded > 0 else 0.0),
        "mean_fee_bp_charged": (1e4 * fee_charged_sum / fee_charged_n
                                if fee_charged_n > 0 else 0.0),
        "suppressed_frac": suppressed_steps / n_steps,
        "eff_spread_bp": 1e4 * es_wsum / es_wtot if es_wtot > 0 else np.nan,
        "fee_by_regime": {r: v for r, v in fee_by_regime.items() if v},
        "informed_fill_share": (arb_fills / (arb_fills + noise_done)
                                if (arb_fills + noise_done) else 0.0),
        "min_x_frac": min_x_frac,
        "min_y_frac": min_y_frac,
        "es_by_regime_bp": {r: 1e4 * w / n for r, (w, n) in es_reg.items() if n > 0},
    }
    if return_series:
        out["pnl_series"] = pnl_series
        out["fee_series"] = fee_series
        out["unhedged_series"] = unhedged_series
        out["div_series"] = div_series
        out["vpin_series"] = vpin_series
    return out


# ===========================================================================
# STEP 7: the CRN loop.
# ===========================================================================
def run_crn(ticker, n_paths, n_days, steps_per_day, fee_rules,
            base_seed=1000, luld=0.05, force_regime=None, **arm_kw):
    results = {r.name: [] for r in fee_rules}
    for i in range(n_paths):
        bundle = make_bundle(ticker, seed=base_seed + i, n_days=n_days,
                             steps_per_day=steps_per_day, force_regime=force_regime)
        for rule in fee_rules:
            results[rule.name].append(run_arm(bundle, rule, luld=luld, **arm_kw))
    return results


def summ(rows, key):
    return np.array([r[key] for r in rows])


# The module-level demo that used to sit here was removed on 8 Sep 2026. It called
# default_rules() at STEPS_PER_DAY = 5 with alpha = 0.05 and threshold = 0.01, which is
# the retired clock and the superseded parameterisation. config.py refuses to run at any
# clock but SPD = 4680, so the demo contradicted the configuration it sat beside and
# would have produced numbers no reported result uses. Nothing else called it.
# The entry points are the hypothesis runners: hypotheses_measured.py, h2_tost.py,
# h3_measured.py, h4_volume_clock.py, and the sweeps beside them.
