"""
SINGLE SOURCE OF TRUTH for the simulation configuration.

WHY THIS EXISTS: defect D1 (flow bypass).
    make_bundle() is called POSITIONALLY at 91 of 92 live call sites, so Python
    substitutes its pre-calibration defaults: base_noise_per_day=60,
    noise_frac_median=0.0008, depth=$1,000,000, size_spec=None. The measured
    calibration then sits unused on disk while every headline number is computed
    on invented flow.

    D1 IS A TWO-KNOB DEFECT. make_bundle(depth=...) sizes the TRADES, run_arm
    (start_value=...) sizes the POOL. Both default to $1,000,000 and only 4 of
    190 run_arm sites set start_value. Fixing one without the other leaves the
    volume-to-depth ratio wrong by depth/start_value. Always pass BOTH:

        b = make_bundle(tk, seed, 252, SPD, force_regime=rg, **flow_kwargs(tk, rg))
        r = run_arm(b, rule, **arm_kwargs(tk, rg))

DEPTH: $100M, an INITIAL CONDITION, not a measurement.
    Measured 22 Aug 2026: with benign flow OFF, P&L per dollar of depth is
    invariant to 2.5e-09 across a 8.3x depth range, because a CPMM's per-step
    quoting capacity (V/2)(hs - fee) and its LVR (V sigma^2/8) both scale
    linearly in V. So depth does NOT drive the noise/arb results.
    With benign flow ON it DOES matter, because balanced_notional is an absolute
    dollar quantity (experiment.py:764) that cannot scale, correctly so, since
    retail order flow is exogenous. Report benign-channel results against MARKET
    SHARE, not depth.
    At $100M the pool can quote $994-$6,903 per side per step, i.e. 2.2%-39.1%
    of a mean MIDAS trade. That is a scoping limitation to disclose, not a bug.

NOISE_FRAC IS DEPTH-COUPLED.  The CSV column `noise_frac_mean` equals
    midas_usd_per_trade / $1,544,407,192, it is normalised to the depth the
    calibration was derived at. Passing it unchanged at a different depth
    silently rescales every trade. We therefore recompute it against
    POOL_DEPTH_USD so trade sizes stay at their MEASURED MIDAS dollar values at
    any depth. Verified: at $1,544,407,192 this reproduces the CSV column exactly.

CHANGING THE CONFIG: change it HERE, once. Never hardcode SPD, NP or flow.
"""
import os
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import os
import pandas as pd

ROOT = _ROOT

# ---- frozen configuration -------------------------------------------------
# THERE IS ONE CLOCK. SPD is a hard constant, 4680 = 5-second steps over a 6.5h session.
# The AMM_SPD override was REMOVED 23 Aug 2026: any mechanism that can introduce a second
# clock is a route to mixing results, which is defect D4. Only the HORIZON may be shortened
# for smoke tests, via AMM_DAYS, and that prints a loud banner and redirects output.
_ND_ENV = os.environ.get("AMM_DAYS")
if os.environ.get("AMM_SPD"):
    raise SystemExit("\nAMM_SPD is no longer supported. There is ONE clock: SPD=4680.\n"
                     "Shorten AMM_DAYS for a smoke run instead.\n")

SPD = 4680                 # THE clock. 5-second steps over a 6.5h session (23400/4680).
                           # Not overridable. Not swept. One clock, everywhere.
                           # NO regulatory anchor (the LULD 15s justification is FALSE,
                           # that is a halt trigger, not a quoting rate). Swept in
                           # a clock sweep now retired. Frozen so results are comparable.
NP_POOLED = 16             # paths where only POOLED statistics are reported
# RAISED 8 -> 16 on 30 Aug 2026. At 8 paths the Wilcoxon signed-rank p-value has a
# resolution floor of 1/2^8 = 0.0039 one-sided, and every reported H1 p-value sat
# EXACTLY on it: so the tests established consistency of DIRECTION but could not
# resolve effect magnitude, which Chapter 6 had to concede as a limitation. At 16 the
# floor is 1/2^16 = 1.5e-5, well below any conventional level, so the p-values become
# informative rather than saturated. Cost: the confirmatory suite roughly doubles,
# from about 14 to about 29 hours.
#
# calibrate_threshold.py MUST be re-run FIRST when this changes: it is itself
# path-count dependent and writes threshold_calibrated_spd{SPD}.csv, which every
# downstream script reads. risk_metrics_full.py is unaffected, it reads NP_CELL.
NP_CELL   = 200            # paths where PER-CELL tables are published.
# RAISED 16 -> 200 on 26 Aug 2026, on Rajat's instruction, so EXPECTED SHORTFALL at 95%
# is actually estimable. ES95 averages the worst (1-0.95)*N paths: at N=16 that is
# ceil(0.8) = 1, the MINIMUM, a one-observation statistic that cannot honestly be
# called a tail average. Lowering the level to 90% would have given 2 paths, no better,
# and 90% is not a recognised level (95% is the academic convention. Basel FRTB uses
# 97.5%). At N=200, ES95 averages 11 paths. The per-cell standard error of the median,
# 1.253*sigma/sqrt(n), also falls from ~31% to ~9% of sigma.
                           # REDUCED from 40 to 16 on 23 Aug 2026 for the 27 Aug
                           # presentation deadline. Cost: the SE of a cell median is
                           # 1.253*sigma/sqrt(n), so it rises from 1,329 to 2,101,
                           # 2.9% to 4.6% of a typical 46k cell effect. Acceptable for
                           # a per-cell table, restore 40 for the final submission if
                           # compute allows.
                           # per-cell SE = 1.253*sigma/sqrt(n): 74% rel. error at n=8,
                           # 33% at n=40. The pooled SE moves <0.3% from 5 paths upward.
N_DAYS    = 252            # trading days per year. NEVER 365.

if _ND_ENV:
    import sys as _sys
    N_DAYS = int(_ND_ENV)
    print(f"[config] *** SMOKE TEST *** SPD={SPD} (fixed) N_DAYS={N_DAYS} via AMM_DAYS "
          f"-- NOT a headline run", file=_sys.stderr)

POOL_DEPTH_USD = 100_000_000.0     # initial condition, see docstring
# experiment.py:801, rebalance = (t % hedge_interval == 0) or (drift > hedge_trigger).
# So hedge_interval=1 hedges EVERY step and the band never fires. To get the decided
# policy (timer OFF, band-only) the interval must be effectively infinite.
HEDGE_INTERVAL = 10**9             # timer OFF, band-only hedging
HEDGE_TRIGGER  = 0.02              # 2% DELTA band (= 4% price move, x = sqrt(k/p))
KAPPA_DEFAULT  = 0.5               # assumed, swept. A&F unconstrained optimum is 1/2

# BLOCKCHAIN GAS, dollars per on-chain transaction, POST-DENCUN.
# Gas is NOT the swap fee: the fee is pool income, gas is paid to validators, never
# reaches the LP, and only gates whether a transaction is worth doing at all
# (experiment.py:664,674, an arb or a router skips when the edge does not cover gas).
# Regime-dependent because gas rises with congestion.
#
# REVISED 23 Aug 2026. The previous 3/8/25 was anchored to PRE-Dencun costs (~$7 late
# 2023, $2-10 through 2024). Dencun (Mar 2024) cut fees ~95% and Pectra (May 2025)
# doubled blob throughput. Observed mainnet 2026: 0.074 gwei on 23 Aug, 0.536 gwei on
# 5 Aug, ~0.5 gwei daily average through April, a 150k-gas Uniswap swap at ETH ~$2,500
# is therefore ~$0.03 at the spot low. These levels are set ABOVE that, nearer the
# published ~$0.39 typical post-Dencun swap cost, because a single spot reading
# understates typical conditions, and because overstating friction is the conservative
# direction for a viability claim.
GAS_BY_REGIME = {"calm": 0.30, "volatile": 1.00, "extreme": 5.00}

# PROBABILITY OF INFORMED TRADING, per instrument. SINGLE SOURCE OF TRUTH.
#
# WHAT IT IS. PIN = alpha*mu / (alpha*mu + eps_b + eps_s) (Easley, Kiefer, O'Hara &
# Paperman 1996): the share of order flow carrying private information. The engine
# converts it to an arrival intensity via pin_to_intensity().
#
# THE ORDERING IS MEASURED. The six assets are ranked on Amihud (2002) illiquidity,
# median |return| / dollar volume from CRSP daily, 2012 onward to match the MIDAS
# window: and PIN is assigned in that rank order. Measured ranking is
# SPY < AAPL < IWM < GLD < NVDA < XLE, and verify_claims.py checks that the assigned
# PIN reproduces it: Spearman(Amihud, PIN) = 1.0. This is the "informed trading is
# higher where liquidity is lower" ordering of Easley et al. (1996). It is re-verified
# on every run, so the ordering is not an assumption.
#
# THE LEVEL AND SPACING ARE ASSUMED, AND ARE SWEPT. Values run 0.100 to 0.160 evenly
# by rank. Two things about that are simplifications, and neither may be hidden:
#   * the LEVEL (why 0.10-0.16 and not 0.05-0.30) has no measurement behind it.
#   * the SPACING is uniform by RANK, while measured Amihud illiquidity spans a factor
#     of 36 across these six assets: the true cross-section is nothing like even.
# Estimating PIN properly needs the daily count of BUYER- and SELLER-initiated trades
# over >= 60 trading days (Easley et al. 2002 exclude securities with fewer than 60).
# No source available here supplies that: MIDAS has counts but no direction. TAQ is not
# entitled and carries no direction field anyway (Lee-Ready inference biases PIN DOWN,
# Boehmer, Grammig & Theissen 2007), free Nasdaq ITCH has TRUE direction but only 15
# scattered single days across 2018-2020, the free Brown (U. Maryland) PIN panel is
# 1993-2010 common stocks by PERMNO, so no ETF coverage and nothing after 2010.
# The headline treatment of this parameter is therefore pin_sensitivity.py, which
# sweeps it over 0.00-0.25. These point values only hold it fixed while something else
# is being tested.
#
# SINGLE SOURCE OF TRUTH, 26 Aug 2026. This dict was previously copied as a literal
# into ~30 files, which is how it drifted. Import it, never re-type it. The distinct
# dict {SPY:.10, IWM:.12, GLD:.12, XLE:.13, AAPL:.15, NVDA:.15} that appears in
# hypotheses_measured.py and h3_measured.py is NOT a competing value, it is PIN_OLD,
# the deliberate pre-calibration baseline arm those two files compare AGAINST (defect
# D1, kept on purpose). It does not reproduce the Amihud ordering, which is one of the
# things the OLD-vs-NEW comparison is there to show.
PIN = {"SPY": .100, "AAPL": .112, "IWM": .124, "GLD": .136, "NVDA": .148, "XLE": .160}

# LULD PAUSE LENGTH, IN STEPS.  Derived from the clock, never typed as a literal.
#
# A Limit Up-Limit Down pause is FIVE MINUTES (LULD Plan / SEC, extendable to 10),
# after which the security REOPENS via auction. The engine's `halt_reopen_steps`
# counts how many CONSECUTIVE suppressed steps pass before the pool re-anchors to
# the true price, so it must equal five minutes expressed in steps.
#
# FIXED 26 Aug 2026. Every caller passed the literal `halt_reopen_steps=1`. That was
# correct at the OLD SPD=5 clock, where one step was 78 minutes and a 5-minute pause
# genuinely could not persist past it, the engine comment still says "at daily
# resolution a halt cannot persist past the step". At SPD=4680 one step is FIVE
# SECONDS, so `1` modelled a five-SECOND pause: sixty times too short.
#
# SCOPE OF THE FIX. Suppression can only fire where a rule sets a FINITE
# suppress_threshold, which among reported files is h3_measured.py alone, every
# other headline run uses suppress_threshold=INF and its measured luld_halt_frac is
# exactly 0.0000 across all 54 nbbo_cap_diag cells. The parameter is therefore inert
# outside H3, and correcting it does not invalidate any other artefact.
SECONDS_PER_STEP = 23_400.0 / SPD                 # 23,400s = 09:30-16:00
LULD_PAUSE_STEPS = max(1, int(round(300.0 / SECONDS_PER_STEP)))   # 5 min -> 60 @ SPD=4680

# Versioned output directory. Results are written HERE, never to the repo root, so a
# run at one clock can never overwrite a run at another (defect D5/D11).
OUT_DIR = os.path.join(ROOT, "results", f"spd{SPD}" + ("_smoke" if _ND_ENV else ""))

CALIB_CSV = os.path.join(ROOT, "calibration_table_measured.csv")   # price process
FLOW_CSV  = os.path.join(ROOT, "calibration_flow_measured.csv")    # flow (D6: NOT midas_flow_calibration.csv)

_CALIB_DEPTH = 1_544_407_192.0     # depth the flow calibration was normalised to

# ---- measured flow, keyed by (ticker, regime) -----------------------------
_flow = pd.read_csv(FLOW_CSV)
for _c in ("base_noise_per_day", "noise_frac_mean", "midas_usd_per_trade",
           "w_small", "m_small", "m_large", "lam_rel_count", "retail_vol_share"):
    if _c not in _flow.columns:
        raise KeyError(f"{os.path.basename(FLOW_CSV)} lacks required column {_c!r}")
_FLOW = {(r.ticker, r.regime): r for r in _flow.itertuples()}


def _row(ticker, regime):
    key = (ticker, regime)
    if key not in _FLOW:
        raise KeyError(f"no measured flow for {key}; refusing to fall back to the "
                       f"pre-calibration defaults (that is defect D1)")
    return _FLOW[key]


def flow_kwargs(ticker, regime, depth=None):
    """Measured make_bundle flow arguments for one (ticker, regime) cell.

    noise_frac_median is recomputed against `depth` so the MEASURED MIDAS dollar
    trade size is preserved at any pool size. size_spec is the measured two-class
    odd-lot/round-lot mixture, normalised to MEAN 1, without it the legacy
    multiplier's mean of exp(0.5^2/2)=1.1331 inflates realised turnover by 13.31%.
    """
    D = float(POOL_DEPTH_USD if depth is None else depth)
    r = _row(ticker, regime)
    # FLOW CONSERVATION FIX 25 Aug 2026: DOUBLE COUNT REMOVED.
    # base_noise_per_day is the count of ALL MIDAS trades, and its size mixture carries the
    # odd-lot class explicitly (w_small is computed "on MIDAS's own all-trade denominators",
    # recalibrate_all.py:118). balanced_notional() then took retail_vol_share x
    # captured_volume: where captured_volume IS this same noise notional, and the engine
    # ADDED it on top. The odd-lot retail shares therefore traded twice: once inside the
    # noise flow, once again as benign flow. The inflation ran 2.8% (XLE) to 34.2% (NVDA),
    # and it landed on the benign leg, which the engine treats as PURE FEE INCOME with no
    # reserve movement and no adverse selection, so it flowed straight to LP P&L.
    # There is one uninformed population, not two. The benign leg is now CARVED OUT of the
    # noise flow rather than added beside it: noise arrivals are scaled by
    # (1 - retail_vol_share) so that noise + benign reproduces the measured MIDAS volume
    # exactly. Set AMM_NO_CARVE=1 to reproduce the old double-counted behaviour for
    # comparison, nothing should depend on that path.
    # CARVE BY SIZE CLASS, 3 Sep 2026. The carve above scaled the trade COUNT by
    # retail_vol_share, which is a VOLUME share, and left the size mixture untouched. Volume
    # was conserved but the composition was not: it removed a proportional slice of every
    # size rather than the odd-lot class specifically.
    #
    # The two shares are far apart, because odd lots are numerous and small
    # (recalibrate_all.py:121-124, w_small is the odd-lot share of COUNT,
    # retail_vol_share the odd-lot share of VOLUME):
    #
    #       odd-lot COUNT share   odd-lot VOLUME share
    #   SPY        0.340                 0.076
    #   AAPL       0.487                 0.148
    #   NVDA       0.777                 0.355
    #
    # So the old carve removed 17 to 42 percentage points too FEW trades, leaving a noise
    # leg with too many trades each 21% to 194% too small (NVDA 2.94x too small). Because
    # the NBBO size cap truncates by SIZE, undersized trades clear it more often, which
    # inflates executed volume and fee income and therefore FLATTERS viability, the wrong
    # direction for a threshold claim.
    #
    # The noise leg is now the ROUND-LOT class alone: its count is scaled by (1 - w_small)
    # and its mean size is the round-lot dollar mean, usd_per_trade * m_large / mean_raw.
    # Benign takes the odd-lot class. Volume conservation is EXACT rather than approximate,
    # because 1 - (1-w)*m_large/mean_raw is algebraically the odd-lot volume share, so the
    # two legs still sum to the measured MIDAS volume with no residual.
    #
    # Set AMM_OLD_CARVE=1 to reproduce the previous proportional carve.
    _w  = float(r.w_small); _ms = float(r.m_small); _ml = float(r.m_large)
    _mean_raw = _w * _ms + (1.0 - _w) * _ml
    if os.environ.get("AMM_NO_CARVE"):
        _cnt, _usd, _spec = 1.0, float(r.midas_usd_per_trade), dict(
            w_small=_w, m_small=_ms, m_large=_ml)
    elif os.environ.get("AMM_OLD_CARVE"):
        _cnt = 1.0 - float(r.retail_vol_share)
        _usd = float(r.midas_usd_per_trade)
        _spec = dict(w_small=_w, m_small=_ms, m_large=_ml)
    else:
        _cnt = 1.0 - _w                                    # drop the odd-lot COUNT
        _usd = float(r.midas_usd_per_trade) * _ml / _mean_raw   # round-lot dollar mean
        _spec = dict(w_small=0.0, m_small=_ms, m_large=_ml)     # round-lot class only
    return dict(
        base_noise_per_day=float(r.base_noise_per_day) * _cnt,   # a COUNT, depth-free
        noise_frac_median=_usd / D,                              # depth-coupled
        depth=D,
        size_spec=_spec,
        calibration_csv=CALIB_CSV,                               # D9: must match the flow file
    )


def arm_kwargs(ticker, regime, depth=None, benign=True):
    """Measured run_arm arguments. start_value is the SECOND half of D1."""
    D = float(POOL_DEPTH_USD if depth is None else depth)
    kw = dict(start_value=D, hedge_interval=HEDGE_INTERVAL, hedge_trigger=HEDGE_TRIGGER,
              gas=dict(GAS_BY_REGIME))   # full mapping: correct for mixed-regime runs too
    if benign:
        kw.update(balanced_notional=balanced_notional(ticker, regime),
                  balanced_mode="bestex")     # equal buy/sell halves. ARCA mean 49.8%
    return kw


def captured_volume(ticker, regime):
    """Captured lit notional per day = arrivals x MIDAS $/trade. Depth-free."""
    r = _row(ticker, regime)
    return (float(r.base_noise_per_day) * float(r.lam_rel_count)
            * float(r.midas_usd_per_trade))


def balanced_notional(ticker, regime, spd=None):
    """Benign (retail) flow per step, in dollars.

    MIDAS odd-lot retail volume share (O'Hara-Yao-Ye 2014) applied to the
    captured volume. Absolute dollars, NOT a fraction of depth, retail order
    flow is exogenous and does not scale with pool size.

    MATCHED TO THE SIZE-CLASS CARVE, 3 Sep 2026. The noise leg is the round-lot class, so
    benign must be the odd-lot class, and its volume share is taken from the SAME mixture
    rather than from the separately published retail_vol_share. The two agree to within
    0.011, but only the mixture-implied share makes noise + benign reproduce the measured
    volume EXACTLY: conformance.py requires that identity to 1e-9, and the published share
    leaves a residual of about one per cent. Under AMM_OLD_CARVE the published share is used,
    matching the leg definition that carve pairs with.
    """
    r = _row(ticker, regime)
    if os.environ.get("AMM_OLD_CARVE") or os.environ.get("AMM_NO_CARVE"):
        share = float(r.retail_vol_share)
    else:
        _w, _ms, _ml = float(r.w_small), float(r.m_small), float(r.m_large)
        share = (_w * _ms) / (_w * _ms + (1.0 - _w) * _ml)      # odd-lot VOLUME share
    return share * captured_volume(ticker, regime) / float(spd or SPD)


def turnover(ticker, regime, depth=None):
    """INTENDED daily turnover (fraction of depth). Realised turnover is lower:
    the pool is capacity-limited at (V/2)(hs - fee) per side per step."""
    D = float(POOL_DEPTH_USD if depth is None else depth)
    return captured_volume(ticker, regime) / D


if __name__ == "__main__":
    print(f"SPD               = {SPD}   ({23400/SPD:.2f}s per step)")
    print(f"NP pooled / cell  = {NP_POOLED} / {NP_CELL}")
    print(f"pool depth        = ${POOL_DEPTH_USD:,.0f}   (initial condition)")
    print(f"price process     = {os.path.basename(CALIB_CSV)}")
    print(f"flow              = {os.path.basename(FLOW_CSV)}")
    print(f"cells             = {len(_FLOW)}")
    print(f"gas $/txn         = " + "  ".join(f"{k} ${v:.2f}" for k,v in GAS_BY_REGIME.items()))
    k = flow_kwargs("SPY", "calm", depth=_CALIB_DEPTH)
    ref = float(_row("SPY", "calm").noise_frac_mean)
    print(f"\nself-check: at the calibration depth, noise_frac reproduces the CSV column")
    print(f"   computed {k['noise_frac_median']:.12g}   csv {ref:.12g}   "
          f"match={abs(k['noise_frac_median']-ref) < 1e-15}")
    print(f"\n{'cell':16s}{'arrivals/d':>12s}{'$/trade':>11s}{'noise_frac':>13s}"
          f"{'benign $/step':>15s}{'turnover/d':>12s}")
    for (tk, rg) in sorted(_FLOW):
        f = flow_kwargs(tk, rg)
        print(f"  {tk+' '+rg:14s}{f['base_noise_per_day']:>12.1f}"
              f"{f['noise_frac_median']*POOL_DEPTH_USD:>10,.0f}${f['noise_frac_median']:>13.8f}"
              f"{balanced_notional(tk, rg):>15,.0f}{turnover(tk, rg):>12.4f}")
