"""
RISK METRICS, computed PATH-LEVEL (the correct unit) with all definitions explicit.
My earlier Sortino was computed on CONCATENATED STEP P&L while median P&L was
path-level annual, mixing units. Everything here is on the same object: the
per-path ANNUAL P&L (and its within-path step series only for drawdown).
  mean/median  : across paths, annual $ P&L
  Sharpe       : mean(annual P&L) / sd(annual P&L)          [no rf. P&L not return]
  Sortino      : mean(annual P&L) / sd(annual P&L | <0)     [downside dev vs 0 target]
  ES 5%        : mean of worst 5% of paths (Rockafellar-Uryasev)
  maxDD        : median across paths of within-path max drawdown of cumulative P&L
  Calmar       : median(annual P&L) / median(maxDD)
"""

# CLOCK CONVERTED 22 Aug 2026 -> SPD=4680 (5-SECOND steps), hedge_interval=10**9, hedge_trigger=0.02.
#   Divergence scales as sqrt(step length): SPY's calm-p90 threshold is 38.9bp at
#   SPD=5, 5.18bp at SPD=1560 and 3.43bp at SPD=4680, so a threshold calibrated on
#   a slow clock is meaningless on a fast one.
#   hedge_interval=10**9 switches the rebalancing TIMER OFF, so the LP hedge re-syncs only
#   when the delta drifts outside the hedge_trigger=0.02 band. A band is clock-invariant,
#   a timer is not, which is why the band is the reported policy.
#   SPD is a DISCRETISATION CHOICE with no regulatory anchor, the earlier "LULD
#   15-second limit state" justification does not hold (that 15s is a halt trigger,
#   not a quoting frequency). Measured H1 at 15s/5s/1s: 12/12 cells at every clock,
#   p = 0.0586 / 0.0209 / 0.0103.

import warnings; warnings.filterwarnings("ignore")
import os
import resource, time
import numpy as np, pandas as pd
from experiment import make_bundle, run_arm, pin_to_intensity, StaticFee, DivergenceFee
from nbbo import half_spread
from config import (ROOT, SPD, N_DAYS, NP_CELL, CALIB_CSV, OUT_DIR, POOL_DEPTH_USD,
                    KAPPA_DEFAULT, flow_kwargs, arm_kwargs, balanced_notional,
                    LULD_PAUSE_STEPS)

INF=float("inf")
# Risk metrics ARE a per-cell published table (ES, maxDD, P(loss) by asset x regime),
# so NP_CELL not NP_POOLED: per-cell SE is 1.253*sigma/sqrt(n), 33% at n=40, 74% at n=8.
NP=NP_CELL
cal=pd.read_csv(CALIB_CSV); sp=lambda tk,rg:float(cal[(cal.ticker==tk)&(cal.regime==rg)]["spread_bp"].iloc[0])
TK=["SPY","IWM","GLD","XLE","AAPL","NVDA"]
# MEASURED PIN. Until 24 Aug 2026 this file carried the PRE-RECALIBRATION values
# {SPY .10, IWM .12, GLD .12, XLE .13, AAPL .15, NVDA .15} while every other production
# script had already moved to the measured set. AAPL was 25% too high and XLE 23% too
# low, so the published risk table was computed on a different informed-intensity
# calibration from the H1-H4 headline. preflight.py now checks this across all files.
from config import PIN            # SINGLE SOURCE OF TRUTH (config.py)
HALT=dict(halt_true_luld=0.05,halt_reopen_steps=LULD_PAUSE_STEPS)
# EPS removed 26 Aug 2026: see the routing note below. bestex has no elasticity.

# REMOVED: DEPTH=1e6, FRAC=0.0008, the D1 pre-calibration defaults, hardcoded here as
# constants. Also removed the BE={...} dict: six break-even turnovers from an EARLIER RUN,
# baked in and then used to derive the arrival rate. That is circular (results feeding
# their own inputs) and the values came from a run with D1/D2/D9 all live. Arrivals and
# benign flow now come from the measured calibration via config.
_THR=os.path.join(OUT_DIR,f"threshold_calibrated_spd{SPD}.csv")
if not os.path.exists(_THR):
    raise SystemExit(f"\nMISSING {_THR}\nRun `python3 calibrate_threshold.py` first.\n")
_thr=pd.read_csv(_THR)
def threshold_for(tk):
    r=_thr[(_thr.ticker==tk)&(_thr.regime=="calm")]; return float(r["div_p90"].iloc[0])
def stats(pnl,series):
    """Path-level risk statistics on ANNUAL DOLLAR P&L.

    SHARPE here is mean/sd of dollar P&L with NO risk-free rate subtracted. That is a
    Sharpe-LIKE ratio, not a Sharpe ratio: these are P&L levels on a fixed $100M pool, not
    returns on capital at risk, and there is no financing leg to net off. Label it as such.

    SORTINO FIXED 26 Aug 2026. The previous denominator was `pnl[pnl<0].std(ddof=1)`,
    the standard deviation of the NEGATIVE SUBSET about ITS OWN mean. That is not the
    downside deviation, and it fails in the exact case that matters here: when EVERY path
    loses money the negative subset is the whole sample, so the denominator collapses to
    sd and Sortino becomes numerically IDENTICAL to Sharpe. It did, in all 36 cells with
    pct_neg = 100. The textbook denominator (Sortino & Price 1994) is the root-mean-square
    of shortfalls BELOW the target, taken over ALL N paths:
        DD = sqrt( (1/N) * sum( min(0, r_i - MAR)^2 ) )
    Observations above the target contribute zero rather than being dropped, and the
    deviation is measured from the TARGET, not from the subset's own mean. On a
    representative all-negative extreme cell the reported figure was -3.378 where the
    correct value is -0.961: overstated 3.5x."""
    pnl=np.asarray(pnl,float)
    mean=pnl.mean(); median=np.median(pnl); sd=pnl.std(ddof=1)
    MAR=0.0                                   # minimum acceptable return: break even
    dsd=float(np.sqrt(np.mean(np.minimum(0.0, pnl-MAR)**2)))
    # EXPECTED SHORTFALL at 95% (Rockafellar & Uryasev 2000): the MEAN of the worst
    # (1-alpha) fraction of paths. 95% is the common academic convention. Basel FRTB uses
    # 97.5%, calibrated so that under normality 97.5% ES ~= 99% VaR.
    #
    # SAMPLE SIZE IS THE BINDING CONSTRAINT, NOT THE LEVEL. The effective sample for ES
    # is only n*(1-alpha), so at 95% just 5% of paths contribute. At the previous
    # NP_CELL=16 that was ceil(0.8)=1 path, the MINIMUM, a one-observation statistic,
    # not a tail average, and it must not be called an expected shortfall. Lowering the
    # level to 90% would have given 2 paths, which is no better and is not a recognised
    # level. NP_CELL is therefore raised so the tail actually has observations in it.
    ES_ALPHA = 0.95
    # FLOAT GUARD: 1.0-0.95 is 0.050000000000000044, so (1-alpha)*N overshoots the
    # integer and ceil() returns one path too many (6 instead of 5 at N=100, 11 instead
    # of 10 at N=200). Subtract a tolerance so the tail size is the intended ceil((1-a)N).
    k = max(1, int(np.ceil((1.0-ES_ALPHA)*len(pnl) - 1e-9)))
    es = np.sort(pnl)[:k].mean()
    if k < 5:
        import warnings as _w
        _w.warn(f"ES{ES_ALPHA:.0%} averaging only {k} of {len(pnl)} paths -- too thin to "
                f"report as a tail average; raise NP_CELL.")
    dds=[]
    for s in series:
        eq=np.cumsum(s); dds.append(float((np.maximum.accumulate(eq)-eq).max()))
    mdd=float(np.median(dds))
    return dict(mean=mean,median=median,sd=sd,
                sharpe=mean/sd if sd>0 else np.nan,
                sortino=(mean-MAR)/dsd if dsd>0 else np.nan,
                es5=es,es_alpha=ES_ALPHA,es_n_tail=k,maxdd=mdd,calmar=median/mdd if mdd>0 else np.nan,
                pct_neg=100*np.mean(pnl<0))
rows=[]
for tk in TK:
    cb=half_spread(sp(tk,"calm")); DT=threshold_for(tk)
    for rg in ["calm","volatile","extreme"]:
        kw=flow_kwargs(tk,rg)
        I=pin_to_intensity(PIN[tk],kw["base_noise_per_day"]/SPD)   # D3: measured arrivals
        # benign flow ELASTIC in the fee: retail routes away as the pool's fee rises.
        # arm_kwargs defaults benign routing to "bestex" (equal halves when the pool wins
        # the side). This file deliberately uses "elastic" instead, retail size shrinks
        # as the pool's fee rises, so override the mode AFTER taking the config kwargs.
        # ROUTING SWITCHED TO BESTEX, 26 Aug 2026. This file previously overrode the
        # config default to balanced_mode="elastic" with EPS=0.30, and it was the ONLY
        # live file that did, so the published risk table rested on a different economic
        # assumption from every other reported table.
        #
        # Three reasons for the switch, in order of weight:
        #  1. LEGAL. bestex is the broker's duty (FINRA 5310, Reg NMS Rule 611): a retail
        #     order MUST route to the best displayed price. The whole thesis invokes the
        #     protected quote to CAP the fee, it cannot then assume order flow ignores it.
        #  2. THE ELASTIC MODE NEVER LOOKS AT THE POOL'S PRICE. It scales volume by
        #     (hs/fee)^eps, a FEE ratio, while bestex tests
        #     pool_mid*(1+fee) <= ref*(1+hs), which includes how far the pool has drifted
        #     from fair value. Measured divergence is 3-13x the half-spread, so elastic
        #     routed benign flow to the pool on ~95% of steps when it was showing a WORSE
        #     price than the lit market.
        #  3. EPS HAD NO BACKING. 0.30 here vs 1.0 in market_share_elastic.py, neither in
        #     config, neither derived. In CALM the static base IS the calm half-spread, so
        #     fee/hs == 1 exactly and (hs/fee)^0.30 == 1: the elastic mode deterred NOTHING.
        # bestex needs no elasticity parameter at all, it reuses the price test the noise
        # flow already faces. It is the LOWER bound on pool volume. Foucault-Menkveld's 73%
        # trade-through rate puts a realistic venue nearer 27% of the bestex share.
        R=arm_kwargs(tk,rg)
        R.update(arb_first=True)          # keep the config default: balanced_mode="bestex"
        ARMS=[("static_exante",StaticFee(base=cb)),
              ("static_oracle",StaticFee(base=half_spread(sp(tk,rg)))),
              ("divergence",DivergenceFee(base=cb,kappa=KAPPA_DEFAULT,threshold=DT,
                                          suppress_threshold=INF))]
        # STREAMED PER PATH, 28 Aug 2026. The previous version built all NP bundles up
        # front. Each bundle holds 7 arrays of N_DAYS*SPD = 1,179,360 steps (prices,
        # regimes, hspread, arb_draws, oracle_z, informed_draws, informed_size) = 66 MB,
        # so NP_CELL=200 demanded 13.2 GB on a 16 GB machine. The kernel killed the run
        # after 1h46m with NO traceback and NO output, which is why the failure looked
        # like a clean exit. Each path is now built, pushed through all three fee arms,
        # and freed, so peak memory is ONE bundle.
        #
        # THE PAIRING IS UNCHANGED. The three arms still see seed 20000+i for the same i,
        # so the comparison keeps its common random numbers, only the loop order moved
        # (path outer, arm inner, instead of arm outer, path inner).
        acc={nm:([],[]) for nm,_ in ARMS}
        for i in range(NP):
            b=make_bundle(tk,20000+i,N_DAYS,SPD,force_regime=rg,**kw)
            for nm,mk in ARMS:
                x=run_arm(b,mk,informed_intensity=I,return_series=True,**R,**HALT)
                acc[nm][0].append(x["hedged_pnl"]); acc[nm][1].append(x["pnl_series"])
            del b
            if (i+1)%25==0:
                print(f"    {tk} {rg} path {i+1}/{NP}  rss="
                      f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.2f}GB "
                      f"{time.strftime('%H:%M:%S')}",flush=True)
        for nm,_ in ARMS:
            st=stats(acc[nm][0],acc[nm][1])
            rows.append(dict(asset=tk,regime=rg,fee=nm,spd=SPD,n_paths=NP,
                             depth=POOL_DEPTH_USD,kappa=KAPPA_DEFAULT,threshold=DT,
                             benign_per_step=balanced_notional(tk,rg),**st))
        del acc
        print(f"  cell done {tk} {rg}  {time.strftime('%H:%M:%S')}",flush=True)
    print("done",tk,flush=True)
df=pd.DataFrame(rows)
os.makedirs(OUT_DIR,exist_ok=True)
_out=os.path.join(OUT_DIR,"risk_metrics_full.csv"); df.to_csv(_out,index=False)
pd.set_option("display.width",220)
print("\n================ FULL RISK METRICS (path-level annual P&L, $) ================")
for rg in ["calm","volatile","extreme"]:
    print("\n--- %s ---"%rg.upper())
    d=df[df.regime==rg][["asset","fee","mean","median","sd","sharpe","sortino","es5","maxdd","calmar","pct_neg"]]
    print(d.to_string(index=False,float_format=lambda x:f"{x:,.2f}"))
print("\nIf mean < 0 while median > 0 -> LEFT SKEW: a few catastrophic paths drag the mean.")
print("pct_neg = %% of paths losing money. That is the cleanest read of downside frequency.")
print(f"saved -> {_out}")
