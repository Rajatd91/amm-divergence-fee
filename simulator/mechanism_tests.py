"""
Mechanism-identification tests: B3 (fee-matched static) and B4 (shuffled-signal
placebo), extreme regime, all six instruments.

B3 fee-matched static: a CONSTANT fee equal to the dynamic rule's realised MEAN
fee. Both arms then charge the same average fee, so any P&L gap is the value of
TIMING the fee, not of charging more on average.

B4 shuffled-signal placebo: replay the dynamic rule's exact per-step fee sequence
(same values, same number of withdrawals) but with the timing RANDOMLY PERMUTED,
so it is no longer aligned with divergence. If the dynamic advantage comes from
the SIGNAL (charging/withdrawing at the right moments) the placebo loses it, if it
comes only from the fee level/distribution, the placebo keeps it.
"""
import warnings; warnings.filterwarnings("ignore")
import os
import numpy as np, pandas as pd
from price_engine import PriceEngine
from experiment import make_bundle, run_arm, pin_to_intensity, StaticFee, DivergenceFee
from nbbo import half_spread
from config import (ROOT, SPD, N_DAYS, NP_POOLED, CALIB_CSV, OUT_DIR, KAPPA_DEFAULT,
                    flow_kwargs, arm_kwargs, captured_volume,
                    LULD_PAUSE_STEPS, PIN)

TICK = ["SPY", "IWM", "GLD", "XLE", "AAPL", "NVDA"]
# NP was 200. At SPD=4680 that is 4,800 arm runs (~16h). B3/B4 reports POOLED medians
# across assets, not per-cell tables, so NP_POOLED is the right count, see HANDOFF.
NP, NDAYS = NP_POOLED, N_DAYS
RNG = np.random.default_rng(7)
cal = pd.read_csv(CALIB_CSV)
sp = lambda tk, rg: float(cal[(cal.ticker == tk) & (cal.regime == rg)]["spread_bp"].iloc[0])

# The divergence threshold was hardcoded at 0.01 = 100bp. Measured median divergence is
# 1-9bp, so it could NEVER be crossed: the rule degenerated to a constant fee and all
# four arms returned identical P&L (AAPL and NVDA showed dyn-static = 0 exactly).
# It must come from the calibration, which is why calibrate_threshold.py runs first.
_THR_CSV = os.path.join(OUT_DIR, f"threshold_calibrated_spd{SPD}.csv")
if not os.path.exists(_THR_CSV):
    raise SystemExit(
        f"\nMISSING {_THR_CSV}\n"
        f"Run `python3 calibrate_threshold.py` at SPD={SPD} first. B3/B4 cannot use a\n"
        f"hardcoded threshold -- that was the defect that made the rule never fire.\n")
_thr = pd.read_csv(_THR_CSV)
def threshold_for(tk, pct=90):
    """p{pct} of CALM divergence for this asset, from the calibration."""
    r = _thr[(_thr.ticker == tk) & (_thr.regime == "calm")]
    return float(r[f"div_p{pct}"].iloc[0])

def informed_I(tk, rg):
    """D3: PIN converted using the MEASURED arrivals/step, never a literal 60/day.

    PIN LITERAL REMOVED, 31 Aug 2026. This function fixed the ARRIVALS literal and left a
    PIN literal beside it: pin_to_intensity(0.19, ...) applied 0.19 to every ticker, while
    config.PIN: the single source of truth, gives SPY 0.10, AAPL 0.112, IWM 0.124,
    GLD 0.136, NVDA 0.148, XLE 0.16. 0.19 is not any ticker's measured value and does not
    appear in the superseded table either, so it traced to nothing.

    It was not cosmetic. On SPY extreme the literal ran the cell at nearly double the
    correct informed intensity and moved dynamic-arm P&L from -217,052 to -285,309, a 31%
    difference. Found by reproduction_audit.py, which flagged this file as the only one of
    nine checks that would not reproduce, the artefact was faithfully reproducing the
    defect rather than being stale.
    """
    n = flow_kwargs(tk, rg)["base_noise_per_day"]
    return pin_to_intensity(PIN[tk], n / SPD)

class ReplayFee:
    """Plays back a pre-set per-step fee sequence, ignoring the live divergence."""
    name = "placebo"
    def __init__(self, seq): self.seq = np.asarray(seq); self.i = 0
    def reset(self): self.i = 0
    def __call__(self, *a):
        f = self.seq[self.i] if self.i < len(self.seq) else self.seq[-1]; self.i += 1; return float(f)

def med(x): return float(np.median(x))
print(f"MECHANISM TESTS (extreme regime, {NP} paths, SPD={SPD}): is the divergence SIGNAL")
print("real, or is it just the fee level / the fraction of time withdrawn?\n")
print("B3 fee-matches on REALISED fee (total_fees / total_notional_traded), NOT on the")
print("quoted mean. The quoted mean cannot fee-match: it is unweighted, and the old")
print("avg_fee_bp divides all fees by the noise notional alone (1.95-2.28x high on a")
print("CONSTANT fee). Benchmark is EX-ANTE (calm spread), not the realised regime.\n")
print("Gaps are MEDIAN PAIRED per-path differences (CRN), not differences of medians;")
print("the trailing columns are the fraction of paths the dynamic arm wins.")
print("  %-5s %9s %9s %9s %9s | %10s %10s %10s | %s" %
      ("tk","static","fee-match","placebo","dynamic","dyn-static","dyn-placebo","dyn-feemat","win%s/p/f"))
rows = []
for tk in TICK:
    reg = "extreme"; calm_base = half_spread(sp(tk, "calm"))
    I = informed_I(tk, reg); R = arm_kwargs(tk, reg)
    # D2: EX-ANTE benchmark, the static fee is set in advance from the CALM spread.
    static = StaticFee(base=calm_base)
    DT = threshold_for(tk)
    # CLEAN-ROOM AUDIT FINDING (23 Aug): the dynamic rule could suppress while the
    # static/fee-matched arms structurally could not, so dyn-feematched conflated fee
    # TIMING with the entire value of the withdrawal option. halt_true_luld=0.05 is the
    # engine's tool for exactly this, the TRUE-divergence halt applies identically to
    # every arm, and only the surcharge signal differs. suppress_threshold stays INF so
    # the rule's own suppression cannot re-introduce the asymmetry.
    # arb_first=True: the arbitrageur acts on PUBLIC information and wins speed races
    # (Budish, Cramton & Shim 2015). Arb last manufactures adverse selection proportional
    # to step size. Was defaulting to False here, an omission, not a decision.
    R = dict(R, halt_true_luld=0.05, halt_reopen_steps=LULD_PAUSE_STEPS, arb_first=True)
    dynamic = DivergenceFee(base=calm_base, kappa=KAPPA_DEFAULT, threshold=DT,
                            suppress_threshold=float("inf"))
    B = [make_bundle(tk, 20000 + i, NDAYS, SPD, force_regime=reg,
                     **flow_kwargs(tk, reg)) for i in range(NP)]
    s_pnl, d_pnl, p_pnl, realfees = [], [], [], []
    for b in B:
        rd = run_arm(b, dynamic, informed_intensity=I, return_series=True, **R)
        d_pnl.append(rd["hedged_pnl"]); realfees.append(rd["realised_fee_bp"])
        shuf = RNG.permutation(rd["fee_series"])                 # same values, random timing
        p_pnl.append(run_arm(b, ReplayFee(shuf), informed_intensity=I, **R)["hedged_pnl"])
        s_pnl.append(run_arm(b, static, informed_intensity=I, **R)["hedged_pnl"])
    # D7: match on the REALISED average fee. A constant fee realises exactly its own
    # level (verified 1.0000), so this constant charges the same average as the rule.
    fm_bp = med(realfees)
    fm = StaticFee(base=fm_bp / 1e4)
    fm_res = [run_arm(b, fm, informed_intensity=I, **R) for b in B]
    fm_pnl = [r["hedged_pnl"] for r in fm_res]
    fm_check = med([r["realised_fee_bp"] for r in fm_res])
    # CLEAN-ROOM AUDIT FINDING: med(d)-med(s) is NOT med(d-s). The arms are CRN-paired
    # per bundle, so the paired per-path difference is the object with reduced variance.
    # differences of medians discard the pairing and can differ materially, even in
    # sign, under heavy-tailed extreme-regime P&L. Report the PAIRED statistics.
    dd, ss, pp, ff = map(np.asarray, (d_pnl, s_pnl, p_pnl, fm_pnl))
    s, f, p, d = med(ss), med(ff), med(pp), med(dd)
    g_s, g_p, g_f = med(dd - ss), med(dd - pp), med(dd - ff)
    w_s, w_p, w_f = float(np.mean(dd > ss)), float(np.mean(dd > pp)), float(np.mean(dd > ff))
    print("  %-5s %9d %9d %9d %9d | %10d %10d %10d | %4.0f%% %4.0f%% %4.0f%%"
          % (tk, s, f, p, d, g_s, g_p, g_f, 100*w_s, 100*w_p, 100*w_f))
    rows.append(dict(ticker=tk, spd=SPD, n_paths=NP, kappa=KAPPA_DEFAULT,
                     benchmark="ex_ante_calm", threshold=DT,
                     dyn_realised_fee_bp=fm_bp, feematch_realised_fee_bp=fm_check,
                     feematch_error=abs(fm_check - fm_bp),
                     static=int(s), fee_matched=int(f), placebo=int(p), dynamic=int(d),
                     dyn_minus_static=int(g_s), dyn_minus_placebo=int(g_p),
                     dyn_minus_feematched=int(g_f),
                     frac_beats_static=w_s, frac_beats_placebo=w_p, frac_beats_feematched=w_f))
os.makedirs(OUT_DIR, exist_ok=True)
_out = os.path.join(OUT_DIR, "mechanism_tests.csv")
pd.DataFrame(rows).to_csv(_out, index=False)
print(f"\nsaved -> {_out}")
_df = pd.DataFrame(rows)
print("\nFEE-MATCH QUALITY (must be ~0; if not, the match target is wrong):")
for _, r in _df.iterrows():
    print("  %-5s dynamic %.5fbp  matched %.5fbp  error %.2e"
          % (r.ticker, r.dyn_realised_fee_bp, r.feematch_realised_fee_bp, r.feematch_error))
print("\nREADING: dyn-static = total H1 effect. dyn-placebo = value of the SIGNAL (correct")
print("timing). If dyn-placebo is small, the benefit is the fee level/withdrawal fraction,")
print("not the divergence signal. dyn-feematched isolates varying vs constant at equal mean fee.")
