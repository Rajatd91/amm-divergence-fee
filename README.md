# The Divergence Fee for NBBO-Compatible Automated Market Making

**Liquidity-Provider Viability Under Volatility Stress**

Rajat Durge · MSc Emerging Digital Technologies · University College London · 2026

This repository holds the core Python simulator from my MSc dissertation. It asks one question. Can a fee that responds to how stale a pool's price has become protect the people who supply its liquidity, while the pool still competes with the wider market?

## In short

* **The problem.** An automated market maker keeps quoting an old price after the market has moved. Arbitrageurs trade against it, and the liquidity provider pays.
* **The idea.** Charge half of the calm market spread, and add a surcharge once the pool price drifts too far from a reference price.
* **The test.** A simulation on a five second clock, using six US instruments across three volatility regimes, with every fee rule facing the same prices and the same order flow.
* **The finding.** Against a static fee set in advance, the new fee reduced the provider's hedged loss in all 12 stress cells.
* **The limit.** A smaller loss is not the same as a profit. Mean profit stayed negative in 14 of 18 cells, and viability depended on how much the pool traded.

## The problem

An automated market maker (AMM) replaces the order book with a formula over its own reserves. A constant product pool holds two assets in quantities $x$ and $y$ and keeps $x \cdot y = k$. Its price changes only when somebody trades with it. When the outside market moves, the pool stays behind until an arbitrageur trades against it, and that gain comes out of the position of the liquidity provider (LP).

Milionis, Moallemi, Roughgarden and Zhang call this cost loss versus rebalancing (LVR). With no fee, continuous arbitrage and a price that moves smoothly without jumps, a constant product pool loses value at the rate

$$\text{LVR} = \frac{\sigma^2}{8}$$

per unit of pool value and per unit of time, where $\sigma$ is volatility.

The usual defence is a higher fee. In US equities that defence has a limit. Regulation NMS protects the national best bid and offer (NBBO), so a pool that quotes worse than the best price in the market cannot raise its fee freely and still expect to receive orders.

## The fee rule

$$f = f_{\text{base}} + \kappa \cdot \max(0, \delta - \theta) \qquad \delta = \Bigg\lvert \frac{p_{\text{pool}}}{p_{\text{ref}}} - 1 \Bigg\rvert$$

| Symbol | Meaning | Setting |
|:---:|---|---|
| `f_base` | Base fee, charged at all times | Half of the calm market spread |
| `δ` | Gap between the pool price and the reference price | Measured at every step |
| `θ` | Gap at which the surcharge starts | 90th percentile of the calm market gap, set for each instrument |
| `κ` | Strength of the surcharge | 0.5, with reference to Alexander and Fritz (2025) |

The signal needs only the pool price and a reference price. It needs no guess about trade direction, no volume buckets and no estimation window.

### Why κ must stay below 1

Once the gap is above the threshold, what is left for the arbitrageur is the gap minus the fee.

$$\delta - f = (1 - \kappa) \cdot \delta - f_{\text{base}} + \kappa \cdot \theta$$

When κ is below 1, this edge grows as the pool becomes more stale, so arbitrage eventually pulls the price back. When κ is 1 or more, the edge stops growing with the gap. The simulations show the breakdown. Moving κ from 0.5 to 1 multiplied the median realised fee across the extreme cells by about 47, and in 3 of 6 extreme cells the loss became worse than under the static fee.

## How the simulator works

```text
Price engine           regimes with jumps
     │  reference price
     ▼
Fee rule               reads the price gap
     │  fee
     ▼
┌─ Trading, in this order ──────────────────────────┐
│ 1. Arbitrageur    trades only if profit beats gas │
│ 2. Noise traders  size capped by best quote       │
│ 3. Retail flow    comes if pool is competitive    │
└───────────────────────────────────────────────────┘
     │  new reserves and fees
     ▼
Delta hedge            acts outside a 2% band
     │
     ▼
Liquidity provider     hedged profit and loss
```

The diagram shows one five second step of the main runs.

| Part | What it does |
|---|---|
| **Prices** | A regime switching jump diffusion. A bipower variation estimator separates jumps from ordinary volatility during calibration |
| **Pool** | A constant product pool starting at $100M. This size is a modelling choice, not a measurement |
| **Arbitrageur** | Solves for the most profitable trade after the fee and trades only if the profit exceeds gas. A target probability of informed trading (PIN) sets how often it can act |
| **Noise traders** | Arrive at random, with trade sizes based on market data. The best market quote limits how much they can trade with the pool, and they skip the pool when the saving would not cover gas |
| **Retail flow** | Reaches the pool only when the pool's price is competitive after the fee. It is modelled as matched buys and sells that pay fees without moving the pool |
| **Trading halt** | If the pool price drifts 5% from the true price, quoting stops and the pool reopens after five minutes. This is a simplified form of the US Limit Up Limit Down halt |
| **Hedge** | The provider is delta hedged, rebalancing only outside a 2% band and paying the quoted spread to do so |

**One clock.** Every reported result uses five second steps, which gives 4,680 steps in a trading day, and a main horizon of 252 days. The typical price gap grows with the length of a step, so a threshold set on one clock does not carry over to another.

## Study design

**Instruments.** SPY and IWM cover broad equity markets, GLD is a control outside equities, XLE adds a single sector, and AAPL and NVDA add single company risk.

**Regimes.** Each instrument is split into thirds by rolling volatility and cross checked against the VIX. This gives 18 cells. Here "extreme" means the most volatile third, not a formal definition of a crisis.

**Calibration.**

| Input | Source |
|---|---|
| Daily prices, volatility and jumps | CRSP |
| Quoted spread, which sets the base fee and the competitive price limit | LSEG |
| Trade counts, trade size and the share of small retail style trades | SEC MIDAS |
| Gas | Fixed by regime at $0.30, $1 and $5 per transaction |
| Probability of informed trading | The ordering follows measured Amihud illiquidity. The level is assumed and tested over a range |

**Fair comparison.** All fee rules run on identical price paths and identical random order flow, a method known as common random numbers. The main tests use 16 paths per cell and the risk tables use 200. Some supporting checks use fewer paths or shorter horizons.

**Two benchmarks.** The first is a static fee that a provider could really choose in advance. The second is an oracle static fee that already knows the regime. Nobody could use the second one, which makes it a deliberately hard comparison.

## Results

All results come from simulation, and none involves real trading.

| | Question | Method | Verdict |
|:---:|---|---|:---:|
| **H1** | Does the fee cut the hedged loss in volatile and extreme markets? | One sided Wilcoxon signed rank test with Holm correction | **Supported** |
| **H2** | Does it leave traders no worse off in calm markets? | Two one sided tests for equivalence | **Rejected** |
| **H3** | Does withdrawing quotes during extreme episodes pay? | Permutation test within each episode | **Rejected** |
| **H4** | Is the price gap a better fee signal than VPIN, even when VPIN knows the true trade direction? | Paired comparison at the same realised fee rate | **Supported, with a clear limit** |

**H1.** The loss fell in all 12 stress cells against the static fee, and in 11 of 12 against the oracle. The one miss was XLE in volatile markets. All 12 comparisons with the static fee reached p = 0.000015, the smallest value this test can give with 16 paths. This shows a consistent direction, while the size of the effect must be judged separately.

**H2.** The new fee was equivalent to the static fee, within one price tick, in only 1 of the 5 instruments that had enough data to test. Its main effect on traders was to shrink the price improvement they received. For NVDA the improvement turned into a small cost.

**H3.** Withdrawing quotes did not pay in any of the six instruments. The mean benefit was negative in each one. The halt was triggered in only some episodes, so this test had limited power.

**H4.** In extreme markets the price gap beat VPIN, the volume based measure of one sided order flow from Easley, López de Prado and O'Hara, in all 6 instruments. The margin was 4.9 to 15.9 percentage points of loss reduction. Across all regimes it won all 17 comparisons that could be defined.

> **The limit on H4.** The result depends on what is held equal. With the same realised fee **rate**, the price gap rule wins in 6 of 6 instruments. With the same total fee **revenue**, it wins in 5 of 6 when the separate trader with private information is off, and in only **2 of 6** when that trader is on. The rule gains part of its advantage by attracting more volume at the same rate.

### Risk

Mean profit and 5% expected shortfall (the average of the worst outcomes) improved in all 18 cells. In the volatile and extreme cells, the tail loss fell by 14% to 83%, with a median of 40%. Mean profit still remained negative in 14 of 18 cells.

### Is it the timing or just a higher fee?

A placebo rule charged exactly the same fees in a shuffled order. The real rule beat it on every path in all six instruments, and 58% to 81% of the total improvement depended on correct timing. These timing checks use the extreme regime. The rule also beat a flat fee set to a matching rate on 81% to 100% of paths.

On the stress cells, a wild cluster bootstrap with 12 clusters (instrument by regime) gave p = 0.0018 against the static fee and p = 0.0043 against the oracle. With only 6 instrument clusters, both values were about 0.06, which misses the 5% level.

### Viability

How much ordinary trading does the pool need each day to break even, as a share of its own value?

| Median across 18 cells | Static fee | Divergence fee |
|---|:---:|:---:|
| Daily turnover needed to break even | 52.9% | **16.1%** |

The requirement fell in all 18 cells. Whether a pool can meet it depends on how busy the venue is. The table compares it with turnover observed on Uniswap v2, which is mainly a cryptocurrency venue and therefore only a proxy.

| Uniswap v2 turnover per day | Viable cells, static fee | Viable cells, divergence fee |
|---|:---:|:---:|
| 2026 to date, 1.59% | 0 of 18 | 0 of 18 |
| Full sample median, 7.89% | 1 of 18 | 3 of 18 |
| 2020, 23.92% | 3 of 18 | 13 of 18 |

**The takeaway.** A better fee lowers the bar but does not clear it on its own. Within the instruments and activity levels studied, how much the venue traded mattered more for viability than which fee it charged. The break even level is a linear projection from the simulated operating point, so the comparison between the two fees is firmer than either absolute level.

## Checking the simulator

A simulator should earn trust before its results are read. The LVR formula above gives a known answer to test against, but only under its own conditions. Fees, gas and price jumps must be switched off.

* `check_lvr.py` creates a smooth random price path, runs the pool and arbitrage code on it and compares the simulated loss with σ²/8. It needs no market data. It tests the pool and arbitrage maths, not the price engine, the fee rules or the gas rule.
* `simulator/pool_sim.py` contains the fuller dissertation check, which also uses the price engine and compares against the volatility of the smooth price movement only. It needs the calibration file.
* `simulator/test_amm.py` holds five unit tests for the pool.

## Limitations

* **Order flow is simulated.** Trade arrivals and sizes use market data, but nothing replays real orders.
* **Informed trading is assumed.** Only its ordering across instruments is measured. Across the tested range of 0 to 0.25, the H1 loss reduction stayed positive in every instrument.
* **Profit levels are likely optimistic.** The separate private information trader is off in the main runs, and matched retail flow carries no inventory risk.
* **The reference price is ideal.** It comes from the simulation, so the main runs include no delayed or faulty price feed.
* **Costs are simplified.** Gas is fixed within each regime. Scaling it across three orders of magnitude did not reverse the loss reduction.
* **The H4 margin is uncertain.** Its size is sensitive to the random seed. The VPIN rule also has no zone with zero surcharge, which makes the comparison less than perfectly equal.
* **The scope is narrow.** The study covers constant product pools and US equities calibrated for regular trading hours. It does not study quoting while the main market is closed.
* **A fee cannot fix everything.** Once the pool drifts by more than half a spread, one side cannot be quoted within the protected price at any fee, including zero.

## Where this could go next

* Replace simulated flow with real trade and quote data and a live reference feed.
* Test batch execution as a response to quoting on one side only (Canidio and Fritsch, 2025).
* Test auction managed pools, which return some arbitrage value to providers (Adams and others, 2025).
* Run the fee without the trade through limit to measure what that constraint changes.

## Repository guide

```text
.
├── check_lvr.py              theory check, needs no data (added for this public copy)
├── requirements.txt
└── simulator/
    ├── price_engine.py       calm, volatile and extreme price paths with jumps
    ├── amm.py                the constant product pool
    ├── pool_sim.py           optimal arbitrage, the gas rule and the LVR check
    ├── nbbo.py               best quote test and trade size limits
    ├── experiment.py         fee rules, VPIN, placebo, run loop and delta hedge
    ├── config.py             settings for the main experiments
    ├── mechanism_tests.py    placebo and matched fee tests
    ├── risk_metrics_full.py  risk measures across simulated paths
    └── test_amm.py           unit tests for the pool
```

**Best places to start reading.** The `arbitrage` function in `pool_sim.py`, then the `DivergenceFee` class and the `run_arm` loop in `experiment.py`.

## Run it

Developed with Python 3.13.

```bash
pip install -r requirements.txt
python3 simulator/test_amm.py
python3 check_lvr.py
```

## Data and reproducibility

Market data from CRSP, LSEG and SEC MIDAS is **not included**, and neither are the calibration files made from it. The dissertation text, figures, stored results and most analysis scripts are also left out. **The results above therefore cannot be reproduced from this repository alone.** They come from the full dissertation pipeline.

The two commands above run without any data. `config.py`, `mechanism_tests.py`, `risk_metrics_full.py` and the self checks inside `price_engine.py` and `pool_sim.py` need the missing files.

## Notes for readers of the code

* The defaults of `run_arm` are not the settings of the main runs. Those runs let the arbitrageur act first, use a $100M pool, hedge only outside the band, set gas by regime and apply the 5% halt.
* The note at the top of `experiment.py` says gas is zero. That note is out of date. The run loop accepts gas by regime and passes it to the arbitrage trade.
* The private information trader is controlled by `informed_prob`, which is zero in the main runs. PIN instead sets how often the arbitrageur can act.
* `BVCVpinFee` is retired and raises an error unless it is explicitly allowed. `HybridFee`, `MemoryDivergenceFee` and `RealizedVolFee` are experiments that the reported results do not use.
* Comments are working notes from the project. Some are old or mention files that are not here.

## My work and use of AI tools

The work covers the fee rule and its stability condition, the calibration choices, the four hypothesis tests and their robustness checks, and the conclusion about venue turnover. I built the Python simulation using AI coding tools to write the code, while I worked on the fee design, the calibration choices and the checks. The research question, the mechanism, the calibration and the conclusions are my own work.

## Selected references

* Adams, A., Moallemi, C. C., Reynolds, S. and Robinson, D. (2025). [am-AMM: An Auction-Managed Automated Market Maker](https://arxiv.org/abs/2403.03367).
* Alexander, A. and Fritz, L. (2025). [Fees in AMMs: A quantitative study](https://arxiv.org/abs/2406.12417).
* Amihud, Y. (2002). Illiquidity and stock returns: cross-section and time-series effects. *Journal of Financial Markets*, 5(1).
* Canidio, A. and Fritsch, R. (2025). [Arbitrageurs' profits, LVR, and sandwich attacks: batch trading as an AMM design response](https://arxiv.org/abs/2307.02074).
* Easley, D., López de Prado, M. and O'Hara, M. (2012). Flow toxicity and liquidity in a high-frequency world. *Review of Financial Studies*, 25(5).
* Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2).
* Lakens, D. (2017). Equivalence tests: a practical primer for t tests, correlations, and meta-analyses. *Social Psychological and Personality Science*, 8(4).
* Milionis, J., Moallemi, C. C., Roughgarden, T. and Zhang, A. L. (2022). [Automated Market Making and Loss-Versus-Rebalancing](https://arxiv.org/abs/2208.06046).

## Citation

```bibtex
@mastersthesis{durge2026divergence,
  author = {Durge, Rajat},
  title  = {The Divergence Fee for {NBBO}-Compatible Automated Market Making:
            Liquidity-Provider Viability Under Volatility Stress},
  school = {University College London},
  type   = {MSc dissertation},
  year   = {2026}
}
```

## Licence

No licence is included, so please ask before reusing the code.
