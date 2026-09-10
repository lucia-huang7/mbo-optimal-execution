# MBO Optimal Execution

A trader buying one E-mini S&P 500 futures contract can pay the ask, join the bid, or quote inside the spread when there is room. Waiting can improve the price. It also leaves the order exposed to a move in the market before the deadline.

This study replays **CME Market-by-Order (MBO)** messages for the June 2025 ES contract (ESM5). The Level 3 order book tracks individual orders in price–time priority. For each simulated order, the replay records how much volume is ahead, which cancellations advance its position, and whether a trade reaches it. The same event stream supports a comparison of eight execution strategies, a four-contract model predictive controller (MPC) and an order entry latency experiment.

[Replay engine](src/optimal_execution/replay/engine.py) · [Queue and fill rules](docs/methodology.md) · [MPC and latency](docs/control.md) · [Reproduction](#reproduce-the-analysis)

## Queue position and passive fills

Figures 1–3 report **out-of-sample validation on May 1–14, 2025**. The router selects one strategy per urgency level using April 1–2 and keeps those choices fixed. Each of the eight strategies faced the same 6,980 buy and sell decisions across ten May sessions. Historical orders and trades come from Databento. The inserted orders and their fills are simulated.

![Out-of-sample ES fill probabilities for six passive strategies by displayed queue depth in May 2025](results/figures/queue_fill_heatmap.png)

For a limit order joining the best quote for 500 ms, the replay recorded **906 fills in 1,411 orders (64.2%)** with 1–10 contracts ahead and **51 in 352 (14.5%)** with 51–200 ahead. Extending the wait to one second raised those rates to 75.1% and 24.7%. Only two orders had more than 200 contracts ahead. The [queue groups](results/validation/queue_fill.csv) also differ in market conditions, so these rates describe an association.

A cancellation ahead of a resting order moves it closer to the front. A cancellation behind it leaves its position unchanged. The [queue tracker](src/optimal_execution/replay/queue.py) uses order IDs to distinguish these events. It credits a fill only when traded volume at the order price reaches the simulated order.

## Execution cost and the deadline

Each strategy trades one contract. Any quantity still open at the deadline crosses the spread. The vertical axis measures signed execution cost relative to the arrival midpoint, including those deadline trades. The horizontal axis shows the percentage of orders completed without a deadline cross.

![Mean implementation shortfall and completion without a deadline cross for eight strategies on the May sample](results/figures/action_frontier.png)

Across [all May decisions](results/validation/action_summary.csv), immediate execution cost 0.2303 basis points (bp) on average. Joining the best quote for 500 ms reduced mean cost to 0.1504 bp, but 60.6% of orders had to cross at expiry. Joining for two seconds reduced mean cost to 0.1049 bp and left 37.6% for expiry.

The one-tick improvement rule posts inside the spread for up to 500 ms. When the spread is already one tick, it trades immediately. The [execution paths](results/validation/execution_paths.csv) explain the rule’s 98.87% completion rate before the deadline.

| Execution path | May orders |
|---|---:|
| Crossed immediately at a one-tick spread | 6,608 |
| Filled at the improved price | 293 |
| Crossed at 500 ms | 79 |
| Total | 6,980 |

Only 372 orders had room to improve the quote. Of these, 293 filled passively (78.8%).

## Order urgency and adjusted cost

The [routing rule](results/router_lock.json) uses urgency alone. Queue position affects the simulated fill probability. Patient and Balanced orders use the same one-tick improvement rule. Urgent orders execute immediately.

The [objective](configs/study.yaml) adds penalties for waiting, incomplete fills, deadline crosses and adverse five-second price movements. Savings equal the cost of immediate execution minus the cost of the selected action. Each session has equal weight in the estimates below, including the shortened May 1 session.

![Daily adjusted savings for patient orders in the May out-of-sample validation with the day-bootstrap interval for the mean](results/figures/patient_daily_saving.png)

| Sample | Days | Decisions | Raw | Patient | Balanced | Patient 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| Apr 1–17 · development | 13 | 9,290 | +0.1565 | +0.0729 | −0.0309 | [0.0457, 0.1046] |
| Apr 21–22 · audit | 2 | 1,540 | +0.0258 | +0.0174 | +0.0068 | Descriptive only |
| May 1–14 · validation | 10 | 6,980 | +0.0183 | +0.0065 | −0.0080 | [0.0002, 0.0133] |

All savings are in bp. Raw savings use execution prices alone. Patient and Balanced apply different penalties to the same trades. In May the mean adjusted saving was **+0.0065 bp for Patient** and **−0.0080 bp for Balanced**. Urgent savings are zero by construction.

The [prespecified Patient criteria](configs/data.yaml) required a positive lower 95% bound and at least seven positive days. Seven days were positive, two negative and one flat. The lower bound was +0.0002 bp. When omitting one session at a time, seven of the ten intervals included zero. The [daily series](results/validation/router_daily.csv) shows the sensitivity of the estimate to individual sessions.

<details>
<summary>Sample definitions and weighting</summary>

The [April development sample](results/development/summary.json) includes the two days used to choose the routes. The [April audit](results/audit/summary.json) covers two later sessions. Both rows use archived summary statistics. The [May validation](results/validation/summary.json) uses a fresh replay of ten sessions with the April routes fixed. These dates are out of sample for route selection. The MPC experiment below has a separate training split.

Figure 2 averages costs across individual orders. Figure 3 and the table average paired differences within each trading day and then give each day equal weight. May 1 contributes 50 decisions and each other May session contributes 770, so the two weighting schemes give different results.

</details>

## Model predictive control of four-contract ES orders

A four-contract order introduces a second decision alongside the choice of order type. The controller chooses how many contracts to trade at each step over a two-second horizon. This experiment uses a 10 µs entry delay and a [separate fill convention](docs/control.md#limit-order-fills) that also credits a resting order if the opposing quote reaches it.

Every 250 ms, the [model predictive controller](src/optimal_execution/control/mpc.py) observes the remaining quantity, time to deadline, spread, queue depth, imbalance and recent price changes. It can wait, post one contract or cross the spread for any part of the order. It plans three steps ahead, takes the first action and updates the plan when the next observation arrives. Any quantity still open at two seconds trades against displayed depth.

The controller estimated fills and price changes from 748,800 buy and sell observations on May 1, 2, 5, 6 and 7. The comparison covers 115,200 four-contract orders on May 8, 9, 12, 13 and 14. Each strategy faced the same order times, sides and deadlines.

![Shortfall and fraction of volume still open at two seconds for five execution strategies](results/control/mpc.png)

Repeatedly posting one contract at the best quote cost **0.3726 ticks per contract**. Three-step MPC cost **0.3724**. The 95% interval for the difference ran from −0.0167 to +0.0150 ticks, so these data give little evidence of a price advantage over repeated posting. The two strategies differed in how long they left the desk exposed. Repeated posting left 60.81% of volume for the final sweep, compared with 2.06% under MPC.

A second run used the same controller with a one-step horizon. Extending the horizon from 250 to 750 ms reduced average shortfall by **0.0480 ticks per contract** (95% interval 0.0438 to 0.0523). Average time exposed increased from 0.13 to 0.29 seconds per contract.

<details>
<summary>Inventory risk in the execution objective</summary>

The controller minimizes expected shortfall plus a penalty for exposure to price changes while contracts remain open. The penalty grows with the square of the remaining position. The [risk weight](configs/control.yaml) is a modeling choice. Only shortfall measures execution prices. The score includes the risk penalty and cannot be interpreted as cash savings.

| Policy | Shortfall (ticks per contract) | Mean exposure (s) | Volume swept at expiry | Score at weight 0.05 |
|---|---:|---:|---:|---:|
| Immediate | 0.5320 | 0.00 | 0.00% | 0.5320 |
| TWAP, one contract every 500 ms | 0.5206 | 0.75 | 0.00% | 0.6732 |
| Keep posting | 0.3726 | 1.64 | 60.81% | 0.8523 |
| One step | 0.4204 | 0.13 | 0.34% | 0.4686 |
| Three-step MPC | 0.3724 | 0.29 | 2.06% | 0.4335 |

With a risk weight of 0.05, MPC crossed 57.3% of the order on the first decision, on average. At zero weight it crossed 26.4% and averaged 0.2943 ticks of shortfall. At 0.20 it crossed 88.0% and shortfall rose to 0.4791 ticks. The [daily results](results/control/mpc_daily.csv) include both sensitivities and an alternative fill rule.

</details>

## Sensitivity of ES execution costs to order entry latency

Each one-contract order keeps the same limit price and 500 ms deadline as entry delay varies from 1 to 100 µs. One sample starts on each whole second. The other starts at the first change in either best price within each second. Unfilled orders cross at the deadline.

![Mean savings in dollars per thousand orders versus 10 microseconds, with day-bootstrap intervals](results/control/latency.png)

| Moving from 10 to 1 µs | On the second | After a best-price change |
|---|---:|---:|
| Matched buy and sell decisions | 417,600 | 341,004 |
| Different quantity ahead when both orders rested | 981 | 16,186 |
| Different final execution price | 4 | 39 |
| Better / worse price at 1 µs | 3 / 1 | 38 / 1 |
| Mean savings per 1,000 orders (USD) | −0.62 | +1.68 |
| 95% interval per 1,000 orders (USD) | [−2.09, +0.16] | [+1.15, +2.16] |

After a best-price change, arriving earlier often changed queue position without changing the execution price. The probability of filling before a forced sweep rose from 23.264% to 23.274%. The estimated saving was **$0.00168 per contract** before fees.

The clock sample was sensitive to a single sell order on May 5. A sharp move between the two arrival times gave the slower order a price 27 ticks higher. Keeping that observation gives the estimate in the table. Omitting the entire session changes the mean to +$0.09 per 1,000 orders. The [daily comparisons](results/control/latency_daily.csv) also show one-second markouts and the effect of crossing immediately.

### Limits of the ES replay

Both ES experiments cover one futures contract on one venue. The replay walks displayed depth and assumes hypothetical trades leave subsequent market events unchanged. It omits fees, order acknowledgements, cancellation delays and feedback from our trades. Microseconds refer to assumed exchange arrival times. The experiment does not measure a network upgrade or estimate its return.

The latency and MPC estimates give each session equal weight. Intervals resample entire days, so the five MPC evaluation sessions provide limited evidence about other market regimes. The controller and the one-contract study share the same ten May sessions. Their estimates are statistically dependent. [Experiment design, equations and sensitivity checks](docs/control.md) · [Results](results/control/summary.json) · [Fitted policy](results/control/policy.json)

## Order book reconstruction and statistical inference

The ten May files from Databento `GLBX.MDP3` contain [111,731,579 MBO records](results/data_quality.csv) for ESM5, including the initial snapshots and updates before the regular session. Beginning five minutes after the open, the engine simulates one buy and one sell each minute. Figures 1–3 use only the May observations. Across all 25 April and May sessions, 17,810 decisions generate 142,480 action outcomes. Scoring each outcome under three urgency profiles gives 427,440 rows.

![The event stream feeds a FIFO book and a reference book. Valid windows supply matched orders, costs, urgency scores and daily savings.](results/figures/replay_diagram.png)

1. [Book reconstruction](src/optimal_execution/mbo) tracks venue order IDs and price-time priority. A second implementation checks the top five levels and resting order counts. On April 11 and May 1, both books crossed near 14:00 UTC. Replay stopped at the first confirmed cross. Each shortened session contributed 50 decisions, compared with 770 on a full day.
2. [Queue tracking](src/optimal_execution/replay/queue.py) places each hypothetical order behind the displayed quantity at its price. Cancelling an order ahead advances the queue without producing a fill. A fill and its matching cancellation reduce the queue only once. A shadow fill requires traded volume at that price after the quantity ahead is exhausted.
3. [Route selection](src/optimal_execution/analysis/router.py) minimizes mean adjusted cost on April 1–2. Before replaying held-out sessions, the audit stage checks that the SHA-256 hash of the study configuration matches the one saved with the routes.
4. [Inference](src/optimal_execution/analysis/bootstrap.py) pairs each action with immediate execution at the same arrival, averages the differences within each day and resamples daily means 2,000 times. The two-day audit is descriptive.

The [replay rules](docs/methodology.md#5-shadow-orders-and-the-conservative-fill-rule) assume that a single hypothetical order has no market impact and enters the queue without acknowledgement delay. Hidden and implied liquidity are outside the displayed book.

## Application to a six-instrument bond ETF hedge

The ES experiments examine execution within one order book. A separate scheduling model applies the inventory risk objective to six correlated exposures. A $10 million portfolio of corporate bond ETFs (60% LQD, 40% HYG) supplies four Treasury and two credit spread targets. This example uses daily ETF and factor data with assumed trading costs. ES plays no role in the hedge.

A discrete [Almgren–Chriss model](src/optimal_execution/hedge/execution.py) balances quadratic trading cost against the covariance of the risk left open. It allocates six continuous hedge targets across twelve five-minute intervals. At minute 20, the credit impact coefficients quadruple for 15 minutes. The first four decisions are already locked in.

![Six-leg order schedule. Re-optimization shifts credit trading out of the high-cost intervals.](results/hedge/schedule.png)

During the shock, the revised schedule trades **9.1%** of each credit target on average, down from **23.5%** in the initial plan. Across the hour, modeled impact cost falls from 456 to 383 USD. The standard deviation of execution P&L rises from 2,847 to 2,961 USD because more risk stays open.

The scenario combines historical factor covariance with assumed costs. A separate [square-root impact calculation](docs/hedging.md#order-size-and-impact) varies trade size relative to ETF dollar volume. Both exercises depend on their impact assumptions. Neither estimates causal price impact from anonymous orders.

<details>
<summary>ETF pricing, Treasury DV01, credit exposures and hedge sizing</summary>

[Download the interactive hedge calculator](https://github.com/lucia-huang7/mbo-optimal-execution/raw/refs/heads/main/docs/desk.html) · [Hedge construction and data](docs/hedging.md)

The portfolio holds investment-grade (LQD) and high-yield (HYG) corporate bond ETFs. Exchange prices and net asset values (NAVs) provide two marks for the same holdings.

### ETF premiums, discounts and redemption costs in March 2020

![March closing premiums and discounts for LQD and HYG, with March 19 highlighted](results/hedge/discounts.png)

On March 19, LQD closed **5.08% below NAV** while HYG closed **0.85% above**. HYG traded at a 1.28% discount the following day. LQD swung to a 2.93% premium on March 23. The [22 paired closes](results/hedge/discounts.csv) show how quickly both the size and direction of the gap changed.

An authorized participant buying discounted ETF shares has to redeem them for a basket it can sell, finance or hedge. During the sell-off, evaluated bond prices could lag executable bids, and dealers had less capacity to warehouse risk. A redemption basket could also differ from the fund’s full holdings. An intraday indicative value (iNAV) can also use stale marks. Estimating the trade’s proceeds requires bids for the actual basket. The [BIS analysis of bond ETF arbitrage](https://www.bis.org/publications/anatomy-bond-etf-arbitrage) explains these constraints.

### Residual portfolio risk after interest rate and credit spread hedging

The reference portfolio allocates 60% of $10 million to LQD and 40% to HYG. Using 249 matched intervals in 2024, the model estimates each fund’s NAV sensitivity to 2-, 5-, 10- and 30-year Treasury yields and its credit sector’s option-adjusted spread (OAS). The coefficients stay fixed for the next 91 intervals, from January 2 to May 14, 2025.

![Return volatility before and after offsets, alongside the daily NAV and exchange-close residuals](results/hedge/attribution.png)

The offsets reduced return variance by **80.7% using NAV** and **46.3% using exchange closes**. On April 9 the same hedge left a +101.8 bp return on NAV and +260.9 bp at the close. The 159.2 bp gap comes entirely from the two ways of marking the ETF position.

Excluding April 9 raises the close-based reduction to 74.0%. The full sample retains that observation. The [offline calculator](docs/desk.html) lets you vary the portfolio mix, scale the rate and spread offsets, and repeat the comparison with or without that date.

<details>
<summary>From regression sensitivities to Treasury futures and CDX protection</summary>

| Exposure | Estimated dollars lost per +1 bp | Illustrative offset |
|---|---:|---:|
| 2Y Treasury | 266 | Short 7 contracts |
| 5Y Treasury | 1,817 | Short 38 contracts |
| 10Y Treasury | 2,589 | Short 35 contracts |
| 30Y Treasury | 1,476 | Short 9 contracts |
| Investment-grade OAS | 5,823 | Buy 12.94 million USD of CDX IG protection |
| High-yield OAS | 1,210 | Buy 3.03 million USD of CDX HY protection |

The return study uses yield and cash-index spread changes. The sizing example assumes [cheapest-to-deliver bond sensitivities, conversion factors and risky durations](configs/hedge.yaml). No historical CDX or Treasury futures fills enter those variance estimates. Contract rounding, delivery options, differences in index constituents and the cash–CDS basis all matter for an executable hedge.

The [risk calculation](src/optimal_execution/hedge/attribution.py) also reprices a fixed-coupon bond under parallel and individual curve shocks. It separates cash-flow key-rate DV01 from the statistical sensitivities above. The [method note](docs/hedging.md#cash-flow-risk-and-regression-risk) gives the duration, convexity and spread calculations.

</details>

</details>

## Reproduce the analysis

From the repository root, run the tests and verify the saved policy, paired comparisons and intervals. These checks require no market data or API key.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
python -m pytest
python -m optimal_execution.hedge --verify
python -m optimal_execution.control --verify
```

To regenerate all nine figures from the published tables, install Times New Roman and a local Chrome or Chromium browser. The following commands use no API key. The first plotting command checks the May sample dates, router lock, decision counts and day-bootstrap interval before rendering Figures 1–3.

```bash
uv pip install -e ".[figures,control-plots]"
python -m optimal_execution figures --days validation
python -m optimal_execution.control.figures
```

<details>
<summary>Replay May from the licensed Market-by-Order files</summary>

The [data configuration](configs/data.yaml) lists all ten dates. With the MBO and definition files under `data/raw/` and the published router lock in place, run the following in a fresh checkout. Skip normalization if those partitions already exist.

```bash
python -m optimal_execution normalize --days validation
python -m optimal_execution audit --days validation
python -m optimal_execution figures --days validation
```

The audit stage checks the frozen April rule, reconstructs the queues and evaluates the eight actions. The [validation directory](results/validation) contains only aggregate results. Raw exchange messages and order-level records stay local.

For the latency and MPC experiments, run `python -m optimal_execution.control --workers 5` and then `python -m optimal_execution.hedge --inventory`. See the [control study instructions](docs/control.md#reproduction) for the input checks.

</details>

<details>
<summary>Reproduce the day-bootstrap interval and leave-one-session-out estimates</summary>

The following check uses the [saved May daily results](results/validation/router_daily.csv) to reproduce the Patient mean, interval and sensitivity to individual sessions.

```bash
python - <<'PY'
from pathlib import Path

import pandas as pd
import yaml

from optimal_execution.analysis.bootstrap import day_cluster_bootstrap

cfg = yaml.safe_load(Path("configs/study.yaml").read_text())["bootstrap"]
daily = pd.read_csv("results/validation/router_daily.csv")
patient = daily.loc[daily.urgency == "patient"].sort_values("trading_date")
savings = patient.set_index("trading_date").utility_saving_bps

def estimate(values):
    return day_cluster_bootstrap(values, cfg["repetitions"], cfg["seed_audit"])

full = estimate(savings)
print({key: round(full[key], 4) for key in ("mean", "ci_lower", "ci_upper", "positive_days")})
omissions = pd.DataFrame([estimate(savings.drop(day)) for day in savings.index])
print("Mean range", omissions["mean"].agg(["min", "max"]).round(4).tolist())
print("Intervals including zero", ((omissions.ci_lower <= 0) & (omissions.ci_upper >= 0)).sum())
PY
```

</details>

<details>
<summary>Download and replay the complete April and May samples</summary>

Run the setup above in a fresh checkout to keep the published results separate from regenerated files. Set `DATABENTO_API_KEY` in the environment before downloading. The full run requires access to the historical MBO and instrument definition data. Plotly's static export uses Kaleido and a local Chrome or Chromium installation.

```bash
uv pip install -e ".[dev,figures]"
python -m optimal_execution download --days development
python -m optimal_execution normalize --days development
python -m optimal_execution replay --days development
python -m optimal_execution select-router
python -m optimal_execution evaluate

for group in audit validation; do
    python -m optimal_execution download --days "$group"
    python -m optimal_execution normalize --days "$group"
    python -m optimal_execution audit --days "$group"
done

python -m optimal_execution figures --days validation
```

Optional development plots from a full April replay are written to `results/figures/development/` by `python -m optimal_execution figures --days development`. They leave the published validation plots intact.

</details>

<details>
<summary>Reproduce the ETF study from public data</summary>

With `curl` installed, run `python -m optimal_execution.hedge --download`. This fetches missing source files, refits the 2024 model, evaluates both marks and solves the schedules. Inputs stay under `data/etf/`. Run `python -m optimal_execution.control.figures` after installing the plotting extra. [Data availability and file formats](docs/hedging.md#data-and-reproduction) cover the rolling source windows and local-file alternative.

</details>
