# Latency and inventory control on the May ES tape

The [configuration](../configs/control.yaml) fixes the samples, decision clocks, horizons, risk weights and bootstrap seed. The [one-contract urgency study](methodology.md) used the same data at a different frequency and with a separate fill rule. Its existing router lock applies only to that study.

## Data and timing

The [session manifest](../results/control/manifest.json) records the ESM5 file hashes, decision windows, row counts and replay inputs. The replay checks both local DBN files against the daily raw manifest and matches the MBO digest against the [quality table](../results/data_quality.csv). It reads the normalized order stream and completed book snapshots. Each delayed entry and expiry requires matching top prices and sizes in the two representations.

The event clock is `ts_event` in integer nanoseconds. A completed event ends with `F_LAST` in [Databento's CME feed](https://databento.com/docs/datasets/glbx-mdp3). Updates that share a timestamp run in source order before simulated actions at that time. Orders see the last completed state as of the decision. The replay imposes an entry delay and assumes that the completed quote is observable at the decision time. It does not infer a physical feed, gateway or matching-engine latency distribution.

The normal decision window runs from 13:35 through 19:59 UTC, excluding the right endpoint. The engine keeps five minutes after the open for warmup and reserves a minute at the end for expiries and markouts. On May 1 two book implementations confirmed a crossed state near 14:00 UTC. That day's decision window ends at 13:59. No other May session was shortened.

| Sessions in May 2025 | Latency decisions on the second | Latency decisions after price changes | Role in control study |
|---|---:|---:|---|
| 1, 2, 5, 6, 7 | 187,200 | 155,910 | Estimate 748,800 side-specific transitions |
| 8, 9, 12, 13, 14 | 230,400 | 185,094 | Evaluate 115,200 parent orders |

Both sides at a given time are separate hypothetical orders. They never trade against each other. The latency study uses all ten sessions and also reports the later five separately. Only the first five contribute to the fitted control law. The two experiments share dates and are not independent replications.

## Limit-order fills

The buy limit is the decision bid and the sell limit is the decision ask. The limit stays fixed while the order travels. A limit already marketable upon entry executes at the observed opposite price. Otherwise the order takes the back of the queue at its own price. Cancellations and priority changes reduce the quantity ahead. A fill followed by its matching cancellation consumes that quantity once.

A shadow order receives a fill when traded volume at its price exceeds the remaining quantity ahead. The primary simulation also assumes a resting order executes at its limit if a subsequent completed opposing quote reaches or passes it before a credited print. This assumption matters when the historical queue disappears and a hypothetical order would have remained. The earlier of those two events wins. The `fifo` sensitivity drops the quote condition and retains the [original price-level traded-volume rule](../src/optimal_execution/replay/shadow.py). Neither convention observes the counterfactual fill directly.

The full depth walk uses displayed prices and quantities. A sweep of four may pay more per contract than a sweep of one. Every scenario reads the same historical book. The experiment omits hidden liquidity, fees, cancel/replace races, persistent impact and market participants' responses to our orders. A multi-instrument hedge optimizer would also need a risk map, cross-instrument dynamics and an impact model.

## Paired latency experiment

Each second generates a clock decision and at most one quote decision, the first completed change to either best price. Each trigger produces one buy and one sell. Entry delays are 1, 5, 10, 50 and 100 µs. The deadline is always 500 ms after the decision. An unexecuted order crosses the spread then. Fills at the exact deadline count before the forced sweep.

Let $s=1$ for buys and $s=-1$ for sells, $p_d$ denote the final execution price in ticks at delay $d$, and $m_t$ the decision midpoint. The signed cost is $s(p_d-m_t)$. The gross saving against 10 µs is $12.50\,s(p_{10}-p_d)$ in dollars, using the [CME ES outright tick value](https://www.cmegroup.com/markets/equities/sp/e-mini-sandp500/specs). Positive values favor the alternative delay.

| After a best-price change | Quantity ahead when resting | Fill by deadline | Adverse markout on resting fills (ticks) | Savings per 1,000 orders (USD) |
|---|---:|---:|---:|---:|
| 1 µs | 32.807 | 23.274% | 0.1255 | +1.68 |
| 5 µs | 32.826 | 23.270% | 0.1256 | +1.18 |
| 10 µs | 32.847 | 23.264% | 0.1257 | 0.00 |
| 50 µs | 32.966 | 23.245% | 0.1268 | −3.40 |
| 100 µs | 33.052 | 23.229% | 0.1272 | −5.61 |

Fill probability includes limits marketable on arrival and excludes forced sweeps. The one-second adverse markout is $s(p_d-m_{\text{fill}+1s})$. Positive values mean a worse execution price than the later midpoint. The resting-fill subset changes with delay. Its conditional markout captures both spread and subsequent price movement. Queue changes compare only decisions where both delays allowed resting.

At 1 µs relative to 10 µs, the price-change estimate was +1.68 USD per thousand orders across ten sessions, +1.41 on the later five and +1.57 under the print-only sensitivity across all ten. The whole-second estimate was −0.62. The worst single difference occurred on May 5 at 14:00:00 UTC. A completed update 3.701 µs into that second crossed a resting sell. The later sell arrived marketable and received a price 27 ticks higher. Excluding the day is a diagnostic only.

The [latency table](../results/control/latency_daily.csv) also includes immediate market orders. On quote triggers the paired 1 µs market-order saving was **−0.4733 USD per contract**. Both sides cross at each observation, so their average cost equals half the arrival spread. A transiently wide spread after the first price change can therefore make faster arrival more expensive. This control describes the chosen trigger and side mix. It cannot price a directional trading signal.

## Model predictive control

Each parent starts with four contracts and eight 250 ms decisions. Parents on the same side do not overlap. An action can wait, post one lot for this interval, or sweep any positive quantity up to the remaining inventory. All discretionary actions arrive 10 µs after the decision. A missed posting expires without a trade. The next step observes the actual outstanding quantity. A scheduled terminal sweep at exactly two seconds completes any remainder.

The [state encoder and solver](../src/optimal_execution/control/mpc.py) use 36 market states. Each combines a one-tick or wider spread, own-side depth split at 10 and 30 contracts, signed imbalance (own minus opposite depth divided by the sum) split at −0.33 and +0.33, and a volatility indicator. The indicator compares the sum of squared midpoint moves over the last four grid intervals with one tick squared. The first observations use available history within the grid. Time remaining and unexecuted quantity enter the policy separately.

For each state $x$, fit the joint distribution of the next state $x'$ and a one-lot posting outcome $F$ from training observations. Shrink each row toward the pooled distribution using 100 pseudo-observations. The model estimates sweep costs, signed midpoint drift $D=s(m_{t+1}-m_t)$ and its second moment $v(x)=E[D^2\mid x]$ on the same sample. It preserves the association between a fill and the following price move by estimating $E[F(L-D)\mid x]$ directly, where $L$ is the signed posting cost relative to the current midpoint.

For $q$ open contracts and $h$ planning steps, let $C_k$ denote the total signed cost in ticks of sweeping $k$ contracts after entry delay. With $k=0$ the desk waits. With $r=q-k$ the sweep or wait value is

```math
Q_h(x,q,k)=E[C_k+rD+V_{h-1}(x',r)\mid x]+\lambda r^2 v(x).
```

The posting value is

```math
Q_h(x,q,\mathrm{post})=E[qD+F(L-D)+V_{h-1}(x',q-F)\mid x]+\lambda q^2 v(x).
```

The terminal value $V_0$ is the expected cost of sweeping the remaining quantity at the boundary. Backward induction takes the minimum action value at each step. At run time the controller applies only the first action for $h=\min(3,\text{steps remaining})$. It then replans from the next observed state. The [saved policy](../results/control/policy.json) indexes actions by horizon, market state and remaining quantity. A value of −1 posts, 0 waits and a positive integer crosses that many lots. Index zero on the horizon axis is reserved for the terminal sweep.

### Evaluation and sensitivity

Shortfall is the volume-weighted signed cost relative to the original parent midpoint. The per-contract score adds $\lambda\sum_t r_t^2 v(x_t)/4$. Crossed quantities leave exposure at the start of the interval. Posted quantities remain exposed until the next grid boundary even if they fill early. Mean exposure in seconds uses the same convention and sums $0.25 r_t/4$. The reported terminal share counts contracts. The forced-parent rate counts orders with any residual. Under MPC these were 2.06% and 7.38%, respectively.

All policies are scored at 0.05, including controllers optimized at 0 and 0.20. The weight specifies a trade-off in the experiment. An actual desk would have to calibrate it to its risk preferences. The comparison policies sweep four immediately, sweep one at 0, 500, 1,000 and 1,500 ms (TWAP), refresh one posting every step, or use the same model with a single planning step.

| Benchmark minus three-step MPC | Shortfall (ticks per contract) | 95% interval | Score difference | Score difference using observed squared moves |
|---|---:|---:|---:|---:|
| Immediate | +0.1596 | [0.1478, 0.1715] | +0.0985 | +0.1095 |
| TWAP | +0.1483 | [0.1390, 0.1565] | +0.2397 | +0.2294 |
| Keep posting | +0.0002 | [−0.0167, 0.0150] | +0.4188 | +0.3392 |
| One step | +0.0480 | [0.0438, 0.0523] | +0.0351 | +0.0370 |

The last column substitutes observed squared midpoint changes for the fitted second moment during scoring only. Under the print-only fill convention the same three-step policy saved 0.0528 ticks against one step and swept 2.52% of volume at the deadline. Neither check refits the controller on the test days.

## Uncertainty

The [aggregation code](../src/optimal_execution/control/metrics.py) compares identical time and side pairs, averages within each session, then gives each session equal weight. Counts are sums. Percentile intervals use 10,000 resamples of paired daily means with seed 42017. The MPC intervals condition on one fitted model. They exclude model refitting uncertainty. With only five evaluation dates they describe variation in these sessions and cannot establish performance in different liquidity regimes.

## Reproduction

Run from the repository root. The first three commands use only the public files in Git. The plotting extra is optional for verification.

```bash
uv pip install -e ".[dev,control-plots]"
python -m optimal_execution.control --verify
python -m optimal_execution.control.figures
```

The verifier checks file hashes, sample counts and transition probabilities. It solves the saved model again and recomputes the summaries and intervals from the daily CSV files. Reconstructing the queue and fitting the model require licensed data. In a fresh checkout set `DATABENTO_API_KEY` before the download and check any applicable data charges. Skip the first two stages if the raw and normalized May partitions are already present.

```bash
python -m optimal_execution download --days validation
python -m optimal_execution normalize --days validation
python -m optimal_execution.control --workers 5
python -m optimal_execution.control.figures
```

The main command writes per-order panels under the ignored `data/control/` directory. Use `--extract-only` to stop after replay or `--reuse` to fit and evaluate again from matching local panels. The published [daily control results](../results/control/mpc_daily.csv) separate buys and sells. [Action counts](../results/control/actions.csv) include decisions only while inventory remains. The [summary](../results/control/summary.json) reports both fill rules and the paired intervals.
