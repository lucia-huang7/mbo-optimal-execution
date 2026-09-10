# Methodology

The one-contract router uses the same historical sequence for eight actions at every arrival. This note covers its April development and audit samples and the May out-of-sample validation. The [MPC and latency experiments](control.md) have separate decision clocks and fill conventions.

## 1. Data selection

| Item | Specification |
|---|---|
| Source | Databento `GLBX.MDP3`, `mbo` schema, continuous symbol `ES.v.0` resolved to `ESM5` |
| Download window | 00:00 UTC to the 20:00 UTC RTH close, so the session-start snapshot rebuilds the full book before trading |
| Regular trading hours | 13:30 to 20:00 UTC (08:30 to 15:00 Chicago, daylight time) |
| April 2025 | The first 13 eligible sessions form the development sample. The first two (April 1–2) determine the routes. April 21–22 form the audit. |
| May 2025 | The validation sample covers May 1–2, 5–9 and 12–14. All ten sessions follow the selection and audit dates. |

The [sample configuration](../configs/data.yaml) fixes session membership. The [study design tests](../tests/test_study_design.py) check the April trading calendar and the order of selection and audit dates.

Every raw download is stored with its SHA-256 hash, and the definition file is checked to confirm that the continuous symbol resolved to the expected contract.

## 2. Book reconstruction

`mbo/book.py` maintains the displayed book keyed by venue order id, with a FIFO queue at each price level.

| Record | Rule |
|---|---|
| `A` add | Insert at the back of its price level. Duplicate ids, non-positive size and undefined prices are rejected |
| `C` cancel | Reduce by the reported size and remove at zero. Over-cancels are rejected |
| `M` modify | A size reduction at the same price keeps queue priority. A price change, side change or size increase moves the order to the back |
| `R` clear | Empty the book. The book is not ready until the snapshot that follows ends with `F_LAST` |
| `T`, `F`, `N` | State-neutral. The displayed reduction arrives in the accompanying `C` record |
| `F_TOB`, `F_MBP` | Aggregated semantics are rejected because they do not describe individual orders |

The book is inspected only on records that carry `F_LAST`, which marks the end of an exchange event. Rejected records are written with `excluded = true` and are never applied by the replay.

## 3. Day-level quality gate

`mbo/normalize.py` streams each day in bounded chunks through two independent book implementations, and `mbo/quality.py` decides whether the day may be replayed. A day passes only when all checks hold.

| Check | Purpose |
|---|---|
| Single instrument | The continuous symbol did not roll inside the day |
| No `F_MAYBE_BAD_BOOK` | No unrecoverable channel gap |
| Valid lifecycle | Zero rejected records |
| Non-negative quantity, valid ticks | Every price lies on the 0.25 index-point grid |
| No live timestamp reversal | Applying records in source order equals applying them in event-time order |
| Snapshot recovery complete, book ready through RTH | Every RTH record is applied to a fully recovered book |
| Reference book agreement | `mbo/reference.py` is a deliberately simple second implementation that recomputes levels from a flat order map. Top-five levels and resting order counts are compared at a fixed stride of ready states |
| Crossed state confirmed by reference | A crossed RTH book is accepted only when the independent book reproduces it |

A confirmed crossed RTH state is treated as a source-market anomaly. The replay window ends at the first crossed state and the remainder of the day is discarded. The boundary depends only on market data, never on execution outcomes. Both books confirmed a cross near 14:00 UTC on April 11 and May 1. Each of those sessions contributed 50 decisions. Each full session contributed 770. The [quality table](../results/data_quality.csv) lists the window and raw hash for every day.

Venue sequence discontinuities are reported but not gated, because `ES.v.0` filters one instrument out of a feed-wide sequence and gaps there do not imply packet loss.

## 4. Arrivals and decision state

Arrivals start five minutes after the RTH open and repeat every 60 seconds until the earlier of one minute before the close and the end of the replay window minus the longest action horizon (2 seconds). At each arrival the replay records the observable state, which includes spread, top-of-book and five-level depth, depth imbalance, an imbalance and depth regime label and the intraday period, then creates one buy and one sell decision. An arrival is skipped when the book is not ready or is crossed.

## 5. Shadow orders and the conservative fill rule

A passive action places a hypothetical order in a shadow book that is physically separate from the historical control book, so the recorded future is never altered. The shadow order joins behind every displayed order at its price at arrival (`replay/queue.py`, `replay/shadow.py`).

- An order ahead that is cancelled or reduced shrinks the queue ahead without filling the shadow order.
- A fill reported for an order ahead shrinks the queue ahead. The following `C` record for the same quantity is matched to that fill and is not counted twice.
- A modify that loses priority removes the whole order from the queue ahead.
- The shadow order fills only when a fill is reported for an order that is not ahead of it after the queue ahead is exhausted. Depletion that cannot be attributed to an identified order never advances the shadow order.
- A clear (`R`) cancels every shadow order.

This routing study requires a trade for a passive fill. A change in the best opposing quote alone cannot trigger one.

## 6. Actions

Every action starts from the same arrival state and receives the same subsequent records.

| Action | Price at arrival | Patience | Behavior at the deadline |
|---|---|---:|---|
| `market_now` | Best opposite quote | 0 ms | Immediate execution, the paired benchmark |
| `join_best_{100,250,500,1000}ms` | Same-side best quote | 100 to 1,000 ms | Cross at the best opposite quote |
| `improve_one_tick_then_cross` | One tick inside the spread | 500 ms | Cross. When the spread is one tick, improvement is infeasible and the order crosses at arrival |
| `join_then_reprice_once` | Same-side best quote | 1,000 ms | Rejoin the current best quote at 250 ms if still unfilled, cross at the deadline |
| `hybrid_passive_then_cross` | Same-side best quote | 2,000 ms | Cross |

The child order size is one contract under a low-participation, no-impact assumption.

## 7. Accounting

For a buy, cost in basis points is `(price - arrival_mid) / arrival_mid * 10,000`, and the sign flips for a sell. Implementation shortfall uses the quantity-weighted average of passive fills and the deadline fallback price. `accounting_error_bps` checks that the passive and fallback components sum to the total, which must hold within 1e-8 bps.

Markouts at 1 s and 5 s use the first valid two-sided mid at or after the first fill time plus the horizon, inside the replay window. Adverse selection is the negative markout.

`time_to_completion_ms` is the time until the order is complete, by immediate execution, passive fill or a deadline cross, so it is defined for every outcome. `fill_latency_ms` is defined only when the order filled without fallback.

The [daily execution paths](../results/validation/execution_paths.csv) count each decision once per action. Immediate crosses include market orders and infeasible one-tick improvements. A passive fill requires a resting order to trade. A deadline cross completes any remaining quantity. The completion rate in Figure 2 includes both immediate executions and passive fills. Figure 1 restricts the sample to the six rules that always start by joining the queue.

## 8. Urgency utility

Each outcome is scored under three urgency profiles defined in `configs/study.yaml`:

`utility_bps = cost + latency_penalty * time_to_completion_s + incomplete_penalty * (1 - completion) + fallback_penalty * fallback_quantity + adverse_weight * max(adverse_selection_5s, 0)`

Favorable markouts are not rewarded, so a profile cannot prefer an action because of short-horizon price drift alone.

## 9. Router selection, freezing and evaluation

1. **Selection.** For each urgency, the router chooses the action with the lowest mean utility on the two router-selection days. Ties resolve by the configured action order.
2. **Freezing.** `results/router_lock.json` stores the routes, the selection days and the SHA-256 of `configs/study.yaml`. Every later stage refuses to run when the study configuration no longer matches the lock.
3. **Development evaluation.** On all 13 development days, the routed action is paired with `market_now` inside each decision. Because the two selection days are part of the 13, this is an in-sample characterization of the frozen rule.
4. **Audit.** The audit days can only be replayed by the `audit` stage, which refuses to run before the lock exists, and the `replay` stage refuses audit days outright. The audit therefore evaluates routes that were fixed before any audit-day outcome was computed.
5. **Out-of-sample validation.** The May replay uses the same frozen routes. The Patient rule meets the prespecified criteria if the lower bound of the 95% interval exceeds zero and at least seven of the ten daily adjusted savings are positive. The other urgency profiles provide comparisons.

## 10. Statistical inference

Each decision pairs the selected route with immediate execution on the same historical sequence. Figures 1 and 2 pool orders. Figure 3 uses one paired mean per session, including May 1. The [day bootstrap](../src/optimal_execution/analysis/bootstrap.py) resamples those daily means with replacement 2,000 times. The two April audit sessions allow only a descriptive comparison.

## 11. Integrity checks before analysis

`replay/integrity.py` blocks every evaluation unless lifecycle errors are zero, each decision has every action under every urgency exactly once, all actions of a decision share one arrival, queue quantities are non-negative, fills are bounded by the child size, the accounting identity holds and every cost, utility, completion and markout value is finite.

## 12. Limitations

- Hidden and implied liquidity, iceberg refills, acknowledgement latency and participant identity are not observable in displayed MBO data.
- Shadow orders have no market impact, which is appropriate only for one-lot, low-participation flow.
- Fills are attributed by price level. When resting orders on the opposite side trade at the shadow order's price, the shadow order is credited as filled, because a real order at that price would have been marketable against them.
- The shadow order joins the queue at the arrival timestamp and does not model the delay before a real order is acknowledged.
- The validation sample contains ten sessions in one contract. The Patient interval includes zero in seven of ten leave-one-session-out estimates.
