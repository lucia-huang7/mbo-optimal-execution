# Bond ETF risk, hedge construction and trading costs

The three units of analysis are ETF shares trading against a basket, dollar sensitivity to a one-basis-point shock and inventory remaining between trades. Each requires different evidence. The [factor study](../results/hedge/study.json) uses real daily changes. The conversion from those exposures to contracts and the execution cost coefficients are scenarios.

## ETF pricing and redemption mechanics

Net asset value (NAV) per share is the marked value of assets less liabilities divided by shares outstanding. An intraday indicative value (iNAV or IIV), when disseminated, updates an estimate during trading. Its usefulness depends on the underlying inputs. A refreshed calculation can still contain an old bond valuation. The exchange bid and offer tell the desk what size can trade now. The [SEC discussion of indicative values](https://www.sec.gov/comments/s7-11-15/s71115-26.pdf) describes the distinction. Only end-of-day NAV enters this study.

An authorized participant (AP) can exchange a creation basket and any balancing cash for a block of ETF shares. It can also return a block of shares and receive a redemption basket and any balancing cash. A secondary-market investor can simply trade shares on the exchange.

For a discount, compare the executable **bid** for the redemption basket plus cash with the **ask** for the ETF shares. At a premium, compare the ETF bid with the cost of sourcing the creation basket at its offer. In both directions allow for financing, hedging, fees, settlement risk and the size available at each quote. The AP can decline the trade.

For example, a reported NAV of 100 and an ETF ask of 95 suggest a five-point gap. If the actual redemption basket nets 95.30 per share before 0.45 of other costs, the redemption would lose 0.15 per share. These are illustrative prices. The [2020 observations](../results/hedge/discounts.csv) contain neither executable basket bids nor primary-market fills.

In March 2020 ETF prices could incorporate urgent selling before infrequently traded bonds received fresh marks. Wide cash-bond bid–ask spreads, balance-sheet constraints and differences between the redemption basket and portfolio made arbitrage costly. See the [BIS account of March stress](https://www.bis.org/publications/bulletin-6-recent-distress-corporate-bond-markets-cues-etfs) and [research on fractional baskets](https://www.bis.org/publications/anatomy-bond-etf-arbitrage). The [Fed](https://www.federalreserve.gov/monetarypolicy/bsd-recent-developments-202008.htm) announced its corporate credit facilities on March 23 and expanded eligibility on April 9. The time series alone cannot attribute the reversal in discounts to a single event.

## Cash-flow risk and regression risk

The [bond example](../src/optimal_execution/hedge/attribution.py) uses 1 million USD face value, 12 years to maturity and a 5% annual coupon paid semiannually. It discounts fixed payments on a coupon date. The 2Y, 5Y, 10Y and 30Y continuously compounded zero rates are 4.0%, 4.2%, 4.5% and 4.7%. Interpolation is linear with flat endpoints. The example adds a constant 120 bp spread.

```math
P=\sum_i CF_i e^{-(z(t_i)+s)t_i},\qquad
\frac{\Delta P}{P}\approx -D_r\Delta r-D_s\Delta s+\tfrac12 C(\Delta r+\Delta s)^2.
```

With a parallel bump $h=10^{-4}$ in decimal yield units, DV01 is $(P_{-h}-P_{+h})/2$, duration is DV01 divided by $Ph$, and convexity is $(P_{-h}+P_{+h}-2P)/(Ph^2)$. Bump only the spread for spread duration. Bump one curve node at a time, holding the others fixed, for key-rate DV01. The [CFA Institute overview](https://www.cfainstitute.org/insights/professional-learning/refresher-readings/2026/yield-curve-strategies) discusses key-rate exposures under nonparallel moves.

| Price (USD) | Duration | Spread duration | Convexity | DV01 (USD/bp) | 2Y | 5Y | 10Y | 30Y |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 935,538 | 9.027 | 9.027 | 97.16 | 844.51 | 28.20 | 81.25 | 670.92 | 64.13 |

Rate and spread duration coincide here because either parallel shock enters the same exponent and leaves the cash flows fixed. Optionality and default-sensitive payments would require a richer pricing model. A 50 bp increase gives a first-order price change of approximately −4.51%. Convexity adds about 0.12 percentage points.

### Statistical exposures of LQD and HYG

For each fund, use unadjusted market closes, issuer NAVs and ex-date cash distributions. Compound the gross returns $(P_t+d_t)/P_{t-1}$ across each common observation interval. This avoids counting an ex-dividend drop as a price loss or losing a distribution when the bond market closes on a different calendar. Use changes in constant-maturity yields and ICE BofA option-adjusted spreads in basis points.

Fit an intercept and five slopes per fund on the 249 intervals ending in 2024. LQD uses the investment-grade spread and HYG uses the high-yield spread. With both returns and changes in basis points, the sign convention gives a positive exposure for a fund that loses value when a yield rises.

```math
r_{i,t}^{NAV}=a_i-b_i^\top\Delta y_t-c_i\Delta s_{i,t}+\epsilon_{i,t},
\qquad
r_{i,t}^{residual}=r_{i,t}^{mark}+b_i^\top\Delta y_t+c_i\Delta s_{i,t}.
```

The intercept stays in realized returns. The offset uses only the fitted slopes. At the test stage each mark gets identical offsets. The portfolio resets to the stated dollar weights at each interval. That is a constant-weight attribution convention and assumes no rebalancing cost.

| Fund | 2Y | 5Y | 10Y | 30Y | Sum of rate sensitivities | Own OAS |
|---|---:|---:|---:|---:|---:|---:|
| LQD | 0.068 | 1.424 | 3.932 | 2.874 | 8.298 | 9.706 |
| HYG | 0.562 | 2.405 | 0.575 | −0.620 | 2.922 | 3.026 |

The HYG 30Y coefficient is conditional on the other four drivers. Correlated yield moves can make individual coefficients unstable. Interpreting this negative slope as a short position in long bonds would be unwarranted. The estimates measure historical comovement. A bond-level hedge would require current holdings and cash-flow repricing.

### From exposures to instruments

For the 60/40 portfolio, multiply the fitted rate loadings by the dollar positions and divide by 10,000. The 10Y exposure is 2,589 USD/bp. A stylized cheapest-to-deliver (CTD) bond with 62 USD/bp per contract and conversion factor 0.84 gives futures DV01 of approximately 73.81 USD/bp. Rounding to 35 short contracts leaves about 5.70 USD/bp. The [CME Treasury futures guide](https://www.cmegroup.com/content/dam/cmegroup/markets/interest-rates/files/understanding-treasury-futures.pdf) explains the CTD approximation. Real instruments load on multiple nodes and can switch deliverables.

For credit, a protection buyer generally benefits from spread widening. With a first-order risky duration $D$, the assumed gain per basis point of widening is $N D / 10,000$. Using 4.5 years for CDX IG and 4.0 for CDX HY gives the illustrative notionals in the README. This conversion assumes a one-for-one spread response. If the cash spread typically moves by $\beta$ bp per bp of CDX movement, multiply the cash CS01 target by $\beta$ before sizing protection. The [CDX index rules](https://www.spglobal.com/spdji/en/documents/methodologies/sp-cdx-hy-ig-index-rules.pdf) describe the reference entities and rolls. The study has no historical CDX quotes, risky annuities or futures settlements. Cash–CDS basis, roll, index price conventions, hedge carry and realized transaction costs remain unmeasured.

### Decomposition of residual returns

For a fixed offset $H$, $(r^{close}+H)-(r^{NAV}+H)=r^{close}-r^{NAV}$. The gap between the marks remains even when the model exactly offsets a given factor shock. The variance difference also depends on covariance between that gap and the hedged NAV return.

| Sample | Intervals | Close volatility, raw / rates / both (bp) | NAV volatility, raw / rates / both (bp) |
|---|---:|---:|---:|
| Jan 2 – May 14, 2025 | 91 | 47.56 / 44.77 / 34.85 | 35.73 / 30.79 / 15.70 |
| Apr 1 – May 14 | 31 | 70.03 / 72.41 / 57.92 | 47.67 / 46.78 / 23.74 |
| Full sample except Apr 9 | 90 | 42.51 / 34.97 / 21.67 | 35.58 / 28.78 / 11.70 |

Volatility is the sample standard deviation per matched interval. Variance reduction equals one minus residual variance divided by unhedged variance. During the later window the rates-only offset increased close volatility. Rates and credit can partly offset each other before hedging. The removal of April 9 is an ex-post diagnostic. The [interactive page](desk.html) recomputes $\sqrt{w^\top\Sigma w}$ using the test covariance of fund marks and offsets. It illustrates sensitivity, including the effect of scaling the credit leg. Choosing a new optimum on that curve would reuse the evaluation data.

## Six-leg execution model

The [scheduler](../src/optimal_execution/hedge/execution.py) follows the cost–variance trade-off of [Almgren and Chriss](https://static1.squarespace.com/static/5df018ec4c9d61288094246c/t/5e39db229a16b072d97fce9b/1580849954431/Optimal%2BExecution%2Bof%2BPortfolio%2BTransaction%2B_%2BAlmgren%26Chriss%2B1999.pdf). Each hedge leg has unit initial inventory in fractions of its target. A trade $u_t$ leaves $x_t=\mathbf{1}-\sum_{j\le t}u_j$ outstanding. Let $B$ be the diagonal matrix of the six dollar sensitivities and $\Sigma$ their factor-change covariance in bp squared estimated in 2024. The one-bucket dollar covariance is $R=B\Sigma B^\top(5/390)$, which assumes independent increments and constant intraday variance.

```math
\min_{u_t\ge0,\;x_{12}=0}
\sum_{t=1}^{12}\left[u_t^\top H_t u_t + \frac{\gamma}{2}x_t^\top R x_t\right].
```

The [parameters](../configs/hedge.yaml) set $\gamma=0.00005$ per dollar. Diagonal $H_t$ gives quadratic temporary cost. The risk covariance couples the legs. There is no fitted cross-impact or permanent-impact term. The solver allows continuous fractions, including for futures. It solves the initial horizon at ordinary costs. At minute 20 the revised schedule locks the executed trades and solves the remainder assuming a known 15-minute disruption. All policies are evaluated on that same shocked cost path.

| Policy | Temporary cost (USD) | Exposure SD (USD) | Cost + weighted variance |
|---|---:|---:|---:|
| TWAP | 304.79 | 6,775 | 1,452.32 |
| Separate schedules, diagonal risk during planning | 396.97 | 3,395 | 685.05 |
| Joint schedule, fixed at inception | 455.56 | 2,847 | 658.16 |
| Joint schedule, replan at minute 20 | 382.97 | 2,961 | 602.12 |

TWAP has the lowest assumed cost here. Its larger exposure drives up the objective. This example replans once on a specified event. The separate [ES controller](control.md) replans every 250 ms using realized fills, queue conditions and remaining inventory. Daily ETF data cannot validate the ES fill model or calibrate microsecond credit execution.

## Order size and impact

The size sensitivity uses $I=Y\sigma\sqrt{Q/V}$ as a scenario for peak response. Here $Q$ is trade notional, $V$ is 2024 average daily close times shares traded and $\sigma$ is 2024 volatility of distribution-adjusted exchange returns on matched intervals. At $Y=1$ the estimated magnitudes in basis points are

| ETF | 100,000 USD | 1 million USD | 10 million USD |
|---|---:|---:|---:|
| LQD | 0.27 | 0.84 | 2.66 |
| HYG | 0.17 | 0.54 | 1.70 |

The [sensitivity grid](../results/hedge/study.json) also uses 0.5 and 1.5. The coefficient and exponent are assumed. A peak response is different from average implementation shortfall. Splitting a parent into children and summing independent square-root estimates would ignore the response path. [Zarinelli et al.](https://arxiv.org/abs/1412.2152) discuss participation, duration and alternative functional forms. No square-root term is added to the quadratic schedule cost.

## Data and reproduction

Run in a fresh checkout with Python 3.12 and `curl`. The source downloader caches files in `data/etf/`, skips existing files and never needs broker access.

```bash
uv pip install -e ".[dev,hedge,control-plots]"
python -m optimal_execution.hedge --verify
python -m optimal_execution.hedge --download
python -m optimal_execution.control.figures
```

- [LQD](https://www.ishares.com/us/products/239566/ishares-iboxx-investment-grade-corporate-bond-etf) and [HYG](https://www.ishares.com/us/products/239565/ishares-iboxx-high-yield-corporate-bond-etf) supply the historical NAV and ex-distribution worksheets. Save the issuer Excel XML as `TICKER.issuer.xml`.
- The [historical stock and ETF archive](https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset) supplies March 2020 unadjusted closes (`TICKER.2020.csv`). Use `Close` to compare with the same day’s NAV. Adjusted close would introduce dividend effects into the price gap.
- Stock Analysis supplies [LQD](https://stockanalysis.com/etf/lqd/history/) and [HYG](https://stockanalysis.com/etf/hyg/history/) daily raw closes and volume for the regression period. `TICKER.market.json` contains `data` records with `t`, `c` and `v`.
- Treasury constant-maturity series from the Federal Reserve via FRED cover [2Y](https://fred.stlouisfed.org/series/DGS2), [5Y](https://fred.stlouisfed.org/series/DGS5), [10Y](https://fred.stlouisfed.org/series/DGS10) and [30Y](https://fred.stlouisfed.org/series/DGS30). ICE Data Indices supplies [corporate OAS](https://fred.stlouisfed.org/series/BAMLC0A0CM) and [high-yield OAS](https://fred.stlouisfed.org/series/BAMLH0A0HYM2) via FRED. The CSV filenames are the series IDs. Some histories roll forward. Reruns need coverage from late December 2023 through May 14, 2025.

The [source reader](../src/optimal_execution/hedge/sources.py) lists the endpoints and schemas. Existing local files can be used without `--download`. The [manifest](../results/hedge/manifest.json) records input and output hashes. Vendor changes to data outside the experiment can change file hashes. The offline verifier checks the public aggregate files and the embedded dashboard data. Re-estimation requires source observations.
