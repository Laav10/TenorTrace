# Portfolio experiment methodology

## Controls and sizing

The three treatment portfolios share a long-only 63-observation momentum signal on an equal-weight 2/5/10-year synthetic coupon-bond basket. A positive cumulative basket return permits investment; otherwise exposure is zero. There is no leverage or shorting. Uninvested cash earns zero. An unscaled basket ignores the signal and stays fully invested.

Fixed sizing is calibrated once from the RMS return in the initial 504-observation training window: `min(cap, target_vol / sqrt(252 * initial_variance))`. It stays frozen throughout the test. EWMA/GARCH sizing uses `min(cap, target_vol / sqrt(252 * forecast_variance))`. Common target: 4%; cap: 100%. An explicit fixed-exposure override appears in the manifest. Realized risks still differ, so raw-return superiority is not an unqualified improvement.

Specifications were not selected by maximizing the test return. The test has now been inspected; subsequent specification changes are exploratory unless evaluated on new data.

## Curves and cashflows

Official Federal Reserve GSW Svensson parameters quote betas in percent and taus in years. Continuously compounded zero rates and discount factors are:

```text
A(x) = (1 - exp(-x)) / x, A(0) = 1
z(t) = [beta0 + beta1*A(t/tau1)
        + beta2*(A(t/tau1)-exp(-t/tau1))
        + beta3*(A(t/tau2)-exp(-t/tau2))] / 100
D(t) = exp(-z(t) * t)
```

The code uses expm1 and the analytic zero-maturity limit. A test checks the Fed's separately published 2007-01-02 zero yields at 2, 5 and 10 years. Incomplete curves are dropped, never filled.

For maturity M, synthetic cashflows occur at 0.5, 1.0, ..., M years, with face 100. The annual coupon rate makes inception value exactly 100:

`coupon = 2 * (1 - D(M)) / sum(D(payment_times))`.

Unpaid cashflows are discounted at their remaining maturities. Paid coupons/principal are counted separately. Dirty value includes accrued value through remaining cashflow times. This is full cashflow repricing under the chosen curve and schedule, not a duration approximation. It is not Treasury settlement pricing: ACT/365.25 ages and idealized semiannual times replace actual CUSIP payment dates and conventions.

A cohort is replaced at the first observed close of each calendar month. New bonds start at par using that close's curve. The interval return is:

`(ending_dirty_value + cash_paid_during_interval) / starting_dirty_value - 1`.

Carry/roll is the return if the previous curve remained unchanged as the bond aged; curve-move return is the remaining repricing contribution. These components reconcile to the full return. At short coupon maturities the fitted GSW curve is an extrapolation; the fit excludes Treasury bills.

## Timing

For the return ending at close i, inputs end at i-2, trades occur at i-1, and returns accrue to i. Thus `as_of < entry_date < target_date`. There is no same-close signal execution. Calendar gaps are retained.

Training slice: `r[i-window-1 : i-1]`. It excludes both the entry-close return and the target return. GARCH uses the **second** analytical future variance. Gaussian, zero-mean GARCH(1,1) fits percentage returns, then variances are converted to decimal-return-squared units. EWMA's expected future variance is unchanged across the two horizons. Static variance stays at its initial estimate.

Risk multipliers update every fifth observed test date. Between updates the requested exposure remains constant. Sleeve weights are rebalanced equally daily within that exposure, including the resulting trading costs. Optimizer failure stops the run; warning counts are retained.

## Self-financing costs

Costs are basis points of **one-way traded notional**, not yield basis points or per-order fees. All strategies use the same nine cost scenarios: 0, 0.5, 1, 2, 5, 10, 20, 50, 100 bp. Main report: 1 bp.

Previous weights are drifted weights before trading; target weights apply to capital remaining after costs. The cost fraction c solves:

`c = rate * sum(abs((1-c)*target - previous))`.

At a monthly replacement old and new securities differ. Turnover is therefore `sum(previous) + (1-c)*sum(target)`, not the difference of similar-looking weights. Initial test entry and final liquidation are charged once each. Earlier training-period rolls do not incur test fees.

Wealth multiplies by `(1-c)*(1+target_weighted_return)` each interval, followed by final liquidation. Cash is not borrowed to fund fees. Per-date costs and turnover are retained.

Cost break-even is a bracketed total-return crossing against Fixed with the same cost imposed on both. Missing advantages/crossings are reported explicitly. No first-crossing or global monotonic-dominance claim is made.

## Evaluation

Forecast QLIKE is `log(v) + r^2/v`, with both quantities in percentage-return units. Squared realized returns are a noisy variance proxy and contain the mean under the zero-mean assumption. Lower is better on the same observations; QLIKE is not an investment-return percentage.

Portfolio metrics: total return, calendar-time CAGR, standard deviation annualized with sqrt(252), zero-cash Sharpe, drawdown from initial wealth 1, exposure, cap frequency and one-way annual turnover. The unscaled basket is daily rebalanced and monthly rolled, not buy-and-hold. Annualization over irregular observations is an approximation.

Moving-block bootstrap: 1,000 draws, contiguous 20-observation blocks, seed 1729. Paired dates preserve model comparability. Intervals cover GARCH-minus-EWMA mean QLIKE and annualized arithmetic mean net-return differences, not CAGR, Sharpe or alpha. They are conditional on this history and fixed specifications, with no multiple-testing adjustment.

Calendar-year returns preserve the sequence. High-volatility classification uses trailing 60-observation volatility ending at i-2 compared with its expanding historical 80th percentile, also known at the cutoff. Regime summaries report conditional mean/volatility, without chaining disconnected observations into fictional portfolios.

## Scope and vintages

The 2007-2025 snapshot was downloaded later. Historical GSW estimates can change. Past row dates do not prove those exact values were available then. This is a chronological research backtest on revised data, not a point-in-time investment simulation.

No actual security prices, quotes, financing, taxes, market impact or orders are included. Cash earns zero rather than a historical bill rate. Results support a methodological comparison, not tradable alpha.

## Primary references

- https://www.federalreserve.gov/data/nominal-yield-curve.htm
- https://www.federalreserve.gov/pubs/feds/2006/200628/
- https://www.treasurydirect.gov/marketable-securities/treasury-notes/
- https://arch.readthedocs.io/en/latest/univariate/forecasting.html
