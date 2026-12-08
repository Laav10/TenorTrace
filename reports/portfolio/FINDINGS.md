# Observed portfolio findings

Evaluated 1,500 dates from 2020-01-02 through 2025-12-31.

EWMA had lower average two-observation-ahead QLIKE in this sample.

| Strategy | CAGR | Annualized volatility | Max drawdown | One-way turnover/year |
| --- | --- | --- | --- | --- |
| Unscaled basket | 0.88% | 4.82% | -15.91% | 24.63x |
| Fixed | 1.63% | 3.37% | -5.89% | 16.15x |
| EWMA | 1.47% | 2.64% | -4.90% | 14.92x |
| GARCH | 1.49% | 2.56% | -4.27% | 14.08x |

## What the experiment can establish

The measured forecast losses and portfolio outcomes differ. Check the paired bootstrap intervals in manifest.json before interpreting model differences. Results do not establish live tradability or statistically robust alpha.

All portfolios use the same synthetic bond-return series. Fixed, EWMA and GARCH use the same momentum signal and execution delay, with different exposure sizes. The unscaled basket ignores the signal.

Fixed active exposure was 100.00%, calibrated using initial training data only (unless explicitly overridden). All sizing policies share the same risk target and exposure cap; realized risks still differ. Compare volatility, exposure and drawdown alongside returns.

Costs include monthly bond replacement, drift rebalancing and final liquidation. Cash earns zero. Curves are revised historical estimates. See docs/PORTFOLIO_METHODOLOGY.md for the full assumptions.
