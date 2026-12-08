# Methodology

## Research questions

1. Does a fixed ARIMA mean-change model improve on forecasting no change in Treasury yields?
2. How do zero-mean GARCH and EWMA conditional-variance forecasts compare on the same future observations?

These are separate questions. No investable strategy or portfolio return is inferred from either comparison.

## Data preparation

The bundled CSV contains DGS2, DGS5 and DGS10 yields from FRED for 2022-01-03 through 2025-12-31. Values are in percent per annum. Validation rejects duplicate/missing dates, invalid numeric strings and infinite values. Dates are sorted. Incomplete dates are dropped jointly across all three series; holidays are not filled.

For yield `y[t]`, the observed change is `x[t] = 100 * (y[t] - y[t-1])`. Thus 4.00 to 4.10 percent is a +10 basis-point change. This is a yield change, not a bond return.

Calendar gaps are recorded. The horizon is one retained observation ahead, which can span a weekend or holiday.

## Chronological evaluation

Let `N` be the number of yield-change observations. Target indices begin at `N - test_size`. For each target `i`, the model fits observations `[i-window, i)`, excluding the target. The training cutoff must precede the target date.

The default window is 504 observations. The final 252 observations define the test interval, and the step is 5. This gives 51 evaluated dates per maturity and 153 maturity/date cases. Models are re-estimated at every selected origin. No random split or outer-test order selection is used.

## Models

### ARIMA mean forecast

Statsmodels fits ARIMA(1,0,0), with a constant, to yield changes in basis points. The one-step forecast is compared with zero change. This is an autoregressive specification for changes; there is no additional hidden differencing of yield levels.

### GARCH conditional variance

The arch package fits Gaussian, zero-mean GARCH(1,1):

```text
x[t] = sigma[t] * z[t]
variance[t+1] = omega + alpha * x[t]^2 + beta * variance[t]
```

The zero-mean assumption is explicit. This is separate from the ARIMA mean model, rather than a model of ARIMA residuals. Optimizer convergence and positive, finite forecast variance are checked.

### EWMA baseline

Initial variance is the mean squared value of the first 20 training changes. Subsequent training changes update `variance_next = decay * variance + (1 - decay) * change^2`. Default decay is 0.94. Initialization and updates use training data only.

## Scores

Mean forecasts use MAE and RMSE in basis points. Variance forecasts use the Gaussian QLIKE kernel `log(forecast_variance) + observed_change^2 / forecast_variance` and RMSE against squared changes, in basis points squared.

Lower QLIKE is better on the same observations and scale. Daily squared changes are a noisy proxy for conditional variance. QLIKE values should not be compared across different unit scales or converted into a financial-return improvement percentage.

Scoring rejects missing/non-finite predictions, duplicate maturity/date cases, non-positive variances and invalid training cutoffs. Reports require matching target dates across all maturities.

## Reproducibility and scope

Reports record configuration, package/library versions, input checksum, provenance, quality counts and warning counts. A bundled snapshot supports offline reproduction after dependency installation. Checksums detect changes relative to recorded bytes; they do not independently authenticate the upstream publisher.

The historical download is not a vintage database. No portfolio weights, bond cashflows, carry, financing or transaction costs are modelled. Results are descriptive, without a formal forecast-superiority test. Observed findings are reported even when a simple baseline performs better.

## References

- https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html
- https://arch.readthedocs.io/en/latest/univariate/univariate_volatility_modeling.html
- https://arch.readthedocs.io/en/latest/univariate/forecasting.html
