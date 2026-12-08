# TenorTrace: observed findings

Research snapshot: 8 December 2026. This is a fixed, descriptive evaluation, not an investment-performance claim.

## Experiment

- Three Treasury maturities: 2, 5 and 10 years.
- 998 complete yield dates after dropping 45 incomplete dates from 1,043 source rows.
- Each fit uses 504 preceding yield-change observations.
- The final 252 observations define the test interval; every fifth target is evaluated.
- 51 target dates per maturity, 153 maturity/date cases.
- 16 local tests passed; the benchmark reported zero optimizer warnings.

## Variance forecasting

QLIKE kernel on the same dates and basis-point units; lower is better.

| Maturity | EWMA | GARCH(1,1) | Lower loss in this sample |
| --- | ---: | ---: | --- |
| DGS2 | 4.3117 | 4.5078 | EWMA |
| DGS5 | 4.4090 | 4.5893 | EWMA |
| DGS10 | 4.1023 | 4.1877 | EWMA |

EWMA had lower QLIKE than GARCH at all three maturities. No significance test was performed, and no general superiority is claimed.

## Mean-change forecasting

| Maturity | Zero-change RMSE (bp) | ARIMA RMSE (bp) |
| --- | ---: | ---: |
| DGS2 | 5.7446 | 5.7120 |
| DGS5 | 5.9376 | 5.9474 |
| DGS10 | 4.8990 | 4.9220 |

ARIMA did not consistently beat the zero-change baseline. The model does not show a consistent improvement across maturities in this fixed evaluation.

## Reproduce

```bash
python -m unittest discover -s tests -v
python -m tenortrace run --window 504 --test-size 252 --step 5
```

Saved outputs include predictions, metrics, configuration, data-quality counts, input hash and dependency versions. No portfolio returns or alpha are calculated.
