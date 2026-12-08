# Testing and reproducibility

## Local checks

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
tenortrace validate
tenortrace run
tenortrace portfolio
```

The unit suite is offline. Fetch tests replace the network with controlled responses.

| Area | Checks |
| --- | --- |
| Data | Required columns, malformed dates, duplicates, numeric corruption, missing-data policy, hashes |
| Pricing | Independently published Fed zero yields, par bond value, flat-curve carry, coupon cashflows |
| Attribution | Carry/roll plus curve movement reconciles to full synthetic total return |
| Chronology | Future curves do not change earlier returns; entry-close return does not affect the decision |
| Forecast timing | Training ends before execution; second-horizon GARCH variance is selected |
| Trading costs | Independent self-financing equations, both sides of monthly replacement, final liquidation |
| Portfolio | Shared signal, exposure caps, risk-update frequency, wealth and initial-wealth drawdown |
| Evaluation | Known scores, bootstrap pairing/reproducibility, separate economic and forecast comparisons |
| Integration | Offline reports, complete manifests, installed snapshots, CLI errors |

## Installed-package check

```bash
python -m pip wheel . --no-deps --wheel-dir dist
python -m pip install --force-reinstall --no-deps dist/*.whl
```

From another directory, execute all three commands: `tenortrace validate`, `tenortrace run --output /path/to/forecast-report`, `tenortrace portfolio --output /path/to/portfolio-report`. This verifies that the CLI and data do not depend on the checkout's working directory.

The full portfolio run exercises real GARCH fits across all 1,500 targets. Small timing tests mock the estimator to isolate horizon/index handling; the end-to-end run independently validates actual estimation. No optimizer fallback is allowed.

## CI

GitHub Actions is configured for Python 3.11 and 3.12: tests, installed-wheel checks and both full research workflows. Remote status only exists after pushing. Local Python 3.12 verification does not establish a passing remote matrix.

## Comparing runs

Use identical snapshot hashes, configurations and dependency versions. Forecast, ledger and metric CSVs should agree numerically. Manifests expose assumptions and package versions. Failed fits stop the experiment rather than silently producing baseline forecasts.

See verification.json for the actual local release checks.
