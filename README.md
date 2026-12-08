# TenorTrace

**Does better volatility forecasting produce a better bond portfolio after trading costs?**

TenorTrace connects forecast evaluation to portfolio outcomes. It prices hypothetical Treasury coupon bonds from Federal Reserve zero curves and compares three exposure-sizing policies using exactly the same momentum signal. Reports separate statistical accuracy from returns, drawdown, turnover and cost sensitivity.

This is an implemented research experiment, not a live trading platform or a claim of investment alpha. The methods are established; the contribution is a reproducible, auditable comparison.

![Portfolio outcomes](reports/portfolio/portfolio.png)

## Experiment

| Component | Specification |
| --- | --- |
| Source | Official Federal Reserve GSW nominal Treasury curve parameters |
| Snapshot | 4,754 complete curve dates, 2007-2025; 204 incomplete rows dropped |
| Assets | Hypothetical 2-, 5- and 10-year semiannual coupon bonds |
| Pricing | Full discounted-cashflow repricing, bond aging and monthly replacement |
| Test | 1,500 observations, January 2020 through December 2025 |
| Shared signal | Trailing 63-observation equal-weight basket return greater than zero |
| Fixed sizing | Calibrated once on the initial 504-observation training window |
| Dynamic sizing | EWMA or Gaussian GARCH(1,1), 4% annual risk target, 100% exposure cap |
| Execution | One observed close after the information cutoff; two-observation-ahead forecasts |
| Costs | Nine scenarios, 0-100 bp of one-way traded notional |
| Uncertainty | Paired moving-block bootstrap, 1,000 draws, 20-observation blocks |

An always-invested equal-weight basket supplies a fourth benchmark. Fixed, EWMA and GARCH share the same signal, risk target, cap, execution delay and return series. Only sizing differs. Realized exposure and volatility can still differ, so raw returns alone do not establish superiority.

## Run locally

Python 3.11 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
tenortrace portfolio
```

On Windows, activate with `.venv\Scripts\Activate.ps1`. Open `reports/portfolio/index.html`. The default experiment runs offline using the bundled checksummed snapshot. Installation requires access to the package index. A run fits 1,500 GARCH models and evaluates the cost scenarios; runtime depends on the machine.

The installed command and bundled data work outside the checkout. `python -m tenortrace` provides the same interface.

### Configure

```bash
tenortrace portfolio --window 504 --test-start 2020-01-01 --momentum 63 \
  --rebalance 5 --target-vol 0.04 --cost-bps 1 --output reports/local-study
```

Risk multipliers update every five observations. Equal-weight sleeve rebalancing is charged daily; monthly replacements incur costs on both outgoing and incoming bonds. Costs also include initial entry and final liquidation. Cash earns zero; leverage is prohibited.

`--fixed-exposure 0.5` explicitly overrides initial-training calibration. Other options: `--decay`, `--max-exposure`, `--bootstrap-draws`, `--input`. Different settings define a different experiment, not a reason to select the best historical outcome.

### Refresh curves

```bash
tenortrace fetch-curves --start 2007-01-01 --end 2025-12-31 --output data/gsw_curves.csv
tenortrace portfolio --input data/gsw_curves.csv --output reports/refreshed
```

The download records its official URL, raw-response hash, filtered CSV hash, date range and timestamp. It retains six curve parameters. Historical estimates may be revised; later downloads need not reproduce the snapshot.

## Results

The committed [findings](reports/portfolio/FINDINGS.md) and [report](reports/portfolio/index.html) contain the actual run. Read forecast QLIKE, portfolio performance, exposure, costs and confidence intervals together. Forecast accuracy need not translate into portfolio value; a small point-estimate advantage is not proof of superiority.

| Output | Purpose |
| --- | --- |
| `bond_returns.csv` | Synthetic returns, carry/roll and curve-move decomposition |
| `portfolio_forecasts.csv` | Cutoffs, execution dates, signals and variance forecasts |
| `portfolio_ledger.csv` | Exposures, returns, entry/exit fees, traded notional and wealth |
| `portfolio_metrics.csv` | CAGR, volatility, zero-cash Sharpe, drawdown and turnover |
| `cost_sensitivity.csv` | Four portfolios across nine cost assumptions |
| `yearly_returns.csv`, `regime_metrics.csv` | Calendar-year and past-volatility breakdowns |
| `manifest.json` | Configuration, hashes, versions, warnings and bootstrap intervals |
| `index.html`, PNGs, `FINDINGS.md` | Readable results and interpretation |

Keep the HTML beside its PNGs. CSVs remain usable independently.

## Tests and CI

```bash
python -m unittest discover -s tests -v
```

Tests check published zero yields, par pricing, coupon cashflows, carry, future-data exclusion, execution lag, GARCH horizon selection, self-financing trading costs, both sides of monthly rolls, final liquidation and reports. Original forecasting tests remain included.

GitHub Actions is configured for Python 3.11 and 3.12: tests, wheel installation, and both workflows outside the checkout. Remote CI results only exist after pushing.

## Earlier yield-change benchmark

```bash
tenortrace validate
tenortrace run
```

The original ARIMA/GARCH experiment uses a separate FRED DGS2/DGS5/DGS10 snapshot and 153 maturity/date cases. Its scores are not numerically comparable to portfolio-return scores. See [original methodology](docs/METHODOLOGY.md).

## Limitations

- Hypothetical bonds and fitted off-the-run curves; no actual-security or CUSIP-level returns.
- ACT/365.25 ages, idealized semiannual payments and monthly rolls are research conventions.
- Revised historical curves are not point-in-time release vintages. GSW excludes Treasury bills; short coupon discounting extrapolates the fitted curve.
- No transaction quotes, taxes, financing, market impact or live execution. Per-notional trading costs are assumptions.
- Cash earns zero. Sharpe uses that convention, not historical Treasury-bill returns.
- The exposure cap means the 4% risk target is not guaranteed to be achieved.
- The test has now been inspected. Subsequent model changes are exploratory unless evaluated on new data.

Read [portfolio methodology](docs/PORTFOLIO_METHODOLOGY.md), [testing](docs/TESTING.md) and [research context](docs/RESEARCH_CONTEXT.md).

## Sources and license

- https://www.federalreserve.gov/data/nominal-yield-curve.htm
- https://www.federalreserve.gov/pubs/feds/2006/200628/
- https://www.treasurydirect.gov/marketable-securities/treasury-notes/
- https://arch.readthedocs.io/en/latest/univariate/forecasting.html

Software is MIT licensed. Data attribution and applicable source terms remain separate.
