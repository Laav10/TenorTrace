"""Artifacts for the matched-signal fixed-income experiment."""

import hashlib
import importlib.metadata
import json
from dataclasses import asdict
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import __version__
from .curves import build_bond_returns, load_curves
from .data import verify_provenance
from .portfolio import (PortfolioConfig, backtest, compare_models, cost_break_even,
                        forecast_portfolio, portfolio_metrics)

COST_GRID = (0, 0.5, 1, 2, 5, 10, 20, 50, 100)


def write_portfolio_report(input_path, output, config=PortfolioConfig()):
    config.validate()
    curves, quality = load_curves(input_path)
    bonds = build_bond_returns(curves)
    forecasts = forecast_portfolio(bonds, config)
    ledger = backtest(forecasts, config)
    metrics = portfolio_metrics(ledger)
    sensitivity = pd.concat([portfolio_metrics(backtest(forecasts, config, cost))
                             for cost in COST_GRID], ignore_index=True)
    comparison = compare_models(forecasts, ledger, config)
    break_even = cost_break_even(forecasts, config)
    regimes = []
    for (name, high), group in ledger.groupby(['strategy', 'high_vol'], sort=False):
        regimes.append(dict(strategy=name, regime='High trailing volatility' if high else 'Other',
                            observations=len(group), mean_daily_return=group.net_return.mean(),
                            annualized_arithmetic_mean=group.net_return.mean()*252,
                            annualized_vol=group.net_return.std(ddof=1)*np.sqrt(252)))
    regimes = pd.DataFrame(regimes)
    by_year = ledger.assign(year=pd.to_datetime(ledger.date).dt.year).groupby(
        ['strategy', 'year'], sort=False).net_return.agg(lambda r: np.prod(1+r)-1).reset_index(name='net_return')
    manifest = dict(tenortrace_version=__version__, experiment='Does forecast quality translate into portfolio value?',
                    config=asdict(config), quality=quality, provenance=verify_provenance(input_path),
                    input_sha256=hashlib.sha256(Path(input_path).read_bytes()).hexdigest(),
                    versions={name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','arch']},
                    test_start=str(forecasts.index[0].date()), test_end=str(forecasts.index[-1].date()),
                    out_of_sample_dates=len(forecasts), forecast_horizon_observations=2,
                    execution_delay_closes=1, strategies=4, matched_signal_treatments=3,
                    calibrated_fixed_exposure=float(forecasts.static_exposure.iloc[0]),
                    cost_scenarios_bps=list(COST_GRID), warning_count=int(forecasts.warning_count.sum()),
                    bootstrap=comparison, cost_break_even_vs_fixed=break_even,
                    scope='Synthetic monthly-rolled coupon-bond research; historical revised fitted curves, not live trading or realized security returns.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    bonds.to_csv(output/'bond_returns.csv', index_label='date')
    forecasts.to_csv(output/'portfolio_forecasts.csv', index_label='date')
    ledger.to_csv(output/'portfolio_ledger.csv', index=False)
    metrics.to_csv(output/'portfolio_metrics.csv', index=False)
    sensitivity.to_csv(output/'cost_sensitivity.csv', index=False)
    regimes.to_csv(output/'regime_metrics.csv', index=False)
    by_year.to_csv(output/'yearly_returns.csv', index=False)
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    _plot(ledger, sensitivity, output)
    limitations = (
        'Hypothetical 2-, 5- and 10-year coupon bonds repriced from fitted GSW zero curves. '
        'Semiannual coupons, ACT/365.25 ages and monthly rolls are research conventions, not CUSIP settlement pricing. '
        'All curves are from a later historical download; this is not a point-in-time vintage backtest. '
        'Decisions end one observed close before execution; GARCH forecasts the second future observation. '
        'The same configured momentum signal is used for Fixed, EWMA and GARCH; only exposure sizing differs. '
        'Fixed sizing is calibrated once from initial training volatility and the common target, then frozen; '
        'an explicit fixed-exposure override is available. Dynamic sizing uses the same configured target and cap. '
        'Realized exposures and risks still differ, so returns alone do not establish superiority. '
        'Risk multipliers update every five observations; equal-weight sleeve trades and monthly rolls are charged. '
        'Cash earns zero; there is no leverage, financing, taxes, market impact, execution slippage beyond the cost assumption, '
        'or live fill model. The unscaled basket is a daily-rebalanced, monthly-rolled benchmark, not buy-and-hold. '
        'Net returns include entry, daily rebalancing, both sides of monthly rolls and final liquidation costs. '
        'Bootstrap intervals are descriptive, conditional on this history and these fixed choices; no multiple-testing adjustment '
        'or independent replication is claimed. Do not interpret a negative QLIKE difference as investment alpha.')
    table = metrics.copy()
    for col in ['total_return', 'cagr', 'annualized_vol', 'max_drawdown', 'mean_exposure', 'cap_fraction']:
        table[col] = table[col].map(lambda x:f'{x:.2%}')
    table = table.rename(columns={'sharpe_zero_cash':'Sharpe (cash = 0)', 'annual_one_way_turnover':'One-way turnover / year'})
    body = '<h1>TenorTrace: From volatility forecasts to portfolio outcomes</h1>'
    body += '<p class="question">Does better volatility forecasting improve the same bond strategy after trading costs?</p>'
    body += f'<p>{len(forecasts):,} out-of-sample dates, {manifest["test_start"]} through {manifest["test_end"]}. '
    body += f'Four portfolios; three matched-signal sizing treatments; {len(COST_GRID)} cost scenarios.</p>'
    body += '<h2>Portfolio outcomes</h2><p>Base case: '+str(config.cost_bps)+' bp per unit of one-way traded notional. Higher return with higher exposure is not automatically better.</p>'
    body += table.to_html(index=False, float_format=lambda x:f'{x:.3f}', escape=True)
    body += '<img src="portfolio.png" alt="Cumulative net wealth and drawdowns including the initial unit of wealth">'
    body += '<h2>Forecast accuracy versus economic value</h2><pre>'+escape(json.dumps(comparison,indent=2))+'</pre>'
    body += '<h2>Transaction-cost sensitivity</h2><img src="costs.png" alt="Portfolio total returns at nine assumed transaction costs">'
    body += '<p>Break-even compares each dynamic strategy with Fixed at the same assumed cost. A missing crossing is reported explicitly.</p><pre>'+escape(json.dumps(break_even,indent=2))+'</pre>'
    body += '<h2>Calendar-year net returns</h2>'+by_year.pivot(index='year',columns='strategy',values='net_return').to_html(float_format=lambda x:f'{x:.2%}')
    body += '<h2>Trailing-volatility breakdown</h2><p>Regimes use past information only; disconnected observations are not treated as a tradable subperiod portfolio.</p>'+regimes.to_html(index=False,float_format=lambda x:f'{x:.5f}')
    body += '<h2>Assumptions and limitations</h2><p>'+escape(limitations)+'</p>'
    body += '<h2>Reproduction manifest</h2><pre>'+escape(json.dumps(manifest,indent=2))+'</pre>'
    html = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TenorTrace portfolio experiment</title><style>body{font:16px system-ui;max-width:1180px;margin:36px auto;padding:0 20px;color:#152b44}h1{max-width:850px}.question{font-size:21px}p{line-height:1.65}table{border-collapse:collapse;font-size:13px;display:block;overflow-x:auto}td,th{border:1px solid #d2dce8;padding:9px;text-align:right}th{background:#edf3fa}img{max-width:100%}pre{background:#f2f5f9;padding:18px;white-space:pre-wrap}</style></head><body>'+body+'</body></html>'
    (output/'index.html').write_text(html)
    _findings(metrics, manifest, output)
    return manifest


def _plot(ledger, sensitivity, output):
    fig, axes = plt.subplots(2,1,figsize=(11,8),sharex=True)
    for name, group in ledger.groupby('strategy',sort=False):
        dates = pd.to_datetime(group.date)
        dates = pd.DatetimeIndex([pd.Timestamp(group.entry_date.iloc[0]), *dates])
        wealth = np.r_[1, group.wealth.to_numpy()]
        axes[0].plot(dates,wealth,label=name)
        axes[1].plot(dates,wealth/np.maximum.accumulate(wealth)-1,label=name)
    axes[0].set_ylabel('Net wealth, initial = 1')
    axes[1].set_ylabel('Drawdown')
    for ax in axes:
        ax.grid(alpha=.2)
    axes[0].legend(ncol=4)
    fig.suptitle('Same signal, different risk sizing: synthetic coupon-bond portfolios')
    fig.tight_layout()
    fig.savefig(output/'portfolio.png',dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(12,4.7))
    for ax, limit, title in zip(axes,[10,100],['0-10 bp detail','0-100 bp stress range']):
        for name, group in sensitivity.groupby('strategy',sort=False):
            group = group[group.cost_bps <= limit]
            ax.plot(group.cost_bps,group.total_return*100,marker='o',label=name)
        ax.set(xlabel='One-way trading cost (bp)',ylabel='Total net return (%)',title=title)
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=9)
    fig.suptitle('Cost sensitivity; identical rates applied to every strategy')
    fig.tight_layout()
    fig.savefig(output/'costs.png',dpi=150)
    plt.close(fig)


def _findings(metrics, manifest, output):
    comparison = manifest['bootstrap']
    winner = min(comparison['forecast_qlike'], key=comparison['forecast_qlike'].get)
    lines = ['# Observed portfolio findings', '',
             f"Evaluated {manifest['out_of_sample_dates']:,} dates from {manifest['test_start']} through {manifest['test_end']}.", '',
             f"{winner} had lower average two-observation-ahead QLIKE in this sample.", '',
             '| Strategy | CAGR | Annualized volatility | Max drawdown | One-way turnover/year |',
             '| --- | --- | --- | --- | --- |']
    for row in metrics.itertuples():
        lines.append(f'| {row.strategy} | {row.cagr:.2%} | {row.annualized_vol:.2%} | {row.max_drawdown:.2%} | {row.annual_one_way_turnover:.2f}x |')
    lines += ['', '## What the experiment can establish', '',
              'The measured forecast losses and portfolio outcomes differ. Check the paired bootstrap intervals in manifest.json before interpreting model differences. Results do not establish live tradability or statistically robust alpha.', '',
              'All portfolios use the same synthetic bond-return series. Fixed, EWMA and GARCH use the same momentum signal and execution delay, with different exposure sizes. The unscaled basket ignores the signal.', '',
              f"Fixed active exposure was {manifest['calibrated_fixed_exposure']:.2%}, calibrated using initial training data only (unless explicitly overridden). All sizing policies share the same risk target and exposure cap; realized risks still differ. Compare volatility, exposure and drawdown alongside returns.", '',
              'Costs include monthly bond replacement, drift rebalancing and final liquidation. Cash earns zero. Curves are revised historical estimates. See docs/PORTFOLIO_METHODOLOGY.md for the full assumptions.', '']
    (output/'FINDINGS.md').write_text('\n'.join(lines))
