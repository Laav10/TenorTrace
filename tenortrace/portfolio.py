"""Matched-signal risk-sizing experiment with delayed execution and turnover costs."""

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.optimize import brentq

from .curves import MATURITIES
from .models import ewma_variance

STRATEGIES = ('Unscaled basket', 'Fixed', 'EWMA', 'GARCH')


@dataclass(frozen=True)
class PortfolioConfig:
    window: int = 504
    test_start: str = '2020-01-01'
    momentum: int = 63
    rebalance: int = 5
    decay: float = 0.94
    target_vol: float = 0.04
    fixed_exposure: float | None = None
    max_exposure: float = 1.0
    cost_bps: float = 1.0
    bootstrap_draws: int = 1000
    block_size: int = 20
    seed: int = 1729

    def validate(self):
        for name in ['window', 'momentum', 'rebalance', 'bootstrap_draws', 'block_size']:
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.window < 40 or self.momentum > self.window:
            raise ValueError('Window must be at least 40 and cover the momentum lookback')
        values = [self.decay, self.target_vol, self.max_exposure, self.cost_bps]
        if not np.isfinite(values).all() or not 0 < self.decay < 1 or self.target_vol <= 0:
            raise ValueError('Invalid finite sizing parameters or decay')
        if not 0 < self.max_exposure <= 1 or not 0 <= self.cost_bps <= 100:
            raise ValueError('Maximum exposure must be in (0,1]; costs must be 0-100 bp')
        if self.fixed_exposure is not None and (not np.isfinite(self.fixed_exposure)
                or not 0 < self.fixed_exposure <= self.max_exposure):
            raise ValueError('Fixed exposure must be positive and not exceed the maximum')
        pd.Timestamp(self.test_start)


def forecast_portfolio(bonds, config=PortfolioConfig()):
    config.validate()
    returns = bonds.basket_return.to_numpy()
    first = int(bonds.index.searchsorted(pd.Timestamp(config.test_start)))
    if first < config.window+1 or first >= len(bonds):
        raise ValueError('Test start needs window+1 preceding returns and at least one test return')
    rows = []
    initial_variance = float(np.mean(returns[first-config.window-1:first-1]**2))
    if initial_variance <= 0:
        raise ValueError('Initial training variance must be positive')
    static_exposure = (min(config.max_exposure,config.target_vol/np.sqrt(252*initial_variance))
                       if config.fixed_exposure is None else config.fixed_exposure)
    past_vol = bonds.basket_return.rolling(60).std().shift(2)
    past_threshold = past_vol.expanding(min_periods=100).quantile(0.8)
    for i in range(first, len(bonds)):
        # Last input ends at i-2; execute at i-1 close; hold through i close.
        history = returns[i-config.window-1:i-1] * 100
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model = arch_model(history, mean='Zero', vol='GARCH', p=1, q=1,
                               dist='normal', rescale=False).fit(disp='off', show_warning=False)
        if model.convergence_flag != 0:
            raise RuntimeError(f'GARCH optimization failed for {bonds.index[i].date()}')
        garch = float(model.forecast(horizon=2, reindex=False).variance.iloc[-1, 1]) / 10000
        ewma = ewma_variance(history, config.decay) / 10000
        if not np.isfinite([garch, ewma]).all() or min(garch, ewma) <= 0:
            raise RuntimeError('Portfolio variance forecast must be finite and positive')
        momentum_return = float(np.prod(1+returns[i-config.momentum-1:i-1])-1)
        row = dict(date=bonds.index[i], as_of=bonds.index[i-2], entry_date=bonds.index[i-1],
                   training_start=bonds.index[i-config.window-1], training_rows=len(history),
                   signal=int(momentum_return > 0), momentum_return=momentum_return,
                   high_vol=bool(past_vol.iloc[i] > past_threshold.iloc[i]),
                   ewma_variance=ewma, garch_variance=garch,
                   static_variance=initial_variance, static_exposure=static_exposure,
                   actual_return=float(returns[i]), warning_count=len(caught),
                   rebalance=(i-first) % config.rebalance == 0)
        row.update(bonds.iloc[i].to_dict())
        rows.append(row)
    result = pd.DataFrame(rows).set_index('date')
    if not ((result.as_of < result.entry_date) & (result.entry_date < result.index)).all():
        raise ValueError('Expected as_of < execution close < realized-return close')
    return result


def desired_exposures(forecasts, config):
    requested = {
        'Unscaled basket': np.ones(len(forecasts)),
        'Fixed': forecasts.signal.to_numpy()*forecasts.static_exposure.to_numpy(),
        'EWMA': forecasts.signal.to_numpy()*np.minimum(config.max_exposure,
            config.target_vol/np.sqrt(252*forecasts.ewma_variance.to_numpy())),
        'GARCH': forecasts.signal.to_numpy()*np.minimum(config.max_exposure,
            config.target_vol/np.sqrt(252*forecasts.garch_variance.to_numpy())),
    }
    for name in ('Fixed', 'EWMA', 'GARCH'):
        values = requested[name].copy()
        for i in range(1, len(values)):
            if not forecasts.rebalance.iloc[i]:
                values[i] = values[i-1]
        requested[name] = values
    return requested


def trade_cost(previous, target, rate, rolled=False):
    """Solve the self-financing post-cost allocation, including both sides of rolls."""
    previous, target = np.asarray(previous, float), np.asarray(target, float)
    if (previous < 0).any() or (target < 0).any() or target.sum() > 1+1e-10 or not 0 <= rate <= 0.01:
        raise ValueError('Only unlevered long-only allocations and 0-100 bp costs are supported')
    def turnover(cost):
        return float(previous.sum()+(1-cost)*target.sum() if rolled
                     else np.abs((1-cost)*target-previous).sum())
    cost = brentq(lambda c: c-rate*turnover(c), 0, 0.1, xtol=1e-14) if rate else 0.0
    return cost, turnover(cost)


def backtest(forecasts, config=PortfolioConfig(), cost_bps=None):
    config.validate()
    cost_bps = config.cost_bps if cost_bps is None else cost_bps
    if not np.isfinite(cost_bps) or not 0 <= cost_bps <= 100:
        raise ValueError('Costs must be finite and between 0 and 100 bp')
    leg_returns = forecasts[[f'bond_{m}y' for m in MATURITIES]].to_numpy(float)
    if len(forecasts) == 0 or not np.isfinite(leg_returns).all() or (leg_returns <= -1).any():
        raise ValueError('Need nonempty finite bond returns above -100%')
    records = []
    for name, exposures in desired_exposures(forecasts, config).items():
        previous = np.zeros(3)
        for i, (date, row) in enumerate(forecasts.iterrows()):
            weights = np.full(3, exposures[i]/3)
            cost, turnover = trade_cost(previous, weights, cost_bps/10000, bool(row.roll_at_entry) and i > 0)
            gross = float(weights @ leg_returns[i])
            factor = (1-cost)*(1+gross)
            previous = weights*(1+leg_returns[i])/(1+gross)
            exit_cost = 0.0
            if i == len(forecasts)-1:
                exit_turnover = float(previous.sum())
                exit_cost = exit_turnover*cost_bps/10000
                factor *= 1-exit_cost
                turnover += exit_turnover
            records.append(dict(date=date, entry_date=row.entry_date, strategy=name, exposure=exposures[i],
                                gross_return=gross, net_return=factor-1, turnover=turnover,
                                entry_cost_fraction=cost, exit_cost_fraction=exit_cost,
                                high_vol=bool(row.high_vol), cost_bps=float(cost_bps)))
    result = pd.DataFrame(records)
    result['wealth'] = result.groupby('strategy', sort=False).net_return.transform(lambda r: (1+r).cumprod())
    return result


def portfolio_metrics(ledger):
    rows = []
    for name, group in ledger.groupby('strategy', sort=False):
        r = group.net_return.to_numpy()
        wealth = np.cumprod(1+r)
        peaks = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
        years = (pd.Timestamp(group.date.iloc[-1])-pd.Timestamp(group.entry_date.iloc[0])).days/365.25
        vol = float(np.std(r, ddof=1)*np.sqrt(252)) if len(r)>1 else 0.0
        rows.append(dict(strategy=name, cost_bps=float(group.cost_bps.iloc[0]), observations=len(r),
                         total_return=float(wealth[-1]-1), cagr=float(wealth[-1]**(1/years)-1),
                         annualized_vol=vol, sharpe_zero_cash=float(np.mean(r)*252/vol) if vol else 0.0,
                         max_drawdown=float(np.min(wealth/peaks-1)),
                         annual_one_way_turnover=float(group.turnover.sum()/years),
                         mean_exposure=float(group.exposure.mean()),
                         cap_fraction=float(np.mean(group.exposure >= 1-1e-10))))
    return pd.DataFrame(rows)


def moving_block_ci(values, draws=1000, block_size=20, seed=1729):
    values = np.asarray(values, float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Bootstrap requires a finite nonempty vector')
    if not 1 <= block_size <= len(values) or draws < 1:
        raise ValueError('Invalid bootstrap draw or block count')
    rng = np.random.default_rng(seed)
    count = int(np.ceil(len(values)/block_size))
    estimates = []
    for _ in range(draws):
        starts = rng.integers(0, len(values)-block_size+1, size=count)
        sampled = (starts[:, None]+np.arange(block_size)).ravel()[:len(values)]
        estimates.append(values[sampled].mean())
    low, high = np.quantile(estimates, [0.025, 0.975])
    return dict(mean=float(values.mean()), ci95_low=float(low), ci95_high=float(high),
                draws=draws, block_size=block_size, seed=seed)


def compare_models(forecasts, ledger, config):
    actual = forecasts.actual_return.to_numpy()*100
    losses = {}
    for name, column in [('Static', 'static_variance'), ('EWMA', 'ewma_variance'), ('GARCH', 'garch_variance')]:
        variance = forecasts[column].to_numpy()*10000
        losses[name] = np.log(variance)+actual**2/variance
    size = min(config.block_size, len(forecasts))
    qlike = moving_block_ci(losses['GARCH']-losses['EWMA'], config.bootstrap_draws, size, config.seed)
    qlike['interpretation'] = 'GARCH minus EWMA QLIKE; negative favors GARCH. Percent-return-squared units.'
    paired = ledger.pivot(index='date', columns='strategy', values='net_return')
    difference = moving_block_ci((paired.GARCH-paired.EWMA).to_numpy()*252,
                                config.bootstrap_draws, size, config.seed)
    difference['interpretation'] = 'GARCH minus EWMA annualized arithmetic mean net return; not a CAGR difference.'
    return dict(qlike_garch_minus_ewma=qlike, return_garch_minus_ewma=difference,
                forecast_qlike={name:float(values.mean()) for name, values in losses.items()})


def cost_break_even(forecasts, config, upper=100):
    def advantage(name, cost):
        metrics = portfolio_metrics(backtest(forecasts, config, cost)).set_index('strategy')
        return float(metrics.loc[name, 'total_return']-metrics.loc['Fixed', 'total_return'])
    results = {}
    for name in ['EWMA', 'GARCH']:
        zero, high = advantage(name, 0), advantage(name, upper)
        root = None
        status = 'No crossing bracketed in the tested interval'
        if zero*high < 0:
            root = float(brentq(lambda c: advantage(name, c), 0, upper, xtol=1e-5))
            status = ('Dynamic advantage disappears at this crossing' if zero > 0
                      else 'Dynamic policy overtakes Fixed at this crossing')
        results[name] = dict(cost_bps=root, upper_bound_bps=upper, status=status,
                             total_return_advantage_at_zero=zero,
                             total_return_advantage_at_upper_bound=high)
    return results
