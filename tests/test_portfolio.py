import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from tenortrace.cli import main
from tenortrace.curves import (MATURITIES, PARAMETERS, bond_value, build_bond_returns,
                            bundled_curves, clean_curves, load_curves, par_coupon, zero_rates)
from tenortrace.data import verify_provenance
from tenortrace.portfolio import (PortfolioConfig, backtest, compare_models, desired_exposures,
                               cost_break_even, forecast_portfolio, moving_block_ci, portfolio_metrics, trade_cost)
from tenortrace.portfolio_report import write_portfolio_report


def sample_curves(count=110):
    dates = pd.bdate_range('2022-01-03', periods=count)
    x = np.arange(count)
    return pd.DataFrame({'BETA0':4+0.25*np.sin(x/4), 'BETA1':-0.1,
                         'BETA2':0.2, 'BETA3':0.1, 'TAU1':1.5, 'TAU2':3.0},index=dates)


def fake_fit(history, **kwargs):
    values = np.array([0.01, 0.04])
    model = SimpleNamespace(convergence_flag=0)
    model.forecast = lambda **kwargs: SimpleNamespace(variance=pd.DataFrame([values]))
    return SimpleNamespace(fit=lambda **kwargs:model)


def sample_forecasts(count=10):
    curves = sample_curves(80+count)
    bonds = build_bond_returns(curves)
    config = PortfolioConfig(window=40,momentum=5,test_start=str(bonds.index[-count].date()),
                             bootstrap_draws=30,block_size=3,fixed_exposure=.5)
    with patch('tenortrace.portfolio.arch_model',side_effect=fake_fit):
        forecasts = forecast_portfolio(bonds,config)
    return forecasts, config


class CurvePricingTests(unittest.TestCase):
    def test_snapshot_provenance_and_known_published_yields(self):
        curves, quality = load_curves(bundled_curves())
        self.assertEqual(verify_provenance(bundled_curves())['status'],'verified')
        self.assertEqual(quality['complete_rows'],4754)
        observed = zero_rates(curves.loc['2007-01-02'].to_numpy(),np.array([2,5,10]))*100
        np.testing.assert_allclose(observed,[4.7516,4.5787,4.7193],atol=0.00005)

    def test_flat_curve_and_zero_maturity_limit(self):
        p = [5,0,0,0,1,2]
        np.testing.assert_allclose(zero_rates(p,np.array([0,.5,2,10])),.05)
        self.assertAlmostEqual(float(zero_rates([5,2,1,1,1,2],0)),.07)

    def test_par_bonds_reprice_to_par(self):
        p = [4,-1,2,1,1.5,5]
        for maturity in MATURITIES:
            value, paid = bond_value(p,maturity,par_coupon(p,maturity))
            self.assertAlmostEqual(value,100,places=10)
            self.assertEqual(paid,0)

    def test_unchanged_flat_curve_has_positive_carry(self):
        p = [5,0,0,0,1,2]
        coupon = par_coupon(p,5)
        value, paid = bond_value(p,5,coupon,7/365.25)
        self.assertAlmostEqual(value/100,np.exp(.05*7/365.25),places=10)
        self.assertEqual(paid,0)

    def test_coupon_payment_is_counted_once(self):
        p = [5,0,0,0,1,2]
        c = par_coupon(p,2)
        before, paid0 = bond_value(p,2,c,.5-1e-8)
        after, paid1 = bond_value(p,2,c,.5)
        self.assertAlmostEqual(before,after+paid1-paid0,places=5)
        self.assertAlmostEqual(paid1,50*c)
        value, paid = bond_value(p,2,c,2)
        self.assertEqual(value,0)
        self.assertAlmostEqual(paid,100+200*c)

    def test_higher_curve_lowers_bond_price(self):
        p = [4,0,0,0,1,2]
        q = [5,0,0,0,1,2]
        self.assertLess(bond_value(q,10,par_coupon(p,10))[0],100)

    def test_return_components_reconcile_and_monthly_roll_is_explicit(self):
        result = build_bond_returns(sample_curves())
        for m in MATURITIES:
            np.testing.assert_allclose(result[f'bond_{m}y'],
                result[f'carry_roll_{m}y']+result[f'curve_move_{m}y'],atol=1e-14)
        self.assertEqual(int(result.roll_at_entry.sum()),5)
        self.assertTrue((result.calendar_days>1).any())

    def test_future_curve_changes_do_not_change_past_bond_returns(self):
        original = sample_curves()
        changed = original.copy()
        changed.iloc[-5:,0] += 2
        pd.testing.assert_frame_equal(build_bond_returns(original).iloc[:-5],
                                      build_bond_returns(changed).iloc[:-5])

    def test_bad_curves_and_dates_are_rejected(self):
        frame = sample_curves().reset_index(names='Date')
        with self.assertRaises(ValueError):
            clean_curves(pd.concat([frame,frame.iloc[[0]]]))
        frame.loc[0,'TAU1'] = 0
        with self.assertRaises(ValueError):
            clean_curves(frame)
        with self.assertRaises(ValueError):
            build_bond_returns(sample_curves().iloc[::-1])


class ForecastBoundaryTests(unittest.TestCase):
    def test_execution_is_delayed_and_second_horizon_is_used(self):
        forecasts, config = sample_forecasts()
        self.assertTrue((forecasts.as_of<forecasts.entry_date).all())
        self.assertTrue((forecasts.entry_date<forecasts.index).all())
        np.testing.assert_allclose(forecasts.garch_variance,0.04/10000)
        self.assertTrue((forecasts.training_rows==config.window).all())

    def test_entry_close_return_cannot_influence_first_decision(self):
        curves = sample_curves()
        bonds = build_bond_returns(curves)
        first = 80
        config = PortfolioConfig(window=40,momentum=5,test_start=str(bonds.index[first].date()))
        altered = bonds.copy()
        altered.iloc[first-1,altered.columns.get_loc('basket_return')] += .05
        with patch('tenortrace.portfolio.arch_model',side_effect=fake_fit):
            a = forecast_portfolio(bonds,config).iloc[0]
            b = forecast_portfolio(altered,config).iloc[0]
        for name in ['signal','momentum_return','garch_variance','ewma_variance','high_vol','static_exposure']:
            self.assertEqual(a[name],b[name])

    def test_optimizer_failure_stops_instead_of_substituting(self):
        bonds = build_bond_returns(sample_curves())
        broken = SimpleNamespace(fit=lambda **kwargs:SimpleNamespace(convergence_flag=1))
        config = PortfolioConfig(window=40,momentum=5,test_start=str(bonds.index[-3].date()))
        with patch('tenortrace.portfolio.arch_model',return_value=broken),self.assertRaises(RuntimeError):
            forecast_portfolio(bonds,config)

    def test_static_sizing_is_calibrated_once_from_initial_past(self):
        bonds = build_bond_returns(sample_curves())
        config = PortfolioConfig(window=40,momentum=5,target_vol=.001,
                                 test_start=str(bonds.index[80].date()))
        h = bonds.basket_return.iloc[39:79].to_numpy()
        expected = min(1,.001/np.sqrt(np.mean(h*h)*252))
        with patch('tenortrace.portfolio.arch_model',side_effect=fake_fit):
            forecasts = forecast_portfolio(bonds,config)
        np.testing.assert_allclose(forecasts.static_exposure,expected)

    def test_invalid_configuration(self):
        for config in [PortfolioConfig(window=20),PortfolioConfig(momentum=505),
                       PortfolioConfig(decay=1),PortfolioConfig(cost_bps=-1),
                       PortfolioConfig(target_vol=float('nan')),PortfolioConfig(max_exposure=2)]:
            with self.assertRaises(ValueError):
                config.validate()


class PortfolioAccountingTests(unittest.TestCase):
    def test_self_financing_initial_trade_and_both_sides_of_roll(self):
        target = np.array([.2,.2,.2])
        rate = .001
        cost, turnover = trade_cost(np.zeros(3),target,rate)
        self.assertAlmostEqual(cost,.6*rate/(1+.6*rate))
        self.assertAlmostEqual(cost,turnover*rate)
        rolled, volume = trade_cost(target,target,rate,True)
        self.assertAlmostEqual(rolled,rate*1.2/(1+rate*.6))
        self.assertGreater(volume,1.19)
        unchanged, _ = trade_cost(target,target,rate)
        self.assertEqual(unchanged,0)

    def test_identical_signal_risk_caps_and_rebalance_frequency(self):
        f, c = sample_forecasts()
        f['signal'] = [0,1,1,0,1,1,0,1,1,1]
        c = replace(c,rebalance=1)
        f['rebalance'] = True
        weights = desired_exposures(f,c)
        for name in ['Fixed','EWMA','GARCH']:
            self.assertTrue((weights[name][f.signal==0]==0).all())
            self.assertTrue((weights[name]<=1).all())
        f['rebalance'] = [True,False,False,False,False,True,False,False,False,False]
        weights = desired_exposures(f,c)
        self.assertEqual(len(set(weights['Fixed'][:5])),1)

    def test_zero_cost_return_identity_and_initial_wealth_drawdown(self):
        f,c = sample_forecasts()
        ledger = backtest(f,c,0)
        unscaled = ledger[ledger.strategy=='Unscaled basket']
        np.testing.assert_allclose(unscaled.net_return,f.actual_return,atol=1e-14)
        f.loc[:,[f'bond_{m}y' for m in MATURITIES]] = -.01
        loss = portfolio_metrics(backtest(f,c,0)).set_index('strategy')
        self.assertAlmostEqual(loss.loc['Unscaled basket','max_drawdown'],.99**len(f)-1)

    def test_costs_reduce_wealth_and_include_final_exit(self):
        f,c = sample_forecasts()
        a,b = backtest(f,c,0),backtest(f,c,10)
        left = a.groupby('strategy').wealth.last()
        right = b.groupby('strategy').wealth.last()
        self.assertTrue((right<=left+1e-12).all())
        self.assertGreater(b[b.strategy=='Unscaled basket'].exit_cost_fraction.iloc[-1],0)

    def test_single_period_costs_match_independent_cash_accounting(self):
        f,c = sample_forecasts(1)
        f['signal'] = 1
        f.loc[:,[f'bond_{m}y' for m in MATURITIES]] = 0
        c = replace(c,cost_bps=10)
        ledger = backtest(f,c)
        actual = ledger[ledger.strategy=='Fixed'].wealth.iloc[-1]
        entry = .001*.5/(1+.001*.5)
        self.assertAlmostEqual(actual,(1-entry)*(1-.001*.5),places=12)

    def test_bootstrap_is_paired_reproducible_and_constant_difference_exact(self):
        a = moving_block_ci(np.full(40,.02),100,5,1)
        self.assertAlmostEqual(a['ci95_low'],.02)
        self.assertAlmostEqual(a['ci95_high'],.02)
        values = np.arange(40)/100
        self.assertEqual(moving_block_ci(values,100,5,3),moving_block_ci(values,100,5,3))

    def test_forecast_and_economic_comparisons_are_separate(self):
        f,c = sample_forecasts()
        result = compare_models(f,backtest(f,c),c)
        self.assertEqual(set(result['forecast_qlike']),{'Static','EWMA','GARCH'})
        self.assertIn('not a CAGR',result['return_garch_minus_ewma']['interpretation'])

    def test_cost_crossings_are_detected_in_both_directions(self):
        f,c = sample_forecasts()
        def metrics(cost):
            return pd.DataFrame({'strategy':['Fixed','EWMA','GARCH'],
                                 'total_return':[0,1-cost/10,-1+cost/20]})
        with patch('tenortrace.portfolio.backtest',side_effect=lambda f,c,cost:cost), \
             patch('tenortrace.portfolio.portfolio_metrics',side_effect=metrics):
            result = cost_break_even(f,c)
        self.assertAlmostEqual(result['EWMA']['cost_bps'],10)
        self.assertAlmostEqual(result['GARCH']['cost_bps'],20)
        self.assertIn('disappears',result['EWMA']['status'])
        self.assertIn('overtakes',result['GARCH']['status'])


class PortfolioIntegrationTests(unittest.TestCase):
    def test_small_offline_report_and_json_manifest(self):
        frame = sample_curves(90).reset_index(names='Date')
        config = PortfolioConfig(window=40,momentum=5,test_start=str(frame.Date.iloc[-8].date()),
                                 bootstrap_draws=20,block_size=3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'curves.csv'
            frame.to_csv(path,index=False)
            output = Path(directory)/'report'
            with patch('tenortrace.portfolio.arch_model',side_effect=fake_fit):
                manifest = write_portfolio_report(path,output,config)
            self.assertEqual(manifest['out_of_sample_dates'],8)
            self.assertEqual(manifest['forecast_horizon_observations'],2)
            self.assertEqual(json.loads((output/'manifest.json').read_text()),manifest)
            for name in ['portfolio_ledger.csv','portfolio_metrics.csv','cost_sensitivity.csv',
                         'FINDINGS.md','index.html','portfolio.png','costs.png']:
                self.assertTrue((output/name).stat().st_size>0)

    def test_cli_rejects_invalid_portfolio_config_without_running_models(self):
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as error:
            main(['portfolio','--target-vol','-1'])
        self.assertEqual(error.exception.code,1)


if __name__ == '__main__':
    unittest.main()
