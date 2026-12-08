import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tenortrace.data import SERIES, clean_yields
from tenortrace.models import check_history, ewma_variance, forecast_models
from tenortrace.research import forecast_origins, summarize, walk_forward
from tenortrace.report import write_report


def sample_data(size=120):
    rng = np.random.default_rng(41)
    data = pd.DataFrame(index=pd.bdate_range('2024-01-01', periods=size))
    for i, name in enumerate(SERIES):
        changes = rng.normal(0, 0.045, size)
        data[name] = 3 + i * 0.4 + np.cumsum(changes)
    data.index.name = 'observation_date'
    return data


class ResearchTests(unittest.TestCase):
    def test_split_keeps_training_before_forecasts(self):
        self.assertEqual(list(forecast_origins(120, 60, 10, 3)), [110, 113, 116, 119])

    def test_invalid_split_is_rejected(self):
        for args in [(50, 60, 5, 1), (120, 30, 5, 1), (120, 60, 0, 1), (120, 60, 5, 0)]:
            with self.assertRaises(ValueError):
                forecast_origins(*args)

    def test_history_validation(self):
        for values in [np.ones(50), np.ones(3), np.r_[np.arange(49), np.nan]]:
            with self.assertRaises(ValueError):
                check_history(values)

    def test_ewma_is_positive_and_decay_is_validated(self):
        values = np.random.default_rng(9).normal(0, 5, 60)
        self.assertGreater(ewma_variance(values), 0)
        for decay in [0, 1, -0.1]:
            with self.assertRaises(ValueError):
                ewma_variance(values, decay)

    def test_fitted_forecasts_are_finite_and_variances_positive(self):
        values = sample_data().DGS2.diff().dropna().to_numpy() * 100
        result = forecast_models(values)
        self.assertTrue(np.isfinite(result['arima_mean_bp']))
        self.assertGreater(result['garch_var_bp2'], 0)
        self.assertGreater(result['ewma_var_bp2'], 0)

    def test_future_values_do_not_change_first_forecast(self):
        original = sample_data()
        changed = original.copy()
        changed.iloc[-5:, :] += 2
        left = walk_forward(original, window=80, test_size=5, step=5)
        right = walk_forward(changed, window=80, test_size=5, step=5)
        columns = ['arima_mean_bp', 'garch_var_bp2', 'ewma_var_bp2']
        np.testing.assert_allclose(left[columns], right[columns], rtol=1e-8)
        self.assertTrue((pd.to_datetime(left.as_of) < pd.to_datetime(left.target_date)).all())
        self.assertFalse(np.allclose(left.actual_change_bp, right.actual_change_bp))

    def test_summary_scores_identical_dates_for_each_model(self):
        results = walk_forward(sample_data(), window=80, test_size=10, step=5)
        metrics = summarize(results)
        self.assertEqual(len(results), 6)
        self.assertEqual(len(metrics), 12)
        self.assertEqual(set(metrics.forecasts), {2})
        self.assertTrue((metrics.mae_bp.dropna() >= 0).all())
        self.assertTrue((metrics.rmse_bp.dropna() >= metrics.mae_bp.dropna() - 1e-10).all())

    def test_report_is_complete_and_declares_research_scope(self):
        data = sample_data()
        results = walk_forward(data, window=80, test_size=5, step=5)
        _, quality = clean_yields(data.reset_index())
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'input.csv'
            data.to_csv(path)
            report = Path(root) / 'report'
            manifest = write_report(results, path, report, quality, dict(window=80, test_size=5, step=5))
            self.assertEqual(manifest['series_date_forecasts'], 3)
            for name in ['forecasts.csv', 'metrics.csv', 'manifest.json', 'index.html', 'volatility.png']:
                self.assertTrue((report / name).is_file(), name)
            html = (report / 'index.html').read_text()
            self.assertIn('not bond total returns', html)
            self.assertIn('No random train/test split', html)
