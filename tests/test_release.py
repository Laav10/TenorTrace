import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from tenortrace.cli import main
from tenortrace.data import SERIES, bundled_data, fetch_data, load_data, verify_provenance
from tenortrace.research import summarize
from tenortrace.report import write_report


def forecasts():
    rows = []
    for name in SERIES:
        for as_of, date, actual in [('2024-01-01', '2024-01-02', 1.0),
                                    ('2024-01-02', '2024-01-03', -1.0)]:
            rows.append(dict(tenor=name, as_of=as_of, target_date=date, actual_change_bp=actual,
                             zero_mean_bp=0.0, arima_mean_bp=0.0, ewma_var_bp2=1.0,
                             garch_var_bp2=2.0, warning_count=0))
    return pd.DataFrame(rows)


class ProvenanceTests(unittest.TestCase):
    def test_bundled_snapshot_and_checksum(self):
        path = bundled_data()
        self.assertTrue(path.is_file())
        self.assertEqual(verify_provenance(path)['status'], 'verified')
        _, quality = load_data(path)
        self.assertEqual(quality['complete_rows'], 998)

    def test_missing_provenance_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.csv'
            path.write_text('sample')
            result = verify_provenance(path)
            self.assertEqual(result['status'], 'not provided')
            self.assertEqual(result['sha256'], hashlib.sha256(b'sample').hexdigest())

    def test_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.csv'
            path.write_text('original')
            path.with_suffix('.provenance.json').write_text(json.dumps(dict(sha256=hashlib.sha256(b'original').hexdigest())))
            path.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                verify_provenance(path)

    def test_fetch_writes_filtered_snapshot_and_matching_provenance(self):
        csv = 'observation_date,DGS2,DGS5,DGS10\n2023-12-29,4,4,4\n2024-01-02,4,4,4\n2024-01-03,4.1,4.1,4.1\n2024-01-04,4.2,4.2,4.2\n'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.csv'
            with patch('tenortrace.data.urlopen', return_value=io.BytesIO(csv.encode())):
                result = fetch_data(path, '2024-01-01', '2024-01-31')
            self.assertEqual(result['quality']['complete_rows'], 3)
            self.assertEqual(len(pd.read_csv(path)), 3)
            self.assertEqual(verify_provenance(path)['status'], 'verified')

    def test_invalid_fetch_range_never_calls_network(self):
        with patch('tenortrace.data.urlopen') as network:
            with self.assertRaises(ValueError):
                fetch_data('unused.csv', '2025-01-01', '2024-01-01')
            network.assert_not_called()


class ScoringTests(unittest.TestCase):
    def test_known_error_and_qlike_scores(self):
        metrics = summarize(forecasts())
        means = metrics[metrics.task == 'Mean change']
        np.testing.assert_allclose(means.mae_bp, 1.0)
        np.testing.assert_allclose(means.rmse_bp, 1.0)
        variances = metrics[metrics.task == 'Variance']
        np.testing.assert_allclose(variances[variances.model == 'EWMA'].qlike, 1.0)
        np.testing.assert_allclose(variances[variances.model == 'GARCH(1,1)'].qlike, np.log(2) + 0.5)

    def test_duplicate_forecasts_are_rejected(self):
        data = forecasts()
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            summarize(pd.concat([data, data.iloc[[0]]]))

    def test_non_finite_actual_or_prediction_is_rejected(self):
        for column in ['actual_change_bp', 'arima_mean_bp', 'ewma_var_bp2']:
            for value in [np.nan, np.inf]:
                data = forecasts()
                data.loc[0, column] = value
                with self.assertRaises(ValueError):
                    summarize(data)

    def test_invalid_training_cutoff_is_rejected(self):
        data = forecasts()
        data.loc[0, 'as_of'] = data.loc[0, 'target_date']
        with self.assertRaisesRegex(ValueError, 'precede'):
            summarize(data)

    def test_invalid_variance_is_rejected(self):
        data = forecasts()
        data.loc[0, 'garch_var_bp2'] = 0
        with self.assertRaisesRegex(ValueError, 'positive'):
            summarize(data)

    def test_empty_forecasts_are_rejected(self):
        with self.assertRaises(ValueError):
            summarize(pd.DataFrame())

    def test_missing_maturity_fails_before_writing_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'report'
            data = forecasts().query("tenor != 'DGS10'")
            with self.assertRaisesRegex(ValueError, 'three'):
                write_report(data, bundled_data(), output, {}, {})
            self.assertFalse(output.exists())

    def test_mismatched_maturity_dates_fail_before_writing(self):
        data = forecasts()
        data.loc[0, 'target_date'] = '2024-01-04'
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'report'
            with self.assertRaisesRegex(ValueError, 'same forecast'):
                write_report(data, bundled_data(), output, {}, {})
            self.assertFalse(output.exists())


class CliTests(unittest.TestCase):
    def test_help_and_version(self):
        for flag in ['--help', '--version']:
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream), self.assertRaises(SystemExit) as exit:
                main([flag])
            self.assertEqual(exit.exception.code, 0)
            self.assertIn('tenortrace', stream.getvalue().lower())

    def test_default_validation_is_offline(self):
        stream = io.StringIO()
        with patch('tenortrace.data.urlopen', side_effect=AssertionError('unexpected network')), contextlib.redirect_stdout(stream):
            main(['validate'])
        result = json.loads(stream.getvalue())
        self.assertEqual(result['provenance']['status'], 'verified')
        self.assertEqual(result['quality']['complete_rows'], 998)

    def test_missing_input_has_failure_exit_code(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit:
            main(['validate', '--input', '/missing/tenortrace.csv'])
        self.assertEqual(exit.exception.code, 1)

    def test_invalid_decay_fails_cleanly(self):
        stream = io.StringIO()
        with contextlib.redirect_stderr(stream), self.assertRaises(SystemExit) as exit:
            main(['run', '--decay', '1'])
        self.assertEqual(exit.exception.code, 1)
        self.assertIn('decay', stream.getvalue())
