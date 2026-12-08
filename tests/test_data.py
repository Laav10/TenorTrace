import unittest

import numpy as np
import pandas as pd

from tenortrace.data import SERIES, clean_yields, yield_changes


def frame(size=8):
    data = pd.DataFrame({'observation_date': pd.bdate_range('2024-01-01', periods=size)})
    for i, name in enumerate(SERIES):
        data[name] = 3 + i + np.arange(size) * 0.01
    return data


class DataTests(unittest.TestCase):
    def test_percentage_point_to_basis_point_conversion(self):
        data, _ = clean_yields(frame())
        np.testing.assert_allclose(yield_changes(data)['DGS2'], 1)

    def test_missing_dates_are_dropped_without_filling(self):
        raw = frame()
        raw.loc[2, 'DGS2'] = np.nan
        data, quality = clean_yields(raw)
        self.assertEqual(quality['missing_rows'], 1)
        self.assertEqual(len(data), 7)
        self.assertNotIn(raw.observation_date.iloc[2], data.index)
        self.assertAlmostEqual(yield_changes(data).DGS2.iloc[1], 2)

    def test_duplicate_dates_are_rejected(self):
        raw = frame()
        with self.assertRaises(ValueError):
            clean_yields(pd.concat([raw, raw.iloc[[0]]]))

    def test_invalid_numbers_are_not_silently_dropped(self):
        raw = frame().astype({'DGS2': object})
        raw.loc[0, 'DGS2'] = 'corrupt'
        with self.assertRaises(ValueError):
            clean_yields(raw)

    def test_infinity_is_rejected(self):
        raw = frame()
        raw.loc[0, 'DGS2'] = np.inf
        with self.assertRaises(ValueError):
            clean_yields(raw)

    def test_dates_are_sorted_and_filtered(self):
        data, _ = clean_yields(frame().iloc[::-1], '2024-01-03', '2024-01-09')
        self.assertTrue(data.index.is_monotonic_increasing)
        self.assertEqual(str(data.index[0].date()), '2024-01-03')
        self.assertEqual(str(data.index[-1].date()), '2024-01-09')

    def test_invalid_or_missing_dates_are_rejected(self):
        for value in ['invalid', None]:
            raw = frame().astype({'observation_date': object})
            raw.loc[0, 'observation_date'] = value
            with self.assertRaises((ValueError, TypeError)):
                clean_yields(raw)

    def test_missing_columns_are_rejected(self):
        with self.assertRaises(ValueError):
            clean_yields(frame().drop(columns='DGS5'))
