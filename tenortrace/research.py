import numpy as np
import pandas as pd

from .data import SERIES, yield_changes
from .models import forecast_models


def forecast_origins(length, window, test_size, step):
    if type(window) is not int or window < 40:
        raise ValueError('Training window must be an integer of at least 40')
    if type(test_size) is not int or test_size < 1 or type(step) is not int or step < 1:
        raise ValueError('Test size and step must be positive integers')
    first = length - test_size
    if first < window:
        raise ValueError('Insufficient observations for the requested train/test split')
    return range(first, length, step)


def walk_forward(data, window=504, test_size=252, step=5, decay=0.94):
    if not np.isfinite(decay) or not 0 < decay < 1:
        raise ValueError('EWMA decay must be finite and between zero and one')
    changes = yield_changes(data)
    rows = []
    origins = forecast_origins(len(changes), window, test_size, step)
    for i in origins:
        history = changes.iloc[i-window:i]
        for name in SERIES:
            fitted = forecast_models(history[name].to_numpy(), decay)
            rows.append(dict(tenor=name, training_start=str(history.index[0].date()),
                             as_of=str(history.index[-1].date()),
                             target_date=str(changes.index[i].date()), training_rows=len(history),
                             calendar_gap_days=int(changes['calendar_gap_days'].iloc[i]),
                             actual_change_bp=float(changes[name].iloc[i]), **fitted))
    return pd.DataFrame(rows)


def validate_predictions(predictions):
    required = {'tenor', 'as_of', 'target_date', 'actual_change_bp', 'zero_mean_bp',
                'arima_mean_bp', 'ewma_var_bp2', 'garch_var_bp2'}
    if predictions.empty or not required.issubset(predictions.columns):
        raise ValueError('Forecast data are empty or missing required columns')
    if predictions[['tenor', 'as_of', 'target_date']].isna().any().any():
        raise ValueError('Forecast identifiers and dates must be present')
    if not set(predictions.tenor).issubset(SERIES):
        raise ValueError('Unknown Treasury maturity')
    if predictions.duplicated(['tenor', 'target_date']).any():
        raise ValueError('Duplicate maturity/date forecast')
    as_of = pd.to_datetime(predictions.as_of, format='ISO8601', errors='raise')
    targets = pd.to_datetime(predictions.target_date, format='ISO8601', errors='raise')
    if not (as_of < targets).all():
        raise ValueError('Every training cutoff must precede its forecast target')
    values = predictions[['actual_change_bp', 'zero_mean_bp', 'arima_mean_bp',
                          'ewma_var_bp2', 'garch_var_bp2']].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Actual observations and forecasts must be finite')
    if (predictions[['ewma_var_bp2', 'garch_var_bp2']] <= 0).any().any():
        raise ValueError('Variance forecasts must be positive')


def summarize(predictions):
    validate_predictions(predictions)
    rows = []
    for tenor, group in predictions.groupby('tenor', sort=True):
        actual = group['actual_change_bp'].to_numpy()
        for model, column in [('Zero change', 'zero_mean_bp'), ('ARIMA(1,0,0)', 'arima_mean_bp')]:
            error = actual - group[column].to_numpy()
            rows.append(dict(tenor=tenor, task='Mean change', model=model, forecasts=len(actual),
                             mae_bp=float(np.mean(np.abs(error))),
                             rmse_bp=float(np.sqrt(np.mean(error ** 2)))))
        for model, column in [('EWMA', 'ewma_var_bp2'), ('GARCH(1,1)', 'garch_var_bp2')]:
            variance = group[column].to_numpy()
            if not np.isfinite(variance).all() or (variance <= 0).any():
                raise ValueError('Scoring requires positive finite variance forecasts')
            rows.append(dict(tenor=tenor, task='Variance', model=model, forecasts=len(actual),
                             qlike=float(np.mean(np.log(variance) + actual ** 2 / variance)),
                             variance_rmse_bp2=float(np.sqrt(np.mean((actual ** 2 - variance) ** 2)))))
    return pd.DataFrame(rows)
