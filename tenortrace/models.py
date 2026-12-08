import warnings

import numpy as np
from arch import arch_model
from statsmodels.tsa.arima.model import ARIMA


def check_history(history):
    values = np.asarray(history, dtype=float)
    if values.ndim != 1 or len(values) < 40 or not np.isfinite(values).all():
        raise ValueError('History requires at least 40 finite, one-dimensional observations')
    if np.std(values) < 1e-10:
        raise ValueError('Constant history is not supported by the fitted models')
    return values


def ewma_variance(history, decay=0.94):
    values = check_history(history)
    if not 0 < decay < 1:
        raise ValueError('EWMA decay must be between zero and one')
    variance = float(np.mean(values[:20] ** 2))
    for value in values[20:]:
        variance = decay * variance + (1 - decay) * value ** 2
    return max(float(variance), 1e-8)


def forecast_models(history, decay=0.94):
    values = check_history(history)
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter('always')
        arima = ARIMA(values, order=(1, 0, 0), trend='c').fit()
        garch = arch_model(values, mean='Zero', vol='GARCH', p=1, q=1,
                           dist='normal', rescale=False).fit(disp='off', show_warning=False)
    if not arima.mle_retvals.get('converged', True) or garch.convergence_flag != 0:
        raise RuntimeError('Model optimization did not converge; no fallback forecast was substituted')
    result = dict(arima_mean_bp=float(arima.forecast(1)[0]), zero_mean_bp=0.0,
                  garch_var_bp2=float(garch.forecast(horizon=1, reindex=False).variance.iloc[-1, 0]),
                  ewma_var_bp2=ewma_variance(values, decay),
                  warning_count=len(messages))
    if not np.isfinite([result[k] for k in ('arima_mean_bp', 'garch_var_bp2', 'ewma_var_bp2')]).all():
        raise RuntimeError('Non-finite model forecast')
    if min(result['garch_var_bp2'], result['ewma_var_bp2']) <= 0:
        raise RuntimeError('Non-positive conditional variance forecast')
    return result
