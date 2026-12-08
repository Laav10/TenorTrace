import hashlib
import importlib.metadata
import json
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from . import __version__
from .data import SERIES, verify_provenance
from .research import summarize


def write_report(predictions, input_path, output, quality, config):
    metrics = summarize(predictions)
    if set(predictions.tenor) != set(SERIES):
        raise ValueError('The report requires forecasts for all three Treasury maturities')
    date_sets = [set(predictions[predictions.tenor == name].target_date) for name in SERIES]
    if any(dates != date_sets[0] for dates in date_sets[1:]):
        raise ValueError('All maturities must use the same forecast target dates')
    provenance = verify_provenance(input_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / 'forecasts.csv', index=False)
    metrics.to_csv(output / 'metrics.csv', index=False)
    manifest = dict(tenortrace_version=__version__, config=config, quality=quality, provenance=provenance,
                    input_sha256=hashlib.sha256(Path(input_path).read_bytes()).hexdigest(),
                    versions={name: importlib.metadata.version(name)
                              for name in ['numpy', 'pandas', 'scipy', 'statsmodels', 'arch']},
                    series_date_forecasts=len(predictions),
                    test_origin_dates=int(predictions.target_date.nunique()),
                    warning_count=int(predictions.warning_count.sum()),
                    scope='Historical one-observation-ahead Treasury yield-change research; not bond total returns or an investable strategy.')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for axis, name in zip(axes, SERIES):
        group = predictions[predictions.tenor == name].sort_values('target_date')
        dates = pd.to_datetime(group.target_date)
        axis.plot(dates, np.sqrt(group.ewma_var_bp2), label='EWMA forecast std. dev.')
        axis.plot(dates, np.sqrt(group.garch_var_bp2), label='GARCH forecast std. dev.')
        axis.set_ylabel(f'{name}\nbasis points')
        axis.grid(alpha=0.2)
    locator = mdates.AutoDateLocator(minticks=3, maxticks=7)
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axes[0].legend(ncol=2)
    fig.suptitle('One-observation-ahead yield-change volatility forecasts')
    fig.tight_layout()
    fig.savefig(output / 'volatility.png', dpi=140)
    plt.close(fig)
    limitations = ('ARIMA predicts mean yield changes; GARCH and EWMA predict their variance. '
                   'These are different tasks. Squared observed changes are a noisy variance proxy. '
                   'No random train/test split, filling of holidays, hyperparameter search, transaction-cost model, '
                   'portfolio return, alpha claim or point-in-time vintage reconstruction is included. '
                   'Positive yield changes are not positive bond returns. Historical data may be revised.')
    body = (f'<h1>TenorTrace research report</h1><p>{len(predictions)} out-of-sample series/date forecasts across '
            f'{predictions.target_date.nunique()} target dates and 3 Treasury maturities.</p>'
            '<h2>Mean-change forecast accuracy</h2>' + metrics[metrics.task == 'Mean change'].dropna(axis=1, how='all').to_html(index=False, float_format=lambda x: f'{x:.4f}', escape=True) +
            '<h2>Variance forecast loss</h2><p>QLIKE kernel: log(v) + change²/v; lower is better on the same observations.</p>' +
            metrics[metrics.task == 'Variance'].dropna(axis=1, how='all').to_html(index=False, float_format=lambda x: f'{x:.4f}', escape=True) +
            '<img src="volatility.png" alt="EWMA and GARCH yield-change volatility forecasts">'
            '<h2>Research scope</h2><p>' + escape(limitations) + '</p><h2>Reproduction configuration</h2><pre>' +
            escape(json.dumps(manifest, indent=2)) + '</pre>')
    html = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TenorTrace results</title><style>body{font:16px system-ui;max-width:1050px;margin:36px auto;padding:0 18px;color:#152b44}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;border:1px solid #d2dce8;text-align:left}th{background:#edf3fa}img{max-width:100%}pre{white-space:pre-wrap;background:#f2f5f9;padding:18px}p{line-height:1.6}</style></head><body>' + body + '</body></html>'
    (output / 'index.html').write_text(html)
    return manifest
