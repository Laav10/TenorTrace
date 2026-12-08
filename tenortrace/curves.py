"""Federal Reserve GSW curves and synthetic coupon-bond total returns."""

import hashlib
import io
import json
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from .data import verify_provenance

PARAMETERS = ('BETA0', 'BETA1', 'BETA2', 'BETA3', 'TAU1', 'TAU2')
MATURITIES = (2, 5, 10)
GSW_URL = 'https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv?download=1'


def bundled_curves():
    return Path(str(files('tenortrace').joinpath('datasets', 'gsw_curves.csv')))


def clean_curves(frame):
    required = ['Date', *PARAMETERS]
    if not set(required).issubset(frame.columns):
        raise ValueError(f'Required curve columns: {required}')
    frame = frame[required].copy()
    frame['Date'] = pd.to_datetime(frame.Date, format='ISO8601', errors='raise')
    if frame.Date.isna().any() or frame.Date.duplicated().any():
        raise ValueError('Curve dates must be present and unique')
    for column in PARAMETERS:
        frame[column] = pd.to_numeric(frame[column], errors='raise')
        if np.isinf(frame[column]).any():
            raise ValueError('Infinite curve parameter')
    before = len(frame)
    frame = frame.dropna().sort_values('Date').set_index('Date')
    if len(frame) < 3 or (frame[['TAU1', 'TAU2']] <= 0).any().any():
        raise ValueError('Need at least three valid Svensson curves with positive taus')
    return frame, dict(input_rows=before, complete_rows=len(frame), dropped_rows=before-len(frame),
                       start=str(frame.index[0].date()), end=str(frame.index[-1].date()),
                       missing_policy='Drop incomplete curves; never fill missing dates.')


def load_curves(path):
    verify_provenance(path)
    return clean_curves(pd.read_csv(path))


def save_curve_snapshot(payload, output, start='2007-01-01', end='2025-12-31'):
    if pd.Timestamp(start) > pd.Timestamp(end):
        raise ValueError('Start must not exceed end')
    text = payload.decode('utf-8-sig')
    lines = text.splitlines()
    header = next((i for i, line in enumerate(lines) if line.startswith('Date,BETA0,')), None)
    if header is None:
        raise ValueError('Federal Reserve CSV header was not found')
    raw = pd.read_csv(io.StringIO('\n'.join(lines[header:])), na_values=['NA'])
    dates = pd.to_datetime(raw.Date, errors='raise')
    selected = raw.loc[(dates >= start) & (dates <= end), ['Date', *PARAMETERS]]
    _, quality = clean_curves(selected)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output, index=False, float_format='%.15g')
    provenance = dict(source=GSW_URL, source_provider='Board of Governors of the Federal Reserve System',
                      reference='Gurkaynak, Sack and Wright (2007), nominal off-the-run Treasury curve',
                      units='BETA0-BETA3 in percent; TAU1-TAU2 in years; continuous compounding',
                      requested_start=start, requested_end=end, quality=quality,
                      retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
                      source_payload_sha256=hashlib.sha256(payload).hexdigest(),
                      sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                      vintage_warning='Historical fitted curves, not point-in-time release vintages. Subject to revision.')
    output.with_suffix('.provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    return provenance


def fetch_curves(output, start='2007-01-01', end='2025-12-31'):
    with urlopen(GSW_URL, timeout=45) as response:
        payload = response.read(30_000_001)
    if len(payload) > 30_000_000:
        raise ValueError('Curve download exceeded 30 MB')
    return save_curve_snapshot(payload, output, start, end)


def zero_rates(parameters, years):
    p = np.asarray(parameters, dtype=float)
    t = np.asarray(years, dtype=float)
    if p.shape != (6,) or not np.isfinite(p).all() or min(p[-2:]) <= 0:
        raise ValueError('Expected six finite Svensson parameters and positive taus')
    if not np.isfinite(t).all() or (t < 0).any():
        raise ValueError('Maturities must be finite and nonnegative')
    def loading(tau):
        x = t / tau
        return np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x != 0), np.exp(-x)
    a1, e1 = loading(p[4])
    a2, e2 = loading(p[5])
    return (p[0] + p[1]*a1 + p[2]*(a1-e1) + p[3]*(a2-e2)) / 100


def discount(parameters, years):
    return np.exp(-zero_rates(parameters, years) * np.asarray(years))


def par_coupon(parameters, maturity):
    if maturity not in MATURITIES:
        raise ValueError('Supported maturities are 2, 5 and 10 years')
    times = np.arange(0.5, maturity+0.25, 0.5)
    discounts = discount(parameters, times)
    return float(2*(1-discounts[-1])/discounts.sum())


def bond_value(parameters, maturity, coupon, age=0.0):
    """Dirty value and cash paid to date per 100 face, using ACT/365.25 age."""
    if not np.isfinite([coupon, age]).all() or age < 0 or age > maturity:
        raise ValueError('Invalid coupon or bond age')
    times = np.arange(0.5, maturity+0.25, 0.5)
    amounts = np.full(len(times), 100*coupon/2)
    amounts[-1] += 100
    remaining = times > age + 1e-12
    value = float(np.dot(amounts[remaining], discount(parameters, times[remaining]-age)))
    return value, float(amounts[~remaining].sum())


def build_bond_returns(curves):
    """Hold monthly coupon-bond cohorts; reset at the first observed close each month."""
    if not isinstance(curves.index, pd.DatetimeIndex) or not curves.index.is_monotonic_increasing or curves.index.has_duplicates:
        raise ValueError('Curve dates must be unique and sorted')
    if not np.isfinite(curves[list(PARAMETERS)].to_numpy()).all():
        raise ValueError('Curve parameters must be finite')
    rows = []
    cohort = curves.index[0]
    coupons = [par_coupon(curves.iloc[0][list(PARAMETERS)], m) for m in MATURITIES]
    for i in range(1, len(curves)):
        entry, target = curves.index[i-1], curves.index[i]
        rolled = entry.to_period('M') != cohort.to_period('M')
        p0 = curves.iloc[i-1][list(PARAMETERS)].to_numpy()
        p1 = curves.iloc[i][list(PARAMETERS)].to_numpy()
        if rolled:
            cohort = entry
            coupons = [par_coupon(p0, m) for m in MATURITIES]
        age0, age1 = (entry-cohort).days/365.25, (target-cohort).days/365.25
        row = dict(date=target, entry_date=entry, roll_at_entry=bool(rolled),
                   calendar_days=(target-entry).days)
        for maturity, coupon in zip(MATURITIES, coupons):
            start, paid0 = bond_value(p0, maturity, coupon, age0)
            end, paid1 = bond_value(p1, maturity, coupon, age1)
            unchanged, _ = bond_value(p0, maturity, coupon, age1)
            row[f'bond_{maturity}y'] = (end+paid1-paid0)/start-1
            row[f'carry_roll_{maturity}y'] = (unchanged+paid1-paid0)/start-1
            row[f'curve_move_{maturity}y'] = (end-unchanged)/start
        rows.append(row)
    result = pd.DataFrame(rows).set_index('date')
    result['basket_return'] = result[[f'bond_{m}y' for m in MATURITIES]].mean(axis=1)
    if not np.isfinite(result.basket_return).all() or (result.basket_return <= -1).any():
        raise ValueError('Invalid synthetic bond return')
    return result
