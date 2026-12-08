import hashlib
import json
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

SERIES = ('DGS2', 'DGS5', 'DGS10')
SOURCE_URL = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS2,DGS5,DGS10'


def bundled_data():
    return Path(str(files('tenortrace').joinpath('datasets', 'treasury_yields.csv')))


def verify_provenance(path):
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata_path = path.with_suffix('.provenance.json')
    if not metadata_path.exists():
        return dict(status='not provided', sha256=digest)
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    if not isinstance(metadata, dict) or metadata.get('sha256') != digest:
        raise ValueError('Data checksum does not match its provenance file')
    return dict(status='verified', sha256=digest, metadata=metadata)


def clean_yields(frame, start=None, end=None):
    required = {'observation_date', *SERIES}
    if not required.issubset(frame.columns):
        raise ValueError(f'Required columns: {sorted(required)}')
    data = frame.loc[:, ['observation_date', *SERIES]].copy()
    data['observation_date'] = pd.to_datetime(data['observation_date'], format='ISO8601', errors='raise')
    if data['observation_date'].isna().any() or data['observation_date'].duplicated().any():
        raise ValueError('Dates must be present and unique')
    for name in SERIES:
        data[name] = pd.to_numeric(data[name].replace({'.': np.nan, '': np.nan}), errors='raise')
        if np.isinf(data[name].to_numpy(dtype=float)).any():
            raise ValueError('Yields must be finite or missing')
    data = data.sort_values('observation_date')
    if start is not None:
        data = data[data['observation_date'] >= pd.Timestamp(start)]
    if end is not None:
        data = data[data['observation_date'] <= pd.Timestamp(end)]
    quality = dict(input_rows=len(data), missing_rows=int(data[list(SERIES)].isna().any(axis=1).sum()))
    data = data.dropna(subset=list(SERIES)).set_index('observation_date')
    if len(data) < 3:
        raise ValueError('At least three complete observations are required')
    quality.update(complete_rows=len(data), start=str(data.index[0].date()), end=str(data.index[-1].date()),
                   missing_policy='Drop incomplete dates; never forward-fill or backfill.')
    return data, quality


def yield_changes(data):
    # FRED quotes percentage points: 4.00 -> 4.10 is a 10-basis-point change.
    changes = data.loc[:, list(SERIES)].diff().iloc[1:] * 100.0
    changes['calendar_gap_days'] = data.index.to_series().diff().dt.days.iloc[1:]
    return changes


def load_data(path, start=None, end=None):
    verify_provenance(path)
    return clean_yields(pd.read_csv(path), start, end)


def fetch_data(path, start='2022-01-01', end='2025-12-31'):
    if pd.Timestamp(start) > pd.Timestamp(end):
        raise ValueError('Start date must not exceed end date')
    with urlopen(SOURCE_URL, timeout=45) as response:
        payload = response.read(20_000_001)
    if len(payload) > 20_000_000:
        raise ValueError('Source response exceeds 20 MB')
    import io
    raw = pd.read_csv(io.BytesIO(payload))
    _, quality = clean_yields(raw, start, end)
    dates = pd.to_datetime(raw['observation_date'], errors='raise')
    selected = raw[(dates >= start) & (dates <= end)]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(target, index=False)
    manifest = dict(source=SOURCE_URL, series=list(SERIES), units='percent per annum',
                    source_provider='Board of Governors of the Federal Reserve System via FRED',
                    retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
                    requested_start=start, requested_end=end,
                    sha256=hashlib.sha256(target.read_bytes()).hexdigest(), quality=quality)
    target.with_suffix('.provenance.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest
