import argparse
import json
from pathlib import Path

from . import __version__
from .data import bundled_data, fetch_data, load_data, verify_provenance


def main(argv=None):
    parser = argparse.ArgumentParser(prog='tenortrace', description='Fixed-income forecasting and portfolio research')
    parser.add_argument('--version', action='version', version=f'TenorTrace {__version__}')
    commands = parser.add_subparsers(dest='command', required=True)
    fetch = commands.add_parser('fetch', help='Download a dated FRED snapshot and provenance file')
    fetch.add_argument('--output', default='data/treasury_yields.csv')
    fetch.add_argument('--start', default='2022-01-01')
    fetch.add_argument('--end', default='2025-12-31')
    validate = commands.add_parser('validate', help='Validate data quality and available provenance')
    validate.add_argument('--input', help='CSV path; defaults to the bundled historical snapshot')
    run = commands.add_parser('run', help='Run chronological research and generate reports')
    run.add_argument('--input', help='CSV path; defaults to the bundled historical snapshot')
    run.add_argument('--output', default='reports/latest')
    run.add_argument('--window', type=int, default=504)
    run.add_argument('--test-size', type=int, default=252)
    run.add_argument('--step', type=int, default=5)
    run.add_argument('--decay', type=float, default=0.94, help='EWMA decay, strictly between zero and one')
    curves = commands.add_parser('fetch-curves', help='Download official GSW curve parameters')
    curves.add_argument('--output', default='data/gsw_curves.csv')
    curves.add_argument('--start', default='2007-01-01')
    curves.add_argument('--end', default='2025-12-31')
    portfolio = commands.add_parser('portfolio', help='Compare fixed, EWMA and GARCH portfolio sizing')
    portfolio.add_argument('--input', help='GSW parameter CSV; defaults to bundled curves')
    portfolio.add_argument('--output', default='reports/portfolio')
    portfolio.add_argument('--window', type=int, default=504)
    portfolio.add_argument('--test-start', default='2020-01-01')
    portfolio.add_argument('--momentum', type=int, default=63)
    portfolio.add_argument('--rebalance', type=int, default=5)
    portfolio.add_argument('--decay', type=float, default=0.94)
    portfolio.add_argument('--target-vol', type=float, default=0.04)
    portfolio.add_argument('--fixed-exposure', type=float, default=None,
                           help='Override initial-training-volatility calibration with a fixed exposure')
    portfolio.add_argument('--max-exposure', type=float, default=1.0)
    portfolio.add_argument('--cost-bps', type=float, default=1.0)
    portfolio.add_argument('--bootstrap-draws', type=int, default=1000)
    args = parser.parse_args(argv)
    try:
        if args.command == 'fetch':
            result = fetch_data(args.output, args.start, args.end)
        elif args.command == 'validate':
            path = Path(args.input).expanduser() if args.input else bundled_data()
            _, quality = load_data(path)
            result = dict(quality=quality, provenance=verify_provenance(path))
        elif args.command == 'fetch-curves':
            from .curves import fetch_curves
            result = fetch_curves(args.output, args.start, args.end)
        elif args.command == 'portfolio':
            from .curves import bundled_curves
            from .portfolio import PortfolioConfig
            from .portfolio_report import write_portfolio_report
            path = Path(args.input).expanduser() if args.input else bundled_curves()
            config = PortfolioConfig(**{name:getattr(args,name) for name in
                ['window','test_start','momentum','rebalance','decay','target_vol',
                 'fixed_exposure','max_exposure','cost_bps','bootstrap_draws']})
            result = write_portfolio_report(path,args.output,config)
        else:
            from .report import write_report
            from .research import walk_forward
            path = Path(args.input).expanduser() if args.input else bundled_data()
            data, quality = load_data(path)
            config = dict(window=args.window, test_size=args.test_size, step=args.step,
                          ewma_decay=args.decay, arima_order=[1, 0, 0], garch_order=[1, 1])
            forecasts = walk_forward(data, args.window, args.test_size, args.step, args.decay)
            result = write_report(forecasts, path, args.output, quality, config)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
