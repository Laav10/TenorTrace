# Research context and overlap

TenorTrace does not claim a novel forecasting model or unprecedented fixed-income backtest. ARIMA, GARCH, EWMA, curve pricing, risk targeting and cost analysis are established tools.

Related public projects reviewed when defining this extension:

- https://github.com/namuan/trading-utils/blob/main/treasury_vol.py : Treasury yield volatility using GARCH and EWMA.
- https://github.com/hazel-jeon/treasury-yield-forecasting : ARIMA versus persistence benchmarks and forecast comparisons.
- https://github.com/evanwu888/yield-curve-rv : curve factors, relative-value signals and cost-aware strategy research.
- https://github.com/SighFTW/regime-switching-fi-allocation : regime-based bond allocation; its README lists walk-forward validation as future work.
- https://github.com/Tab840o02/macro-momentum-strategy : macro momentum and EWMA volatility targeting across equities and synthetic bonds.
- https://github.com/joshjmin/Volatility_Targeting_Risk_Engine : EWMA equity-exposure sizing versus a static 60/40 benchmark.

These are related-work references, not data sources or code dependencies. Their performance was not independently reproduced. No code from these repositories was copied into TenorTrace.

The narrower experiment holds the signal constant while comparing static, EWMA and GARCH sizing. Pricing, chronology, fees and uncertainty intervals make that comparison inspectable. Its value comes from testable assumptions, not from an absence of similar repositories.

See NAME_AND_ORIGINALITY_CHECK.md for the final dated name search and the limits of the originality check.
