# Name and related-work check

Checked on 2026-12-08 before publication.

## Name

The GitHub REST repository search for `TenorTrace in:name` returned zero results with `incomplete_results=false`. A second quoted query also returned zero results. Exact-name web searches did not identify a relevant match. The package, command and planned repository slug are `tenortrace`.

Reproducible search: https://api.github.com/search/repositories?q=TenorTrace+in%3Aname

This establishes what those public searches returned at that time. It does not establish exclusive rights to the name, exhaustive code-search coverage or the absence of private/unindexed repositories.

## Methodology and implementation

ARIMA, GARCH, EWMA, momentum signals, volatility targeting and curve-based bond pricing are established techniques. A broad GitHub README search for EWMA, GARCH and Treasury returned 258 repositories. That count includes resources and general frameworks; it is not a count of equivalent implementations.

Closest reviewed examples:

| Repository | Overlap | Difference from this experiment |
| --- | --- | --- |
| namuan/trading-utils, treasury_vol.py | Treasury volatility, EWMA and GARCH | A yield-volatility tool, rather than this matched-signal coupon-bond experiment |
| hazel-jeon/treasury-yield-forecasting | Forecast baselines and chronological comparisons | Focuses on yield forecasts rather than this portfolio-sizing experiment |
| evanwu888/yield-curve-rv | Yield curves, signals and cost-aware backtesting | Uses relative-value/butterfly trades rather than this static/EWMA/GARCH sizing comparison |
| SighFTW/regime-switching-fi-allocation | Bond allocation, benchmarks and costs | Uses HMM regimes and optimization; its README lists walk-forward evaluation as future work |
| Tab840o02/macro-momentum-strategy | Momentum, EWMA targeting, synthetic bonds and costs | Uses macro indicators and an equity/bond long-short allocation rather than a fixed bond signal with three sizing controls |
| joshjmin/Volatility_Targeting_Risk_Engine | EWMA sizing and a static benchmark | Targets equity exposure against a 60/40 benchmark, rather than this GSW coupon-bond comparison |

Links to these repositories are in RESEARCH_CONTEXT.md. Their published performance was not independently reproduced. The comparison is based on accessible descriptions, READMEs and selected source inspection, not an exhaustive code-similarity scan.

No exact end-to-end counterpart was identified among the reviewed examples. This is not proof of a novel strategy or algorithm. The implementation was developed for this project; no code from the compared repositories was copied. It uses public Federal Reserve data and standard scientific Python dependencies, with their source attribution retained.

The defensible description is: a reproducible fixed-income research implementation that holds signals constant while testing whether static, EWMA or GARCH risk sizing changes forecast loss and net portfolio outcomes.
