# Premier League Title Model

xG-based team ratings, Dixon-Coles scorelines and a 10,000-season Monte Carlo simulation of the rest of the 2026/27 Premier League. Data comes from [FPL Core Insights](https://github.com/olbauday/FPL-Core-Insights). Bookmaker odds come from [football-data.co.uk](https://www.football-data.co.uk).

The build plan is in `PLAN.md`.

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git clone --depth 1 --filter=blob:none --sparse https://github.com/olbauday/FPL-Core-Insights.git data/fplcore
(cd data/fplcore && git sparse-checkout set data/2024-2025 data/2025-2026 data/2026-2027)

python src/load.py         # clean Parquet tables + current league table
python src/ratings.py      # ratings.csv, covariance, rho estimate, sanity checks
python src/simulate.py     # outputs/forecast_<date>.csv
python src/backtest.py     # outputs/backtest_grid.csv
python src/benchmark.py    # outputs/benchmark.csv
python src/season_backtest.py  # outputs/season_backtest_*.csv (about 4 minutes)
pytest -q
```

To refresh the data, run `git pull` inside `data/fplcore`.

## Model

- **Ratings:** Poisson regression on this season's xG, one row per team per match: `log E[xG] = base + home + attack_i - defence_j`. Attack and defence are coded to sum to zero. The covariance uses a quasi-Poisson dispersion, because xG is less variable than Poisson goals (dispersion about 0.4).
- **Settings, chosen by backtest:** ridge penalty 2 on attack and defence, and time decay `exp(-0.01 × days ago)` (half-life about 70 days).
- **Scorelines:** Dixon-Coles grid with rho = -0.107, estimated by maximum likelihood from 2024/25 and 2025/26 goals.
- **Simulation:** each simulated season draws its own ratings from the fitted uncertainty. Teams that changed manager mid-season (`reference/manager_changes.csv`) get double the rating variance. Each remaining fixture's scoreline is sampled, and the table is ranked by points, then goal difference, then goals scored. 10,000 seasons take about 2 seconds.

## Results so far

### Backtest (Phase 4)

Walk-forward backtest on 2024/25 and 2025/26, gameweek 7 onwards: 640 matches, each predicted only from earlier matches in the same season.

| Model | RPS |
|---|---|
| Home advantage only | 0.2330 |
| Goals ratings | 0.2140 |
| Simple xG average | 0.2101 |
| xG ratings, no penalty or decay | 0.2058 |
| **xG ratings, penalty 2, decay 0.01 (final)** | **0.2042** |

- **Penalty and decay:** together they improve RPS by 0.0017 (95% bootstrap CI -0.0040 to +0.0007), so the gain is small and not clearly beyond noise. Both were chosen on the same two seasons they are scored on.
- **Rho:** changes RPS by less than 0.0002 across -0.15 to 0.
- **Rating uncertainty:** averaging predictions over sampled ratings doesn't improve match-level RPS. A manager-change variance multiplier of 2 scores about the same as 1, and 4 is worse.

### Bookmakers (Phase 5)

Scored on the same 640 matches:

| | RPS | 2024/25 | 2025/26 |
|---|---|---|---|
| Model | 0.2042 | 0.1978 | 0.2105 |
| Bookmakers, average pre-match odds | 0.2049 | 0.2045 | 0.2054 |
| Bookmakers, average closing odds | 0.2040 | 0.2028 | 0.2051 |
| 50/50 blend of model and pre-match odds | 0.2030 | 0.1994 | 0.2066 |

**The model is level with the bookmakers:** model minus pre-match odds is -0.0008 RPS (95% CI -0.0059 to +0.0042). It beat them clearly in 2024/25 and lost in 2025/26. Treat this with care:

- The model's two settings were tuned on these same matches.
- 640 matches is a small sample.

A 50/50 blend is best, but it only works for matches that already have odds, so the season simulation uses the model alone.

### Season-level backtest

`python src/season_backtest.py` freezes a full-season forecast after 70, 140, 210 and 280 matches (about gameweeks 7, 14, 21 and 28) and scores it against the final table. Goals-only ratings cover 2016/17 to 2025/26 (football-data.co.uk, no xG; penalty 5 and decay 0.005, tuned on the match backtest). xG ratings cover 2024/25 and 2025/26. Points deductions are in `reference/points_deductions.csv`.

| Version | Position RPS, goals 2016-26 | Points in 80% range, goals 2016-26 | Position RPS, xG 2024-26 | Points in 80% range, xG 2024-26 |
|---|---|---|---|---|
| Current table + luck only | 0.0794 | 57% | 0.0803 | 63% |
| Ratings, no uncertainty | 0.0795 | 67% | 0.0792 | 73% |
| **Ratings + uncertainty (live model)** | **0.0762** | **82%** | **0.0770** | **86%** |
| Ratings + uncertainty ×2 | 0.0767 | 89% | 0.0772 | 89% |
| Ratings + uncertainty ×4 | 0.0791 | 95% | 0.0793 | 94% |

- **Sampling rating uncertainty matters.** It made no difference to match-level RPS, but without it the season forecasts are overconfident: only 67% of final points totals land in the 80% range.
- **The width is about right as it is.** Widening it (×2, ×4) scores worse. Pooled title, top-four and relegation probabilities are well calibrated (`outputs/season_backtest_calibration.csv`).
- **xG beats goals** on the same two seasons: position RPS 0.0770 vs 0.0820, title Brier 0.165 vs 0.259. Two seasons is a small sample.
- **Early-season ratings are weak.** At gameweek 14, goals-only ratings barely beat "current table + luck" (0.088 vs 0.087). This is where a prior from last season or the market should help most.
- On the two xG seasons, fixed ratings score better on the title alone, because both champions (Liverpool, Arsenal) were clear favourites. Over ten seasons, sampling uncertainty wins on the title too.

### Forecast

The latest run is in `outputs/forecast_<date>.csv`.

## Notes and known gaps

- **League position:** after 14 games Chelsea are 7th, not 6th. Brentford are also on 22 points with a better goal difference.
- **Manager changes:** `reference/manager_changes.csv` was written from memory and stops at early January 2026. Check it against Wikipedia before relying on it.
- **Goals prevented:** players are matched to teams using the season-level `players.csv`, so a goalkeeper who moved clubs mid-season is credited to his current club.
- **Points test:** the reference table in `tests/data/` came from a model summary of the Sky Sports table, not a verbatim copy. It matches our rebuilt table on every row.

## Sources

FPL Core Insights (FotMob-derived match data); football-data.co.uk (odds). Credit both on published charts.
