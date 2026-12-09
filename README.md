# Premier League Title Model

xG-based team ratings, Dixon-Coles scorelines and a 10,000-season Monte Carlo simulation of the rest of the 2026/27 Premier League. Data comes from [FPL Core Insights](https://github.com/olbauday/FPL-Core-Insights). Bookmaker odds come from [football-data.co.uk](https://www.football-data.co.uk).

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
python src/prior.py            # outputs/prior_tuning.csv (about 2 minutes)
python src/season_backtest.py --study prior   # outputs/season_backtest_prior_*.csv
pytest -q
```

To refresh the data, run `git pull` inside `data/fplcore`.

## Model

- **Ratings:** Poisson regression on this season's xG, one row per team per match: `log E[xG] = base + home + attack_i - defence_j`. Attack and defence are coded to sum to zero. The covariance uses a quasi-Poisson dispersion, because xG is less variable than Poisson goals (dispersion about 0.4).
- **Settings, chosen by backtest:** time decay `exp(-0.01 × days ago)` (half-life about 70 days).
- **Prior from the betting market:** the ridge penalty (strength 10) pulls ratings towards ratings implied by bookmaker odds instead of towards average. Each match's average home/draw/away and over/under 2.5 odds are converted into the two expected-goal numbers that reproduce them, then fitted with the same Poisson model and a faster time decay (0.02). The fit uses every match so far plus the next week's fixtures, whose odds are already out. That comes from football-data.co.uk for past matches and The Odds API (`ODDS_API_KEY` in `.env`) for upcoming ones. The prior matters most early in the season and fades as xG data builds up. Set `RATING_PRIOR = None` in `config.py` to turn it off.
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

### Priors

A rating prior gives early-season ratings somewhere better to start than "every team is average". `src/prior.py` builds two:

- **Last season:** last season's ratings kept at a share k. Promoted teams start at the average of the teams they replaced.
- **Market:** ratings implied by bookmaker odds, as described under Model.

Each was tuned on the match backtest from gameweek 3 (`outputs/prior_tuning.csv`), then tested in the season backtest with an extra checkpoint at about gameweek 3.

| | Position RPS, goals 2016-26 | Title Brier, goals 2016-26 | Position RPS, xG 2024-26 | Title Brier, xG 2024-26 | Top-four Brier, xG 2024-26 |
|---|---|---|---|---|---|
| No prior | 0.0894 | 0.536 | 0.0873 | 0.288 | 1.53 |
| Last-season prior | 0.0782 | 0.408 | 0.0833 | 0.320 | 1.40 |
| **Market prior (live model)** | **0.0725** | **0.361** | **0.0834** | **0.278** | **1.26** |
| Market ratings only | 0.0742 | 0.387 | 0.0849 | 0.343 | 1.20 |

- **The market prior wins.** Over ten seasons it beats no prior by a wide margin (standard errors about 0.004) and beats using market ratings alone. On the two xG seasons it ties the last-season prior on position RPS and is better on title and top-four odds.
- **Most of the gain is early.** At about gameweek 3, position RPS falls from 0.142 to 0.098 (goals). By gameweek 14 the xG model scores the same with or without a prior.
- **It is slightly overconfident early.** For goals ratings, 72 to 78% of final points totals land in the 80% range at gameweeks 7 to 14. With xG ratings it is 75 to 80%.
- **On 9 December 2026** the prior moves Arsenal from 54% to 63% for the title and Man City from 18% to 20%. Brighton fall from 10% to 5% and Bournemouth from 5% to 2%, because the market rates them lower than their xG so far.
- **Caveat:** the prior's strength was tuned on the same seasons it is scored on, and only two seasons have xG.
- **Fixed along the way:** in early-season simulations a few rating draws gave a team 15 or more expected goals in a match, which broke the 0-10 goal grid and was silently scored as 0-0. Simulated expected goals are now capped at 8.

### Forecast

The latest run is in `outputs/forecast_<date>.csv`.

## Notes and known gaps

- **League position:** after 14 games Chelsea are 7th, not 6th. Brentford are also on 22 points with a better goal difference.
- **Manager changes:** `reference/manager_changes.csv` was written from memory and stops at early January 2026. Check it against Wikipedia before relying on it.
- **Goals prevented:** players are matched to teams using the season-level `players.csv`, so a goalkeeper who moved clubs mid-season is credited to his current club.
- **Points test:** the reference table in `tests/data/` came from a model summary of the Sky Sports table, not a verbatim copy. It matches our rebuilt table on every row.

## Sources

FPL Core Insights (FotMob-derived match data); football-data.co.uk (odds). Credit both on published charts.
