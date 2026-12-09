"""Project-wide settings. Change values here, not in the code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FPLCORE = ROOT / "data" / "fplcore" / "data"
CLEAN = ROOT / "data" / "clean"
CACHE = ROOT / "data" / "cache"
OUTPUTS = ROOT / "outputs"

CURRENT_SEASON = "2026-2027"
HISTORY_SEASONS = ["2024-2025", "2025-2026"]

# Simulation
N_SIMS = 10_000
SEED = 2026
RHO = -0.107  # Dixon-Coles low-score correction, MLE on 2024/25 + 2025/26 goals (ratings.estimate_rho)

# Teams whose rating variance gets widened (mid-season manager changes).
# Values are multipliers on the variance of that team's attack/defence parameters.
MANAGER_CHANGE_VAR_MULT = 2.0
MANAGER_CHANGES_FILE = ROOT / "reference" / "manager_changes.csv"


def manager_changes(season: str = CURRENT_SEASON, before=None) -> list[str]:
    """Teams that changed manager in `season` (optionally before a date)."""
    import pandas as pd
    mc = pd.read_csv(MANAGER_CHANGES_FILE, comment="#", parse_dates=["date"])
    mc = mc[mc["season"] == season]
    if before is not None:
        mc = mc[mc["date"] < pd.Timestamp(before)]
    return sorted(set(mc["team"]))

# Chosen by the Phase 4 backtest (outputs/backtest_grid.csv), 2024/25 + 2025/26, GW7 onwards:
#   plain xG ratings RPS 0.2058 -> penalty 2, xi 0.01: 0.2042 (gain 0.0017, 95% CI -0.0040 to +0.0007).
RATING_PENALTY = 2.0   # ridge penalty on attack/defence
RATING_XI = 0.01       # time decay per day (half-life ~70 days)

# Goals-only ratings for seasons without xG (2016/17 to 2023/24, football-data.co.uk).
# Chosen by the match backtest in season_backtest.tune_goals (outputs/season_backtest_goals_tuning.csv).
GOALS_PENALTY = 5.0
GOALS_XI = 0.005

# Places
TOP_N = 4
RELEGATION_N = 3

# football-data.co.uk team names -> FPL Core names (Phase 5). Aliases are tried against each
# season's own team list, because FPL Core spells some promoted clubs differently by season.
FOOTBALL_DATA_NAMES = {
    "Man United": ["Man Utd"],
    "Tottenham": ["Spurs"],
    "Ipswich": ["Ipswich", "Ipswich Town"],
    "Hull": ["Hull City", "Hull"],
    "Coventry": ["Coventry City", "Coventry"],
    "Leeds": ["Leeds", "Leeds United"],
    "Sunderland": ["Sunderland"],
    "Nott'm Forest": ["Nott'm Forest"],
}

# PitchAPI (Phase 6c). The key lives in .env as PITCHAPI_KEY (never committed).
PITCHAPI_PL_LEAGUE_ID = "l_4WFCIZ"   # English Premier League; free plan, seasons 2021/22 to 2026/27
PITCHAPI_CACHE = CACHE / "pitchapi"

# The Odds API: live pre-match odds for upcoming fixtures. Key in .env as ODDS_API_KEY.
# Free plan: 500 credits a month; one request for EPL head-to-head odds in one region costs 1 credit.
# It has no Premier League title (outright) market, so title odds come from simulating market-implied ratings.
ODDS_API_SPORT = "soccer_epl"

# The Odds API team names -> FPL Core names (only those that differ).
ODDS_API_NAMES = {
    "AFC Bournemouth": "Bournemouth",
    "Brighton and Hove Albion": "Brighton",
    "Ipswich": "Ipswich Town",
    "Hull": "Hull City",
    "Coventry": "Coventry City",
    "Leeds United": "Leeds",
    "Manchester City": "Man City",
    "Manchester United": "Man Utd",
    "Newcastle United": "Newcastle",
    "Nottingham Forest": "Nott'm Forest",
    "Tottenham Hotspur": "Spurs",
    "Wolverhampton Wanderers": "Wolves",
    "West Ham United": "West Ham",
}

# Prior on ratings for the live forecast: None, "last_season" or "market" (see src/prior.py).
# Only switch it on if it beats "no prior" in the season backtest (outputs/season_backtest_prior_summary.csv).
# Chosen 9 Dec 2026: the market prior won the season backtest on both data sets (position RPS, goals
# 2016-26: 0.0725 vs 0.0894 with no prior; xG 2024-26: 0.0834 vs 0.0873). Settings from outputs/prior_tuning.csv.
RATING_PRIOR = "market"
PRIOR_PENALTY = 10.0
PRIOR_K = None
PRIOR_MARKET_XI = 0.02
