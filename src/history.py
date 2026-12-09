"""Past seasons from football-data.co.uk, in the same shape as load.py's tables, plus final tables.

football-data.co.uk has results and odds back to the 1990s but no xG, so these seasons are used for
goals-only ratings and for market (odds-implied) ratings.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from benchmark import fetch_football_data  # noqa: E402
from load import league_table  # noqa: E402

DEDUCTIONS_FILE = config.ROOT / "reference" / "points_deductions.csv"


def fd_matches(season: str) -> pd.DataFrame:
    """Raw football-data.co.uk rows for a season, sorted by date, with a stable match_id."""
    d = pd.read_csv(fetch_football_data(season), encoding="latin-1").dropna(subset=["HomeTeam"]).copy()
    d["kickoff_time"] = pd.to_datetime(d["Date"], dayfirst=True, format="mixed")
    d = d.sort_values(["kickoff_time", "HomeTeam"]).reset_index(drop=True)
    d["match_id"] = [f"fd{season}-{i}" for i in range(len(d))]
    d["gameweek"] = d.index // 10 + 1  # pseudo-gameweek, used only by the match backtest's start_gw
    return d

def fd_team_matches(season: str) -> pd.DataFrame:
    """football-data.co.uk results in the same two-rows-per-match shape as load_team_matches."""
    d = fd_matches(season).dropna(subset=["FTHG"])
    if len(d) != 380:
        raise ValueError(f"{season}: {len(d)} matches in football-data file, expected 380")
    rows = []
    for side, opp, gf, ga, is_home in (("HomeTeam", "AwayTeam", "FTHG", "FTAG", 1), ("AwayTeam", "HomeTeam", "FTAG", "FTHG", 0)):
        rows.append(pd.DataFrame({
            "season": season, "match_id": d.match_id, "gameweek": d.gameweek, "kickoff_time": d.kickoff_time,
            "finished": True, "team": d[side], "opponent": d[opp], "home": is_home,
            "goals_for": d[gf].astype(float), "goals_against": d[ga].astype(float),
            "xg_for": np.nan, "xg_against": np.nan,
        }))
    tm = pd.concat(rows, ignore_index=True)
    tm["points"] = np.where(tm.goals_for > tm.goals_against, 3, np.where(tm.goals_for == tm.goals_against, 1, 0))
    return tm.sort_values(["kickoff_time", "match_id", "home"], ascending=[True, True, False]).reset_index(drop=True)


def matches_from_team_matches(tm: pd.DataFrame) -> pd.DataFrame:
    """One row per match (home perspective), with the columns backtest.evaluate needs."""
    h = tm[tm.home == 1].rename(columns={"team": "home_team", "opponent": "away_team",
                                         "goals_for": "home_goals", "goals_against": "away_goals"})
    m = h[["season", "match_id", "gameweek", "kickoff_time", "home_team", "away_team", "home_goals", "away_goals"]]
    m = m.sort_values(["kickoff_time", "match_id"]).reset_index(drop=True)
    m["date"] = m.kickoff_time.dt.normalize()
    return m


def deductions(season: str, before: pd.Timestamp | None = None) -> pd.Series:
    d = pd.read_csv(DEDUCTIONS_FILE, comment="#", parse_dates=["date"])
    d = d[d.season == season]
    if before is not None:
        d = d[d.date < before]
    return d.groupby("team").points.sum()


def table_with_deductions(tm: pd.DataFrame, season: str, before: pd.Timestamp | None = None) -> pd.DataFrame:
    t = league_table(tm).drop(columns="pos")
    t["points"] = t["points"].add(deductions(season, before), fill_value=0).astype(int)
    t = t.sort_values(["points", "gd", "gf"], ascending=False)
    t["pos"] = range(1, len(t) + 1)
    return t
