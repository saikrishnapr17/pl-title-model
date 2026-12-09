"""Phase 1: load and clean FPL Core Premier League data.

Public functions:
    load_matches(seasons)       one row per match
    load_team_matches(seasons)  two rows per match (team perspective, for/against)
    load_fixtures()             current season's unplayed matches
    league_table(team_matches)  points table from finished matches
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

# Per-side stats we keep (each exists as home_<x> and away_<x>).
SIDE_STATS = {
    "score": "goals",
    "expected_goals_xg": "xg",
    "non_penalty_xg": "npxg",
    "xg_open_play": "xg_open_play",
    "xg_set_play": "xg_set_play",
    "xg_on_target_xgot": "xgot",
    "touches_in_opposition_box": "box_touches",
    "opposition_half": "opp_half_passes",
    "total_shots": "shots",
    "shots_on_target": "shots_on_target",
}


# ---------------------------------------------------------------- helpers
def _to_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().eq("true")


def _to_num(s: pd.Series) -> pd.Series:
    if s.dtype == object:
        s = s.astype(str).str.replace("%", "", regex=False).str.strip().replace({"": np.nan, "nan": np.nan})
    return pd.to_numeric(s, errors="coerce")


def _season_dir(season: str) -> Path:
    return config.FPLCORE / season


def _match_files(season: str) -> list[Path]:
    d = _season_dir(season)
    pl = d / "By Tournament" / "Premier League"
    if pl.exists():
        return sorted(pl.glob("GW*/matches.csv"))
    return sorted((d / "matches").glob("**/matches.csv"))


def _pms_files(season: str) -> list[Path]:
    d = _season_dir(season)
    pl = d / "By Tournament" / "Premier League"
    if pl.exists():
        return sorted(pl.glob("GW*/playermatchstats.csv"))
    return sorted((d / "playermatchstats").glob("**/playermatchstats.csv"))


def team_names(season: str) -> dict[int, str]:
    d = _season_dir(season)
    f = d / "teams.csv" if (d / "teams.csv").exists() else d / "teams" / "teams.csv"
    t = pd.read_csv(f)
    return dict(zip(t["code"].astype(int), t["name"]))


def _read_raw(season: str) -> pd.DataFrame:
    frames = [pd.read_csv(f, low_memory=False) for f in _match_files(season)]
    if not frames:
        raise FileNotFoundError(f"No matches.csv for {season}")
    raw = pd.concat(frames, ignore_index=True)
    if "tournament" in raw:
        raw = raw[raw["tournament"].isna() | raw["tournament"].eq("prem")]
    # The same match sits in several GW folders; keep the most complete copy.
    raw = raw.copy()
    raw["_finished"] = _to_bool(raw["finished"])
    raw = raw.sort_values("_finished").drop_duplicates("match_id", keep="last")
    return raw


def _goals_prevented(season: str) -> pd.DataFrame:
    """Sum goals_prevented per team per match (from per-player rows)."""
    files = _pms_files(season)
    if not files:
        return pd.DataFrame(columns=["match_id", "team_code", "goals_prevented"])
    pms = pd.concat([pd.read_csv(f, usecols=lambda c: c in {"player_id", "match_id", "goals_prevented", "minutes_played"})
                     for f in files], ignore_index=True).drop_duplicates(["player_id", "match_id"])
    d = _season_dir(season)
    players_f = d / "players.csv" if (d / "players.csv").exists() else d / "players" / "players.csv"
    # Season-level player -> team mapping. Fine for goalkeepers, who rarely move mid-season.
    pl = pd.read_csv(players_f)[["player_id", "team_code"]].drop_duplicates("player_id")
    pms = pms.merge(pl, on="player_id", how="left")
    pms["goals_prevented"] = _to_num(pms["goals_prevented"]).fillna(0)
    out = pms.groupby(["match_id", "team_code"], as_index=False)["goals_prevented"].sum()
    out["team_code"] = out["team_code"].astype("Int64")
    return out


# ---------------------------------------------------------------- public API
def load_matches(seasons: list[str] | str | None = None, finished_only: bool = False) -> pd.DataFrame:
    """One row per Premier League match."""
    if seasons is None:
        seasons = config.HISTORY_SEASONS + [config.CURRENT_SEASON]
    if isinstance(seasons, str):
        seasons = [seasons]
    out = []
    for season in seasons:
        raw = _read_raw(season)
        names = team_names(season)
        df = pd.DataFrame({
            "season": season,
            "match_id": raw["match_id"].astype(str),
            "gameweek": _to_num(raw["gameweek"]).astype("Int64"),
            "kickoff_time": pd.to_datetime(raw["kickoff_time"], utc=True, format="mixed").dt.tz_convert(None),
            "finished": raw["_finished"],
            "home_code": _to_num(raw["home_team"]).astype("Int64"),
            "away_code": _to_num(raw["away_team"]).astype("Int64"),
        })
        df["home_team"] = df["home_code"].map(names)
        df["away_team"] = df["away_code"].map(names)
        for col, name in SIDE_STATS.items():
            for side in ("home", "away"):
                src = f"{side}_{col}"
                df[f"{side}_{name}"] = _to_num(raw[src]) if src in raw else np.nan
        gp = _goals_prevented(season)
        for side in ("home", "away"):
            g = gp.rename(columns={"team_code": f"{side}_code", "goals_prevented": f"{side}_goals_prevented"})
            g["match_id"] = g["match_id"].astype(str)
            df = df.merge(g, on=["match_id", f"{side}_code"], how="left")
        missing = df.loc[df["home_team"].isna() | df["away_team"].isna()]
        if len(missing):
            raise ValueError(f"{season}: {len(missing)} matches with unmapped team codes")
        out.append(df)
    m = pd.concat(out, ignore_index=True).sort_values(["kickoff_time", "match_id"]).reset_index(drop=True)
    if finished_only:
        m = m[m["finished"]].reset_index(drop=True)
    return m


def load_team_matches(seasons: list[str] | str | None = None, finished_only: bool = True) -> pd.DataFrame:
    """Two rows per match, one per team, with <stat>_for and <stat>_against columns."""
    m = load_matches(seasons, finished_only=finished_only)
    stats = list(SIDE_STATS.values()) + ["goals_prevented"]
    rows = []
    for side, opp, is_home in (("home", "away", 1), ("away", "home", 0)):
        t = m[["season", "match_id", "gameweek", "kickoff_time", "finished"]].copy()
        t["team"] = m[f"{side}_team"]
        t["opponent"] = m[f"{opp}_team"]
        t["home"] = is_home
        for s in stats:
            t[f"{s}_for"] = m[f"{side}_{s}"]
            t[f"{s}_against"] = m[f"{opp}_{s}"]
        rows.append(t)
    tm = pd.concat(rows, ignore_index=True)
    gf, ga = tm["goals_for"], tm["goals_against"]
    tm["points"] = np.where(gf > ga, 3, np.where(gf == ga, 1, 0))
    tm.loc[gf.isna(), "points"] = np.nan
    return tm.sort_values(["kickoff_time", "match_id", "home"], ascending=[True, True, False]).reset_index(drop=True)


def load_fixtures(season: str | None = None) -> pd.DataFrame:
    """This season's matches not yet played."""
    m = load_matches(season or config.CURRENT_SEASON)
    cols = ["season", "match_id", "gameweek", "kickoff_time", "home_team", "away_team"]
    return m.loc[~m["finished"], cols].reset_index(drop=True)


def league_table(team_matches: pd.DataFrame) -> pd.DataFrame:
    tm = team_matches[team_matches["finished"]]
    t = tm.groupby("team").agg(
        played=("match_id", "size"),
        won=("points", lambda p: (p == 3).sum()),
        drawn=("points", lambda p: (p == 1).sum()),
        lost=("points", lambda p: (p == 0).sum()),
        gf=("goals_for", "sum"), ga=("goals_against", "sum"),
        xg=("xg_for", "sum"), xga=("xg_against", "sum"),
        points=("points", "sum"),
    )
    t["gd"] = t["gf"] - t["ga"]
    t = t.astype({c: int for c in ["won", "drawn", "lost", "gf", "ga", "points", "gd"]})
    t = t.sort_values(["points", "gd", "gf"], ascending=False)
    t.insert(0, "pos", range(1, len(t) + 1))
    return t


def build_clean() -> None:
    """Write cleaned Parquet tables to data/clean/."""
    config.CLEAN.mkdir(parents=True, exist_ok=True)
    seasons = config.HISTORY_SEASONS + [config.CURRENT_SEASON]
    load_matches(seasons).to_parquet(config.CLEAN / "matches.parquet", index=False)
    load_team_matches(seasons).to_parquet(config.CLEAN / "team_matches.parquet", index=False)
    load_fixtures().to_parquet(config.CLEAN / "fixtures.parquet", index=False)


if __name__ == "__main__":
    build_clean()
    tm = load_team_matches(config.CURRENT_SEASON)
    print(league_table(tm).to_string())
