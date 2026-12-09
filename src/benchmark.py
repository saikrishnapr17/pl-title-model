"""Phase 5: compare the model with bookmaker odds (football-data.co.uk average odds).

Downloads E0.csv per season into data/cache/football-data/ if missing, removes the margin
(1/odds, normalised), and scores bookmakers with RPS on exactly the backtest's matches.
Also tests a blend of model and odds.
"""
from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import backtest  # noqa: E402
from load import team_names  # noqa: E402

FD_DIR = config.CACHE / "football-data"


def _code(season: str) -> str:  # "2024-2025" -> "2425"
    a, b = season.split("-")
    return a[2:] + b[2:]


def fetch_football_data(season: str, league: str = "E0", max_age_hours: float = 24) -> Path:
    """Cached path to a football-data.co.uk season file.

    Past seasons are downloaded once. The current season's file is refreshed when its copy is
    older than max_age_hours, because it changes every week.
    """
    FD_DIR.mkdir(parents=True, exist_ok=True)
    f = FD_DIR / f"{league}_{_code(season)}.csv"
    stale = season == config.CURRENT_SEASON and f.exists() and (time.time() - f.stat().st_mtime) > max_age_hours * 3600
    if not f.exists() or stale:
        req = urllib.request.Request(f"https://www.football-data.co.uk/mmz4281/{_code(season)}/{league}.csv",
                                     headers={"User-Agent": "Mozilla/5.0 (pl-title-model)"})
        with urllib.request.urlopen(req, timeout=60) as r:
            body = r.read()
        if b"Div" not in body[:10]:
            raise ValueError(f"football-data {league} {season}: unexpected response")
        f.write_bytes(body)
    return f


def fd_to_fpl(name: str, fpl_names: set[str], season: str = "") -> str:
    """football-data.co.uk team name -> the FPL Core name used in that season."""
    for cand in config.FOOTBALL_DATA_NAMES.get(name, []) + [name]:
        if cand in fpl_names:
            return cand
    raise KeyError(f"{season}: no FPL Core name for football-data team {name!r}")


def load_odds(season: str, league: str = "E0") -> pd.DataFrame:
    f = fetch_football_data(season, league)
    d = pd.read_csv(f, encoding="latin-1").dropna(subset=["HomeTeam"]).copy()
    d["date"] = pd.to_datetime(d["Date"], dayfirst=True)
    names = set(team_names(season).values())
    d["home_team"] = d.HomeTeam.map(lambda t: fd_to_fpl(t, names, season))
    d["away_team"] = d.AwayTeam.map(lambda t: fd_to_fpl(t, names, season))
    for prefix, cols in [("bk", ["AvgH", "AvgD", "AvgA"]), ("bkc", ["AvgCH", "AvgCD", "AvgCA"])]:
        if set(cols) <= set(d):
            inv = 1 / d[cols].to_numpy(float)
            p = inv / inv.sum(1, keepdims=True)
            d[f"{prefix}_home"], d[f"{prefix}_draw"], d[f"{prefix}_away"] = p.T
    d["season"] = season
    return d


def attach_odds(pred: pd.DataFrame) -> pd.DataFrame:
    odds = pd.concat([load_odds(s) for s in pred.season.unique()])
    keep = ["season", "home_team", "away_team", "date", "bk_home", "bk_draw", "bk_away", "bkc_home", "bkc_draw", "bkc_away"]
    out = pred.merge(odds[keep], on=["season", "home_team", "away_team"], how="left")
    gap = (out.kickoff_time.dt.normalize() - out.date).abs().dt.days
    if out.bk_home.isna().any() or (gap > 1).any():
        raise ValueError("some backtest matches have no odds or a mismatched date")
    return out


def main():
    _, pred = backtest.evaluate(backtest.make_rating_model(rho=config.RHO, penalty=config.RATING_PENALTY,
                                                           xi=config.RATING_XI))
    d = attach_odds(pred)
    y = backtest.outcomes(d)
    model = d[["p_home", "p_draw", "p_away"]].to_numpy()
    rows = {"model": backtest.rps(model, y)}
    rows["bookmakers (average, pre-match)"] = backtest.rps(d[["bk_home", "bk_draw", "bk_away"]].to_numpy(), y)
    if d.bkc_home.notna().all():
        rows["bookmakers (average, closing)"] = backtest.rps(d[["bkc_home", "bkc_draw", "bkc_away"]].to_numpy(), y)
    bk = d[["bk_home", "bk_draw", "bk_away"]].to_numpy()
    for w in [0.9, 0.7, 0.5, 0.3]:
        rows[f"blend {int(w * 100)}% model / {int(round((1 - w) * 100))}% odds"] = backtest.rps(w * model + (1 - w) * bk, y)
    res = pd.DataFrame({k: {"rps": v.mean(), **{s: v[d.season.eq(s)].mean() for s in d.season.unique()}}
                        for k, v in rows.items()}).T
    gap = rows["model"] - rows["bookmakers (average, pre-match)"]
    rng = np.random.default_rng(0)
    bs = [gap[rng.integers(0, len(gap), len(gap))].mean() for _ in range(5000)]
    print(res.round(4).to_string())
    print(f"\nmodel minus bookmakers: {gap.mean():+.4f} RPS (95% CI {np.percentile(bs, 2.5):+.4f} to "
          f"{np.percentile(bs, 97.5):+.4f}), n={len(d)}")
    res.to_csv(config.OUTPUTS / "benchmark.csv")
    return res


if __name__ == "__main__":
    main()
