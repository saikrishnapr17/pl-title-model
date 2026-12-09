"""Phase 4: walk-forward backtest scored by ranked probability score (RPS).

For every match from gameweek 7 onwards in the test seasons, fit on matches kicked off
before that match's date (same season only) and predict home / draw / away.
Lower RPS is better.

Usage:
    python src/backtest.py            # baselines + settings grid, writes outputs/backtest_grid.csv
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from load import load_matches, load_team_matches  # noqa: E402
from ratings import dc_grid, fit_ratings, outcome_probs  # noqa: E402

START_GW = 7


def rps(probs: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    """Ranked probability score per match. probs (k, 3) H/D/A; outcome 0=H, 1=D, 2=A."""
    obs = np.eye(3)[outcome]
    cp, co = np.cumsum(probs, 1)[:, :2], np.cumsum(obs, 1)[:, :2]
    return ((cp - co) ** 2).sum(1) / 2


def outcomes(m: pd.DataFrame) -> np.ndarray:
    return np.where(m.home_goals > m.away_goals, 0, np.where(m.home_goals == m.away_goals, 1, 2))


def test_set(seasons=None) -> pd.DataFrame:
    seasons = seasons or config.HISTORY_SEASONS
    m = load_matches(seasons, finished_only=True)
    m["date"] = m["kickoff_time"].dt.normalize()
    return m


def _walk(m: pd.DataFrame, tm: pd.DataFrame, predict_fn, start_gw: int = START_GW) -> np.ndarray:
    """Call predict_fn(train_team_matches, matches_on_date, season, date) -> (k, 3) for each match date."""
    out = np.full((len(m), 3), np.nan)
    for (season, date), grp in m[m.gameweek >= start_gw].groupby(["season", "date"]):
        train = tm[(tm.season == season) & (tm.kickoff_time < date)]
        out[m.index.get_indexer(grp.index)] = predict_fn(train, grp, season, date)
    return out


# ---------------------------------------------------------------- models
def model_home_only(train, grp, season, date):
    o = outcomes(train[train.home == 1].rename(columns={"goals_for": "home_goals", "goals_against": "away_goals"}))
    p = np.bincount(o, minlength=3) / len(o)
    return np.tile(p, (len(grp), 1))


def make_rating_model(target="xg_for", rho=config.RHO, penalty=0.0, xi=0.0, n_draws=0,
                      mgr_mult=1.0, seed=0):
    """Fitted Poisson ratings + Dixon-Coles. n_draws > 0 averages over sampled ratings."""
    rng = np.random.default_rng(seed)

    def fn(train, grp, season, date):
        r = fit_ratings(train, target=target, penalty=penalty, xi=xi, as_of=date)
        missing = set(grp.home_team) | set(grp.away_team)
        if not missing <= set(r.teams):
            raise ValueError(f"teams missing from training data: {missing - set(r.teams)}")
        if n_draws == 0:
            lh, la = r.expected_goals(grp.home_team, grp.away_team)
            return outcome_probs(dc_grid(lh, la, rho))
        vm = {t: mgr_mult for t in config.manager_changes(season, before=date)}
        P = r.sample(n_draws, rng, vm)
        n = len(r.teams)
        idx = {t: i for i, t in enumerate(r.teams)}
        h = grp.home_team.map(idx).to_numpy()
        a = grp.away_team.map(idx).to_numpy()
        lh = np.exp(P[:, [0]] + P[:, [1]] + P[:, 2 + h] - P[:, 2 + n + a])  # (draws, k)
        la = np.exp(P[:, [0]] + P[:, 2 + a] - P[:, 2 + n + h])
        p = outcome_probs(dc_grid(lh.ravel(), la.ravel(), rho)).reshape(n_draws, len(grp), 3)
        return p.mean(0)

    return fn


def model_xg_average(rho=config.RHO):
    """Simple xG average: each side's expected goals = mean of own xG for and opponent's xG against,
    scaled by league home/away xG ratios."""
    def fn(train, grp, season, date):
        f = train.groupby("team").xg_for.mean()
        a = train.groupby("team").xg_against.mean()
        hx, ax = train[train.home == 1].xg_for.mean(), train[train.home == 0].xg_for.mean()
        mean = (hx + ax) / 2
        lh = (f[grp.home_team].to_numpy() + a[grp.away_team].to_numpy()) / 2 * hx / mean
        la = (f[grp.away_team].to_numpy() + a[grp.home_team].to_numpy()) / 2 * ax / mean
        return outcome_probs(dc_grid(lh, la, rho))
    return fn


def evaluate(fn, m=None, tm=None, start_gw: int = START_GW) -> tuple[float, pd.DataFrame]:
    m = test_set() if m is None else m
    tm = load_team_matches(config.HISTORY_SEASONS) if tm is None else tm
    p = _walk(m, tm, fn, start_gw)
    ok = ~np.isnan(p).any(1)
    scores = rps(p[ok], outcomes(m[ok]))
    detail = m.loc[ok, ["season", "match_id", "gameweek", "kickoff_time", "home_team", "away_team",
                        "home_goals", "away_goals"]].copy()
    detail[["p_home", "p_draw", "p_away"]] = p[ok]
    detail["rps"] = scores
    return float(scores.mean()), detail


def main():
    m, tm = test_set(), load_team_matches(config.HISTORY_SEASONS)
    rows = []

    def record(name, fn, **settings):
        score, detail = evaluate(fn, m, tm)
        by_season = detail.groupby("season").rps.mean().to_dict()
        rows.append({"model": name, **settings, "rps": score, **{f"rps_{k}": v for k, v in by_season.items()},
                     "n": len(detail)})
        print(f"{name:<28} {settings} RPS={score:.4f}", flush=True)
        return detail

    record("home advantage only", model_home_only)
    record("goals ratings", make_rating_model(target="goals_for"))
    record("simple xG average", model_xg_average())

    for rho, pen, xi in itertools.product([0.0, -0.05, config.RHO, -0.15], [0.0, 2.0, 5.0, 10.0, 20.0],
                                          [0.0, 0.002, 0.005, 0.01]):
        record("xG ratings", make_rating_model(rho=rho, penalty=pen, xi=xi), rho=rho, penalty=pen, xi=xi)

    grid = pd.DataFrame(rows)
    best = grid[grid.model == "xG ratings"].sort_values("rps").iloc[0]
    print(f"\nbest point-estimate settings: rho={best.rho} penalty={best.penalty} xi={best.xi} RPS={best.rps:.4f}")

    # Does integrating rating uncertainty help, and how wide should manager changes be?
    for mult in [1.0, 2.0, 4.0]:
        record("xG ratings + uncertainty", make_rating_model(rho=best.rho, penalty=best.penalty, xi=best.xi,
                                                              n_draws=200, mgr_mult=mult),
               rho=best.rho, penalty=best.penalty, xi=best.xi, mgr_mult=mult)

    grid = pd.DataFrame(rows)
    config.OUTPUTS.mkdir(exist_ok=True)
    grid.to_csv(config.OUTPUTS / "backtest_grid.csv", index=False)
    _, detail = evaluate(make_rating_model(rho=best.rho, penalty=best.penalty, xi=best.xi), m, tm)
    detail.to_csv(config.OUTPUTS / "backtest_predictions.csv", index=False)
    return grid


if __name__ == "__main__":
    main()
