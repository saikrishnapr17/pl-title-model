"""Season-level backtest: are the simulated title, top-four and relegation odds calibrated?

The match backtest (backtest.py) scores next-gameweek predictions. This one freezes a full
season forecast at several points in past seasons and scores it against the final table.

Two data sets:
    goals  2016/17 to 2025/26 from football-data.co.uk (no xG), ratings fitted on goals
    xg     2024/25 and 2025/26 from FPL Core, ratings fitted on xG (the live model)

Checkpoints are "after k matches" (70 ~ gameweek 7, 140 ~ 14, ...): matches are sorted by date,
the cutoff is the date of match k + 1, and everything before that date is known.

Usage:
    python src/season_backtest.py            # tune goals ratings, run everything, write outputs
    python src/season_backtest.py --n 2000   # faster, noisier
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from backtest import evaluate, make_rating_model  # noqa: E402
from benchmark import fetch_football_data  # noqa: E402
from load import league_table, load_team_matches  # noqa: E402
from ratings import fit_ratings  # noqa: E402
from simulate import simulate  # noqa: E402

GOALS_SEASONS = [f"{y}-{y + 1}" for y in range(2016, 2026)]
XG_SEASONS = config.HISTORY_SEASONS
CHECKPOINTS = [70, 140, 210, 280]
DEDUCTIONS_FILE = config.ROOT / "reference" / "points_deductions.csv"


# ---------------------------------------------------------------- data
def fd_team_matches(season: str) -> pd.DataFrame:
    """football-data.co.uk results in the same two-rows-per-match shape as load_team_matches."""
    d = pd.read_csv(fetch_football_data(season), encoding="latin-1").dropna(subset=["HomeTeam", "FTHG"]).copy()
    d["kickoff_time"] = pd.to_datetime(d["Date"], dayfirst=True, format="mixed")
    d = d.sort_values(["kickoff_time", "HomeTeam"]).reset_index(drop=True)
    if len(d) != 380:
        raise ValueError(f"{season}: {len(d)} matches in football-data file, expected 380")
    d["match_id"] = [f"fd{season}-{i}" for i in range(len(d))]
    d["gameweek"] = d.index // 10 + 1  # pseudo-gameweek, used only by the match backtest's START_GW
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


# ---------------------------------------------------------------- models
@dataclasses.dataclass(frozen=True)
class Variant:
    name: str
    target: str = "xg_for"
    penalty: float | None = None   # None = config default
    xi: float | None = None
    sample: bool = True            # draw ratings from their uncertainty in each simulated season
    cov_mult: float = 1.0          # scale the whole rating covariance (tests over/under-confidence)


def variants(target: str, penalty: float, xi: float) -> list[Variant]:
    kw = dict(target=target, penalty=penalty, xi=xi)
    return [
        Variant("table + luck only", target=target, penalty=1e6, xi=0.0, sample=False),
        Variant("ratings, fixed", sample=False, **kw),
        Variant("ratings + uncertainty", **kw),
        Variant("ratings + uncertainty x2", cov_mult=2.0, **kw),
        Variant("ratings + uncertainty x4", cov_mult=4.0, **kw),
    ]


def forecast(v: Variant, tm: pd.DataFrame, season: str, cutoff: pd.Timestamp, n_sims: int, seed: int):
    train = tm[tm.kickoff_time < cutoff]
    rest = tm[(tm.kickoff_time >= cutoff) & (tm.home == 1)]
    fixtures = rest.rename(columns={"team": "home_team", "opponent": "away_team"})[["home_team", "away_team"]]
    r = fit_ratings(train, target=v.target, penalty=v.penalty, xi=v.xi, as_of=cutoff,
                    teams=sorted(set(tm.team)))
    if v.cov_mult != 1.0:
        r = dataclasses.replace(r, cov=r.cov * v.cov_mult)
    # manager_changes.csv uses FPL Core names; translate for football-data seasons.
    to_fd = {alias: fd for fd, aliases in config.FOOTBALL_DATA_NAMES.items() for alias in aliases}
    changed = [t if t in r.teams else to_fd.get(t, t) for t in config.manager_changes(season, before=cutoff)]
    var_mult = {t: config.MANAGER_CHANGE_VAR_MULT for t in changed}
    table = table_with_deductions(train, season, before=cutoff)
    return simulate(r, table, fixtures.reset_index(drop=True), n_sims=n_sims, var_mult=var_mult, seed=seed,
                    sample_ratings=v.sample)


# ---------------------------------------------------------------- scoring
def score(res, final: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Score one frozen forecast against the final table."""
    n = len(res.teams)
    actual_pos = final.pos.reindex(res.teams).to_numpy()
    actual_pts = final.points.reindex(res.teams).to_numpy()
    pos_p = np.stack([(res.position == k).mean(0) for k in range(1, n + 1)], axis=1)  # (team, position)
    obs = (actual_pos[:, None] == np.arange(1, n + 1)[None, :]).astype(float)
    pos_rps = ((np.cumsum(pos_p, 1) - np.cumsum(obs, 1))[:, :-1] ** 2).sum(1) / (n - 1)

    p_title, p_top4 = pos_p[:, 0], pos_p[:, :config.TOP_N].sum(1)
    p_rel = pos_p[:, n - config.RELEGATION_N:].sum(1)
    y_title, y_top4, y_rel = actual_pos == 1, actual_pos <= config.TOP_N, actual_pos > n - config.RELEGATION_N
    p10, p90 = np.percentile(res.points, [10, 90], axis=0)
    champ = int(np.flatnonzero(y_title)[0])
    metrics = {
        "title_brier": float(((p_title - y_title) ** 2).sum()),
        "title_logloss": float(-np.log(max(p_title[champ], 1 / (2 * len(res.points))))),
        "top4_brier": float(((p_top4 - y_top4) ** 2).sum()),
        "relegation_brier": float(((p_rel - y_rel) ** 2).sum()),
        "position_rps": float(pos_rps.mean()),
        "points_in_80pct_interval": float(((actual_pts >= p10) & (actual_pts <= p90)).mean()),
        "points_mae": float(np.abs(res.points.mean(0) - actual_pts).mean()),
    }
    teams = pd.DataFrame({
        "team": res.teams, "p_title": p_title, "p_top4": p_top4, "p_relegation": p_rel,
        "exp_points": res.points.mean(0), "p10_points": p10, "p90_points": p90,
        "actual_points": actual_pts, "actual_pos": actual_pos,
    })
    return metrics, teams


def run_dataset(label: str, seasons: list[str], load_fn, vs: list[Variant], n_sims: int):
    rows, team_rows = [], []
    for season in seasons:
        tm = load_fn(season)
        final = table_with_deductions(tm, season)
        dates = tm[tm.home == 1].kickoff_time.sort_values().dt.normalize().to_numpy()
        for k in CHECKPOINTS:
            cutoff = pd.Timestamp(dates[k])
            for vi, v in enumerate(vs):
                # Same seed for every variant at a checkpoint, so differences are not simulation noise.
                res = forecast(v, tm, season, cutoff, n_sims, seed=config.SEED + k)
                m, t = score(res, final)
                played = int((tm[tm.home == 1].kickoff_time < cutoff).sum())
                rows.append({"data": label, "variant": v.name, "season": season, "checkpoint": k,
                             "matches_known": played, "cutoff": cutoff.date(), **m})
                team_rows.append(t.assign(data=label, variant=v.name, season=season, checkpoint=k))
            print(f"  {label} {season} after {k:>3} matches: "
                  + " ".join(f"{r['position_rps']:.4f}" for r in rows[-len(vs):]) + "  (position RPS by variant)",
                  flush=True)
    return rows, team_rows


# ---------------------------------------------------------------- tuning (goals ratings)
def tune_goals(seasons: list[str]) -> pd.DataFrame:
    """Pick penalty and time decay for goals-only ratings with the match backtest (from pseudo-gameweek 7)."""
    tm = pd.concat([fd_team_matches(s) for s in seasons], ignore_index=True)
    m = matches_from_team_matches(tm)
    rows = []
    for pen, xi in itertools.product([2.0, 5.0, 10.0, 20.0], [0.0, 0.005, 0.01]):
        rps_, _ = evaluate(make_rating_model(target="goals_for", penalty=pen, xi=xi), m, tm)
        rows.append({"penalty": pen, "xi": xi, "rps": rps_})
        print(f"  goals ratings penalty={pen:<4} xi={xi:<5} RPS={rps_:.4f}", flush=True)
    return pd.DataFrame(rows).sort_values("rps")


# ---------------------------------------------------------------- reporting
METRICS = ["position_rps", "title_brier", "title_logloss", "top4_brier", "relegation_brier",
           "points_in_80pct_interval", "points_mae"]


def calibration(teams: pd.DataFrame) -> pd.DataFrame:
    """Pooled reliability table: predicted vs observed frequency, binned."""
    out = []
    bins = [0, 0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98, 1.0001]
    for (data, variant), g in teams.groupby(["data", "variant"]):
        for ev, p, y in [("title", g.p_title, g.actual_pos == 1), ("top4", g.p_top4, g.actual_pos <= config.TOP_N),
                         ("relegation", g.p_relegation, g.actual_pos > 20 - config.RELEGATION_N)]:
            b = pd.cut(p, bins, right=False)
            c = pd.DataFrame({"p": p, "y": y.astype(float), "bin": b}).groupby("bin", observed=True).agg(
                n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
            out.append(c.reset_index().assign(data=data, variant=variant, event=ev))
    return pd.concat(out, ignore_index=True)[["data", "variant", "event", "bin", "n", "predicted", "observed"]]


def summarise(detail: pd.DataFrame) -> pd.DataFrame:
    """Mean of each metric per data set and variant, with the spread across seasons."""
    per_season = detail.groupby(["data", "variant", "season"])[METRICS].mean()
    g = per_season.groupby(["data", "variant"])
    mean, se = g.mean(), g.std() / np.sqrt(g.size().to_numpy()[:, None])
    out = mean.copy()
    for c in ["position_rps", "title_brier"]:
        out[f"{c}_se"] = se[c]
    return out


def main(n_sims: int = 5000):
    t0 = time.time()
    config.OUTPUTS.mkdir(exist_ok=True)

    print("Tuning goals-only ratings on the match backtest (2016/17 to 2025/26):")
    tune = tune_goals(GOALS_SEASONS)
    tune.to_csv(config.OUTPUTS / "season_backtest_goals_tuning.csv", index=False)
    best = tune.iloc[0]
    print(f"  -> penalty={best.penalty} xi={best.xi}\n")

    print("Season forecasts:")
    rows, teams = [], []
    for label, seasons, load_fn, target, pen, xi in [
        ("goals 2016-2026", GOALS_SEASONS, fd_team_matches, "goals_for", best.penalty, best.xi),
        ("goals 2024-2026", XG_SEASONS, fd_team_matches, "goals_for", best.penalty, best.xi),
        ("xg 2024-2026", XG_SEASONS, load_team_matches, "xg_for", config.RATING_PENALTY, config.RATING_XI),
    ]:
        if label == "goals 2024-2026":  # same forecasts as the long run, just reported on the xG seasons
            r_, t_ = [r for r in rows if r["season"] in seasons], [t for t in teams if t.season.iloc[0] in seasons]
            rows += [{**r, "data": label} for r in r_]
            teams += [t.assign(data=label) for t in t_]
            continue
        r_, t_ = run_dataset(label, seasons, load_fn, variants(target, pen, xi), n_sims)
        rows += r_
        teams += t_

    detail = pd.DataFrame(rows)
    teams = pd.concat(teams, ignore_index=True)
    summary = summarise(detail)
    cal = calibration(teams)
    by_checkpoint = detail.groupby(["data", "variant", "checkpoint"])[METRICS].mean()

    detail.to_csv(config.OUTPUTS / "season_backtest.csv", index=False)
    teams.to_csv(config.OUTPUTS / "season_backtest_predictions.csv", index=False)
    summary.to_csv(config.OUTPUTS / "season_backtest_summary.csv")
    by_checkpoint.to_csv(config.OUTPUTS / "season_backtest_by_checkpoint.csv")
    cal.to_csv(config.OUTPUTS / "season_backtest_calibration.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nSummary (lower is better, except points_in_80pct_interval which should be near 0.80):")
    print(summary.round(4).to_string())
    print("\nBy checkpoint, position RPS and 80% interval coverage:")
    print(by_checkpoint[["position_rps", "points_in_80pct_interval"]].unstack("checkpoint").round(3).to_string())
    print(f"\n{time.time() - t0:.0f}s")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="simulated seasons per forecast")
    main(ap.parse_args().n)
