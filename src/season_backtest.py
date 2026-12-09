"""Season-level backtest: are the simulated title, top-four and relegation odds calibrated?

The match backtest (backtest.py) scores next-gameweek predictions. This one freezes a full
season forecast at several points in past seasons and scores it against the final table.

Two data sets:
    goals  2016/17 to 2025/26 from football-data.co.uk (no xG), ratings fitted on goals
    xg     2024/25 and 2025/26 from FPL Core, ratings fitted on xG (the live model)

Checkpoints are "after k matches" (70 ~ gameweek 7, 140 ~ 14, ...): matches are sorted by date,
the cutoff is the date of match k + 1, and everything before that date is known.

Two studies:
    uncertainty  is rating uncertainty needed, and is it the right width?  (season_backtest_*.csv)
    prior        do priors from last season or the betting market help?   (season_backtest_prior_*.csv)

Usage:
    python src/season_backtest.py                  # uncertainty study (tunes goals ratings first)
    python src/season_backtest.py --study prior    # prior study, settings from outputs/prior_tuning.csv
    python src/season_backtest.py --n 2000         # faster, noisier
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
from history import deductions, fd_team_matches, matches_from_team_matches, table_with_deductions  # noqa: E402,F401
from prior import Context  # noqa: E402
from ratings import fit_ratings  # noqa: E402
from simulate import simulate  # noqa: E402

GOALS_SEASONS = [f"{y}-{y + 1}" for y in range(2016, 2026)]
XG_SEASONS = config.HISTORY_SEASONS
CHECKPOINTS = [70, 140, 210, 280]
PRIOR_CHECKPOINTS = [30, 70, 140, 210, 280]   # a prior should matter most early, so add ~gameweek 3


# ---------------------------------------------------------------- models
@dataclasses.dataclass(frozen=True)
class Variant:
    name: str
    target: str = "xg_for"
    penalty: float | None = None   # None = config default
    xi: float | None = None
    sample: bool = True            # draw ratings from their uncertainty in each simulated season
    cov_mult: float = 1.0          # scale the whole rating covariance (tests over/under-confidence)
    prior: str | None = None       # None, "last_season", "market", or "market_only" (simulate market ratings)
    k: float = 1.0                 # last-season prior: share of last season's rating kept
    market_xi: float = 0.0         # market prior: time decay on odds-implied ratings

    def spec(self) -> dict:
        return {"prior": self.prior, "k": self.k, "market_xi": self.market_xi}


def variants(target: str, penalty: float, xi: float) -> list[Variant]:
    kw = dict(target=target, penalty=penalty, xi=xi)
    return [
        Variant("table + luck only", target=target, penalty=1e6, xi=0.0, sample=False),
        Variant("ratings, fixed", sample=False, **kw),
        Variant("ratings + uncertainty", **kw),
        Variant("ratings + uncertainty x2", cov_mult=2.0, **kw),
        Variant("ratings + uncertainty x4", cov_mult=4.0, **kw),
    ]


def prior_variants(kind: str, best: dict) -> list[Variant]:
    """Baseline plus each prior, with settings from the match-backtest tuning (outputs/prior_tuning.csv)."""
    from prior import GOALS, XG
    s = GOALS if kind == "goals" else XG
    kw = dict(target=s["target"], xi=s["xi"])
    ls, mk, mo = best["last season"], best["market"], best["market only"]
    return [
        Variant("no prior", penalty=s["penalty"], **kw),
        Variant("last-season prior", penalty=ls["penalty"], prior="last_season", k=ls["k"], **kw),
        Variant("market prior", penalty=mk["penalty"], prior="market", market_xi=mk["market_xi"], **kw),
        Variant("market only", penalty=s["penalty"], prior="market_only", market_xi=mo["market_xi"], **kw),
    ]


def forecast(v: Variant, ctx: Context, cutoff: pd.Timestamp, n_sims: int, seed: int):
    tm, season = ctx.tm, ctx.season
    train = tm[tm.kickoff_time < cutoff]
    rest = tm[(tm.kickoff_time >= cutoff) & (tm.home == 1)]
    fixtures = rest.rename(columns={"team": "home_team", "opponent": "away_team"})[["home_team", "away_team"]]
    r = fit_ratings(train, target=v.target, penalty=v.penalty, xi=v.xi, as_of=cutoff, teams=ctx.teams,
                    prior=ctx.prior(v.spec(), cutoff))
    if v.prior == "market_only":
        # Market ratings as the centre; the data fit's covariance as their uncertainty.
        m = ctx.market(cutoff, v.market_xi)
        r = dataclasses.replace(m, cov=r.cov, dispersion=r.dispersion)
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


def run_dataset(label: str, seasons: list[str], kind: str, vs: list[Variant], n_sims: int,
                checkpoints: list[int] = CHECKPOINTS):
    rows, team_rows = [], []
    for season in seasons:
        ctx = Context(kind, season)
        tm = ctx.tm
        final = table_with_deductions(tm, season)
        dates = tm[tm.home == 1].kickoff_time.sort_values().dt.normalize().to_numpy()
        for k in checkpoints:
            cutoff = pd.Timestamp(dates[k])
            for vi, v in enumerate(vs):
                # Same seed for every variant at a checkpoint, so differences are not simulation noise.
                res = forecast(v, ctx, cutoff, n_sims, seed=config.SEED + k)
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


def best_prior_settings(kind: str) -> dict:
    t = pd.read_csv(config.OUTPUTS / "prior_tuning.csv")
    t = t[t.data == kind].sort_values("rps")
    return {name: g.iloc[0].to_dict() for name, g in t.groupby("prior")}


def main(n_sims: int = 5000, study: str = "uncertainty"):
    t0 = time.time()
    config.OUTPUTS.mkdir(exist_ok=True)

    if study == "uncertainty":
        print("Tuning goals-only ratings on the match backtest (2016/17 to 2025/26):")
        tune = tune_goals(GOALS_SEASONS)
        tune.to_csv(config.OUTPUTS / "season_backtest_goals_tuning.csv", index=False)
        best = tune.iloc[0]
        print(f"  -> penalty={best.penalty} xi={best.xi}\n")
        make = {"goals": variants("goals_for", best.penalty, best.xi),
                "xg": variants("xg_for", config.RATING_PENALTY, config.RATING_XI)}
        checkpoints, suffix = CHECKPOINTS, ""
    else:
        make = {kind: prior_variants(kind, best_prior_settings(kind)) for kind in ("goals", "xg")}
        for kind, vs in make.items():
            print(kind, [(v.name, v.penalty, v.k, v.market_xi) for v in vs])
        checkpoints, suffix = PRIOR_CHECKPOINTS, "_prior"

    print("Season forecasts:")
    rows, teams = [], []
    for label, seasons, kind in [
        ("goals 2016-2026", GOALS_SEASONS, "goals"),
        ("goals 2024-2026", XG_SEASONS, "goals"),
        ("xg 2024-2026", XG_SEASONS, "xg"),
    ]:
        if label == "goals 2024-2026":  # same forecasts as the long run, just reported on the xG seasons
            r_, t_ = [r for r in rows if r["season"] in seasons], [t for t in teams if t.season.iloc[0] in seasons]
            rows += [{**r, "data": label} for r in r_]
            teams += [t.assign(data=label) for t in t_]
            continue
        r_, t_ = run_dataset(label, seasons, kind, make[kind], n_sims, checkpoints)
        rows += r_
        teams += t_

    detail = pd.DataFrame(rows)
    teams = pd.concat(teams, ignore_index=True)
    summary = summarise(detail)
    cal = calibration(teams)
    by_checkpoint = detail.groupby(["data", "variant", "checkpoint"])[METRICS].mean()

    detail.to_csv(config.OUTPUTS / f"season_backtest{suffix}.csv", index=False)
    teams.to_csv(config.OUTPUTS / f"season_backtest_predictions{suffix}.csv", index=False)
    summary.to_csv(config.OUTPUTS / f"season_backtest_summary{suffix}.csv")
    by_checkpoint.to_csv(config.OUTPUTS / f"season_backtest_by_checkpoint{suffix}.csv")
    cal.to_csv(config.OUTPUTS / f"season_backtest_calibration{suffix}.csv", index=False)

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
    ap.add_argument("--study", choices=["uncertainty", "prior"], default="uncertainty")
    a = ap.parse_args()
    main(a.n, a.study)
