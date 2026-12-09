"""Priors for team ratings, so early-season ratings don't start from "every team is average".

Two sources:

last season   Last season's fitted ratings, pulled part of the way back to average (factor k).
              Promoted teams start at the average rating of the teams they replaced (last season's
              bottom three), also scaled by k.

market        Ratings implied by bookmaker odds. Each match's average home/draw/away and over/under
              2.5 odds are turned into the two expected-goal numbers that reproduce them under
              Dixon-Coles. Those are then fitted with the same Poisson model as xG, with time decay,
              using every match up to the cutoff plus the next week's fixtures (whose odds are
              already published). Early in the season this is close to the market's pre-season view.

fit_ratings(..., prior=(attack, defence), penalty=p) then pulls the data-fitted ratings towards the
prior instead of towards zero. The prior's weight is fixed while data keeps arriving, so it fades.

Usage:
    python src/prior.py      # tune both priors on the match backtest, write outputs/prior_tuning.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from backtest import evaluate, test_set  # noqa: E402
from benchmark import fd_to_fpl  # noqa: E402
from history import fd_matches, fd_team_matches, matches_from_team_matches, table_with_deductions  # noqa: E402
from load import load_team_matches, team_names  # noqa: E402
from ratings import Ratings, dc_grid, fit_ratings, outcome_probs  # noqa: E402

MARKET_CACHE = config.CACHE / "market"
LOOKAHEAD_DAYS = 7          # fixtures this close after the cutoff already have published odds
MARKET_FIT_PENALTY = 0.5    # implied expected goals are precise; a little ridge just keeps early fits stable

# Odds columns in order of preference. Each row uses the first set that is complete for it.
X12_COLS = [("AvgH", "AvgD", "AvgA"), ("BbAvH", "BbAvD", "BbAvA"), ("B365H", "B365D", "B365A"), ("PSH", "PSD", "PSA")]
OU_COLS = [("Avg>2.5", "Avg<2.5"), ("BbAv>2.5", "BbAv<2.5"), ("B365>2.5", "B365<2.5"), ("P>2.5", "P<2.5")]


# ---------------------------------------------------------------- market-implied expected goals
def _devig(d: pd.DataFrame, sets) -> np.ndarray:
    """Margin-free probabilities from the first complete odds set per row (NaN where none)."""
    k = len(sets[0])
    out = np.full((len(d), k), np.nan)
    for cols in sets:
        if not set(cols) <= set(d.columns):
            continue
        o = d[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        ok = np.isnan(out).any(1) & np.isfinite(o).all(1) & (o > 1).all(1)
        inv = 1 / o[ok]
        out[ok] = inv / inv.sum(1, keepdims=True)
    return out


def _ou_probs(lam_h, lam_a, rho):
    grid = dc_grid(lam_h, lam_a, rho)
    g = np.arange(grid.shape[1])
    under = (g[:, None] + g[None, :]) <= 2
    return (grid * ~under).sum(axis=(1, 2))


def implied_lambdas(p1x2: np.ndarray, p_over: np.ndarray, rho: float = config.RHO) -> np.ndarray:
    """(k, 3) home/draw/away and (k,) over-2.5 probabilities -> (k, 2) home and away expected goals."""
    out = np.full((len(p1x2), 2), np.nan)
    for i, (p, po) in enumerate(zip(p1x2, p_over)):
        if np.isnan(p).any():
            continue

        def resid(x, p=p, po=po):
            lh, la = np.exp(x)
            r = outcome_probs(dc_grid([lh], [la], rho))[0] - p
            if np.isfinite(po):
                r = np.append(r, _ou_probs([lh], [la], rho)[0] - po)
            return r

        out[i] = np.exp(least_squares(resid, np.log([1.5, 1.2]), method="lm").x)
    return out


def fd_market(season: str) -> pd.DataFrame:
    """Per match: kickoff, football-data team names and market-implied expected goals. Cached."""
    MARKET_CACHE.mkdir(parents=True, exist_ok=True)
    f = MARKET_CACHE / f"fd_{season}.parquet"
    if f.exists() and season != config.CURRENT_SEASON:
        return pd.read_parquet(f)
    d = fd_matches(season)
    lam = implied_lambdas(_devig(d, X12_COLS), _devig(d, OU_COLS)[:, 0])
    out = pd.DataFrame({"season": season, "kickoff_time": d.kickoff_time, "home_team": d.HomeTeam,
                        "away_team": d.AwayTeam, "mkt_home": lam[:, 0], "mkt_away": lam[:, 1]})
    out = out.dropna(subset=["mkt_home"]).reset_index(drop=True)
    out.to_parquet(f, index=False)
    return out


def fetch_upcoming_odds(max_age_hours: float = 12) -> pd.DataFrame:
    """Upcoming Premier League odds from The Odds API, as market-implied expected goals (FPL Core names).

    Costs 2 credits (head-to-head and totals, UK region) when the cached copy is stale.
    """
    import json
    import os
    import urllib.request

    from dotenv import load_dotenv

    cache = config.CACHE / "odds-api"
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / "soccer_epl_latest.json"
    if not f.exists() or (time.time() - f.stat().st_mtime) > max_age_hours * 3600:
        load_dotenv(config.ROOT / ".env")
        key = os.environ["ODDS_API_KEY"]
        url = (f"https://api.the-odds-api.com/v4/sports/{config.ODDS_API_SPORT}/odds/"
               f"?regions=uk&markets=h2h,totals&oddsFormat=decimal&apiKey={key}")
        with urllib.request.urlopen(url, timeout=30) as r:
            body = r.read()
            print(f"The Odds API: {r.headers.get('x-requests-remaining')} credits left this month")
        f.write_bytes(body)
        (cache / f"soccer_epl_{pd.Timestamp.now():%Y-%m-%d_%H%M}.json").write_bytes(body)  # keep a history
    events = json.loads(f.read_bytes())
    names = set(team_names(config.CURRENT_SEASON).values())

    def fpl(t):
        t = config.ODDS_API_NAMES.get(t, t)
        if t not in names:
            raise KeyError(f"The Odds API team {t!r} has no FPL Core name; add it to config.ODDS_API_NAMES")
        return t

    rows = []
    for e in events:
        h, a = e["home_team"], e["away_team"]
        x12, ou = [], []
        for b in e.get("bookmakers", []):
            for m in b.get("markets", []):
                out = {o["name"]: o for o in m["outcomes"]}
                if m["key"] == "h2h" and {h, a, "Draw"} <= set(out):
                    x12.append([out[h]["price"], out["Draw"]["price"], out[a]["price"]])
                if m["key"] == "totals" and {"Over", "Under"} <= set(out) and out["Over"].get("point") == 2.5:
                    ou.append([out["Over"]["price"], out["Under"]["price"]])
        if not x12:
            continue
        inv = 1 / np.array(x12, float)
        p = (inv / inv.sum(1, keepdims=True)).mean(0)
        po = np.nan
        if ou:
            inv = 1 / np.array(ou, float)
            po = (inv / inv.sum(1, keepdims=True)).mean(0)[0]
        rows.append({"season": config.CURRENT_SEASON, "home_team": fpl(h), "away_team": fpl(a),
                     "kickoff_time": pd.Timestamp(e["commence_time"]).tz_convert(None), "p": p, "po": po})
    if not rows:
        return pd.DataFrame(columns=["season", "kickoff_time", "home_team", "away_team", "mkt_home", "mkt_away"])
    d = pd.DataFrame(rows)
    lam = implied_lambdas(np.vstack(d.p), d.po.to_numpy(float))
    d["mkt_home"], d["mkt_away"] = lam[:, 0], lam[:, 1]
    return d.drop(columns=["p", "po"])


def market_team_matches(mk: pd.DataFrame) -> pd.DataFrame:
    """Two rows per match with mkt_for / mkt_against, the shape fit_ratings expects."""
    rows = []
    for side, opp, is_home in (("home", "away", 1), ("away", "home", 0)):
        rows.append(pd.DataFrame({"season": mk.season, "kickoff_time": mk.kickoff_time, "team": mk[f"{side}_team"],
                                  "opponent": mk[f"{opp}_team"], "home": is_home,
                                  "mkt_for": mk[f"mkt_{side}"], "mkt_against": mk[f"mkt_{opp}"]}))
    return pd.concat(rows, ignore_index=True)


def market_ratings(mtm: pd.DataFrame, cutoff: pd.Timestamp, xi: float, teams: list[str] | None = None,
                   lookahead_days: int = LOOKAHEAD_DAYS) -> Ratings:
    known = mtm[mtm.kickoff_time < cutoff + pd.Timedelta(days=lookahead_days)]
    return fit_ratings(known, target="mkt_for", penalty=MARKET_FIT_PENALTY, xi=xi, as_of=cutoff, teams=teams)


# ---------------------------------------------------------------- last season
def last_season_prior(prev_tm: pd.DataFrame, prev_table: pd.DataFrame, teams: list[str], target: str,
                      penalty: float, xi: float, k: float, rename=None) -> tuple[pd.Series, pd.Series]:
    """Last season's ratings scaled by k; promoted teams get the relegated teams' average.

    rename maps last season's team names to this season's (for a change of data source).
    """
    r = fit_ratings(prev_tm, target=target, penalty=penalty, xi=xi, as_of=prev_tm.kickoff_time.max())
    att, dfn = r.attack.copy(), r.defence.copy()
    relegated = list(prev_table.sort_values("pos").index[-config.RELEGATION_N:])
    promoted_att, promoted_def = att[relegated].mean(), dfn[relegated].mean()
    if rename is not None:
        att.index = dfn.index = [rename(t) for t in att.index]
    promoted = [t for t in teams if t not in att.index]
    if len(promoted) != config.RELEGATION_N:
        raise ValueError(f"expected {config.RELEGATION_N} promoted teams, got {promoted} (check team names)")
    a = pd.Series({t: att.get(t, promoted_att) for t in teams}) * k
    d = pd.Series({t: dfn.get(t, promoted_def) for t in teams}) * k
    return a, d


# ---------------------------------------------------------------- data sets
GOALS = dict(target="goals_for", penalty=config.GOALS_PENALTY, xi=config.GOALS_XI)
XG = dict(target="xg_for", penalty=config.RATING_PENALTY, xi=config.RATING_XI)


def prev_season(season: str) -> str:
    a, b = season.split("-")
    return f"{int(a) - 1}-{int(b) - 1}"


class Context:
    """Everything a prior needs for one season of one data set ("goals" = football-data names,
    "xg" = FPL Core names). Built once per season and reused across settings."""

    def __init__(self, kind: str, season: str):
        self.kind, self.season = kind, season
        if kind == "goals":
            self.tm = fd_team_matches(season)
            self.rename = None
            mk = fd_market(season)
        else:
            self.tm = load_team_matches(season)
            names = set(team_names(season).values())
            self.rename = lambda t: fd_to_fpl(t, names, season)
            mk = fd_market(season).assign(home_team=lambda d: d.home_team.map(self.rename),
                                          away_team=lambda d: d.away_team.map(self.rename))
            if season == config.CURRENT_SEASON:  # add published odds for fixtures not yet played
                up = fetch_upcoming_odds()
                played = set(zip(mk.home_team, mk.away_team))
                up = up[[(h, a) not in played for h, a in zip(up.home_team, up.away_team)]]
                mk = pd.concat([mk, up], ignore_index=True)
        self.teams = sorted(set(self.tm.team))
        self.mtm = market_team_matches(mk)
        self._prev = None
        self._market = {}

    def last_season(self, k: float) -> tuple[pd.Series, pd.Series]:
        if self._prev is None:
            ps = prev_season(self.season)
            if self.kind == "xg" and ps in config.HISTORY_SEASONS + [config.CURRENT_SEASON]:
                prev_tm, settings, rename = load_team_matches(ps), XG, None
            else:  # no xG last season: fall back to goals ratings from football-data
                prev_tm, settings, rename = fd_team_matches(ps), GOALS, (None if self.kind == "goals" else self._fd_rename_soft)
            self._prev = (prev_tm, table_with_deductions(prev_tm, ps), settings, rename)
        prev_tm, prev_table, s, rename = self._prev
        return last_season_prior(prev_tm, prev_table, self.teams, s["target"], s["penalty"], s["xi"], k, rename)

    def _fd_rename_soft(self, t):
        try:
            return self.rename(t)
        except KeyError:  # a relegated team that isn't in this season's FPL Core list
            return t

    def market(self, cutoff: pd.Timestamp, xi: float) -> Ratings:
        key = (cutoff, xi)
        if key not in self._market:
            self._market[key] = market_ratings(self.mtm, cutoff, xi, self.teams)
        return self._market[key]

    def prior(self, spec: dict, cutoff: pd.Timestamp):
        if spec.get("prior") == "last_season":
            return self.last_season(spec["k"])
        if spec.get("prior") == "market":
            r = self.market(cutoff, spec["market_xi"])
            return r.attack, r.defence
        return None


# ---------------------------------------------------------------- tuning on the match backtest
def make_model(ctxs: dict, target: str, penalty: float, xi: float, spec: dict, rho: float = config.RHO):
    def fn(train, grp, season, date):
        ctx = ctxs[season]
        if spec.get("prior") == "market_only":
            r = ctx.market(date, spec["market_xi"])
        else:
            r = fit_ratings(train, target=target, penalty=penalty, xi=xi, as_of=date, teams=ctx.teams,
                            prior=ctx.prior(spec, date))
        lh, la = r.expected_goals(grp.home_team, grp.away_team)
        return outcome_probs(dc_grid(lh, la, rho))
    return fn


def grid_specs():
    yield "no prior", {}, [2.0, 5.0, 10.0]
    for k in [0.5, 0.7, 0.85]:
        yield "last season", {"prior": "last_season", "k": k}, [5.0, 10.0, 20.0, 40.0]
    for mxi in [0.005, 0.02]:
        yield "market", {"prior": "market", "market_xi": mxi}, [5.0, 10.0, 20.0, 40.0, 80.0]
        yield "market only", {"prior": "market_only", "market_xi": mxi}, [0.0]


def tune(kind: str, seasons: list[str], start_gw: int = 3) -> pd.DataFrame:
    s = GOALS if kind == "goals" else XG
    ctxs = {se: Context(kind, se) for se in seasons}
    if kind == "goals":
        tm = pd.concat([c.tm for c in ctxs.values()], ignore_index=True)
        m = matches_from_team_matches(tm)
    else:
        tm, m = pd.concat([c.tm for c in ctxs.values()], ignore_index=True), test_set(seasons)
    rows = []
    for name, spec, penalties in grid_specs():
        for pen in penalties:
            score, det = evaluate(make_model(ctxs, s["target"], pen, s["xi"], spec), m, tm, start_gw=start_gw)
            early = det[det.gameweek <= 10].rps.mean()
            late = det[det.gameweek > 10].rps.mean()
            rows.append({"data": kind, "prior": name, **{k: v for k, v in spec.items() if k != "prior"},
                         "penalty": pen, "rps": score, "rps_gw3_10": early, "rps_gw11_on": late, "n": len(det)})
            print(f"  {kind:<5} {name:<12} {str({k: v for k, v in spec.items() if k != 'prior'}):<22} "
                  f"penalty={pen:<5} RPS={score:.4f}  GW3-10={early:.4f}  GW11+={late:.4f}", flush=True)
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    goals_seasons = [f"{y}-{y + 1}" for y in range(2016, 2026)]
    print("Goals ratings, 2016/17 to 2025/26, from gameweek 3:")
    g = tune("goals", goals_seasons)
    print("\nxG ratings, 2024/25 and 2025/26, from gameweek 3:")
    x = tune("xg", config.HISTORY_SEASONS)
    out = pd.concat([g, x], ignore_index=True)
    config.OUTPUTS.mkdir(exist_ok=True)
    out.to_csv(config.OUTPUTS / "prior_tuning.csv", index=False)
    print("\nBest per data set and prior type:")
    best = out.sort_values("rps").groupby(["data", "prior"]).head(1).sort_values(["data", "rps"])
    print(best.round(4).to_string(index=False))
    print(f"\n{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
