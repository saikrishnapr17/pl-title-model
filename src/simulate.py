"""Phase 3: Monte Carlo season simulation.

For each of N simulated seasons: sample team ratings from their fitted uncertainty
(widened for teams that changed manager mid-season), play every remaining fixture
by sampling a Dixon-Coles scoreline, add to the real table and rank.

All N seasons are simulated at once per fixture (numpy), so 10,000 seasons take seconds.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from load import league_table, load_fixtures, load_team_matches  # noqa: E402
from ratings import MAX_GOALS, Ratings, dc_grid, fit_ratings  # noqa: E402


LAM_MIN, LAM_MAX = 0.05, 8.0


@dataclass
class SimResult:
    teams: list[str]
    points: np.ndarray        # (N, n) final points
    gd: np.ndarray            # (N, n)
    gf: np.ndarray            # (N, n)
    position: np.ndarray      # (N, n) final position, 1 = champion
    fixture_results: np.ndarray  # (N, n_fixtures) 0 = home win, 1 = draw, 2 = away win
    sampled_params: np.ndarray   # (N, 2 + 2n)
    fixtures: pd.DataFrame

    def summary(self) -> pd.DataFrame:
        n = len(self.teams)
        df = pd.DataFrame({
            "title_pct": (self.position == 1).mean(0) * 100,
            "top4_pct": (self.position <= config.TOP_N).mean(0) * 100,
            "relegation_pct": (self.position > n - config.RELEGATION_N).mean(0) * 100,
            "avg_points": self.points.mean(0),
            "p10_points": np.percentile(self.points, 10, axis=0),
            "p90_points": np.percentile(self.points, 90, axis=0),
            "avg_position": self.position.mean(0),
        }, index=self.teams)
        return df.sort_values(["title_pct", "avg_points"], ascending=False)

    def position_matrix(self) -> pd.DataFrame:
        n = len(self.teams)
        m = np.stack([(self.position == k).mean(0) for k in range(1, n + 1)], axis=1) * 100
        return pd.DataFrame(m, index=self.teams, columns=range(1, n + 1))


def sample_scores(lam_h: np.ndarray, lam_a: np.ndarray, rho: float, rng: np.random.Generator):
    """Sample one Dixon-Coles scoreline per element of lam_h / lam_a."""
    grid = dc_grid(lam_h, lam_a, rho)
    g = MAX_GOALS + 1
    cum = grid.reshape(len(lam_h), -1).cumsum(axis=1)
    u = rng.random(len(lam_h))[:, None] * cum[:, -1:]
    k = (cum < u).sum(axis=1)
    k = np.minimum(k, g * g - 1)
    return k // g, k % g


def simulate(ratings: Ratings, table: pd.DataFrame, fixtures: pd.DataFrame, n_sims: int = config.N_SIMS,
             rho: float = config.RHO, var_mult: dict[str, float] | None = None, seed: int = config.SEED,
             lambda_adjust=None, sample_ratings: bool = True) -> SimResult:
    """Simulate the rest of the season.

    lambda_adjust: optional f(home_team, away_team, lam_h, lam_a) -> (lam_h, lam_a), used by what-ifs.
    """
    rng = np.random.default_rng(seed)
    teams = ratings.teams
    n = len(teams)
    idx = {t: i for i, t in enumerate(teams)}
    if var_mult is None:
        var_mult = {t: config.MANAGER_CHANGE_VAR_MULT for t in config.manager_changes()}

    P = ratings.sample(n_sims, rng, var_mult) if sample_ratings else np.tile(ratings.params, (n_sims, 1))
    base, home = P[:, 0], P[:, 1]
    att, dfn = P[:, 2:2 + n], P[:, 2 + n:]

    tab = table.reindex(teams).fillna(0)
    pts = np.tile(tab["points"].to_numpy(float), (n_sims, 1))
    gf = np.tile(tab["gf"].to_numpy(float), (n_sims, 1))
    ga = np.tile(tab["ga"].to_numpy(float), (n_sims, 1))
    results = np.empty((n_sims, len(fixtures)), dtype=np.int8)

    for f, (h_name, a_name) in enumerate(zip(fixtures["home_team"], fixtures["away_team"])):
        h, a = idx[h_name], idx[a_name]
        lam_h = np.exp(base + home + att[:, h] - dfn[:, a])
        lam_a = np.exp(base + att[:, a] - dfn[:, h])
        if lambda_adjust is not None:
            lam_h, lam_a = lambda_adjust(h_name, a_name, lam_h, lam_a)
        # Very early in a season a few rating draws are extreme (15+ expected goals), which breaks the
        # 0-10 goal grid. Cap at a level no real match reaches.
        lam_h, lam_a = np.clip(lam_h, LAM_MIN, LAM_MAX), np.clip(lam_a, LAM_MIN, LAM_MAX)
        sh, sa = sample_scores(lam_h, lam_a, rho, rng)
        gf[:, h] += sh; ga[:, h] += sa
        gf[:, a] += sa; ga[:, a] += sh
        hw, dr = sh > sa, sh == sa
        pts[:, h] += np.where(hw, 3, np.where(dr, 1, 0))
        pts[:, a] += np.where(sa > sh, 3, np.where(dr, 1, 0))
        results[:, f] = np.where(hw, 0, np.where(dr, 1, 2))

    gd = gf - ga
    # Rank by points, goal difference, goals scored; remaining ties broken at random.
    key = pts * 1e8 + (gd + 1000) * 1e4 + gf + rng.random(pts.shape) * 0.5
    order = np.argsort(-key, axis=1)
    position = np.empty_like(order)
    np.put_along_axis(position, order, np.arange(1, n + 1)[None, :].repeat(n_sims, 0), axis=1)
    return SimResult(teams, pts, gd, gf, position, results, P, fixtures.reset_index(drop=True))


def live_prior(cutoff: pd.Timestamp) -> dict:
    """fit_ratings arguments for the prior set in config.RATING_PRIOR ({} when there is none)."""
    if not config.RATING_PRIOR:
        return {}
    from prior import Context
    ctx = Context("xg", config.CURRENT_SEASON)
    spec = {"prior": config.RATING_PRIOR, "k": config.PRIOR_K, "market_xi": config.PRIOR_MARKET_XI}
    return {"prior": ctx.prior(spec, cutoff), "penalty": config.PRIOR_PENALTY, "teams": ctx.teams}


def run(as_of: str | None = None, n_sims: int = config.N_SIMS, save: bool = True) -> SimResult:
    tm = load_team_matches(config.CURRENT_SEASON)
    fixtures = load_fixtures()
    if as_of:
        cutoff = pd.Timestamp(as_of)
        late = tm[tm["kickoff_time"] >= cutoff]
        tm = tm[tm["kickoff_time"] < cutoff]
        fixtures = pd.concat([late[late.home == 1].rename(columns={"team": "home_team", "opponent": "away_team"})
                              [fixtures.columns], fixtures]).sort_values("kickoff_time")
    cutoff = pd.Timestamp(as_of) if as_of else pd.Timestamp.today().normalize()
    ratings = fit_ratings(tm, as_of=cutoff, **live_prior(cutoff))
    res = simulate(ratings, league_table(tm), fixtures, n_sims=n_sims)
    if save:
        config.OUTPUTS.mkdir(exist_ok=True)
        stamp = (as_of or pd.Timestamp.today().strftime("%Y-%m-%d"))
        out = res.summary().join(league_table(tm)[["points"]].rename(columns={"points": "current_points"}))
        out.round(2).to_csv(config.OUTPUTS / f"forecast_{stamp}.csv", index_label="team")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", help="only use matches before this date (YYYY-MM-DD)")
    ap.add_argument("--n", type=int, default=config.N_SIMS)
    args = ap.parse_args()
    t0 = time.time()
    res = run(args.as_of, args.n)
    s = res.summary()
    print(s.round(1).to_string())
    print(f"\ntitle % sums to {s.title_pct.sum():.1f}; {args.n} seasons in {time.time() - t0:.1f}s")
