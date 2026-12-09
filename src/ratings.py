"""Phase 2: xG team ratings and Dixon-Coles scoreline grids.

Model (one row per team per match):
    log(E[xG of team i vs j]) = base + home * is_home + attack_i - defence_j

Attack and defence use sum-to-zero coding, so every team is treated the same and
an average team has attack = defence = 0.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

MAX_GOALS = 10


# ---------------------------------------------------------------- fitting
@dataclass
class Ratings:
    teams: list[str]
    base: float
    home: float
    attack: pd.Series
    defence: pd.Series
    cov: np.ndarray            # covariance of [base, home, attack(n), defence(n)]
    dispersion: float = 1.0
    n_matches: int = 0
    params: np.ndarray = field(repr=False, default=None)

    def table(self) -> pd.DataFrame:
        se = np.sqrt(np.diag(self.cov))
        n = len(self.teams)
        return pd.DataFrame({
            "attack": self.attack, "attack_se": se[2:2 + n],
            "defence": self.defence, "defence_se": se[2 + n:],
            "net": self.attack + self.defence,
        }, index=self.teams).sort_values("net", ascending=False)

    def expected_goals(self, home_team, away_team):
        """Expected goals for a fixture (vectorised over arrays of names)."""
        a, d = self.attack, self.defence
        lam_h = np.exp(self.base + self.home + a[home_team].to_numpy() - d[away_team].to_numpy())
        lam_a = np.exp(self.base + a[away_team].to_numpy() - d[home_team].to_numpy())
        return lam_h, lam_a

    def sample(self, n: int, rng: np.random.Generator, var_mult: dict[str, float] | None = None) -> np.ndarray:
        """Draw n parameter vectors [base, home, attack(n), defence(n)] from N(params, cov).

        var_mult scales the variance of named teams' attack/defence (manager changes).
        """
        cov = self.cov.copy()
        if var_mult:
            s = np.ones(len(self.params))
            nt = len(self.teams)
            for team, m in var_mult.items():
                if team in self.teams:
                    i = self.teams.index(team)
                    s[2 + i] = s[2 + nt + i] = np.sqrt(m)
            cov = cov * np.outer(s, s)
        return rng.multivariate_normal(self.params, cov, size=n, method="eigh")  # cov is singular (sum-to-zero)


def _design(tm: pd.DataFrame, teams: list[str]) -> np.ndarray:
    """Columns: base, home, attack (n-1 sum-to-zero), defence (n-1 sum-to-zero)."""
    n = len(teams)
    idx = {t: k for k, t in enumerate(teams)}
    ti = tm["team"].map(idx).to_numpy()
    oi = tm["opponent"].map(idx).to_numpy()
    rows = np.arange(len(tm))

    def effect(ix, sign):
        m = np.zeros((len(tm), n))
        m[rows, ix] = sign
        # sum-to-zero: last team = -(sum of others)
        return m[:, :-1] - m[:, [-1]]

    return np.column_stack([np.ones(len(tm)), tm["home"].to_numpy(float), effect(ti, 1.0), effect(oi, -1.0)])


def _expand(n: int) -> np.ndarray:
    """Map reduced params (2 + 2(n-1)) to full params (2 + 2n)."""
    k = n - 1
    T = np.zeros((2 + 2 * n, 2 + 2 * k))
    T[0, 0] = T[1, 1] = 1
    for blk in range(2):
        r0, c0 = 2 + blk * n, 2 + blk * k
        T[r0:r0 + k, c0:c0 + k] = np.eye(k)
        T[r0 + k, c0:c0 + k] = -1
    return T


def poisson_irls(X, y, w=None, penalty=0.0, penalize_from=2, prior_mean=None, max_iter=100, tol=1e-10):
    """Weighted Poisson regression with an optional ridge penalty (y need not be integer).

    The penalty pulls coefficients towards prior_mean (zero by default).
    Returns (beta, inverse penalised Fisher information).
    """
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    P = np.zeros(X.shape[1])
    P[penalize_from:] = penalty
    m = np.zeros(X.shape[1]) if prior_mean is None else np.asarray(prior_mean, float)
    beta = m.copy()
    beta[0] = np.log(np.average(y, weights=w))
    for _ in range(max_iter):
        mu = np.exp(X @ beta)
        grad = X.T @ (w * (y - mu)) - P * (beta - m)
        H = (X * (w * mu)[:, None]).T @ X + np.diag(P)
        step = np.linalg.solve(H, grad)
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    mu = np.exp(X @ beta)
    H = (X * (w * mu)[:, None]).T @ X + np.diag(P)
    return beta, np.linalg.inv(H)


def fit_ratings(team_matches: pd.DataFrame, target: str = "xg_for", penalty: float | None = None,
                xi: float | None = None, as_of: pd.Timestamp | None = None, teams: list[str] | None = None,
                prior: tuple[pd.Series, pd.Series] | None = None) -> Ratings:
    """Fit attack/defence ratings on one row per team per match.

    penalty: ridge strength on attack/defence (config.RATING_PENALTY by default).
    xi: Dixon-Coles time decay; weight = exp(-xi * days before as_of).
    prior: (attack, defence) indexed by team. The penalty pulls ratings towards these instead of
        towards zero, so with little data a team starts from its prior. Each is centred to sum to zero.
    """
    penalty = config.RATING_PENALTY if penalty is None else penalty
    xi = config.RATING_XI if xi is None else xi
    tm = team_matches.dropna(subset=[target])
    teams = sorted(teams or set(tm["team"]) | set(tm["opponent"]))
    X = _design(tm, teams)
    y = tm[target].to_numpy(float)
    w = None
    if xi:
        as_of = as_of or tm["kickoff_time"].max()
        days = (as_of - tm["kickoff_time"]).dt.total_seconds().to_numpy() / 86400
        w = np.exp(-xi * np.clip(days, 0, None))
    prior_mean = None
    if prior is not None:
        att0 = prior[0].reindex(teams)
        def0 = prior[1].reindex(teams)
        if att0.isna().any() or def0.isna().any():
            raise ValueError(f"prior missing for {sorted(set(att0[att0.isna()].index) | set(def0[def0.isna()].index))}")
        att0, def0 = (att0 - att0.mean()).to_numpy(), (def0 - def0.mean()).to_numpy()
        # Reduced (sum-to-zero) coordinates are the first n-1 teams of each block.
        prior_mean = np.concatenate([[0.0, 0.0], att0[:-1], def0[:-1]])
    beta_r, cov_r = poisson_irls(X, y, w=w, penalty=penalty, prior_mean=prior_mean)

    # Quasi-Poisson dispersion: xG is not Poisson-distributed, so scale the covariance.
    mu = np.exp(X @ beta_r)
    ww = np.ones(len(y)) if w is None else w
    dof = max(ww.sum() - X.shape[1], 1)
    dispersion = float(np.sum(ww * (y - mu) ** 2 / mu) / dof)

    T = _expand(len(teams))
    beta = T @ beta_r
    cov = T @ (cov_r * dispersion) @ T.T
    n = len(teams)
    return Ratings(
        teams=teams, base=beta[0], home=beta[1],
        attack=pd.Series(beta[2:2 + n], index=teams),
        defence=pd.Series(beta[2 + n:], index=teams),
        cov=cov, dispersion=dispersion, n_matches=len(tm) // 2, params=beta,
    )


# ---------------------------------------------------------------- scorelines
def dc_grid(lam_h, lam_a, rho: float = config.RHO, max_goals: int = MAX_GOALS) -> np.ndarray:
    """Dixon-Coles scoreline probabilities. Vectorised: lam_h, lam_a shape (k,) -> (k, G, G).

    Index [.., i, j] = P(home scores i, away scores j). Each grid is renormalised to sum to 1.
    Matches penaltyblog.models.create_dixon_coles_grid (checked in tests).
    """
    lam_h = np.atleast_1d(np.asarray(lam_h, float))
    lam_a = np.atleast_1d(np.asarray(lam_a, float))
    g = np.arange(max_goals + 1)
    ph = poisson.pmf(g[None, :], lam_h[:, None])
    pa = poisson.pmf(g[None, :], lam_a[:, None])
    grid = ph[:, :, None] * pa[:, None, :]
    grid[:, 0, 0] *= 1 - lam_h * lam_a * rho
    grid[:, 0, 1] *= 1 + lam_h * rho
    grid[:, 1, 0] *= 1 + lam_a * rho
    grid[:, 1, 1] *= 1 - rho
    grid = np.clip(grid, 0, None)
    return grid / grid.sum(axis=(1, 2), keepdims=True)


def outcome_probs(grid: np.ndarray) -> np.ndarray:
    """(k, G, G) grid -> (k, 3) array of [home win, draw, away win]."""
    home = np.tril(np.ones(grid.shape[1:]), -1)
    away = np.triu(np.ones(grid.shape[1:]), 1)
    ph = (grid * home).sum(axis=(1, 2))
    pa = (grid * away).sum(axis=(1, 2))
    return np.column_stack([ph, 1 - ph - pa, pa])


def predict(ratings: Ratings, fixtures: pd.DataFrame, rho: float = config.RHO) -> pd.DataFrame:
    lh, la = ratings.expected_goals(fixtures["home_team"], fixtures["away_team"])
    p = outcome_probs(dc_grid(lh, la, rho))
    out = fixtures.copy()
    out["xg_home"], out["xg_away"] = lh, la
    out["p_home"], out["p_draw"], out["p_away"] = p.T
    return out


def estimate_rho(matches: pd.DataFrame, seasons: list[str] | None = None) -> float:
    """MLE of rho from actual goals, with each match's lambdas from an in-season xG fit."""
    from load import load_team_matches  # local import to avoid a cycle at module load

    seasons = seasons or config.HISTORY_SEASONS
    lams, goals = [], []
    for s in seasons:
        tm = load_team_matches(s)
        r = fit_ratings(tm, penalty=0.0, xi=0.0)
        m = matches[(matches["season"] == s) & matches["finished"]]
        lh, la = r.expected_goals(m["home_team"], m["away_team"])
        lams.append(np.column_stack([lh, la]))
        goals.append(m[["home_goals", "away_goals"]].to_numpy(int))
    lam, gl = np.vstack(lams), np.vstack(goals)
    gl = np.clip(gl, 0, MAX_GOALS)

    def nll(rho):
        grid = dc_grid(lam[:, 0], lam[:, 1], rho)
        return -np.log(grid[np.arange(len(gl)), gl[:, 0], gl[:, 1]]).sum()

    return float(minimize_scalar(nll, bounds=(-0.3, 0.3), method="bounded").x)


def expected_points_table(ratings: Ratings, rho: float = config.RHO) -> pd.DataFrame:
    """Each team's expected points per game against every other team, home and away."""
    teams = ratings.teams
    pairs = pd.DataFrame([(h, a) for h in teams for a in teams if h != a], columns=["home_team", "away_team"])
    p = predict(ratings, pairs, rho)
    home = p.groupby("home_team").apply(lambda d: (3 * d.p_home + d.p_draw).mean())
    away = p.groupby("away_team").apply(lambda d: (3 * d.p_away + d.p_draw).mean())
    return ((home + away) / 2).rename("exp_ppg").sort_values(ascending=False).to_frame()


if __name__ == "__main__":
    from load import load_matches, load_team_matches

    tm = load_team_matches(config.CURRENT_SEASON)
    r = fit_ratings(tm)
    config.OUTPUTS.mkdir(exist_ok=True)
    tab = r.table()
    tab["home_adv"] = r.home
    tab.to_csv(config.OUTPUTS / "ratings.csv")
    np.save(config.OUTPUTS / "ratings_cov.npy", r.cov)
    print(f"base={r.base:.3f} home={r.home:.3f} (x{np.exp(r.home):.2f}) dispersion={r.dispersion:.2f}")
    print(tab.round(3).to_string())

    rho = estimate_rho(load_matches(config.HISTORY_SEASONS))
    print(f"\nrho estimated from {config.HISTORY_SEASONS}: {rho:.3f}")

    xg_tab = tm.groupby("team")[["xg_for", "xg_against"]].mean()
    xg_tab["xgd"] = xg_tab.xg_for - xg_tab.xg_against
    ep = expected_points_table(r, rho).join(xg_tab["xgd"])
    print("\nExpected points per game vs xG difference per game:")
    print(ep.round(2).to_string())
    print(predict(r, pd.DataFrame({"home_team": ["Arsenal"], "away_team": ["Crystal Palace"]}), rho).round(3).to_string())
