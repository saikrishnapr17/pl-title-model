import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import penaltyblog as pb
import pytest
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import backtest  # noqa: E402
import ratings as R  # noqa: E402
import simulate as S  # noqa: E402
from load import league_table, load_fixtures, load_team_matches  # noqa: E402


@pytest.fixture(scope="module")
def tm():
    return load_team_matches("2026-2027")


def test_dc_grid_matches_penaltyblog():
    for lh, la, rho in [(1.6, 1.1, -0.1), (2.8, 0.7, -0.05), (0.9, 0.9, 0.0)]:
        ours = R.dc_grid(lh, la, rho)[0]
        theirs = np.asarray(pb.models.create_dixon_coles_grid(lh, la, rho, max_goals=R.MAX_GOALS).grid)
        theirs = theirs[: R.MAX_GOALS + 1, : R.MAX_GOALS + 1]
        np.testing.assert_allclose(ours, theirs / theirs.sum(), atol=1e-6)


def test_irls_matches_statsmodels(tm):
    teams = sorted(set(tm.team))
    X, y = R._design(tm, teams), tm.xg_for.to_numpy()
    ours, _ = R.poisson_irls(X, y)
    ref = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    np.testing.assert_allclose(ours, ref.params, atol=1e-6)


def test_ratings_sensible(tm):
    r = R.fit_ratings(tm)
    assert abs(r.attack.sum()) < 1e-8 and abs(r.defence.sum()) < 1e-8
    assert 0 < r.home < 0.5
    p = R.predict(r, pd.DataFrame({"home_team": ["Arsenal"], "away_team": ["Crystal Palace"]}))
    assert p.p_home.iloc[0] > 0.6


def test_simulation_fast_and_consistent(tm):
    r = R.fit_ratings(tm)
    t0 = time.time()
    res = S.simulate(r, league_table(tm), load_fixtures(), n_sims=10_000)
    assert time.time() - t0 < 60
    s = res.summary()
    assert s.title_pct.sum() == pytest.approx(100)
    assert s.top4_pct.sum() == pytest.approx(400)
    assert s.relegation_pct.sum() == pytest.approx(300)
    # every team plays 38 games: max points can't exceed current + 3 * remaining
    assert (res.points <= 114).all()


def test_rps_known_values():
    assert backtest.rps(np.array([[1.0, 0, 0]]), np.array([0]))[0] == 0
    assert backtest.rps(np.array([[0, 0, 1.0]]), np.array([0]))[0] == 1


def test_extreme_lambdas_are_capped():
    rng = np.random.default_rng(0)
    sh, sa = S.sample_scores(np.clip(np.array([25.0, 1.2]), S.LAM_MIN, S.LAM_MAX), np.array([0.5, 1.0]), -0.1, rng)
    assert sh[0] > 0  # an uncapped 25 would give an all-NaN grid and a silent 0-0
