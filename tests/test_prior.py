import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import prior as P  # noqa: E402
import ratings as R  # noqa: E402
from load import load_team_matches  # noqa: E402


def test_implied_lambdas_round_trip():
    lh, la = np.array([1.8, 1.1, 2.6, 0.7]), np.array([0.9, 1.3, 0.5, 0.8])
    p = R.outcome_probs(R.dc_grid(lh, la))
    po = P._ou_probs(lh, la, R.config.RHO)
    np.testing.assert_allclose(P.implied_lambdas(p, po), np.column_stack([lh, la]), atol=1e-4)
    # without over/under odds the 1X2 alone still pins both numbers down
    np.testing.assert_allclose(P.implied_lambdas(p, np.full(4, np.nan)), np.column_stack([lh, la]), atol=1e-3)


def test_devig_removes_margin_and_falls_back():
    d = pd.DataFrame({"AvgH": [2.0, np.nan], "AvgD": [3.4, np.nan], "AvgA": [3.8, np.nan],
                      "B365H": [2.1, 1.5], "B365D": [3.3, 4.2], "B365A": [3.6, 6.5]})
    p = P._devig(d, P.X12_COLS)
    np.testing.assert_allclose(p.sum(1), 1)
    assert p[0, 0] == pytest.approx((1 / 2.0) / (1 / 2.0 + 1 / 3.4 + 1 / 3.8))  # first row uses Avg
    assert p[1, 0] == pytest.approx((1 / 1.5) / (1 / 1.5 + 1 / 4.2 + 1 / 6.5))  # second falls back to B365


def test_prior_dominates_with_little_data_and_fades():
    tm = load_team_matches("2025-2026")
    teams = sorted(set(tm.team))
    att = pd.Series(np.linspace(0.4, -0.4, len(teams)), index=teams)
    dfn = pd.Series(np.linspace(-0.3, 0.3, len(teams)), index=teams)
    early = tm[tm.kickoff_time < tm.kickoff_time.min() + pd.Timedelta(days=2)]
    r_early = R.fit_ratings(early, penalty=1e4, xi=0, teams=teams, prior=(att, dfn))
    np.testing.assert_allclose(r_early.attack, att - att.mean(), atol=0.02)
    r_full_with = R.fit_ratings(tm, penalty=5, xi=0, teams=teams, prior=(att, dfn))
    r_full_without = R.fit_ratings(tm, penalty=5, xi=0, teams=teams)
    # with a full season of data the prior moves ratings much less than it does early on
    assert np.abs(r_full_with.attack - r_full_without.attack).max() < np.abs(att).max() / 2


def test_zero_prior_matches_plain_ridge():
    tm = load_team_matches("2025-2026")
    teams = sorted(set(tm.team))
    zero = pd.Series(0.0, index=teams)
    a = R.fit_ratings(tm, penalty=5, teams=teams, prior=(zero, zero))
    b = R.fit_ratings(tm, penalty=5, teams=teams)
    np.testing.assert_allclose(a.params, b.params, atol=1e-9)


@pytest.mark.parametrize("kind,season", [("xg", "2024-2025"), ("xg", "2025-2026"), ("goals", "2019-2020")])
def test_last_season_prior_covers_every_team(kind, season):
    ctx = P.Context(kind, season)
    a, d = ctx.last_season(0.7)
    assert set(a.index) == set(ctx.teams) and a.notna().all() and d.notna().all()
