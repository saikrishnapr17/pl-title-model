import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import season_backtest as sb  # noqa: E402
from load import league_table  # noqa: E402
from simulate import SimResult  # noqa: E402


def test_final_table_applies_deductions():
    t = sb.table_with_deductions(sb.fd_team_matches("2023-2024"), "2023-2024")
    assert t.loc["Man City", "pos"] == 1
    assert t.loc["Everton", "points"] == 40 and t.loc["Nott'm Forest", "points"] == 32
    # only deductions made before the cutoff count
    mid = sb.table_with_deductions(sb.fd_team_matches("2023-2024").query("kickoff_time < '2024-01-01'"),
                                   "2023-2024", before=pd.Timestamp("2024-01-01"))
    full = league_table(sb.fd_team_matches("2023-2024").query("kickoff_time < '2024-01-01'"))
    assert mid.loc["Everton", "points"] == full.loc["Everton", "points"] - 10


def test_fd_seasons_complete():
    for s in sb.GOALS_SEASONS:
        tm = sb.fd_team_matches(s)
        assert len(tm) == 760 and tm.team.nunique() == 20


def _fake_result(positions: np.ndarray, points: np.ndarray) -> SimResult:
    n = positions.shape[1]
    teams = [f"T{i}" for i in range(n)]
    z = np.zeros_like(points)
    return SimResult(teams, points, z, z, positions, np.zeros((len(points), 0)), np.zeros((len(points), 0)),
                     pd.DataFrame())


def test_perfect_forecast_scores_zero():
    n = 20
    pos = np.tile(np.arange(1, n + 1), (100, 1))
    pts = np.tile(np.arange(n, 0, -1) * 3.0, (100, 1))
    res = _fake_result(pos, pts)
    final = pd.DataFrame({"pos": np.arange(1, n + 1), "points": pts[0]}, index=res.teams)
    m, _ = sb.score(res, final)
    assert m["position_rps"] == 0 and m["title_brier"] == 0 and m["top4_brier"] == 0
    assert m["points_in_80pct_interval"] == 1


def test_wrong_champion_is_penalised():
    n = 20
    pos = np.tile(np.arange(1, n + 1), (100, 1))
    res = _fake_result(pos, np.tile(np.arange(n, 0, -1) * 3.0, (100, 1)))
    final_pos = np.arange(1, n + 1)
    final_pos[[0, 1]] = [2, 1]
    final = pd.DataFrame({"pos": final_pos, "points": np.zeros(n)}, index=res.teams)
    m, _ = sb.score(res, final)
    assert m["title_brier"] == pytest.approx(2.0)
    assert m["title_logloss"] > 5
