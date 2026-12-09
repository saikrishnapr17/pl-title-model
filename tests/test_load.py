import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import load  # noqa: E402

SEASON = "2026-2027"
OFFICIAL = Path(__file__).parent / "data" / "official_table_2026-12-06.csv"


@pytest.fixture(scope="module")
def matches():
    return load.load_matches(SEASON)


def test_match_counts(matches):
    # 140 finished / 240 left as of 8 Dec 2026. Finished grows weekly; total stays 380.
    assert len(matches) == 380
    assert matches["finished"].sum() >= 140
    assert matches["finished"].sum() + (~matches["finished"]).sum() == 380


def test_no_duplicate_match_ids(matches):
    assert not matches["match_id"].duplicated().any()


@pytest.mark.parametrize("season", ["2024-2025", "2025-2026"])
def test_past_seasons_complete(season):
    m = load.load_matches(season)
    assert len(m) == 380 and m["finished"].all() and not m["match_id"].duplicated().any()
    assert m[["home_goals", "away_goals", "home_xg", "away_xg"]].notna().all().all()


def test_points_match_official_table(matches):
    official = pd.read_csv(OFFICIAL, comment="#").set_index("team")
    cutoff = pd.Timestamp("2026-12-07")  # table snapshot date
    tm = load.load_team_matches(SEASON)
    tm = tm[tm["kickoff_time"] < cutoff]
    ours = load.league_table(tm)
    assert set(ours.index) == set(official.index)
    for col in ["played", "won", "drawn", "lost", "gf", "ga", "points"]:
        pd.testing.assert_series_equal(ours[col].sort_index(), official[col].sort_index(),
                                       check_names=False, check_dtype=False)
    assert list(ours.index) == list(official.index)
