"""Unit tests for the pieces the slate run depends on."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nba_hist.box import DNP, INACTIVE, NONE, PLAYED, TeamHistory, dk_points
from nba_hist.config import STATS, GameLine, ScenarioConfig, SimilarityConfig
from nba_hist.context import Scenario, TeamContext, Tonight
from nba_hist.engine import GRID, HistoryEngine, temper
from nba_hist.names import normalize_name, similar
from nba_hist.project import _blend
from nba_hist.slate import OUT, QUESTIONABLE, parse_line_spec, read_salaries
from nba_hist.volatility import pearson3_ppf

ROOT = Path(__file__).resolve().parents[1]


def test_normalize_name_handles_accents_suffixes_and_aliases() -> None:
    assert normalize_name("Kristaps Porziņģis") == "kristaps porzingis"
    assert normalize_name("Jaime Jaquez Jr.") == "jaime jaquez"
    assert normalize_name("Egor Dёmin") == "egor demin"
    assert normalize_name("GG Jackson II") == "gregory jackson"
    assert normalize_name("Kel'el Ware") == "kelel ware"


def test_similar_catches_truncation_and_nicknames_not_different_people() -> None:
    assert similar("tristan da", "tristan da silva")
    assert similar("ron holland", "ronald holland")
    assert not similar("kevin porter", "michael porter")


def test_dk_points_bonuses() -> None:
    line = np.zeros(len(STATS))
    line[STATS.index("pts")], line[STATS.index("reb")], line[STATS.index("ast")] = 20, 10, 10
    # 20 + 12.5 + 15 = 47.5, plus double-double 1.5 and triple-double 3
    assert dk_points(line) == pytest.approx(52.0)
    line[STATS.index("ast")] = 9
    assert dk_points(line) == pytest.approx(20 + 12.5 + 13.5 + 1.5)


def test_game_line_implied_points() -> None:
    g = GameLine("NYK", "CHA", 4.5, 228.5, "test")
    assert g.implied_points("NYK") == pytest.approx(116.5)
    assert g.implied_points("CHA") == pytest.approx(112.0)
    assert g.team_spread("NYK") == -4.5
    assert GameLine("A", "B", -3.0, None, "t").implied_points("A") is None


def test_parse_line_spec() -> None:
    g = parse_line_spec("NYK@CHA=-3.5/228.5")
    assert (g.away, g.home, g.home_spread, g.total) == ("NYK", "CHA", -3.5, 228.5)
    assert parse_line_spec("POR@DAL=2").total is None
    with pytest.raises(SystemExit):
        parse_line_spec("NYK-CHA")


def _toy_team() -> TeamHistory:
    """Six games, three players: star (col 0), starter (col 1), bench (col 2)."""
    status = np.array([
        [PLAYED, PLAYED, PLAYED],
        [INACTIVE, PLAYED, PLAYED],
        [INACTIVE, PLAYED, DNP],
        [PLAYED, INACTIVE, PLAYED],
        [INACTIVE, PLAYED, PLAYED],
        [PLAYED, PLAYED, NONE],
    ], dtype=np.int8)
    mp = np.where(status == PLAYED, np.array([[35.0, 30.0, 15.0]]), 0.0).astype(np.float32)
    fp = np.where(status == PLAYED, np.array([[50.0, 30.0, 12.0]]), 0.0).astype(np.float32)
    games = pd.DataFrame({"game_id": [f"g{i}" for i in range(6)], "date": pd.date_range("2026-11-01", periods=6), "season": 2026, "opp": "X", "home": 1, "score": 110, "opp_score": 105, "margin": 5, "ot": False})
    stats = np.zeros((6, 3, len(STATS)), dtype=np.float32)
    return TeamHistory("TST", games, ("star", "starter", "bench"), ("Star", "Starter", "Bench"), status, mp, stats, fp, np.zeros((6, 3), dtype=np.int8))


def _ctx(roster: dict[str, Tonight]) -> TeamContext:
    from nba_hist.config import KeyPlayerConfig, RecencyConfig

    keys = KeyPlayerConfig(min_fp=20, min_minutes=18, min_games=2)
    return TeamContext.build(_toy_team(), pd.Timestamp("2026-12-01"), 2026, roster, keys, RecencyConfig(team_half_life=1000, prior_season_weight=1.0), 3)


def test_context_exact_matches_and_penalties() -> None:
    ctx = _ctx({"star": Tonight(OUT, 1.0), "starter": Tonight("active", 0.0), "bench": Tonight("active", 0.0)})
    assert [k.key for k in ctx.keys] == ["star", "starter"]
    gw = ctx.weights(ctx.scenarios[0], SimilarityConfig(tau=10.0))
    assert gw.exact.tolist() == [False, True, True, False, True, False]
    # a game breaking the star's constraint costs exp(-50/10); breaking both multiplies
    assert gw.similarity[0] == pytest.approx(np.exp(-5.0))
    assert gw.similarity[3] == pytest.approx(np.exp(-5.0) * np.exp(-3.0))
    # a player's own constraint is divided out of his own weights
    assert gw.without("starter")[3] == pytest.approx(np.exp(-5.0) * gw.recency[3])


def test_context_releases_unsatisfiable_constraint() -> None:
    hist = _toy_team()
    hist.status[:, 1] = PLAYED  # the starter never missed a game
    from nba_hist.config import KeyPlayerConfig, RecencyConfig

    ctx = TeamContext.build(hist, pd.Timestamp("2026-12-01"), 2026, {"star": Tonight("active", 0.0), "starter": Tonight(OUT, 1.0)}, KeyPlayerConfig(min_fp=20, min_minutes=18, min_games=2), RecencyConfig(), 3)
    gw = ctx.weights(ctx.scenarios[0], SimilarityConfig())
    assert [n for n, _ in gw.released] == ["Starter"]


def test_strict_mode_releases_least_impactful_first() -> None:
    ctx = _ctx({"star": Tonight(OUT, 1.0), "starter": Tonight(OUT, 1.0), "bench": Tonight("active", 0.0)})
    gw = ctx.weights(ctx.scenarios[0], SimilarityConfig(strict=True, strict_min_games=2))
    assert [n for n, _ in gw.released] == ["Starter"]
    assert gw.exact.sum() == 3


def test_questionable_key_branches_scenarios() -> None:
    ctx = _ctx({"star": Tonight(QUESTIONABLE, 0.25), "starter": Tonight("active", 0.0), "bench": Tonight("active", 0.0)})
    assert sorted(round(s.prob, 2) for s in ctx.scenarios) == [0.25, 0.75]
    sits = next(s for s in ctx.scenarios if s.sits)
    assert ctx.required(sits)["star"] is False
    assert ctx.required(next(s for s in ctx.scenarios if not s.sits))["star"] is True


def test_temper_reaches_target_ess_and_keeps_order() -> None:
    w = np.array([1.0, 0.05, 0.04, 0.03, 0.02, 0.01, 0.0] + [0.01] * 20)
    t, alpha = temper(w, 12.0)
    ess = t.sum() ** 2 / (t**2).sum()
    assert ess == pytest.approx(12.0, rel=0.02)
    assert 0 < alpha < 1
    assert t[6] == 0.0
    assert np.all(np.diff(t[:6]) <= 0)


def test_pearson3_is_standardized() -> None:
    u = (np.arange(200_000) + 0.5) / 200_000
    for g in (0.0, 0.5, 1.2):
        z = pearson3_ppf(u, g)
        assert z.mean() == pytest.approx(0.0, abs=2e-3)
        assert z.std() == pytest.approx(1.0, abs=5e-3)
    assert pearson3_ppf(0.99, 0.75) > 2.6


def test_lookup_interpolates_quantile_grid() -> None:
    q = np.tile(np.linspace(0.0, 1.0, GRID), (2, 1))
    u = np.array([[0.25, 0.75]])
    out = HistoryEngine._lookup(q, u)
    assert out[0, 0] == pytest.approx(0.25, abs=2e-3)
    assert out[0, 1] == pytest.approx(0.75, abs=2e-3)


def test_blend() -> None:
    assert _blend(30.0, 4.0, 20.0, 4.0) == pytest.approx(25.0)
    assert _blend(np.nan, 4.0, 20.0, 4.0) == 20.0
    assert _blend(30.0, 0.0, 20.0, 4.0) == 20.0


@pytest.mark.skipif(not (ROOT / "DKSalaries.csv").exists(), reason="needs DKSalaries.csv")
def test_read_salaries_statuses_and_overrides() -> None:
    sal, date = read_salaries(ROOT / "DKSalaries.csv", ScenarioConfig(), out=["Jalen Brunson"], questionable=["Josh Hart=0.5"])
    assert date == pd.Timestamp("2026-12-10")
    row = sal.set_index("Name")
    assert row.at["Jalen Brunson", "status"] == OUT
    assert row.at["Josh Hart", "scratch"] == 0.5
    assert row.at["Cade Cunningham", "status"] == OUT
    assert row.at["Giannis Antetokounmpo", "status"] == QUESTIONABLE
    assert row.at["Karl-Anthony Towns", "opp"] == "CHA"
    with pytest.raises(SystemExit):
        read_salaries(ROOT / "DKSalaries.csv", ScenarioConfig(), out=["Not A Player"])


def test_scenario_label() -> None:
    assert Scenario(frozenset(), 1.0).label({}) == "all play"
    assert Scenario(frozenset({"a"}), 0.25).label({"a": "Player A"}) == "Player A sit"
