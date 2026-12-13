from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

TEAM_ALIASES: dict[str, str] = {"NO": "NOP", "GS": "GSW", "SA": "SAS", "NY": "NYK", "PHO": "PHX", "UTAH": "UTA", "WSH": "WAS", "BRK": "BKN", "CHO": "CHA"}

STATS: tuple[str, ...] = ("pts", "reb", "ast", "fg3", "stl", "blk", "tov")

PROP_STAT_MAP: dict[str, str] = {
    "points": "pts",
    "rebounds": "reb",
    "assists": "ast",
    "3 pointers": "fg3",
    "steals": "stl",
    "blocks": "blk",
    "turnovers": "tov",
}

DK_WEIGHTS: dict[str, float] = {"pts": 1.0, "fg3": 0.5, "reb": 1.25, "ast": 1.5, "stl": 2.0, "blk": 2.0, "tov": -0.5}


@dataclass(frozen=True, slots=True)
class GameLine:
    """Market line for one game on the slate.

    Attributes:
        away: Away team code (DK abbreviation).
        home: Home team code.
        home_spread: Home team spread (negative when the home team is favored).
        total: Game total, or ``None`` when no total was found.
        source: Where the number came from.
    """

    away: str
    home: str
    home_spread: float
    total: float | None
    source: str

    @property
    def key(self) -> str:
        """``AWAY@HOME``."""
        return f"{self.away}@{self.home}"

    def implied_points(self, team: str, fallback_total: float) -> float:
        """Implied team points from the spread and total (fallback total when none was quoted)."""
        total = self.total if self.total is not None else fallback_total
        margin_home = -self.home_spread
        home_pts = 0.5 * (total + margin_home)
        return home_pts if team == self.home else total - home_pts


class DispersionConfig(BaseModel):
    """Negative-binomial size parameter per stat (larger is closer to Poisson).

    Fitted by maximum likelihood on the props history: for each candidate size the
    market mean of every prop is solved from its line and no-vig price, and the
    realized results are scored under that distribution.
    """

    pts: float = 8.0
    reb: float = 20.0
    ast: float = 20.0
    fg3: float = 20.0
    stl: float = 12.0
    blk: float = 8.0
    tov: float = 15.0


class CorrelationConfig(BaseModel):
    """Dependence targets measured from realized prop residuals.

    Attributes:
        within_player: Off-diagonal normal-score correlations between one player's stats,
            keyed ``"a|b"`` over :data:`STATS` (unlisted pairs are zero).
        teammate_centering: Per-stat strength of the zero-sum share effect among teammates.
        game_factor: Variance share of a factor common to every player in a game (pace).
        team_factor: Variance share of a factor common to one team (shooting night).
        centering_scale: With the game-script model, scale on ``teammate_centering``,
            applied within a team's starters and within its bench separately.
        role_factor_starter: Loading of a team's starters on its minutes-split factor.
        role_factor_bench: Loading of its bench on the same factor, with opposite sign
            (when starters play more, the bench plays less). With the margin and overtime
            effects, these reproduce the measured DK-points correlations around market
            means: starter-starter teammates +0.01, starter-bench -0.07, opponents ~+0.01.
        script_game_factor: ``game_factor`` under the game-script model (overtime and
            margin already carry most of the shared game effect).
    """

    within_player: dict[str, float] = Field(
        default_factory=lambda: {
            "pts|fg3": 0.59,
            "pts|reb": 0.26,
            "pts|ast": 0.15,
            "reb|ast": 0.20,
            "fg3|ast": 0.17,
            "pts|stl": 0.12,
            "reb|blk": 0.10,
            "fg3|reb": 0.09,
            "ast|stl": 0.09,
            "fg3|stl": 0.10,
            "ast|tov": 0.45,
            "pts|tov": 0.25,
        }
    )
    teammate_centering: dict[str, float] = Field(default_factory=lambda: {"pts": 1.1, "reb": 0.7, "ast": 0.2, "fg3": 0.5, "stl": 0.0, "blk": 0.3, "tov": 0.2})
    game_factor: float = 0.015
    team_factor: float = 0.02
    centering_scale: float = 0.6
    role_factor_starter: float = 0.19
    role_factor_bench: float = 0.235
    script_game_factor: float = 0.004


class BlowoutConfig(BaseModel):
    """Minutes shift with the final margin.

    The multiplier on a player's counting stats is
    ``1 + beta * (h(|margin|) - h_ref)`` with ``h(x) = max(0, x - knee) / scale``.
    ``beta`` is negative for a team's top five by market fantasy points (starters sit)
    and positive for the rest (bench plays more). ``h_ref`` is the expected ``h`` for a
    typical game, so a typical game leaves the market mean unchanged while a lopsided
    spread moves it.
    """

    margin_sd: float = 12.5
    knee: float = 12.0
    scale: float = 10.0
    beta_starter: float = -0.16
    beta_bench: float = 0.22
    reference_spread: float = 5.0
    n_starters: int = 5


class FillConfig(BaseModel):
    """Salary-based pricing for players with no props history.

    Attributes:
        min_salary: Fill players below this salary are left out of the optimizer pool
            (no market evidence of a rotation role).
        drop_zero_avg: Leave out fill players whose DK average is 0 (no games this season).
            Used only as an availability flag, never as a projection.
        prior_games: Pseudo-games of salary-curve evidence blended into each props player.
        stale_decay: Weight a props player's own market keeps per later team game in
            which he had no line (stale or dropped lines lean back toward salary).
        live_weight: Minimum weight on a player's own market when he has a line for the
            slate's date (fetched with ``fetch_props.py``).
        props_only: Keep only players with props history in the optimizer pool. Fill
            players still count as teammates when absences are redistributed, but are
            never picked.
        require_line: Keep only players with a line for the slate's own date (from
            ``fetch_props.py``). Players priced from older lines, salary or box scores
            still count as teammates when absences are redistributed, but are never
            picked.
    """

    min_salary: int = 3600
    drop_zero_avg: bool = True
    prior_games: float = 1.0
    stale_decay: float = 0.6
    live_weight: float = 0.9
    props_only: bool = False
    require_line: bool = False


class BoxConfig(BaseModel):
    """How box scores are used (roles and stat mix; the price level stays market-fitted).

    Attributes:
        half_life_games: Recency half-life of the per-game box line, in games played.
        min_games: Games played needed before a player's own box line is used.
        min_recent_minutes: A no-props player is in the pool if he averaged this many
            minutes over his team's last three games (DNPs as 0)...
        min_usual_minutes: ...or this many minutes in the games he played.
        min_vacated_minutes: Minutes in the team's latest game for a player ruled out
            tonight to count as a fresh absence whose role is redistributed.
    """

    half_life_games: float = 4.0
    min_games: int = 2
    min_recent_minutes: float = 10.0
    min_usual_minutes: float = 16.0
    min_vacated_minutes: float = 15.0


class SimConfig(BaseModel):
    """Top-level settings for one slate run."""

    salaries_path: Path
    props_path: Path
    out_dir: Path
    boxscores_path: Path | list[Path] | None = None
    n_sims: int = 20_000
    n_opt_sims: int = 3_000
    seed: int = 20261104
    half_life_games: float = 3.0
    opp_shrink_games: float = 20.0
    total_exponent: float = 0.5
    league_total: float = 226.0
    salary_cap: int = 50_000
    max_per_team: int = 8
    min_games: int = 2
    prune_top_k: int = 14
    min_mean_fp: float = 6.0
    dispersion: DispersionConfig = Field(default_factory=DispersionConfig)
    correlation: CorrelationConfig = Field(default_factory=CorrelationConfig)
    blowout: BlowoutConfig = Field(default_factory=BlowoutConfig)
    fill: FillConfig = Field(default_factory=FillConfig)
    box: BoxConfig = Field(default_factory=BoxConfig)
    workers: int = 2
