"""Constants and settings for the history-based slate simulator.

Every tunable number lives here with a note on what it does and where its default came
from. Defaults marked "backtest" were chosen by ``backtest.py`` on the 2025-26 and
2026-27 box scores and are refit by ``backtest.py --calibrate``.
"""

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

TEAM_ALIASES: dict[str, str] = {"NO": "NOP", "GS": "GSW", "SA": "SAS", "NY": "NYK", "PHO": "PHX", "UTAH": "UTA", "WSH": "WAS", "BRK": "BKN", "CHO": "CHA"}

STATS: tuple[str, ...] = ("pts", "reb", "ast", "fg3", "stl", "blk", "tov")

DK_WEIGHTS: dict[str, float] = {"pts": 1.0, "fg3": 0.5, "reb": 1.25, "ast": 1.5, "stl": 2.0, "blk": 2.0, "tov": -0.5}

BONUS_STATS: tuple[str, ...] = ("pts", "reb", "ast", "stl", "blk")

BOX_COLUMNS: dict[str, str] = {"trb": "reb"}


@dataclass(frozen=True, slots=True)
class GameLine:
    """Market line for one game on the slate (same JSON as ``nba-market-sim``'s ``lines_live.json``).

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

    def implied_points(self, team: str) -> float | None:
        """Implied team points from the spread and total (``None`` without a total).

        Example:
            NYK@CHA with CHA -3.5 and total 228: CHA 115.75, NYK 112.25.
        """
        if self.total is None:
            return None
        home_pts = 0.5 * (self.total - self.home_spread)
        return home_pts if team == self.home else self.total - home_pts

    def team_spread(self, team: str) -> float:
        """Spread from ``team``'s side (negative when ``team`` is favored)."""
        return self.home_spread if team == self.home else -self.home_spread


class RecencyConfig(BaseModel):
    """How fast old games lose weight.

    Attributes:
        team_half_life: Half-life, in the team's own games, of a team-game's weight. The
            offseason does not count as time, only games do.
        player_half_life: Half-life, in the player's own games, for his baseline (the
            prior every team-context estimate shrinks toward).
        prior_season_weight: Extra multiplier per season back. Rosters and roles change
            over a summer, so last season's games count less than their age alone says.
    """

    team_half_life: float = 20.0
    player_half_life: float = 25.0
    prior_season_weight: float = 0.6


class KeyPlayerConfig(BaseModel):
    """Who counts as an impactful player whose presence defines a team's context.

    A player is a key for his team when, over his games for that team, his recency-
    weighted DK points per game played reach ``min_fp`` and his minutes ``min_minutes``,
    across at least ``min_games`` games. At most ``max_keys`` per team, by impact.

    Departed players (key-level for this team in the window but not on its DK roster
    tonight: traded, waived, long gone) are keys too, and are out tonight by
    definition. Their window is ``departed_window`` team games, so last season's
    departures still separate the old roster's games from the new one's.
    """

    min_fp: float = 20.0
    min_minutes: float = 18.0
    min_games: int = 3
    max_keys: int = 9
    departed_window: int = 110


class SimilarityConfig(BaseModel):
    """How a historical team-game is weighted by how closely it matches tonight's context.

    Every key player is a constraint: tonight he is in (the game should have him
    playing) or out (the game should have him absent). A game that matches every
    constraint has similarity 1. Each constraint it breaks multiplies its weight by
    ``exp(-impact / tau)``, where ``impact`` is that player's DK points per game, so a
    game missing a star who plays tonight barely counts while one missing a bench piece
    still counts for a lot.

    Example (tau = 25, the backtest choice):
        Breaking a 45-point star: x0.17. A 30-point starter: x0.30. A 20-point rotation
        player: x0.45. A game that matches tonight therefore outweighs one missing a
        star 6 to 1, but a long run of near-misses still informs a thin exact sample.

    Backtest (walk-forward, Dec 2025 - Apr 2026 and Nov 2026, 25,000 player-games, MSE
    reduction vs the player's own recent average): tau 2-4 5.7%, 8 6.3%, 16 8.1%,
    25 9.3%, 40 8.7%, 100 7.0%, no context matching at all 4.4%. With two or more key
    players out, RMSE was 10.39 vs 10.71 without matching and 11.07 for the baseline.
    Hard filtering throws away too much; ignoring context throws away the signal.

    ``strict`` drops every game that breaks any constraint (the hard filter); if fewer
    than ``strict_min_games`` games are left, the least impactful constraints are
    released one at a time until enough remain. Use it to see the pure filtered
    sample; the soft weighting predicts better in the backtest (strict is roughly
    tau near 0 with a release rule).
    """

    tau: float = 25.0
    strict: bool = False
    strict_min_games: float = 6.0


class ShrinkConfig(BaseModel):
    """Bayesian shrinkage of a player's context estimate toward his own baseline.

    Each estimate is ``(n * context + kappa * baseline) / (n + kappa)``, where ``n`` is
    the similarity- and recency-weighted count of his games in the team's history
    (minutes-based, in 36-minute units, for per-minute rates). A small kappa trusts the
    matched sample quickly; a large one needs many matched games to move off baseline.
    Minutes react to context more reliably than per-minute rates do, so they shrink
    less. Backtest at tau 25: minutes kappa 0 was best and 0.25 costs 0.01 RMSE (kept
    as a guard for players with almost no history on their team); rate kappa 8 was
    best of 2-32; DNP kappa 2 had the best Brier score.

    Attributes:
        kappa_minutes: For minutes when playing.
        kappa_rate: For per-minute stat rates.
        kappa_dnp: For the chance of a healthy DNP (coach's decision).
        kappa_bonus: For double- and triple-double rates.
        kappa_team_points: For the team's points in context (lines reference level).
        prior_dnp: League-wide healthy-DNP rate for a player with no history.
        dnp_curve_a / dnp_curve_b: League healthy-DNP rate by projected minutes,
            ``1 / (1 + exp(-(a + b * minutes)))``: about 50% at 6 minutes, 20% at 14, 3%
            at 22, 0.3% at 34. A player's context DNP rate shrinks toward this curve
            (backtest Brier 0.0806, vs 0.0833 shrinking toward his own baseline).
        dnp_cap: Ceiling on the DNP chance as a multiple of the curve. One rest-day DNP
            in a five-game context would otherwise give a 36-minute starter a 13%
            zero; a player DraftKings lists as active rarely sits for rest, which the
            box scores cannot show. Costs about 1% Brier in the backtest (which lacks
            those statuses).
    """

    kappa_minutes: float = 0.25
    kappa_rate: float = 8.0
    kappa_dnp: float = 2.0
    kappa_bonus: float = 15.0
    kappa_team_points: float = 10.0
    prior_dnp: float = 0.1
    dnp_curve_a: float = 1.243
    dnp_curve_b: float = -0.201
    dnp_cap: float = 4.0


class OpponentConfig(BaseModel):
    """Opponent adjustment per stat, from what each defense allows relative to expectation.

    For every player-game against a team, the expectation is the player's minutes times
    his baseline per-minute rates. The ratio of what the defense allowed to what was
    expected, per stat, is shrunk toward 1 by ``n / (n + kappa_games)`` with ``n`` the
    defense's recency-weighted games.

    With game lines, the lines set the scoring level (they already price the defense),
    so the opponent factor only reshapes the stat mix (its fantasy-point-weighted mean is
    normalized to 1). Without lines it sets both.
    """

    kappa_games: float = 15.0
    half_life: float = 40.0
    clip: tuple[float, float] = (0.85, 1.15)


class EnvironmentConfig(BaseModel):
    """How tonight's implied team total moves each stat.

    A stat scales by ``(implied / context_points) ** elasticity``, where
    ``context_points`` is what the team scored in the weighted historical sample.
    Points, threes and assists move nearly one for one with team scoring; rebounds,
    steals, blocks and turnovers follow pace, which moves less. Box scores carry no
    historical lines, so these are set from basketball structure, not fitted.
    """

    elasticity: dict[str, float] = Field(default_factory=lambda: {"pts": 0.85, "fg3": 0.85, "ast": 0.8, "reb": 0.5, "stl": 0.5, "blk": 0.5, "tov": 0.5})
    clip: tuple[float, float] = (0.85, 1.15)


class CopulaConfig(BaseModel):
    """Joint draws: which historical team-game each team replays in a simulated draw.

    Each draw, every game's home margin is drawn from the line,
    ``Normal(-home_spread, margin_sd)``. Each team then replays one of its historical
    team-games, chosen with probability proportional to its context weight times
    ``exp(-0.5 * ((margin_hist - margin_tonight) / bandwidth) ** 2)``, so a draw where
    tonight's game is a blowout replays the team's historical blowouts. The replayed
    game gives every teammate a rank (his percentile within his own weighted history),
    so who did well together in real games carries over; each rank is then read off the
    player's calibrated distribution.

    Attributes:
        margin_sd: Standard deviation of the final margin around the spread.
        bandwidth: Width of the margin match, in points.
        min_ess: Fewest effective games a scenario's replay draws from. Projections use
            the full context weights; the replay only needs enough real games to show
            how teammates move together, so a history concentrated on one or two games
            is flattened (see ``engine.temper``).
    """

    margin_sd: float = 12.5
    bandwidth: float = 9.0
    min_ess: float = 12.0


class ScenarioConfig(BaseModel):
    """Uncertain statuses.

    A questionable (Q/GTD) or doubtful (D) key player splits his team into two worlds:
    one where he plays and his teammates follow the with-him history, one where he sits
    and they follow the without-him history. Each draw picks a world independently per
    player with these probabilities. Non-key uncertain players are simply zeroed in the
    same share of draws. At most ``max_branch_players`` per team branch (the most
    impactful); the rest are zeroed without changing teammates.
    """

    q_scratch: float = 0.25
    d_scratch: float = 0.75
    max_branch_players: int = 3


class VolatilityConfig(BaseModel):
    """Shape of each player's DK-points distribution around his projection, given he plays.

    ``sd = c * m ** p * rel`` with ``m`` the projection and ``rel`` the player's own
    volatility (shrunk toward 1). Skewness ``skew0 - skew1 * ln(m / 20)``, clipped to
    [0, 1.5]: cheap players are right-skewed, stars near symmetric. ``bias_a`` and
    ``bias_b`` correct the projection's level by tier, ``actual = a + b * projection``.
    All fitted by ``backtest.py --calibrate`` on walk-forward projections.
    """

    c: float = 2.6
    p: float = 0.40
    skew0: float = 0.55
    skew1: float = 0.60
    bias_a: float = 0.0
    bias_b: float = 1.0
    rel_shrink_games: float = 150.0


class PoolConfig(BaseModel):
    """Who is eligible for lineups.

    Attributes:
        min_projection: Projected DK points (including healthy-DNP risk) to enter the pool.
        min_minutes: Projected minutes when playing.
        max_dnp: Largest healthy-DNP probability allowed.
        absent_games: A player DK lists without a status who sat each of his last this
            many roster games is treated as out (0 to disable); see
            ``model.rule_out_long_absences``.
    """

    min_projection: float = 8.0
    min_minutes: float = 10.0
    max_dnp: float = 0.5
    absent_games: int = 5


class SimConfig(BaseModel):
    """Top-level settings for one slate run."""

    salaries_path: Path
    boxscores: list[Path]
    out_dir: Path = Path("out")
    lines_path: Path | None = None
    calibration_path: Path | None = None
    n_sims: int = 20_000
    seed: int = 20261210
    salary_cap: int = 50_000
    prune_top_k: int = 14
    workers: int = 2
    recency: RecencyConfig = Field(default_factory=RecencyConfig)
    keys: KeyPlayerConfig = Field(default_factory=KeyPlayerConfig)
    similarity: SimilarityConfig = Field(default_factory=SimilarityConfig)
    shrink: ShrinkConfig = Field(default_factory=ShrinkConfig)
    opponent: OpponentConfig = Field(default_factory=OpponentConfig)
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    copula: CopulaConfig = Field(default_factory=CopulaConfig)
    scenario: ScenarioConfig = Field(default_factory=ScenarioConfig)
    volatility: VolatilityConfig = Field(default_factory=VolatilityConfig)
    pool: PoolConfig = Field(default_factory=PoolConfig)
