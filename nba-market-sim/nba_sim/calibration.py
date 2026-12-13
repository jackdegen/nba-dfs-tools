from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nba_sim.config import DK_WEIGHTS
from nba_sim.market import PropHistory, normalize_name

logger = logging.getLogger(__name__)

MARKET_STATS: tuple[str, ...] = ("pts", "reb", "ast")
FILL_STATS: dict[str, float] = {"stl": 0.8, "blk": 0.5}


DEFAULT_KNOTS: tuple[float, ...] = (-30.0, -22.5, -17.5, -12.5, -7.5, -2.5, 2.5, 7.5, 12.5, 17.5, 22.5, 30.0)


@dataclass(frozen=True, slots=True)
class GameScript:
    """How a player's output moves with his team's final margin and with overtime.

    ``starter`` and ``bench`` are multipliers on DK points at each margin in ``knots``
    (team's own margin, positive when winning), each normalized to average 1. Measured
    over three seasons: starters on a team losing by 25+ produce about 0.82x, winning
    starters are unaffected even in routs, and the winning side's bench jumps to about
    1.22x. Overtime lifts starters about 1.23x on both teams at once.

    Attributes:
        knots: Team margin at each multiplier.
        starter: Starter multipliers.
        bench: Bench multipliers.
        ot_starter: Starter multiplier in overtime games.
        ot_bench: Bench multiplier in overtime games.
        ot_rate: Share of games reaching overtime when the spread is a pick'em.
    """

    knots: tuple[float, ...] = DEFAULT_KNOTS
    starter: tuple[float, ...] = (0.82, 0.88, 0.90, 0.97, 1.01, 1.03, 1.04, 1.06, 1.06, 1.07, 1.00, 1.01)
    bench: tuple[float, ...] = (1.00, 0.95, 0.96, 0.95, 0.99, 0.97, 1.01, 0.99, 0.97, 0.99, 1.05, 1.22)
    ot_starter: float = 1.23
    ot_bench: float = 1.07
    ot_rate: float = 0.06

    def as_dict(self) -> dict[str, object]:
        """Plain values for diagnostics."""
        return {"knots": list(self.knots), "starter": [round(x, 3) for x in self.starter], "bench": [round(x, 3) for x in self.bench], "ot_starter": round(self.ot_starter, 3), "ot_bench": round(self.ot_bench, 3), "ot_rate": self.ot_rate}


@dataclass(frozen=True, slots=True)
class VolatilityModel:
    """How wide a player's DK-points distribution should be, measured from real outcomes.

    ``target_sd(m) = c * m**p * rel`` where ``m`` is the market mean, ``c`` and ``p``
    come from how actual DK points spread around the market's implied points across all
    priced player-games, and ``rel`` is the player's own volatility relative to his
    tier, measured over several seasons of box scores and shrunk toward 1.

    The exponent is the important part. A constant coefficient of variation
    (``p = 1``), which per-stat negative binomials with a fixed size imply, gives a 50-
    point star the same relative upside as a 15-point role player. Real outcomes have
    ``p`` near 0.4: a star's spread is about 11 points (CV 0.25), a 15-point player's
    about 7 (CV 0.45). Overstating star upside is what pushes per-draw optimal lineups
    to stars plus minimum-salary fill.

    Attributes:
        c: Scale of the tier curve.
        p: Exponent of the tier curve.
        mean_bias: Average actual / market-implied DK points.
        bias_intercept: ``a`` in ``actual = a + b * market`` (DK points), fit across all
            priced player-games; see ``mean_multiplier``.
        bias_slope: ``b`` in the same fit, or ``None`` to fall back to ``mean_bias``.
        rel: Player relative volatility by name key (missing means 1).
        n_market: Player-games behind the tier curve.
        n_players: Players with a relative volatility.
    """

    c: float = 2.6
    p: float = 0.38
    mean_bias: float = 1.0
    rel: dict[str, float] = field(default_factory=dict)
    n_market: int = 0
    n_players: int = 0
    skew0: float = 0.52
    skew1: float = 0.60
    script: GameScript = field(default_factory=lambda: GameScript())
    bias_intercept: float = 0.0
    bias_slope: float | None = None

    def mean_multiplier(self, mean: np.ndarray) -> np.ndarray:
        """Factor that turns each market-implied mean into the expected actual DK points.

        Actual points run below the market's implied points on average, and further
        below for low-projection players: their props are posted after good games and
        their minutes are the first to disappear. A straight line ``a + b * m`` fit to
        actual against market across all priced player-games captures both; the factor
        is that line divided by ``m``, kept within [0.8, 1.1].

        Example:
            With ``a = -1.0`` and ``b = 0.98``: a 15-point player keeps 91% of his market
            mean, a 30-point player 95%, a 50-point star 96%.
        """
        m = np.maximum(np.asarray(mean, dtype=float), 1.0)
        if self.bias_slope is None:
            return np.full(m.shape, self.mean_bias)
        return np.clip((self.bias_intercept + self.bias_slope * m) / m, 0.8, 1.1)

    def skew(self, mean: np.ndarray) -> np.ndarray:
        """Target skewness of DK points: ``skew0 - skew1 * ln(m / 20)``, clipped to [0, 1.5].

        Cheap players' outcomes are floored at zero and occasionally double, so they are
        strongly right-skewed (about 0.75 at 14 points). Stars are close to symmetric
        (about 0 above 45): their big games are no further above the mean than their bad
        games are below it.
        """
        return np.clip(self.skew0 - self.skew1 * np.log(np.maximum(np.asarray(mean, dtype=float), 1.0) / 20.0), 0.0, 1.5)

    def target_sd(self, mean: np.ndarray, keys: pd.Series | None = None) -> np.ndarray:
        """Target DK-points standard deviation for each player."""
        base = self.c * np.maximum(np.asarray(mean, dtype=float), 1.0) ** self.p
        if keys is None:
            return base
        return base * keys.map(self.rel).fillna(1.0).to_numpy()

    def summary(self) -> dict[str, float]:
        """Fitted numbers, for diagnostics."""
        return {"c": self.c, "p": self.p, "skew0": self.skew0, "skew1": self.skew1, "script": self.script.as_dict(), "mean_bias": self.mean_bias, "bias_intercept": self.bias_intercept, "bias_slope": self.bias_slope, "n_market_games": self.n_market, "n_players_rel": self.n_players, "sd_at_15": float(self.c * 15**self.p), "sd_at_30": float(self.c * 30**self.p), "sd_at_50": float(self.c * 50**self.p)}


def market_fp_vs_actual(history: PropHistory, box: pd.DataFrame) -> pd.DataFrame:
    """Market-implied DK points next to actual DK points, for player-games priced on points, rebounds and assists.

    Market points use each stat's market mean. Steals and blocks are posted by few
    books, so a missing line takes the player's average market mean on other dates,
    else a typical value (0.8 steals, 0.5 blocks). Books mostly price these for
    players who rack them up, so the median posted line would overstate everyone else. Threes default to 0.3 when no line, turnovers come from
    the usual formula. Only games the player actually played count.
    """
    f = history.frame
    w = f.pivot_table(index=["key", "date"], columns="stat", values="mu").dropna(subset=list(MARKET_STATS))
    for s, fallback in FILL_STATS.items():
        col = w[s] if s in w.columns else pd.Series(np.nan, index=w.index)
        own = col.groupby(level="key").transform("mean")
        w[s] = col.fillna(own).fillna(fallback)
    w["fg3"] = w["fg3"].fillna(0.3) if "fg3" in w.columns else 0.3
    w["tov"] = 0.3 + 0.22 * w["ast"] + 0.045 * w["pts"]
    w["mfp"] = sum(w[s] * v for s, v in DK_WEIGHTS.items())
    b = box.assign(key=box["name"].map(normalize_name), date=pd.to_datetime(box["date"]))
    m = w.reset_index().merge(b[["key", "date", "fpts", "mp"]], on=["key", "date"])
    return m[m["mp"] > 0]


def fit_tier_curve(joined: pd.DataFrame, n_buckets: int = 10) -> tuple[float, float]:
    """Fit ``sd = c * m**p`` to bucketed mean squared errors of actual around market points.

    Example:
        Buckets at market means 12, 22, 32, 45 with root-mean-square errors 6.7, 9.3,
        9.9, 11.0 give ``p`` near 0.38 and ``c`` near 2.6.
    """
    j = joined.assign(bucket=pd.qcut(joined["mfp"], n_buckets, duplicates="drop"))
    g = j.groupby("bucket", observed=True).apply(lambda x: pd.Series({"m": x["mfp"].mean(), "v": float(((x["fpts"] - x["mfp"]) ** 2).mean())}), include_groups=False)
    slope, intercept = np.polyfit(np.log(g["m"]), np.log(g["v"]), 1)
    return float(np.exp(intercept / 2.0)), float(slope / 2.0)


def box_residuals(box: pd.DataFrame, min_prior: int = 8) -> pd.DataFrame:
    """Every game played, next to a pre-game baseline built only from earlier games.

    The baseline is the exponentially weighted mean of the player's earlier DK points
    (half-life 6 games, at least ``min_prior`` games). Adds ``margin`` (team's final
    margin) and ``ot`` (team minutes above 245) when the box file carries scores.
    """
    b = box[box["mp"] > 0].assign(key=box["name"].map(normalize_name), date=pd.to_datetime(box["date"])).sort_values("date")
    b["base"] = b.groupby("key")["fpts"].transform(lambda s: s.shift(1).ewm(halflife=6, min_periods=min_prior).mean())
    if all(c in b.columns for c in ("score", "opp_score", "game_id", "team")):
        b["margin"] = b["score"] - b["opp_score"]
        b["ot"] = b.groupby(["game_id", "team"])["mp"].transform("sum") > 245
    d = b.dropna(subset=["base"])
    return d[d["base"] >= 4].copy()


def player_relative_volatility(d: pd.DataFrame, shrink_games: float = 150.0) -> pd.Series:
    """Each player's spread relative to players at his level, shrunk toward 1.

    The squared miss around the baseline is compared with the typical squared miss at
    that baseline (``E[r²] ∝ m**q``, fitted across everyone). ``rel = sqrt(own /
    typical)``, shrunk by ``n / (n + shrink_games)``. Season-to-season the raw ratio
    correlates about 0.27, hence the heavy shrinkage: a player with 160 games keeps
    about half his deviation.
    """
    d = d.assign(r2=(d["fpts"] - d["base"]) ** 2)
    d["bucket"] = pd.qcut(d["base"], 20, duplicates="drop")
    g = d.groupby("bucket", observed=True).agg(m=("base", "mean"), v=("r2", "mean"))
    q, lc = np.polyfit(np.log(g["m"]), np.log(g["v"]), 1)
    d["typical"] = np.exp(lc) * d["base"] ** q
    per = d.groupby("key").agg(n=("r2", "size"), own=("r2", "mean"), typ=("typical", "mean"))
    raw = np.sqrt(per["own"] / per["typ"])
    rel = 1.0 + (raw - 1.0) * per["n"] / (per["n"] + shrink_games)
    return rel.clip(0.8, 1.25)


def fit_skew(d: pd.DataFrame, n_buckets: int = 12) -> tuple[float, float]:
    """Fit ``skew = skew0 - skew1 * ln(m / 20)`` to the skewness of misses by baseline level."""
    d = d[d["base"] >= 8].assign(r=lambda x: x["fpts"] - x["base"])
    d["bucket"] = pd.qcut(d["base"], n_buckets, duplicates="drop")
    g = d.groupby("bucket", observed=True).agg(m=("base", "mean"), sk=("r", "skew"))
    slope, intercept = np.polyfit(np.log(g["m"] / 20.0), g["sk"], 1)
    return float(intercept), float(-slope)


def fit_game_script(d: pd.DataFrame, min_rows: int = 20_000) -> GameScript:
    """Measure the margin and overtime multipliers by role; defaults when data is thin."""
    need = ("margin", "ot", "starter")
    if any([any(c not in d.columns for c in need), len(d) < min_rows]):
        logger.warning("not enough box-score rows with scores for the game-script fit; using defaults")
        return GameScript()
    d = d[d["base"] >= 6].assign(ratio=lambda x: x["fpts"] / x["base"])
    edges = [-np.inf, -25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25, np.inf]
    reg = d[~d["ot"]].assign(bin=lambda x: pd.cut(x["margin"], edges))
    out = {}
    for role, flag in (("starter", 1), ("bench", 0)):
        part = reg[reg["starter"] == flag]
        out[role] = tuple(float(v) for v in (part.groupby("bin", observed=False)["ratio"].mean() / part["ratio"].mean()).to_numpy())
    ot = {flag: float(d[d["ot"] & (d["starter"] == flag)]["ratio"].mean() / d[~d["ot"] & (d["starter"] == flag)]["ratio"].mean()) for flag in (0, 1)}
    return GameScript(DEFAULT_KNOTS, out["starter"], out["bench"], ot[1], ot[0])


def build_volatility(history: PropHistory, box: pd.DataFrame | None) -> VolatilityModel:
    """Fit spread, skew, player volatility and game script, with defaults where data is thin."""
    if box is None:
        logger.warning("no box scores: using default volatility curve sd = 2.6 * m^0.38 and default game script")
        return VolatilityModel()
    joined = market_fp_vs_actual(history, box)
    if len(joined) >= 300:
        c, p = fit_tier_curve(joined)
        bias = float(joined["fpts"].mean() / joined["mfp"].mean())
        slope, intercept = np.polyfit(joined["mfp"].to_numpy(dtype=float), joined["fpts"].to_numpy(dtype=float), 1)
        a, b = (float(intercept), float(slope)) if len(joined) >= 600 else (0.0, None)
    else:
        logger.warning(f"only {len(joined)} fully priced player-games with results; using default curve")
        c, p, bias, a, b = 2.6, 0.38, 1.0, 0.0, None
    d = box_residuals(box)
    rel = player_relative_volatility(d)
    s0, s1 = fit_skew(d) if len(d) >= 5_000 else (0.52, 0.60)
    script = fit_game_script(d)
    model = VolatilityModel(c, p, bias, rel.to_dict(), len(joined), len(rel), s0, s1, script, a, b)
    tiers = "" if b is None else "; by projection " + ", ".join(f"{m:.0f}: {float(model.mean_multiplier(np.array([m]))[0]):.3f}" for m in (15.0, 30.0, 50.0))
    logger.info(f"volatility: sd = {c:.2f} * m^{p:.2f} from {len(joined)} player-games; actual/market = {bias:.3f}{tiers}; skew = {s0:.2f} - {s1:.2f}*ln(m/20); {len(rel)} players with own volatility")
    logger.info(f"game script from {len(d)} games played: starters {script.starter[0]:.2f}x losing big to {script.starter[-1]:.2f}x winning big; bench {script.bench[-1]:.2f}x winning big; overtime starters {script.ot_starter:.2f}x")
    return model
