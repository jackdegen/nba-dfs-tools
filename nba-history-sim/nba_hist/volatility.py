"""How wide each player's outcomes are around his projection, and how margin moves roles.

- **Tier curves** (``fit_calibration``): from walk-forward projections of past games,
  the spread of actual DK points around the projection by projection level
  (``sd = c * m ** p``), the skewness by level, and the level correction
  ``actual = a + b * projection``. Fitted on this model's own misses, so the simulated
  uncertainty is the uncertainty this projection actually has.
- **Player volatility** (``player_relative_volatility``): a player's own spread relative
  to players at his level, from box scores, heavily shrunk (it is only modestly
  persistent).
- **Game script** (``fit_game_script``): how starters' and benches' output moves with
  the final margin and in overtime, measured over every season supplied.
"""

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from nba_hist.box import PLAYED, BoxHistory
from nba_hist.config import VolatilityConfig

logger = logging.getLogger(__name__)

DEFAULT_KNOTS: tuple[float, ...] = (-30.0, -22.5, -17.5, -12.5, -7.5, -2.5, 2.5, 7.5, 12.5, 17.5, 22.5, 30.0)


def fit_calibration(wf: pd.DataFrame, n_buckets: int = 12) -> dict[str, object]:
    """Level correction, spread curve and skew curve from walk-forward projections.

    Only games the player played are used (healthy DNPs are a separate part of the
    model). The spread is fitted to the root-mean-square miss per projection bucket
    *after* the level correction, so it measures noise, not bias.

    Example:
        Buckets at projections 10, 20, 30, 45 with RMS misses 6.5, 8.6, 10.0, 11.5 give
        ``p`` near 0.42 and ``c`` near 2.4.

    Returns:
        ``VolatilityConfig`` fields plus fit details (bucket table, sample size).
    """
    p = wf[wf["played"] & wf["fp_play"].notna() & (wf["fp_play"] > 2)].copy()
    b, a = np.polyfit(p["fp_play"].to_numpy(), p["actual"].to_numpy(), 1)
    ratio = np.clip((a + b * p["fp_play"]) / p["fp_play"], 0.8, 1.1)
    p["m"] = p["fp_play"] * ratio
    p["r"] = p["actual"] - p["m"]
    p["bucket"] = pd.qcut(p["m"], n_buckets, duplicates="drop")
    g = p.groupby("bucket", observed=True).agg(m=("m", "mean"), rms=("r", lambda x: float(np.sqrt((x**2).mean()))), skew=("r", "skew"), bias=("r", "mean"), n=("r", "size"))
    slope, intercept = np.polyfit(np.log(g["m"]), np.log(g["rms"]), 1)
    sk_slope, sk_int = np.polyfit(np.log(g["m"] / 20.0), g["skew"], 1)
    out = {"c": float(np.exp(intercept)), "p": float(slope), "skew0": float(sk_int), "skew1": float(-sk_slope), "bias_a": float(a), "bias_b": float(b)}
    logger.info(f"calibration from {len(p):,} player-games: actual = {a:.2f} + {b:.3f} * projection; sd = {out['c']:.2f} * m^{out['p']:.2f}; skew = {out['skew0']:.2f} - {out['skew1']:.2f}*ln(m/20)")
    table = g.reset_index(drop=True).round(3)
    return out | {"n": len(p), "buckets": table.to_dict("records")}


def upside_check(wf: pd.DataFrame, vol: VolatilityConfig, levels: tuple[float, ...] = (0.75, 0.9, 0.97), edges: tuple[float, ...] = (0, 15, 22, 30, 40, 200)) -> pd.DataFrame:
    """Share of player-games above the model's percentiles, by projection tier.

    A well-calibrated model puts 25% / 10% / 3% of games above its 75th / 90th / 97th
    percentiles in every tier; a tier above target has its ceiling understated.
    """
    p = wf[wf["played"] & (wf["fp_play"] > 2)].copy()
    from nba_hist.project import bias_ratio

    m = p["fp_play"].to_numpy() * bias_ratio(p["fp_play"].to_numpy(), vol)
    sd = vol.c * m**vol.p
    sk = skewness(m, vol)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (m >= lo) & (m < hi)
        if not k.any():
            continue
        row: dict[str, object] = {"projection": f"{lo}-{hi}", "games": int(k.sum())}
        for q in levels:
            z = pearson3_ppf(q, sk[k])
            row[f"above_p{round(q * 100)}"] = float((p["actual"].to_numpy()[k] > m[k] + sd[k] * z).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def skewness(m: np.ndarray, vol: VolatilityConfig) -> np.ndarray:
    """Target skewness ``skew0 - skew1 * ln(m / 20)``, clipped to [0, 1.5]."""
    return np.clip(vol.skew0 - vol.skew1 * np.log(np.maximum(np.asarray(m, dtype=float), 1.0) / 20.0), 0.0, 1.5)


def pearson3_ppf(u: float | np.ndarray, skew: float | np.ndarray) -> np.ndarray:
    """Standardized Pearson III quantile (mean 0, sd 1) at probability ``u`` for skewness ``skew`` (broadcast).

    ``(G - k) / sqrt(k)`` with ``G ~ Gamma(k)`` and ``k = 4 / skew**2``, whose skewness is
    ``skew``; the normal quantile below a skew of 0.02.

    Example:
        At skew 0.75 the 99th percentile sits 2.9 sd above the mean (normal: 2.33).
    """
    uu, g = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(skew, dtype=float))
    out = np.array(stats.norm.ppf(uu), dtype=float)
    big = g >= 0.02
    if big.any():
        k = 4.0 / g[big] ** 2
        out[big] = (stats.gamma.ppf(uu[big], k) - k) / np.sqrt(k)
    return out


def load_calibration(path: Path | None, base: VolatilityConfig) -> VolatilityConfig:
    """``VolatilityConfig`` with the fitted fields from ``calibration.json`` (defaults when missing)."""
    if path is None or not path.exists():
        logger.warning(f"no calibration file{'' if path is None else f' at {path}'}; using default spread/skew curves and no level correction (run hist-backtest --calibrate)")
        return base
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        logger.error(f"could not read {path}: {exc}; using defaults")
        return base
    fields = {k: raw[k] for k in ("c", "p", "skew0", "skew1", "bias_a", "bias_b") if k in raw}
    logger.info(f"calibration {path} ({raw.get('fitted', '?')}, {raw.get('n', '?')} player-games): " + ", ".join(f"{k}={v:.3f}" for k, v in fields.items()))
    return base.model_copy(update=fields)


def save_calibration(fit: dict[str, object], path: Path, meta: dict[str, object]) -> None:
    """Write the fitted calibration with when and how it was fitted."""
    path.write_text(json.dumps({**fit, **meta, "fitted": datetime.now().isoformat(timespec="seconds")}, indent=2, default=str))


def box_residuals(box: BoxHistory, min_prior: int = 8) -> pd.DataFrame:
    """Every game played next to a pre-game baseline built only from earlier games.

    The baseline is the exponentially weighted mean of the player's earlier DK points
    (half-life 6 games, at least ``min_prior`` games). Adds the team's final ``margin``
    and an overtime flag.
    """
    f = box.frame
    b = f[f["status"] == PLAYED].sort_values("date").copy()
    b["base"] = b.groupby("key")["fpts"].transform(lambda s: s.shift(1).ewm(halflife=6, min_periods=min_prior).mean())
    tg = box.team_games.set_index(["team", "game_id"])
    idx = pd.MultiIndex.from_arrays([b["team"], b["game_id"]])
    b["margin"] = tg["margin"].reindex(idx).to_numpy()
    b["ot"] = tg["ot"].reindex(idx).to_numpy()
    d = b.dropna(subset=["base"])
    return d[d["base"] >= 4].copy()


def player_relative_volatility(d: pd.DataFrame, shrink_games: float = 150.0) -> pd.Series:
    """Each player's spread relative to players at his level, shrunk toward 1, clipped to [0.8, 1.25].

    The squared miss around the baseline is compared with the typical squared miss at
    that baseline (``E[r^2] ∝ m**q`` across everyone); ``rel = sqrt(own / typical)``,
    shrunk by ``n / (n + shrink_games)``. Season to season the raw ratio correlates only
    about 0.27, hence the heavy shrinkage.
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


@dataclass(frozen=True, slots=True)
class GameScript:
    """How a player's output moves with his team's final margin and with overtime.

    ``starter`` and ``bench`` are multipliers on DK points at each margin in ``knots``
    (team's own margin, positive when winning), each normalized to average 1.
    """

    knots: tuple[float, ...] = DEFAULT_KNOTS
    starter: tuple[float, ...] = (0.82, 0.88, 0.90, 0.97, 1.01, 1.03, 1.04, 1.06, 1.06, 1.07, 1.00, 1.01)
    bench: tuple[float, ...] = (1.00, 0.95, 0.96, 0.95, 0.99, 0.97, 1.01, 0.99, 0.97, 0.99, 1.05, 1.22)
    ot_starter: float = 1.23
    ot_bench: float = 1.07

    def multiplier(self, margin: np.ndarray, starter: np.ndarray) -> np.ndarray:
        """Role multiplier at each team margin (broadcast with ``starter``)."""
        k = np.array(self.knots)
        return np.where(starter, np.interp(margin, k, np.array(self.starter)), np.interp(margin, k, np.array(self.bench)))

    def as_dict(self) -> dict[str, object]:
        """Plain values for diagnostics."""
        return {"knots": list(self.knots), "starter": [round(x, 3) for x in self.starter], "bench": [round(x, 3) for x in self.bench], "ot_starter": round(self.ot_starter, 3), "ot_bench": round(self.ot_bench, 3)}


def fit_game_script(d: pd.DataFrame, min_rows: int = 20_000) -> GameScript:
    """Margin and overtime multipliers by role from box residuals; defaults when data is thin."""
    if len(d) < min_rows:
        logger.warning("not enough box-score rows for the game-script fit; using defaults")
        return GameScript()
    d = d[d["base"] >= 6].assign(ratio=lambda x: x["fpts"] / x["base"])
    edges = [-np.inf, -25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25, np.inf]
    reg = d[~d["ot"].astype(bool)].assign(bin=lambda x: pd.cut(x["margin"], edges))
    out = {}
    for role, flag in (("starter", 1), ("bench", 0)):
        part = reg[reg["starter"] == flag]
        out[role] = tuple(float(v) for v in (part.groupby("bin", observed=False)["ratio"].mean() / part["ratio"].mean()).fillna(1.0).to_numpy())
    ot = {flag: float(d[d["ot"].astype(bool) & (d["starter"] == flag)]["ratio"].mean() / d[~d["ot"].astype(bool) & (d["starter"] == flag)]["ratio"].mean()) for flag in (0, 1)}
    return GameScript(DEFAULT_KNOTS, out["starter"], out["bench"], ot[1], ot[0])
