"""Player projections from a team's context-weighted history.

A player's projection is built from two parts, each estimated in tonight's context and
shrunk toward his own baseline by how much matching evidence there is:

- **Minutes** when he plays, and his chance of a healthy DNP. These are what a missing
  teammate changes most.
- **Per-minute production** per stat (points, rebounds, assists, threes, steals,
  blocks, turnovers). A missing star changes usage too, but per-minute rates are noisier
  per game, so they need more matched evidence to move.

Then tonight's opponent reshapes the stat mix, and tonight's implied team total moves
the level relative to what the team scored in the matched games.

Example:
    Mikal Bridges with Towns out: his minutes and per-minute rates in Knicks games
    without Towns (weighted by how closely the rest of the roster matched) are blended
    with his baseline in proportion to how many such games exist, then times his
    opponent's stat factors and the implied-total factor.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nba_hist.box import DNP, PLAYED, BoxHistory
from nba_hist.config import BONUS_STATS, DK_WEIGHTS, STATS, EnvironmentConfig, GameLine, OpponentConfig, RecencyConfig, ShrinkConfig, VolatilityConfig
from nba_hist.context import GameWeights, Scenario, TeamContext

logger = logging.getLogger(__name__)

W = np.array([DK_WEIGHTS[s] for s in STATS])
BONUS_IDX = [STATS.index(s) for s in BONUS_STATS]
RATE_COLS = [f"rate_{s}" for s in STATS]
LEAGUE_KAPPA_36 = 2.0
LEAGUE_MINUTES_KAPPA = 2.0
REPLACEMENT_MINUTES = 14.0


def _tens(stats: np.ndarray) -> np.ndarray:
    return (stats[..., BONUS_IDX] >= 10).sum(axis=-1)


class Baselines:
    """Every player's context-free baseline as of one date, the prior for context estimates.

    Recency-weighted over his own rows on any team (half-life in his own games, with the
    per-season discount). Very thin histories are shrunk toward league bench rates and
    a 14-minute role, so a player with two career games gets a sane prior.

    Attributes:
        table: One row per name key: ``minutes``, ``rate_<stat>``, ``dnp``, ``dd``,
            ``td``, ``starter``, ``n_play``, ``n_avail``, ``n_36`` (weighted 36-minute
            units), ``games`` (raw games played), ``team`` (latest), ``last_date``.
        league_rates: Per-minute league rates of bench minutes, the replacement prior.
    """

    def __init__(self, box: BoxHistory, cut: pd.Timestamp, season: int, rec: RecencyConfig, shrink: ShrinkConfig) -> None:
        f = box.frame
        f = f[f["date"] < cut].sort_values(["key", "date", "mp"]).drop_duplicates(["key", "date"], keep="last")
        ago = f.groupby("key").cumcount(ascending=False).to_numpy(dtype=float)
        w = 0.5 ** (ago / rec.player_half_life) * rec.prior_season_weight ** np.maximum(season - f["season"].to_numpy(), 0)
        st = f["status"].to_numpy()
        played = (st == PLAYED).astype(float)
        dnp = (st == DNP).astype(float)
        mp = f["mp"].to_numpy(dtype=float)
        x = f[list(STATS)].to_numpy(dtype=float)
        tens = _tens(x)
        bench = played.astype(bool) & (mp < 20)
        self.league_rates = x[bench].sum(axis=0) / max(mp[bench].sum(), 1.0)
        cols = {"wp": w * played, "wa": w * (played + dnp), "wd": w * dnp, "wm": w * played * mp, "wdd": w * played * (tens >= 2), "wtd": w * played * (tens >= 3), "wst": w * played * f["starter"].fillna(0).to_numpy(dtype=float), "gp": played}
        cols |= {f"w_{s}": w * played * x[:, j] for j, s in enumerate(STATS)}
        agg = pd.DataFrame(cols, index=f.index).groupby(f["key"].to_numpy()).sum()
        last = f.groupby("key").agg(team=("team", "last"), last_date=("date", "last"))
        t = pd.DataFrame(index=agg.index)
        t["n_play"] = agg["wp"]
        t["n_avail"] = agg["wa"]
        t["n_36"] = agg["wm"] / 36.0
        t["games"] = agg["gp"].astype(int)
        t["minutes"] = (agg["wm"] + LEAGUE_MINUTES_KAPPA * REPLACEMENT_MINUTES) / (agg["wp"] + LEAGUE_MINUTES_KAPPA)
        for j, s in enumerate(STATS):
            t[f"rate_{s}"] = (agg[f"w_{s}"] + LEAGUE_KAPPA_36 * 36.0 * self.league_rates[j]) / (agg["wm"] + LEAGUE_KAPPA_36 * 36.0)
        t["dnp"] = (agg["wd"] + shrink.kappa_dnp * shrink.prior_dnp) / (agg["wa"] + shrink.kappa_dnp)
        t["dd"] = agg["wdd"] / agg["wp"].clip(lower=1e-9)
        t["td"] = agg["wtd"] / agg["wp"].clip(lower=1e-9)
        t["starter"] = agg["wst"] / agg["wp"].clip(lower=1e-9)
        self.table = t.join(last)

    def get(self, key: str) -> pd.Series | None:
        """A player's baseline row, or ``None`` if he has never played."""
        if key not in self.table.index:
            return None
        row = self.table.loc[key]
        return row if row["games"] > 0 else None


def opponent_factors(box: BoxHistory, cut: pd.Timestamp, season: int, base: Baselines, cfg: OpponentConfig, rec: RecencyConfig) -> pd.DataFrame:
    """Per-stat ratio of what each defense allowed to what its opponents' players usually produce.

    For every player-game against defense ``D`` before ``cut``, the expectation is his
    minutes times his baseline per-minute rates. ``D``'s ratio per stat is actual over
    expected, weighted by recency in ``D``'s own games, then shrunk toward 1 by
    ``n / (n + kappa_games)`` and clipped.

    Returns:
        One row per defense with a column per stat and ``n`` (weighted games).
    """
    f = box.frame
    f = f[(f["date"] < cut) & (f["status"] == PLAYED)]
    tg = box.team_games[box.team_games["date"] < cut].copy()
    tg["ago"] = tg.groupby("team").cumcount(ascending=False)
    tg["w"] = 0.5 ** (tg["ago"] / cfg.half_life) * rec.prior_season_weight ** np.maximum(season - tg["season"], 0)
    gw = tg.set_index(["team", "game_id"])["w"]
    w = gw.reindex(pd.MultiIndex.from_arrays([f["opp"], f["game_id"]])).fillna(0.0).to_numpy()
    rates = base.table.reindex(f["key"])[RATE_COLS].to_numpy()
    ok = ~np.isnan(rates).any(axis=1)
    exp = f["mp"].to_numpy()[:, None] * np.nan_to_num(rates)
    act = f[list(STATS)].to_numpy(dtype=float)
    frame = pd.DataFrame(np.hstack([act * (w * ok)[:, None], exp * (w * ok)[:, None]]), columns=[*(f"a_{s}" for s in STATS), *(f"e_{s}" for s in STATS)])
    sums = frame.groupby(f["opp"].to_numpy()).sum()
    n = tg.groupby("team")["w"].sum()
    out = pd.DataFrame(index=sums.index)
    lo, hi = cfg.clip
    for s in STATS:
        ratio = sums[f"a_{s}"] / sums[f"e_{s}"].clip(lower=1e-9)
        shrink = n.reindex(out.index).fillna(0.0) / (n.reindex(out.index).fillna(0.0) + cfg.kappa_games)
        out[s] = (1.0 + (ratio - 1.0) * shrink).clip(lo, hi)
    out["n"] = n.reindex(out.index).fillna(0.0)
    return out


@dataclass(frozen=True, slots=True)
class ProjectionInputs:
    """Everything a team projection needs besides the context."""

    base: Baselines
    opp: pd.DataFrame
    shrink: ShrinkConfig
    env: EnvironmentConfig
    vol: VolatilityConfig


def bias_ratio(fp: np.ndarray, vol: VolatilityConfig) -> np.ndarray:
    """Calibrated ``(a + b * fp) / fp``, kept within [0.8, 1.1] (1 below 1 point)."""
    fp = np.asarray(fp, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(fp > 1.0, (vol.bias_a + vol.bias_b * fp) / fp, 1.0)
    return np.clip(r, 0.8, 1.1)


def project_team(ctx: TeamContext, scenario: Scenario, gw: GameWeights, players: pd.DataFrame, line: GameLine | None, opp: str, inp: ProjectionInputs, use_lines: bool = True) -> pd.DataFrame:
    """Projection of every listed player of one team in one scenario.

    Args:
        ctx: The team's context.
        scenario: Which uncertain key players sit.
        gw: The scenario's game weights.
        players: The team's players who play in this scenario (``key`` and ``Name``
            columns at least).
        line: Tonight's line (``None`` or a line without a total: no implied-total move).
        opp: Tonight's opponent.
        inp: Baselines, opponent factors and settings.
        use_lines: Apply the implied-total factor when a total exists.

    Returns:
        One row per player (index as ``players``) with the context and baseline pieces,
        the final ``minutes``, ``dnp``, stat means conditional on playing,
        ``fp_play`` (DK points when he plays) and ``proj`` (including DNP risk). Players
        with no history at all get NaN projections and a ``note``.
    """
    sh, h, t = inp.shrink, ctx.hist, ctx.upto
    rows = []
    rec_pts = ctx.team_points(ctx.recency) if t else np.nan
    ctx_pts_raw = ctx.team_points(gw.weight) if gw.total > 0 else rec_pts
    n_team = gw.total
    team_pts = (n_team * ctx_pts_raw + sh.kappa_team_points * rec_pts) / (n_team + sh.kappa_team_points) if t else np.nan
    implied = line.implied_points(ctx.team) if (line is not None and use_lines) else None
    env = np.ones(len(STATS))
    if implied is not None and np.isfinite(team_pts) and team_pts > 0:
        lo, hi = inp.env.clip
        env = np.clip(np.array([(implied / team_pts) ** inp.env.elasticity.get(s, 0.5) for s in STATS]), lo, hi)
    opp_f = inp.opp.reindex([opp])[list(STATS)].fillna(1.0).to_numpy()[0] if opp in inp.opp.index else np.ones(len(STATS))
    label = scenario.label({kp.key: kp.name for kp in ctx.keys})
    for _, p in players.iterrows():
        key = p["key"]
        b = inp.base.get(key)
        r: dict[str, object] = {"key": key, "scenario": label, "scenario_prob": scenario.prob}
        if b is None:
            rows.append(r | {"note": "no games played in the box scores"})
            continue
        col = h.column(key)
        n_play = n_avail = n_36 = 0.0
        c_min = c_dnp = c_dd = c_td = c_start = np.nan
        c_rates = np.full(len(STATS), np.nan)
        exact = 0
        if col is not None and t > 0:
            st = h.status[:t, col]
            pl = st == PLAYED
            av = pl | (st == DNP)
            w = gw.without(key)
            wp, wa = w * pl, w * av
            n_play, n_avail = float(wp.sum()), float(wa.sum())
            mp = h.mp[:t, col].astype(float)
            n_36 = float((wp * mp).sum()) / 36.0
            if n_play > 0:
                x = h.stats[:t, col].astype(float)
                c_min = float((wp * mp).sum() / n_play)
                c_rates = (wp[:, None] * x).sum(axis=0) / max((wp * mp).sum(), 1e-9)
                tens = _tens(x)
                c_dd = float((wp * (tens >= 2)).sum() / n_play)
                c_td = float((wp * (tens >= 3)).sum() / n_play)
                c_start = float((wp * h.starter[:t, col]).sum() / n_play)
            if n_avail > 0:
                c_dnp = float((w * (st == DNP)).sum() / n_avail)
            exact = int((gw.exact & pl).sum())
        b_rates = b[RATE_COLS].to_numpy(dtype=float)
        minutes = _blend(c_min, n_play, b["minutes"], sh.kappa_minutes)
        rates = np.array([_blend(c_rates[j], n_36, b_rates[j], sh.kappa_rate) for j in range(len(STATS))])
        curve = 1.0 / (1.0 + np.exp(-(sh.dnp_curve_a + sh.dnp_curve_b * minutes)))
        dnp = min(_blend(c_dnp, n_avail, curve, sh.kappa_dnp), sh.dnp_cap * curve)
        dd = _blend(c_dd, n_play, b["dd"], sh.kappa_bonus)
        td = _blend(c_td, n_play, b["td"], sh.kappa_bonus)
        starter = _blend(c_start, n_play, b["starter"], sh.kappa_minutes)
        raw = minutes * rates
        raw_fp = max(float(W @ raw), 1e-9)
        opp_level = float(W @ (raw * opp_f)) / raw_fp
        mix = opp_f / opp_level if implied is not None else opp_f
        mixed_fp = max(float(W @ (raw * mix)), 1e-9)
        mu = raw * mix * env
        env_level = float(W @ mu) / mixed_fp
        scale = float(W @ mu) / raw_fp
        fp_play_raw = float(W @ mu) + scale * (1.5 * dd + 3.0 * td)
        ratio = float(bias_ratio(np.array([fp_play_raw]), inp.vol)[0])
        mu = mu * ratio
        fp_play = fp_play_raw * ratio
        base_fp = float(W @ (b["minutes"] * b_rates)) + 1.5 * b["dd"] + 3.0 * b["td"]
        r |= {
            "n_ctx_games": n_play, "n_exact_games": exact, "n_36": n_36,
            "ctx_minutes": c_min, "base_minutes": float(b["minutes"]), "minutes": minutes,
            "ctx_dnp": c_dnp, "dnp": dnp, "starter": starter,
            "ctx_fp_per_min": float(W @ c_rates) if np.isfinite(c_rates).all() else np.nan, "base_fp_per_min": float(W @ b_rates), "fp_per_min": float(W @ rates),
            "dd": dd, "td": td, "opp_level": mixed_fp / raw_fp, "env_level": env_level,
            "base_fp_play": base_fp, "fp_play": fp_play, "proj": (1.0 - dnp) * fp_play, "bias_ratio": ratio,
            "team_points_ctx": team_pts, "implied_points": implied if implied is not None else np.nan,
            "baseline_team": b["team"], "new_to_team": col is None or n_play == 0,
        }
        r |= {f"{s}_mean": float(mu[j]) for j, s in enumerate(STATS)}
        r |= {f"ctx_rate_{s}": float(c_rates[j]) for j, s in enumerate(STATS)} | {f"base_rate_{s}": float(b_rates[j]) for j, s in enumerate(STATS)} | {f"opp_{s}": float(mix[j] * env[j]) for j, s in enumerate(STATS)}
        r |= {"n_avail": n_avail, "base_dnp": float(b["dnp"]), "dnp_curve": float(curve), "ctx_dd": c_dd, "ctx_td": c_td, "base_dd": float(b["dd"]), "base_td": float(b["td"])}
        rows.append(r)
    return pd.DataFrame(rows, index=players.index)


def _blend(ctx: float, n: float, base: float, kappa: float) -> float:
    """``(n * ctx + kappa * base) / (n + kappa)``; the baseline alone when there is no context."""
    if not np.isfinite(ctx) or n <= 0:
        return float(base)
    return float((n * ctx + kappa * base) / (n + kappa))
