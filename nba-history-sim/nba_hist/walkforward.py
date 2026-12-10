"""Walk-forward projections of past games, for validation and calibration.

For each past team-game, the context is rebuilt from games strictly before that date,
with "tonight's" statuses taken from who actually played (a healthy DNP counts as
available, inactive as out), and every available player is projected. Comparing those
projections with what happened is an honest test: no game is projected with data from
its own date or later.
"""

import logging
import time

import numpy as np
import pandas as pd

from nba_hist.box import DNP, INACTIVE, PLAYED, BoxHistory, season_of
from nba_hist.config import SimConfig
from nba_hist.context import TeamContext, Tonight
from nba_hist.project import Baselines, ProjectionInputs, opponent_factors, project_team
from nba_hist.slate import ACTIVE, OUT

logger = logging.getLogger(__name__)


def walk_forward(box: BoxHistory, cfg: SimConfig, start: str, end: str | None = None, teams: list[str] | None = None) -> pd.DataFrame:
    """Project every available player in every team-game between ``start`` and ``end``.

    Returns:
        One row per player-game with the projection columns of
        :func:`~nba_hist.project.project_team` plus ``actual`` (DK points), ``actual_mp``,
        ``played``, ``date``, ``team``, ``opp``, ``keys_out`` (key players out, not
        counting departed ones), ``ess`` and ``exact_team_games``.
    """
    f = box.frame
    lo = pd.Timestamp(start)
    hi = pd.Timestamp(end) if end else f["date"].max()
    games = box.team_games[(box.team_games["date"] >= lo) & (box.team_games["date"] <= hi)]
    if teams:
        games = games[games["team"].isin(teams)]
    by_game = {k: g for k, g in f[(f["date"] >= lo) & (f["date"] <= hi)].groupby(["team", "game_id"])}
    out: list[pd.DataFrame] = []
    t0 = time.time()
    dates = sorted(games["date"].unique())
    for i, d in enumerate(dates):
        d = pd.Timestamp(d)
        season = int(season_of(pd.Series([d]))[0])
        base = Baselines(box, d, season, cfg.recency, cfg.shrink)
        opp = opponent_factors(box, d, season, base, cfg.opponent, cfg.recency)
        inp = ProjectionInputs(base, opp, cfg.shrink, cfg.environment, cfg.volatility)
        for g in games[games["date"] == d].itertuples():
            rows = by_game.get((g.team, g.game_id))
            if rows is None:
                continue
            roster = {r.key: Tonight(OUT, 1.0) if r.status == INACTIVE else Tonight(ACTIVE, 0.0) for r in rows.itertuples()}
            ctx = TeamContext.build(box.team(g.team), d, season, roster, cfg.keys, cfg.recency, cfg.scenario.max_branch_players)
            sc = ctx.scenarios[0]
            gw = ctx.weights(sc, cfg.similarity)
            avail = rows[rows["status"].isin([PLAYED, DNP])].set_index("key", drop=False)
            proj = project_team(ctx, sc, gw, avail[["key", "name"]].rename(columns={"name": "Name"}), None, g.opp, inp, use_lines=False)
            proj["actual"] = avail["fpts"].to_numpy()
            proj["actual_mp"] = avail["mp"].to_numpy()
            proj["played"] = (avail["status"] == PLAYED).to_numpy()
            proj["date"], proj["team"], proj["opp"], proj["game_id"] = d, g.team, g.opp, g.game_id
            proj["keys_out"] = sum(1 for kp in ctx.keys if not kp.departed and not gw.required.get(kp.key, True))
            proj["ess"], proj["exact_team_games"] = gw.ess, int(gw.exact.sum())
            out.append(proj.reset_index(drop=True))
        if (i + 1) % 20 == 0:
            logger.info(f"walk-forward: {i + 1}/{len(dates)} dates, {time.time() - t0:.0f}s")
    res = pd.concat(out, ignore_index=True)
    return res[res["proj"].notna()].reset_index(drop=True)


def score(wf: pd.DataFrame) -> dict[str, float]:
    """Accuracy of ``fp_play`` (when he played) and ``proj`` (all available), next to the naive baseline.

    ``naive`` is the player's own recency-weighted DK points per game played, ignoring
    tonight's context: what the projection has to beat.
    """
    p = wf[wf["played"]]
    err = p["actual"] - p["fp_play"]
    nerr = p["actual"] - p["base_fp_play"]
    ctx = p[p["keys_out"] > 0]
    out = {
        "n": len(p), "mae": float(err.abs().mean()), "rmse": float(np.sqrt((err**2).mean())), "bias": float(err.mean()),
        "naive_mae": float(nerr.abs().mean()), "naive_rmse": float(np.sqrt((nerr**2).mean())),
        "n_keys_out": len(ctx), "mae_keys_out": float((ctx["actual"] - ctx["fp_play"]).abs().mean()), "naive_mae_keys_out": float((ctx["actual"] - ctx["base_fp_play"]).abs().mean()),
        "minutes_mae": float((p["actual_mp"] - p["minutes"]).abs().mean()), "naive_minutes_mae": float((p["actual_mp"] - p["base_minutes"]).abs().mean()),
        "all_mae": float((wf["actual"] - wf["proj"]).abs().mean()),
    }
    out["skill_vs_naive"] = 1.0 - out["rmse"] ** 2 / out["naive_rmse"] ** 2
    return out


def reblend(wf: pd.DataFrame, kappa_minutes: float, kappa_rate: float, kappa_dnp: float, kappa_bonus: float) -> pd.DataFrame:
    """Recompute ``minutes``, ``fp_play`` and ``proj`` from stored components with other shrinkage strengths.

    Shrinkage only blends context and baseline numbers that the walk-forward already
    stored, so a grid over kappas needs no new walk-forward run. Valid for runs without
    lines and without a level correction (``bias_a = 0``, ``bias_b = 1``).
    """
    from nba_hist.config import DK_WEIGHTS, STATS

    def blend(c: pd.Series, n: pd.Series, b: pd.Series, k: float) -> pd.Series:
        ok = c.notna() & (n > 0)
        return pd.Series(np.where(ok, (n * c.fillna(0) + k * b) / (n + k), b), index=c.index)

    out = wf.copy()
    out["minutes"] = blend(wf["ctx_minutes"], wf["n_ctx_games"], wf["base_minutes"], kappa_minutes)
    fp = np.zeros(len(wf))
    for s in STATS:
        rate = blend(wf[f"ctx_rate_{s}"], wf["n_36"], wf[f"base_rate_{s}"], kappa_rate)
        fp += DK_WEIGHTS[s] * out["minutes"] * rate * wf[f"opp_{s}"]
    raw = sum(DK_WEIGHTS[s] * out["minutes"] * blend(wf[f"ctx_rate_{s}"], wf["n_36"], wf[f"base_rate_{s}"], kappa_rate) for s in STATS)
    dd = blend(wf["ctx_dd"], wf["n_ctx_games"], wf["base_dd"], kappa_bonus)
    td = blend(wf["ctx_td"], wf["n_ctx_games"], wf["base_td"], kappa_bonus)
    out["fp_play"] = fp + (fp / raw.clip(lower=1e-9)) * (1.5 * dd + 3.0 * td)
    curve = 1.0 / (1.0 + np.exp(-(1.243 - 0.201 * out["minutes"])))
    out["dnp"] = np.minimum(blend(wf["ctx_dnp"], wf["n_avail"], curve, kappa_dnp), 4.0 * curve)
    out["proj"] = (1.0 - out["dnp"]) * out["fp_play"]
    return out
