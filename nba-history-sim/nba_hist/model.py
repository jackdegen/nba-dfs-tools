"""Tonight's slate, projected team by team and scenario by scenario.

For every team: its context (key players and tonight's statuses), one scenario per
combination of uncertain key players, each scenario's game weights, and every playing
player's projection in it. The pool of players eligible for lineups is decided here.
"""

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nba_hist.box import PLAYED, BoxHistory, season_of
from nba_hist.config import SimConfig
from nba_hist.context import GameWeights, Scenario, TeamContext, Tonight
from nba_hist.names import similar
from nba_hist.project import Baselines, ProjectionInputs, opponent_factors, project_team
from nba_hist.slate import ACTIVE, OUT, QUESTIONABLE, Slate

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TeamPlan:
    """One team's scenarios and projections.

    Attributes:
        team: Team code.
        game: ``AWAY@HOME``.
        side: +1 home, -1 away (turns the game's home margin into the team's).
        ctx: The team's context.
        scenarios: Worlds over its uncertain key players.
        weights: Game weights per scenario.
        projections: Per scenario, one row per player who plays in it (index: slate row).
        loose: Uncertain players who do not branch (slate row to the chance he sits):
            zeroed in that share of draws without changing teammates.
    """

    team: str
    game: str
    side: float
    ctx: TeamContext
    scenarios: list[Scenario]
    weights: list[GameWeights]
    projections: list[pd.DataFrame]
    loose: dict[int, float] = field(default_factory=dict)


@dataclass(slots=True)
class SlateModel:
    """Every team's plan, plus a per-player summary and the lineup pool.

    Attributes:
        slate: The slate.
        plans: Team code to plan.
        summary: One row per slate player: status, scenario-weighted projection
            (``proj``), projection if he plays (``fp_play``), minutes, context sizes,
            eligibility and the reason when not eligible.
        pool: Slate row indices eligible for lineups.
    """

    slate: Slate
    plans: dict[str, TeamPlan]
    summary: pd.DataFrame
    pool: list[int]


def match_slate_keys(players: pd.DataFrame, box: BoxHistory) -> pd.DataFrame:
    """Point DK names that are spelled differently in the box scores at the box-score key.

    A DK key with no box-score rows is matched to the one box key of the same team (by
    its latest row) that is similar (word-prefix or near-identical); otherwise it stays
    and the player is projected from nothing (left out of the pool).
    """
    known = set(box.frame["key"].unique())
    latest = box.frame.sort_values("date").groupby("key")["team"].last()
    out = players.copy()
    for i, r in out.iterrows():
        if r["key"] in known:
            continue
        cands = [k for k, t in latest.items() if t == r["team"] and similar(r["key"], k)]
        if len(cands) == 1:
            logger.info(f"DK name {r['Name']!r} matched to box-score name key {cands[0]!r}")
            out.at[i, "key"] = cands[0]
    return out


def rule_out_long_absences(players: pd.DataFrame, box: BoxHistory, when: pd.Timestamp, n_games: int, season: int, min_games: int = 3, min_minutes: float = 20.0) -> pd.DataFrame:
    """Treat as out a player DK lists without a status who sat his last ``n_games`` roster games and has no role this season.

    DraftKings leaves no status on players on G-League assignment or away from the
    team; the box scores list them as inactive game after game. A player who has
    played this season as a regular (``min_games`` games at ``min_minutes`` or more on
    average) and is listed without a status is more likely back from an absence the box
    scores have not caught up with, so he stays active and is only reported. Counting
    his own last roster appearances (not his current team's games) leaves a just-traded
    player alone. ``--active NAME`` / ``--out-player NAME`` override either way.

    Example:
        Inactive for all 21 of his team's games this season and no DK status: ruled out.
        A 30-minute starter who missed the last six games and has no DK status: kept,
        logged as returning.
    """
    if n_games <= 0:
        return players
    out = players.copy()
    gone, back = [], []
    for i, r in out.iterrows():
        if r["status"] != ACTIVE or r.get("override", False):
            continue
        log = box.player(r["key"])
        if log is None:
            continue
        k = log.before(when)
        recent = log.status[max(0, k - n_games) : k]
        if len(recent) < n_games or (recent == PLAYED).any():
            continue
        played = log.status[:k] == PLAYED
        this = played & (log.season[:k] == season)
        last = pd.Timestamp(log.date[:k][played][-1]).date() if played.any() else "never"
        if this.sum() >= min_games and log.mp[:k][this].mean() >= min_minutes:
            back.append(f"{r['Name']} (last played {last})")
            continue
        out.loc[i, ["status", "scratch"]] = [OUT, 1.0]
        gone.append(f"{r['Name']} (last played {last})")
    if gone:
        logger.warning(f"ruled out {len(gone)} players listed active by DK who sat each of their last {n_games} roster games and have no regular role this season (--active NAME keeps one): " + ", ".join(gone))
    if back:
        logger.warning(f"treated as returning (no DK status after missing their last {n_games} roster games; --out-player NAME if still out): " + ", ".join(back))
    return out


def build_model(slate: Slate, box: BoxHistory, cfg: SimConfig) -> SlateModel:
    """Contexts, scenarios and projections for every team on the slate."""
    stale = (slate.date - box.last_date).days
    if stale > 3:
        logger.warning(f"box scores end {box.last_date.date()}, {stale} days before the slate: games since then are not in the history (statuses, roles and form after that date are unknown)")
    season = int(season_of(pd.Series([slate.date]))[0])
    players = rule_out_long_absences(match_slate_keys(slate.players, box), box, slate.date, cfg.pool.absent_games, season)
    base = Baselines(box, slate.date, season, cfg.recency, cfg.shrink)
    opp = opponent_factors(box, slate.date, season, base, cfg.opponent, cfg.recency)
    inp = ProjectionInputs(base, opp, cfg.shrink, cfg.environment, cfg.volatility)
    plans: dict[str, TeamPlan] = {}
    for team in slate.teams:
        rows = players[players["team"] == team]
        roster = {r.key: Tonight(r.status, r.scratch) for r in rows.itertuples()}
        try:
            hist = box.team(team)
        except KeyError:
            logger.error(f"{team}: no box scores; its players are left out")
            continue
        ctx = TeamContext.build(hist, slate.date, season, roster, cfg.keys, cfg.recency, cfg.scenario.max_branch_players)
        line = slate.line_for(team)
        side = 1.0 if team == line.home else -1.0
        weights, projs = [], []
        for sc in ctx.scenarios:
            gw = ctx.weights(sc, cfg.similarity)
            playing = rows[(rows["status"] != OUT) & ~rows["key"].isin(sc.sits)]
            projs.append(project_team(ctx, sc, gw, playing, line, slate.opponent(team), inp))
            weights.append(gw)
        branch = set().union(*(s.sits for s in ctx.scenarios))
        loose = {int(i): float(r.scratch) for i, r in rows.iterrows() if r.status == QUESTIONABLE and r.key not in branch and 0.0 < r.scratch < 1.0}
        plans[team] = TeamPlan(team, line.key, side, ctx, list(ctx.scenarios), weights, projs, loose)
        _log_team(plans[team])
    summary = _summary(players, plans, cfg)
    pool = summary.index[summary["eligible"]].tolist()
    logger.info(f"pool: {len(pool)} of {len(summary)} players eligible ({int((summary['status'] == OUT).sum())} out)")
    return SlateModel(slate, plans, summary, pool)


def _log_team(plan: TeamPlan) -> None:
    ctx = plan.ctx
    keys = ", ".join(f"{k.name} {k.impact:.0f}" + ("" if k.tonight == "active" else f" ({'gone' if k.departed else k.tonight})") for k in ctx.keys)
    logger.info(f"{plan.team}: keys {keys or 'none'}")
    for sc, gw in zip(plan.scenarios, plan.weights):
        rel = f"; released {gw.released}" if gw.released else ""
        logger.info(f"  {sc.label({k.key: k.name for k in ctx.keys})} (p={sc.prob:.2f}): {int(gw.exact.sum())} exact games, weight {gw.total:.1f}, effective {gw.ess:.1f}{rel}")
    for n in ctx.notes:
        logger.info(f"  note: {n}")


def _summary(players: pd.DataFrame, plans: dict[str, TeamPlan], cfg: SimConfig) -> pd.DataFrame:
    """Scenario-weighted projection of every slate player and his pool eligibility.

    ``proj`` averages his projection over his team's scenarios (0 where he sits) and
    then over his own chance of sitting when he is uncertain but does not branch.
    ``max_proj`` is his best scenario, so a backup who only starts when a questionable
    starter sits is still eligible. The detail columns (minutes, context sizes, stat
    means) come from the most likely scenario in which he plays.
    """
    proj = pd.Series(0.0, index=players.index)
    best = pd.Series(0.0, index=players.index)
    play = pd.Series(0.0, index=players.index)
    details = []
    for plan in plans.values():
        taken: set[int] = set()
        for j in sorted(range(len(plan.scenarios)), key=lambda j: -plan.scenarios[j].prob):
            sc, pr = plan.scenarios[j], plan.projections[j]
            if pr.empty or "proj" not in pr.columns:
                continue
            ok = pr.index[pr["proj"].notna()]
            proj.loc[ok] += sc.prob * pr.loc[ok, "proj"]
            play.loc[ok] += sc.prob
            best.loc[ok] = np.maximum(best.loc[ok], pr.loc[ok, "proj"])
            fresh = [i for i in pr.index if i not in taken]
            taken.update(fresh)
            details.append(pr.loc[fresh].assign(main_scenario=sc.label({k.key: k.name for k in plan.ctx.keys})))
        for i, q in plan.loose.items():
            proj.loc[i] *= 1.0 - q
            play.loc[i] *= 1.0 - q
    detail = pd.concat(details) if details else pd.DataFrame(index=players.index)
    detail = detail.drop(columns=[c for c in ("key", "proj", "scenario", "scenario_prob") if c in detail.columns])
    out = players.join(detail, how="left")
    out["proj"] = proj
    out["max_proj"] = best
    out["play_prob"] = play
    if "note" not in out.columns:
        out["note"] = ""
    out["note"] = out["note"].fillna("")
    for c in ("fp_play", "minutes", "dnp"):
        if c not in out.columns:
            out[c] = np.nan
    pc = cfg.pool
    reasons = np.select(
        [out["status"] == OUT, out["fp_play"].isna(), out["max_proj"] < pc.min_projection, out["minutes"] < pc.min_minutes, out["dnp"] > pc.max_dnp],
        ["out", "no history", f"projection under {pc.min_projection:g}", f"under {pc.min_minutes:g} minutes", "healthy-DNP risk"],
        "",
    )
    out["excluded"] = reasons
    out["eligible"] = reasons == ""
    return out
