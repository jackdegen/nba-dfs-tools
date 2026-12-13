from __future__ import annotations

import argparse
from collections import Counter
import json
import logging
import pickle
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from nba_sim.calibration import VolatilityModel, build_volatility
from nba_sim.config import STATS, FillConfig, GameLine, SimConfig
from nba_sim.contest import PayoutCurve, blended_scores, evaluate_contest, field_lineups, improve_by_swaps, ownership
from nba_sim.engine import SimResult, SlateEngine
from nba_sim.odds import read_lines
from nba_sim.portfolio import apply_scratch, audit_many, paired_difference, payout_matrix, select_coverage
from nba_sim.optimizer import CLASSIC_SLOTS, ClassicOptimizer, ClassicRules, OptimalSet, PortfolioRules, evaluate_lineups, pool_arrays, questionable_mask, select_portfolio, unpriced_mask
from nba_sim.pool import SlatePool
from nba_sim.showdown import DK_SHOWDOWN_HEADER, SHOWDOWN_SLOTS, ShowdownOptimizer, ShowdownRules, base_index, captain_rates, enumerate_lineups, expand, promising_lineups, showdown_arrays, slot_order

DEFAULT_CAPS: dict[str, tuple[float, float]] = {"classic": (0.5, 0.3), "showdown": (0.9, 1.0)}
from nba_sim.slate import SLATE_2026_11_04

logger = logging.getLogger("run_slate")


def assign_slots(lineup: tuple[int, ...], eligible: np.ndarray) -> list[int]:
    """Order a lineup's players into PG, SG, SF, PF, C, G, F, UTIL (first legal assignment)."""
    for perm in permutations(lineup):
        if all(eligible[p, s] for s, p in enumerate(perm)):
            return list(perm)
    raise ValueError(f"no legal slot assignment for {lineup}")


def lineup_table(optimal: OptimalSet, res: SimResult, eval_fp: np.ndarray, rules: PortfolioRules, q_mask: np.ndarray | None = None) -> tuple[pd.DataFrame, dict[str, float]]:
    """Diversified set of candidate lineups, best first.

    Candidates are the per-draw optimal lineups, ranked on a fresh set of draws
    (``eval_fp``) by estimated chance of being the slate's optimal lineup, then picked
    best-first under the portfolio's exposure and overlap caps.
    """
    counts = optimal.counts
    cands = list(counts)
    ev = evaluate_lineups(cands, eval_fp)
    ev["opt_count"] = [counts[c] for c in cands]
    ev["lineup"] = cands
    ev = ev.sort_values(["win_share", "mean"], ascending=False).reset_index(drop=True)
    picked, used = select_portfolio(list(ev["lineup"]), res.players["Salary"].to_numpy(), rules, unpriced_mask(res.players, rules), q_mask, ev["win_share"].to_numpy(), game_codes(res.players))
    ev = ev.iloc[picked].reset_index(drop=True)
    extra = {"est_optimal_rate": ev["win_share"], "times_optimal": ev["opt_count"], "mean": ev["mean"], "sd": ev["sd"], "p90": ev["p90"], "p99": ev["p99"]}
    return format_lineups(list(ev["lineup"]), res.players, pd.DataFrame(extra), rules.cheap_salary, unpriced=unpriced_mask(res.players, rules)), used


def format_lineups(lineups: list[tuple[int, ...]], p: pd.DataFrame, metrics: pd.DataFrame, cheap_salary: int | None, own: np.ndarray | None = None, unpriced: np.ndarray | None = None) -> pd.DataFrame:
    """Slot-ordered names and DK IDs for each lineup, followed by its metrics and build profile."""
    elig = pool_arrays(p).eligible
    rows = []
    for k, lu in enumerate(lineups):
        order = assign_slots(lu, elig)
        sal = p.loc[list(order), "Salary"]
        row = {slot: p.at[i, "Name"] for slot, i in zip(CLASSIC_SLOTS, order)}
        row |= {f"{slot}_id": int(p.at[i, "ID"]) for slot, i in zip(CLASSIC_SLOTS, order)}
        row |= {"salary": int(sal.sum()), **{c: metrics.iloc[k][c] for c in metrics.columns}}
        if cheap_salary is not None:
            row["cheap_players"] = int((sal <= cheap_salary).sum())
        row |= {"min_salary": int(sal.min()), "max_salary": int(sal.max()), "games": int(p.loc[list(order), "game"].nunique())}
        if unpriced is not None:
            row["unpriced_players"] = int(unpriced[list(order)].sum())
        if own is not None:
            row["sum_ownership"] = float(own[list(order)].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def contest_table(cands: list[tuple[int, ...]], res: SimResult, eval_fp: np.ndarray, field: list[tuple[int, ...]], own: np.ndarray, payout: PayoutCurve, rules: PortfolioRules, workers: int = 1, q_mask: np.ndarray | None = None) -> tuple[pd.DataFrame, dict[str, float]]:
    """Candidates ranked by expected payout against the simulated field, then diversified."""
    ev = evaluate_contest(cands, eval_fp, field, payout, workers=workers)
    ev["lineup"] = cands
    ev = ev.sort_values(["ev", "top1"], ascending=False).reset_index(drop=True)
    picked, used = select_portfolio(list(ev["lineup"]), res.players["Salary"].to_numpy(), rules, unpriced_mask(res.players, rules), q_mask, ev["ev"].to_numpy(), game_codes(res.players))
    sel = ev.iloc[picked].reset_index(drop=True)
    metrics = sel[["ev", "top1", "top01", "win", "mean", "sd", "p90", "p99"]]
    return format_lineups(list(sel["lineup"]), res.players, metrics, rules.cheap_salary, own, unpriced_mask(res.players, rules)), used


def apply_mean_bias(players: pd.DataFrame, vol: VolatilityModel) -> pd.DataFrame:
    """Scale each player's stat means by the measured actual / market ratio at his projection level."""
    out = players.copy()
    mult = vol.mean_multiplier(out["mean_fp_linear"].to_numpy())
    for s in STATS:
        out[s] = out[s] * mult
    out["mean_fp_linear"] = out["mean_fp_linear"] * mult
    return out


def lineup_slots(lineups: pd.DataFrame) -> tuple[str, ...]:
    """Roster slot columns of a lineups table: Showdown when it has a ``CPT`` column, else Classic."""
    return SHOWDOWN_SLOTS if "CPT" in lineups.columns else CLASSIC_SLOTS


def exposure_table(lineups: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Share of the selected lineups each player appears in, next to his optimal rate.

    For Showdown it adds Captain columns: ``cpt_exposure`` (share of your lineups with him
    at Captain), ``field_cpt_own`` and ``cpt_leverage``. ``exposure`` and ``field_own``
    count him in any slot.
    """
    names = pd.Series([n for slot in lineup_slots(lineups) for n in lineups[slot]]).value_counts()
    cols = [c for c in ("Name", "team", "Salary", "cpt_salary", "optimal_rate", "cpt_optimal_rate", "field_own", "field_cpt_own") if c in players.columns]
    out = players[cols].set_index("Name")
    out["lineups"] = names.reindex(out.index).fillna(0).astype(int)
    out["exposure"] = out["lineups"] / len(lineups)
    if "field_own" in out.columns:
        out["leverage"] = out["exposure"] - out["field_own"]
    if "CPT" in lineups.columns:
        out["cpt_exposure"] = lineups["CPT"].value_counts().reindex(out.index).fillna(0) / len(lineups)
        if "field_cpt_own" in out.columns:
            out["cpt_leverage"] = out["cpt_exposure"] - out["field_cpt_own"]
    return out[out["lineups"] > 0].sort_values("exposure", ascending=False).reset_index()


def format_showdown(lineups: list[tuple[int, ...]], xp: pd.DataFrame, metrics: pd.DataFrame, own: np.ndarray | None = None) -> pd.DataFrame:
    """Captain-first names and DK IDs for each Showdown lineup, then its metrics and build.

    ``xp`` holds the expanded rows (UTIL copies, then Captain copies), so a Captain's ID is
    his Captain-row ID from the salary file, which is what DraftKings' upload expects.
    ``team_split`` shows how the six players divide between the teams, e.g.
    ``SAS 4-2 DAL``; ``sum_ownership`` counts the Captain at his Captain ownership.
    """
    n = len(xp) // 2
    sal = xp["Salary"].to_numpy(dtype=float)
    rows = []
    for k, lu in enumerate(lineups):
        order = slot_order(lu, n, sal)
        row = {slot: xp.at[i, "Name"] for slot, i in zip(SHOWDOWN_SLOTS, order)}
        row |= {f"{slot}_id": int(xp.at[i, "ID"]) for slot, i in zip(SHOWDOWN_SLOTS, order)}
        teams = xp.loc[order, "team"].value_counts()
        split = f"{teams.index[0]} {teams.iloc[0]}-{teams.iloc[1]} {teams.index[1]}" if len(teams) > 1 else f"{teams.index[0]} {teams.iloc[0]}-0"
        row |= {"salary": int(sal[order].sum()), **{c: metrics.iloc[k][c] for c in metrics.columns}}
        row |= {"cpt_team": xp.at[order[0], "team"], "team_split": split, "min_salary": int(sal[order].min()), "max_salary": int(sal[order].max())}
        if own is not None:
            row["sum_ownership"] = float(own[order].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def diagnostics(pool: SlatePool, vol: VolatilityModel | None = None, payout: PayoutCurve | None = None, full: bool = False) -> dict[str, object]:
    """Calibration and dependence checks on the props history, plus the salary curve.

    The per-stat dispersion fits take about a minute and feed nothing in the run (the
    sizes in ``DispersionConfig`` are used), so they are only computed with ``full``.
    """
    hist = pool.history
    disp = {s: hist.fit_dispersion(s).best for s in ("pts", "reb", "ast", "fg3", "stl", "blk")} if full else "skipped (pass --full-diagnostics)"
    dep = hist.dependence()
    return {
        "calibration": hist.calibration().round(3).reset_index().astype(str).to_dict("records"),
        "dispersion_mle": disp,
        "dependence": {k: (v.round(3).to_dict() if isinstance(v, pd.DataFrame) else round(v, 4)) for k, v in dep.items()},
        "salary_curve": {"a": pool.curve.a, "b": pool.curve.b, "r2": pool.curve.r2, "n": pool.curve.n},
        "no_props_blend": pool.blend,
        "volatility": vol.summary() if vol is not None else None,
        "payout": {"field_size": payout.field_size, "first_x": float(payout.multiples()[0]), "tenth_x": float(payout.multiples()[9]), "min_cash_x": float(payout.multiples()[int(payout.paid_fraction * (payout.field_size + 1)) - 1])} if payout is not None else None,
        "vacated": pool.vacated.astype(str).to_dict("records"),
        "lines": {k: {"home_spread": g.home_spread, "total": g.total, "source": g.source} for k, g in pool.lines.items()},
    }


def slate_lines(path: Path | None) -> tuple[GameLine, ...]:
    """Game lines from ``fetch_props.py`` output, falling back to the hand-entered slate per game."""
    if path is None:
        return SLATE_2026_11_04
    live = {g.key: g for g in read_lines(path)}
    fallback = [g for g in SLATE_2026_11_04 if g.key not in live]
    if fallback:
        logger.warning(f"no live line for {[g.key for g in fallback]}; using slate.py")
    return (*live.values(), *fallback)


def run_legacy(cfg: SimConfig, pool: SlatePool, args: argparse.Namespace, rules: PortfolioRules) -> tuple[pd.DataFrame, pd.DataFrame, SimResult, dict[str, float]]:
    """Original method: uncalibrated spreads, per-draw optimal lineups ranked by optimal rate."""
    eng = SlateEngine(cfg, pool.players, pool.lines)
    res = eng.run()
    optimal = ClassicOptimizer(res.players, ClassicRules(cfg.salary_cap, 7, cfg.prune_top_k, args.max_cheap_per_lineup, args.cheap_salary), cfg.workers).run(res.fp[: cfg.n_opt_sims])
    players = res.summary().join(optimal.player_rates()[["optimal_rate"]])
    eval_fp = eng.draw(cfg.seed + 1, args.eval_sims).fp
    lineups, used = lineup_table(optimal, res, eval_fp, rules, capped_questionable(res.players, args))
    return lineups, players, res, used


def run_contest(cfg: SimConfig, pool: SlatePool, args: argparse.Namespace, rules: PortfolioRules) -> tuple[pd.DataFrame, pd.DataFrame, SimResult, dict[str, float], VolatilityModel, PayoutCurve]:
    """Calibrated spreads, simulated field, candidates ranked by contest EV.

    1. Distribution: each player's simulated DK points take the spread and skew real
       outcomes show for his market level and his own history, rank for rank, on top of
       a dependence model with one-sided blowouts, overtime and starter/bench minutes.
    2. Field: ``--field`` lineups optimized on noisy copies of the means stand in for
       the contest; their player shares are the ownership estimate.
    3. Candidates: per-draw optimal lineups plus lineups optimal for a blend of the mean
       and one draw, for balanced builds.
    4. Search: the best candidates are hill-climbed on expected payout by one-player swaps.
    5. Ranking: expected payout against the field on fresh draws, then the exposure and
       overlap caps.
    """
    box = pool.box_raw
    vol = build_volatility(pool.history, box)
    players_in = apply_mean_bias(pool.players, vol)
    eng = SlateEngine(cfg, players_in, pool.lines, vol.script)
    base = players_in["mean_fp_linear"].to_numpy()
    cal = eng.fit_marginals(vol.target_sd(base, players_in["key"]), vol.skew(base))
    res = eng.run()
    field_opt = ClassicOptimizer(res.players, ClassicRules(cfg.salary_cap, 7, args.field_prune_k or cfg.prune_top_k), cfg.workers)
    opt = ClassicOptimizer(res.players, ClassicRules(cfg.salary_cap, 7, cfg.prune_top_k, args.max_cheap_per_lineup, args.cheap_salary), cfg.workers)
    mean = res.fp.mean(axis=0)
    n_opt = min(cfg.n_opt_sims, len(res.fp) // 2)
    logger.info(f"building field of {args.field} lineups")
    field = field_lineups(field_opt, mean, args.field, args.field_noise, cfg.seed + 7, args.field_solves)
    own = ownership(field, len(mean))
    logger.info(f"candidates: {n_opt} per-draw optimal + {n_opt} blended")
    pure = opt.run(res.fp[:n_opt])
    blend = opt.run(blended_scores(res.fp[n_opt : 2 * n_opt], mean, args.blend_low, args.blend_high, cfg.seed + 11))
    cands = list(dict.fromkeys([*pure.lineups, *blend.lineups]))
    payout = PayoutCurve(field_size=args.field)
    if args.improve > 0:
        search_fp = res.fp[: min(len(res.fp), args.search_sims)]
        first = evaluate_contest(cands, search_fp, field, payout, workers=cfg.workers)
        seeds = [cands[i] for i in first["ev"].to_numpy().argsort()[::-1][: args.improve]]
        better = improve_by_swaps(seeds, search_fp, field, payout, pool_arrays(res.players), cfg.salary_cap, max_cheap=args.max_cheap_per_lineup, cheap_salary=args.cheap_salary, workers=cfg.workers)
        cands = list(dict.fromkeys([*cands, *better]))
    eval_fp = eng.draw(cfg.seed + 1, args.eval_sims).fp
    lineups, used = contest_table(cands, res, eval_fp, field, own, payout, rules, cfg.workers, capped_questionable(res.players, args))
    players = res.summary().join(pure.player_rates()[["optimal_rate"]])
    for col, src in (("field_own", own), ("target_sd", cal["target_sd"].to_numpy()), ("skew", cal["skew"].to_numpy()), ("starter", cal["starter"].to_numpy())):
        players[col] = pd.Series(src, index=res.players.index).reindex(players.index)
    return lineups, players, res, used, vol, payout


def read_lineup_ids(path: Path, players: pd.DataFrame) -> list[tuple[int, ...]]:
    """Lineups from an earlier lineups.csv (its ``*_id`` columns), as pool indices; lineups with a player not in the pool are skipped."""
    df = pd.read_csv(path)
    pos = {int(pid): i for i, pid in enumerate(players["ID"].to_numpy())}
    if "cpt_id" in players.columns:
        pos |= {int(pid): len(players) + i for i, pid in enumerate(players["cpt_id"].to_numpy())}
    cols = [c for c in df.columns if c.endswith("_id")]
    rows = [tuple(pos.get(int(v), -1) for v in row) for row in df[cols].to_numpy()]
    kept = [tuple(sorted(r)) for r in rows if min(r) >= 0]
    if len(kept) < len(rows):
        logger.warning(f"{path}: skipped {len(rows) - len(kept)} lineups with players not in tonight's pool")
    return kept


def candidate_pool(stats: pd.DataFrame, size: int, cands: list[tuple[int, ...]] | None = None, required: dict[int, int] | None = None, player_of: np.ndarray | None = None, without_each: int = 0) -> np.ndarray:
    """Indices of the candidates the portfolio is chosen from.

    Half are the best by expected payout and half the best by top-0.1% rate. A player
    with a minimum exposure (``required``: pool index to lineups owed) is also
    guaranteed his best lineups by EV, four per lineup owed and at least 50, so the
    selector has real choices for him even when he rarely makes the overall cut.

    With ``without_each`` set, every player also contributes the best ``without_each``
    lineups (by EV) that leave him out, and so does every pair of the 8 players most
    common among the top lineups. The top of the EV and top-0.1% lists is built on
    the same few stars, so without these the selector can run out of legal lineups once
    a star hits his exposure cap; this matters most in Showdown, where one star can be
    in nearly every strong roster.
    """
    half = max(size // 2, 1)
    order_ev = stats["ev"].to_numpy().argsort()[::-1]
    by_top = stats["top01"].to_numpy().argsort()[::-1]
    chosen = list(dict.fromkeys([*order_ev[:half].tolist(), *by_top.tolist()]))[:size]
    for pl, owed in (required or {}).items():
        holding = [int(j) for j in order_ev if pl in (cands[j] if player_of is None else {int(player_of[p]) for p in cands[j]})][: max(4 * owed, 50)]
        if len(holding) < owed:
            logger.warning(f"only {len(holding)} candidate lineups hold player {pl}; his minimum may not be met")
        chosen = list(dict.fromkeys([*chosen, *holding]))
    if all([without_each > 0, cands is not None]):
        ids = [lu if player_of is None else tuple(int(player_of[p]) for p in lu) for lu in cands]
        n = max(max(lu) for lu in ids) + 1
        inc = np.zeros((len(ids), n), dtype=bool)
        for j, lu in enumerate(ids):
            inc[j, list(lu)] = True
        core = np.argsort(-inc[order_ev[: max(half // 10, 50)]].mean(axis=0))[:8]
        groups = [[pl] for pl in range(n)] + [[p, q] for i, p in enumerate(core) for q in core[i + 1 :]]
        for g in groups:
            chosen = list(dict.fromkeys([*chosen, *order_ev[~inc[order_ev][:, g].any(axis=1)][:without_each].tolist()]))
    return np.array(chosen, dtype=int)


def player_limits(specs: list[str] | None, players: pd.DataFrame, flag: str) -> dict[int, float]:
    """Parse ``"Name=share"`` limits into pool index to share.

    Shares may be fractions (0.25) or percents (25). Names match DK's spelling, ignoring
    case, accents and suffixes; an unknown name stops the run with the closest matches,
    since a silently ignored limit is worse than none.

    Example:
        ``["Luka Doncic=0.25", "Victor Wembanyama=10"]`` gives Luka's index 0.25 and
        Wembanyama's 0.10.
    """
    from difflib import get_close_matches

    from nba_sim.market import normalize_name

    keys = {normalize_name(n): i for i, n in enumerate(players["Name"])}
    out: dict[int, float] = {}
    for spec in specs or []:
        name, sep, value = spec.rpartition("=")
        if not all([sep, name.strip(), value.strip()]):
            raise SystemExit(f"{flag} expects Name=share, got {spec!r}")
        share = float(value)
        share = share / 100.0 if share > 1.0 else share
        key = normalize_name(name.strip())
        if key not in keys:
            close = get_close_matches(name.strip(), players["Name"].tolist(), n=3)
            raise SystemExit(f"{flag}: {name.strip()!r} is not in tonight's pool" + (f" (closest: {', '.join(close)})" if close else ""))
        out[keys[key]] = min(max(share, 0.0), 1.0)
    return out


def market_engine(cfg: SimConfig, pool: SlatePool) -> tuple[SlateEngine, SimResult, VolatilityModel, pd.DataFrame]:
    """Calibrated simulation engine for the pool, its first ``cfg.n_sims`` draws, the volatility model and the fitted marginals.

    Market means are corrected by projection level (``apply_mean_bias``), spreads and
    skew come from the calibrated volatility model, and the engine adds team/game
    dependence, blowouts and overtime.
    """
    vol = build_volatility(pool.history, pool.box_raw)
    players_in = apply_mean_bias(pool.players, vol)
    eng = SlateEngine(cfg, players_in, pool.lines, vol.script)
    base = players_in["mean_fp_linear"].to_numpy()
    cal = eng.fit_marginals(vol.target_sd(base, players_in["key"]), vol.skew(base))
    return eng, eng.run(), vol, cal


def run_portfolio(cfg: SimConfig, pool: SlatePool, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, SimResult, dict[str, object], VolatilityModel, PayoutCurve]:
    """Market sims, a realistic field, and a portfolio chosen to cover winning scenarios.

    1. Projections: market means, corrected by projection level (``mean_multiplier``),
       with calibrated spreads and skew, team/game dependence, blowouts and overtime.
    2. Questionable players in the first window are ruled out in ``--q-scratch`` of draws.
    3. Field: ``--field`` lineups, part projection-driven (``--field-noise``) and part
       loose (``--casual-share`` at ``--casual-noise``), standing in for a contest of
       ``--contest-size`` entries.
    4. Candidates: lineups optimal in single draws (scenario winners) and in blends of a
       draw with the mean (balanced), optionally refined by swap search; screened on
       separate draws to a pool of the best by EV and by top-0.1% rate.
    5. Portfolio: every pool lineup's payout in every selection draw; lineups chosen
       greedily to maximize ``(1 - diversity) * total payout + diversity * best payout``
       per draw (``select_coverage``). No salary, overlap or pair rules.
    6. Audit: the chosen lineups, and the alternatives at other diversity settings, are
       scored on a third set of draws, so the reported numbers are not flattered by the
       selection.
    """
    eng, res, vol, cal = market_engine(cfg, pool)
    q = capped_questionable(res.players, args) if args.q_scratch > 0 else np.zeros(len(res.players), dtype=bool)
    if q.any():
        logger.info(f"questionable in the first window, ruled out in {args.q_scratch:.0%} of draws: {', '.join(res.players.loc[q, 'Name'])}")
    scratch = lambda fp, s: apply_scratch(fp, q, args.q_scratch, s)
    gen_fp = scratch(res.fp, cfg.seed + 21)
    mean = gen_fp.mean(axis=0)
    n_players = len(res.players)
    showdown = pool.contest_format == "showdown"
    if showdown:
        sd_rules = ShowdownRules(cfg.salary_cap)
        opt: ClassicOptimizer | ShowdownOptimizer = ShowdownOptimizer(res.players, sd_rules, cfg.workers)
        cols = lambda fp: expand(fp, sd_rules.cpt_mult)
        swap_pool, player_of, lineup_rows = showdown_arrays(res.players, sd_rules), base_index(n_players), opt.expanded
        logger.info(f"showdown: 1 Captain ({sd_rules.cpt_mult}x points and salary) + {sd_rules.n_util} UTIL, both teams required")
    else:
        opt = ClassicOptimizer(res.players, ClassicRules(cfg.salary_cap, 7, cfg.prune_top_k), cfg.workers)
        cols = lambda fp: fp
        swap_pool, player_of, lineup_rows = pool_arrays(res.players), None, res.players
    cap_exp = DEFAULT_CAPS[pool.contest_format][0] if args.cap_exposure is None else args.cap_exposure
    cap_pair = DEFAULT_CAPS[pool.contest_format][1] if args.cap_pair is None else args.cap_pair
    logger.info(f"caps: {cap_exp:.0%} per player, {cap_pair:.0%} per pair{' (showdown defaults)' if all([showdown, args.cap_exposure is None]) else ''}")
    entries = args.contest_size or args.field + 1
    payout = PayoutCurve(field_size=entries - 1, paid_fraction=args.paid_fraction, first_share=args.first_share, rake=args.rake)
    logger.info(f"building field of {args.field} lineups ({1 - args.casual_share:.0%} at noise {args.field_noise}, {args.casual_share:.0%} at {args.casual_noise}) for a {entries:,}-entry contest")
    field_mean = res.fp.mean(axis=0) * np.where(q, 1.0 - 0.5 * args.q_scratch, 1.0)
    field = field_lineups(opt, field_mean, args.field, args.field_noise, cfg.seed + 7, args.field_solves, args.casual_share, args.casual_noise)
    scale = (entries - 1) / len(field)
    own = ownership(field, len(lineup_rows))
    n_opt = min(cfg.n_opt_sims, len(gen_fp) // 2)
    logger.info(f"candidates: {n_opt} per-draw optimal + {n_opt} blended")
    pure = opt.run(gen_fp[:n_opt])
    blend = opt.run(blended_scores(gen_fp[n_opt : 2 * n_opt], mean, args.blend_low, args.blend_high, cfg.seed + 11))
    cands = list(dict.fromkeys([*pure.lineups, *blend.lineups]))
    if all([showdown, args.sd_enum > 0]):
        n_opt_cands = len(cands)
        cands = list(dict.fromkeys([*cands, *promising_lineups(enumerate_lineups(res.players, sd_rules), cols(gen_fp), args.sd_enum)]))
        logger.info(f"showdown candidates: {n_opt_cands} per-draw optimal + {len(cands) - n_opt_cands} more from every legal roster (best {args.sd_enum:,} by mean and by upside)")
    screen_fp = cols(scratch(eng.draw(cfg.seed + 3, args.search_sims).fp, cfg.seed + 23))
    screen = evaluate_contest(cands, screen_fp, field, payout, workers=cfg.workers, scale=scale)
    if args.improve > 0:
        seeds = [cands[i] for i in screen["ev"].to_numpy().argsort()[::-1][: args.improve]]
        better = [lu for lu in improve_by_swaps(seeds, screen_fp, field, payout, swap_pool, cfg.salary_cap, workers=cfg.workers, scale=scale) if lu not in set(cands)]
        if better:
            cands = [*cands, *better]
            screen = pd.concat([screen, evaluate_contest(better, screen_fp, field, payout, workers=cfg.workers, scale=scale)], ignore_index=True)
    p_max = player_limits(args.max_player, res.players, "--max-player")
    p_min = player_limits(args.min_player, res.players, "--min-player")
    for label, lim in (("at most", p_max), ("at least", p_min)):
        if lim:
            logger.info(f"player limits ({label}): " + ", ".join(f"{res.players.loc[i, 'Name']} {s:.0%}" for i, s in lim.items()))
    owed = {i: int(np.ceil(s * args.top - 1e-9)) for i, s in p_min.items()}
    keep = candidate_pool(screen, args.pool_size, cands, owed, player_of, 2 * args.top)
    pool_lineups = [cands[i] for i in keep]
    logger.info(f"screened {len(cands)} candidates to a pool of {len(pool_lineups)}")
    sel_fp = cols(scratch(eng.draw(cfg.seed + 1, args.eval_sims).fp, cfg.seed + 25))
    pm = payout_matrix(pool_lineups, sel_fp, field, payout, scale, workers=cfg.workers)
    sweep = sorted({0.0, 0.25, 0.5, 0.75, 1.0, float(args.diversity)}) if args.sweep else [float(args.diversity)]
    picks = {lam: select_coverage(pm, pool_lineups, args.top, lam, n_players, cap_exp, cap_pair, p_max, p_min, player_of) for lam in sweep}
    if args.sweep and any([cap_exp < 1.0, cap_pair < 1.0]):
        picks[-1.0] = select_coverage(pm, pool_lineups, args.top, args.diversity, n_players, player_max=p_max, player_min=p_min, player_of=player_of)
    audit_fp = cols(scratch(eng.draw(cfg.seed + 5, args.audit_sims).fp, cfg.seed + 27))
    report: dict[str, object] = {}
    others = [(path, read_lineup_ids(Path(path), res.players)) for path in args.compare or []]
    others = [(path, lus) for path, lus in others if lus]
    portfolios = [[pool_lineups[j] for j in sel.picks] for sel in picks.values()] + [lus for _, lus in others]
    results = audit_many(portfolios, audit_fp, field, payout, scale, workers=cfg.workers)
    audited = dict(zip(picks, results[: len(picks)]))
    ref = audited[float(args.diversity)][1].attrs["totals"]
    logger.info(f"audit on {len(audit_fp):,} fresh draws; 'vs chosen' is the ROI gap on the same draws with its standard error (gaps under ~2 se are noise)")
    for lam, (metrics, stats) in audited.items():
        name = f"diversity {args.diversity:.2f} without caps" if lam < 0 else f"diversity {lam:.2f}{' (chosen)' if lam == args.diversity else ''}"
        diff, se = paired_difference(stats.attrs["totals"], ref, args.top)
        metrics |= {"roi_vs_chosen": diff, "roi_vs_chosen_se": se}
        report["uncapped" if lam < 0 else f"diversity_{lam:g}"] = metrics
        gap = "" if lam == args.diversity else f" [vs chosen {diff:+.1%} ± {se:.1%}]"
        logger.info(f"audit {name}: ROI {metrics['roi']:+.1%} (se {metrics['roi_se']:.1%}){gap}, P(profit) {metrics['p_profit']:.1%}, P(any top 1%) {metrics['p_any_top1']:.1%}, P(any top 0.1%) {metrics['p_any_top01']:.1%}, P(any 1st) {metrics['p_any_win']:.2%}")
    for (path, other), (metrics, stats) in zip(others, results[len(picks) :]):
        if other:
            diff, se = paired_difference(stats.attrs["totals"] * args.top / len(other), ref, args.top)
            metrics |= {"roi_vs_chosen": diff, "roi_vs_chosen_se": se}
            report[f"compare:{path}"] = metrics
            logger.info(f"audit {path} ({len(other)} lineups): ROI {metrics['roi']:+.1%} [vs chosen {diff:+.1%} ± {se:.1%}], P(profit) {metrics['p_profit']:.1%}, P(any top 1%) {metrics['p_any_top1']:.1%}, P(any top 0.1%) {metrics['p_any_top01']:.1%}, P(any 1st) {metrics['p_any_win']:.2%}")
    sel = picks[float(args.diversity)]
    chosen = [pool_lineups[j] for j in sel.picks]
    if len(chosen) < args.top:
        logger.warning(f"only {len(chosen)} of {args.top} lineups fit the limits ({cap_exp:.0%} per player, {cap_pair:.0%} per pair, player limits) with this pool; loosen the caps or raise --pool-size / --opt-sims")
    stats = audited[float(args.diversity)][1]
    metrics_df = stats.assign(pick=np.arange(1, len(chosen) + 1, dtype=int), select_ev=sel.ev_gain, new_upside=sel.cover_gain)
    shown = metrics_df[["pick", "ev", "top1", "top01", "win", "mean", "sd", "p90", "p99", "select_ev", "new_upside"]]
    lineups = format_showdown(chosen, lineup_rows, shown, own) if showdown else format_lineups(chosen, res.players, shown, None, own)
    lineups["pick"] = lineups["pick"].astype(int)
    if showdown:
        players = res.summary()
        rate, cpt_rate = captain_rates(pure.lineups, n_players)
        extra = (("cpt_salary", res.players["cpt_salary"].to_numpy()), ("optimal_rate", rate), ("cpt_optimal_rate", cpt_rate), ("field_own", own[:n_players] + own[n_players:]), ("field_cpt_own", own[n_players:]))
    else:
        players = res.summary().join(pure.player_rates()[["optimal_rate"]])
        extra = (("field_own", own),)
    for col, src in (*extra, ("target_sd", cal["target_sd"].to_numpy()), ("skew", cal["skew"].to_numpy()), ("starter", cal["starter"].to_numpy()), ("ruled_out_share", np.where(q, args.q_scratch, 0.0))):
        players[col] = pd.Series(src, index=res.players.index).reindex(players.index)
    used = {"method": "portfolio", "format": pool.contest_format, "diversity": args.diversity, "contest_size": entries, "field": len(field), "pool": len(pool_lineups), "audit": report}
    return lineups, players, res, used, vol, payout


def build_parser() -> argparse.ArgumentParser:
    """Command-line options shared by the slate run and late swap."""
    ap = argparse.ArgumentParser(description="Market-based NBA DK Classic slate simulator")
    ap.add_argument("--salaries", type=Path, default=Path("DKSalaries.csv"))
    ap.add_argument("--props", type=Path, default=Path("props.csv"))
    ap.add_argument("--lines", type=Path, default=None, help="game lines JSON from fetch_props.py")
    ap.add_argument("--boxscores", type=Path, nargs="+", default=None, help="box score CSVs, one per season (pass every season you have)")
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--method", choices=("portfolio", "contest", "legacy"), default="portfolio", help="portfolio: scenario-coverage portfolio (default); contest: previous EV ranking with caps; legacy: optimal-rate method")
    ap.add_argument("--contest-size", type=int, default=None, help="entries in the real contest (default: --field + 1); payouts and ranks are scaled to it")
    ap.add_argument("--first-share", type=float, default=0.10, help="share of the prize pool paid to first place")
    ap.add_argument("--paid-fraction", type=float, default=0.20, help="share of entries that cash")
    ap.add_argument("--rake", type=float, default=0.15, help="share of entry fees kept by the site")
    ap.add_argument("--diversity", type=float, default=0.25, help="portfolio: 0 = highest-EV lineups however clustered, 1 = only the best lineup in each scenario counts")
    ap.add_argument("--pool-size", type=int, default=5000, help="portfolio: candidates kept after screening")
    ap.add_argument("--audit-sims", type=int, default=20_000, help="portfolio: fresh draws used to report the final numbers")
    ap.add_argument("--no-sweep", dest="sweep", action="store_false", help="portfolio: skip the audit of other diversity settings")
    ap.add_argument("--cap-exposure", type=float, default=None, help="portfolio: cap on any player's share of lineups (a guard against field-model error; the audit reports what it costs); default 0.5 Classic, 0.9 Showdown")
    ap.add_argument("--sd-enum", type=int, default=10_000, help="showdown: add the best N of every legal roster by mean and N by upside to the candidates (0 to use only per-draw optimal lineups)")
    ap.add_argument("--compare", nargs="*", default=None, help="portfolio: earlier lineups.csv files to score on the same audit draws, for comparison")
    ap.add_argument("--max-player", action="append", default=None, metavar="NAME=SHARE", help="portfolio: cap one player's share of lineups, overriding --cap-exposure for him (repeatable), e.g. 'Luka Doncic=0.25'")
    ap.add_argument("--min-player", action="append", default=None, metavar="NAME=SHARE", help="portfolio: guarantee one player a share of lineups (repeatable), e.g. 'Victor Wembanyama=0.1'")
    ap.add_argument("--cap-pair", type=float, default=None, help="portfolio: cap on the share of lineups holding the same two players; default 0.3 Classic, none (1.0) in Showdown, where the field pairs its stars in most lineups")
    ap.add_argument("--q-scratch", type=float, default=0.25, help="portfolio: chance an early-window Q player is ruled out, applied in the simulations (0 to treat Q as playing)")
    ap.add_argument("--casual-share", type=float, default=0.3, help="share of the simulated field built from looser projections")
    ap.add_argument("--casual-noise", type=float, default=0.5, help="projection noise of the casual share of the field")
    ap.add_argument("--sims", type=int, default=20_000)
    ap.add_argument("--opt-sims", type=int, default=4_000, help="draws per candidate type (per-draw optimal and blended)")
    ap.add_argument("--eval-sims", type=int, default=30_000)
    ap.add_argument("--field", type=int, default=1_000, help="simulated field lineups (also the contest size the payout curve assumes)")
    ap.add_argument("--field-noise", type=float, default=0.25, help="spread of the field's projection disagreement")
    ap.add_argument("--improve", type=int, default=150, help="top candidates to refine by swap search (0 to skip)")
    ap.add_argument("--search-sims", type=int, default=5_000, help="draws used by the swap search")
    ap.add_argument("--blend-low", type=float, default=0.35)
    ap.add_argument("--blend-high", type=float, default=0.75)
    ap.add_argument("--top", type=int, default=30, help="number of lineups to select")
    ap.add_argument("--max-exposure", type=float, default=0.5, help="max share of lineups per player")
    ap.add_argument("--max-cheap-exposure", type=float, default=0.3, help="max share of lineups per cheap player")
    ap.add_argument("--cheap-salary", type=int, default=4500, help="salary at or below which a player is a cheap play")
    ap.add_argument("--max-overlap", type=int, default=5, help="most players any two lineups may share")
    ap.add_argument("--max-cheap-per-lineup", type=int, default=None, help="most players at or below --cheap-salary in one lineup, built into the optimizer (default: no limit)")
    ap.add_argument("--max-unpriced-exposure", type=float, default=None, help="max share of lineups per player without a current market line (box-score fills, stale props)")
    ap.add_argument("--q-window", type=int, default=60, help="apply --max-q-exposure only to Q players whose game tips within this many minutes of the first tip")
    ap.add_argument("--max-game-players", type=int, default=None, help="most players one lineup may take from a single game")
    ap.add_argument("--greedy-select", action="store_true", help="pick lineups by the old best-first walk instead of the joint optimization")
    ap.add_argument("--select-pool", type=int, default=3000, help="top candidates the joint selection chooses from")
    ap.add_argument("--select-seconds", type=float, default=60.0, help="time limit for one joint selection solve")
    ap.add_argument("--max-q-exposure", type=float, default=None, help="max share of lineups per player listed Q on the salary file")
    ap.add_argument("--unpriced-weight", type=float, default=0.5, help="props weight below which a player counts as unpriced")
    ap.add_argument("--max-pair-exposure", type=float, default=None, help="max share of lineups any two players may share")
    ap.add_argument("--props-only", action="store_true", help="leave players with no props history out of the pool")
    ap.add_argument("--require-line", action="store_true", help="leave players without a line for tonight (from fetch_props.py) out of the pool; they still count as teammates")
    ap.add_argument("--field-solves", type=int, default=None, help="solve this many field lineups and resample to --field (default: solve all)")
    ap.add_argument("--field-prune-k", type=int, default=None, help="players kept per slot when solving field lineups (default: same as candidates, 14)")
    ap.add_argument("--full-diagnostics", action="store_true", help="also fit per-stat dispersion for diagnostics.json (about a minute; not used by the run)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261104)
    return ap


def build_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parsed command-line options."""
    return build_parser().parse_args(argv)


def log_pairs(lineups: pd.DataFrame, top: int = 5) -> None:
    """Report the player pairs that appear together most often across the selected lineups."""
    counts: Counter[tuple[str, str]] = Counter()
    for _, row in lineups.iterrows():
        names = sorted(str(row[s]) for s in lineup_slots(lineups))
        counts.update((a, b) for k, a in enumerate(names) for b in names[k + 1 :])
    n = max(len(lineups), 1)
    logger.info("top pairs: " + ", ".join(f"{a} + {b} {c / n:.0%}" for (a, b), c in counts.most_common(top)))


def log_questionable(players: pd.DataFrame, exposure: pd.DataFrame, rules: PortfolioRules, args: argparse.Namespace) -> None:
    """Report how often each questionable player was used, and whether the Q cap covered him."""
    capped = set(players.loc[capped_questionable(players, args), "Name"])
    names = set(players.loc[questionable_mask(players), "Name"])
    used = exposure[exposure["Name"].isin(names)]
    cap = "no cap" if rules.max_q_exposure is None else f"cap {rules.max_q_exposure:.0%} within {args.q_window} min of first tip"
    detail = ", ".join(f"{n} {e:.0%}{' (capped)' if n in capped and rules.max_q_exposure is not None else ' (late game, swappable)'}" for n, e in zip(used["Name"], used["exposure"])) or "none used"
    logger.info(f"questionable players ({cap}): {detail}")


def tip_times(players: pd.DataFrame, salaries: Path) -> pd.Series:
    """Each pool player's tip-off time, read from the salary file's Game Info (``AWY@HOM MM/DD/YYYY HH:MMPM ET``)."""
    try:
        sal = pd.read_csv(salaries, usecols=["ID", "Game Info"])
    except (OSError, ValueError) as exc:
        logger.warning(f"could not read tip times from {salaries}: {exc}")
        return pd.Series(pd.NaT, index=players.index)
    tip = pd.to_datetime(sal["Game Info"].str.extract(r"(\d{2}/\d{2}/\d{4} \d{1,2}:\d{2}[AP]M)")[0], format="%m/%d/%Y %I:%M%p", errors="coerce")
    return players["ID"].map(dict(zip(sal["ID"], tip)))


def capped_questionable(players: pd.DataFrame, args: argparse.Namespace) -> np.ndarray:
    """Q players the questionable cap applies to: those whose game tips within ``--q-window`` minutes of the first tip.

    A Q player in a later game can be swapped out on DraftKings if he is ruled out, so
    capping him only gives up expected value; one in the first window may be ruled out
    while lineups are being entered, with no time to react.

    Example:
        First tip 7:00 PM, window 60: a Q player at 7:00 or 8:00 is capped, one at 10:00
        is not.
    """
    q = questionable_mask(players)
    if "ID" not in players.columns:
        return q
    tips = tip_times(players, args.salaries)
    if tips.isna().all():
        return q
    early = ((tips - tips.min()).dt.total_seconds() / 60.0 <= args.q_window).fillna(True).to_numpy()
    return q & early


def game_codes(players: pd.DataFrame) -> np.ndarray:
    """Integer code for each pool player's game."""
    return pd.factorize(players["game"])[0]


def log_unpriced(players: pd.DataFrame, exposure: pd.DataFrame, rules: PortfolioRules) -> None:
    """Report which selected players have no current market line, and how often they were used."""
    names = set(players.loc[unpriced_mask(players, rules), "Name"])
    used = exposure[exposure["Name"].isin(names)]
    cap = "no cap" if rules.max_unpriced_exposure is None else f"cap {rules.max_unpriced_exposure:.0%}"
    detail = ", ".join(f"{n} {e:.0%}" for n, e in zip(used["Name"], used["exposure"])) or "none used"
    logger.info(f"unpriced players (props weight < {rules.unpriced_weight}, {cap}): {detail}")


def sim_config(args: argparse.Namespace) -> SimConfig:
    """Run settings from the command-line options."""
    box = args.boxscores[0] if args.boxscores is not None and len(args.boxscores) == 1 else args.boxscores
    return SimConfig(salaries_path=args.salaries, props_path=args.props, boxscores_path=box, out_dir=args.out, n_sims=args.sims, n_opt_sims=args.opt_sims, workers=args.workers, seed=args.seed, fill=FillConfig(props_only=args.props_only, require_line=args.require_line))


def run(args: argparse.Namespace) -> pd.DataFrame:
    """Run the slate and write every output; returns the selected lineups."""
    cfg = sim_config(args)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    pool = SlatePool(cfg, slate_lines(args.lines)).build()
    rules = PortfolioRules(args.top, args.max_exposure, args.max_cheap_exposure, args.cheap_salary, args.max_overlap, max_cheap_per_lineup=args.max_cheap_per_lineup, max_unpriced_exposure=args.max_unpriced_exposure, unpriced_weight=args.unpriced_weight, max_pair_exposure=args.max_pair_exposure, max_q_exposure=args.max_q_exposure, max_game_players=args.max_game_players, joint=not args.greedy_select, joint_pool=args.select_pool, joint_seconds=args.select_seconds)
    vol, payout = None, None
    if all([pool.contest_format == "showdown", args.method != "portfolio"]):
        raise SystemExit(f"showdown salary file: only --method portfolio supports Showdown (got --method {args.method})")
    if args.method == "portfolio":
        lineups, players, res, used, vol, payout = run_portfolio(cfg, pool, args)
    elif args.method == "legacy":
        lineups, players, res, used = run_legacy(cfg, pool, args, rules)
    else:
        lineups, players, res, used, vol, payout = run_contest(cfg, pool, args, rules)
    players.to_csv(cfg.out_dir / "players.csv", index=False)
    lineups.to_csv(cfg.out_dir / "lineups.csv", index=False)
    exposure = exposure_table(lineups, players)
    exposure.to_csv(cfg.out_dir / "exposure.csv", index=False)
    if args.method != "portfolio":
        log_unpriced(players, exposure, rules)
        log_questionable(players, exposure, rules, args)
    log_pairs(lineups)
    logger.info(f"selected {len(lineups)} lineups; top exposures: " + ", ".join(f"{n} {e:.0%}" for n, e in zip(exposure["Name"].head(8), exposure["exposure"].head(8))))
    slots = lineup_slots(lineups)
    header = DK_SHOWDOWN_HEADER if slots == SHOWDOWN_SLOTS else CLASSIC_SLOTS
    lineups[[f"{s}_id" for s in slots]].set_axis(list(header), axis=1).to_csv(cfg.out_dir / "dk_upload.csv", index=False)
    (cfg.out_dir / "diagnostics.json").write_text(json.dumps({**diagnostics(pool, vol, payout, args.full_diagnostics), "selection": used}, indent=2, default=str))
    with open(cfg.out_dir / "sims.pkl", "wb") as fh:
        pickle.dump({"players": res.players, "fp": res.fp.astype(np.float32), "margins": res.margins, "games": res.games}, fh)
    logger.info(f"wrote {cfg.out_dir}: players.csv, lineups.csv, exposure.csv, dk_upload.csv, diagnostics.json, sims.pkl")
    return lineups


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(build_args())


if __name__ == "__main__":
    main()
