"""History-based NBA DK Classic slate: with/without projections, replayed games, GPP portfolio.

    uv run hist-run-slate --lines lines_live.json --contest-size 150000 --top 50 --workers 15

Pipeline:

1. Context. For each team, the impactful players (keys) and tonight's statuses from
   ``DKSalaries.csv`` (plus ``--out`` / ``--active`` / ``--questionable``). Every
   historical team-game is weighted by recency and by how closely its key players'
   in/out pattern matches tonight's (``context.csv``, ``matched_games.csv``).
2. Projections. Each player's minutes, per-minute production and healthy-DNP risk in
   that weighted history, shrunk toward his baseline by how much matching evidence
   exists, then reshaped by tonight's opponent and scaled by the implied team total.
3. Simulation. Each draw replays one matched historical game per team, margin-matched
   to a margin drawn from tonight's spread, so teammates move together the way they
   did; uncertain key players branch their team between with-him and without-him
   history.
4. Lineups. A simulated field, candidate lineups optimal in single draws and in blends
   with the mean, swap-search refinements, and a portfolio chosen to cover winning
   scenarios, audited on fresh draws (the same method as ``nba-market-sim``).
"""

import argparse
import json
import logging
import pickle
from collections import Counter
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from nba_hist.box import BoxHistory
from nba_hist.config import SimConfig
from nba_hist.contest import PayoutCurve, blended_scores, evaluate_contest, field_lineups, improve_by_swaps, ownership
from nba_hist.engine import HistoryEngine, SimResult
from nba_hist.model import SlateModel, build_model
from nba_hist.names import normalize_name
from nba_hist.optimizer import CLASSIC_SLOTS, ClassicOptimizer, ClassicRules, pool_arrays
from nba_hist.portfolio import audit_many, paired_difference, payout_matrix, select_coverage
from nba_hist.slate import QUESTIONABLE, build_slate, parse_line_spec, read_lines, read_salaries
from nba_hist.volatility import box_residuals, fit_game_script, load_calibration, player_relative_volatility

logger = logging.getLogger("run_slate")


def assign_slots(lineup: tuple[int, ...], eligible: np.ndarray) -> list[int]:
    """Order a lineup's players into PG, SG, SF, PF, C, G, F, UTIL (first legal assignment)."""
    for perm in permutations(lineup):
        if all(eligible[p, s] for s, p in enumerate(perm)):
            return list(perm)
    raise ValueError(f"no legal slot assignment for {lineup}")


def format_lineups(lineups: list[tuple[int, ...]], p: pd.DataFrame, metrics: pd.DataFrame, own: np.ndarray | None = None) -> pd.DataFrame:
    """Slot-ordered names and DK IDs for each lineup, followed by its metrics and build profile."""
    elig = pool_arrays(p).eligible
    rows = []
    for k, lu in enumerate(lineups):
        order = assign_slots(lu, elig)
        sal = p.loc[list(order), "Salary"]
        row = {slot: p.at[i, "Name"] for slot, i in zip(CLASSIC_SLOTS, order)}
        row |= {f"{slot}_id": int(p.at[i, "ID"]) for slot, i in zip(CLASSIC_SLOTS, order)}
        row |= {"salary": int(sal.sum()), "proj": float(p.loc[list(order), "proj"].sum()), **{c: metrics.iloc[k][c] for c in metrics.columns}}
        row |= {"min_salary": int(sal.min()), "max_salary": int(sal.max()), "games": int(p.loc[list(order), "game"].nunique()), "questionable": int((p.loc[list(order), "status"] == QUESTIONABLE).sum())}
        if own is not None:
            row["sum_ownership"] = float(own[list(order)].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def exposure_table(lineups: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Share of the selected lineups each player appears in, next to his optimal rate and field ownership."""
    names = pd.Series([n for slot in CLASSIC_SLOTS for n in lineups[slot]]).value_counts()
    cols = [c for c in ("Name", "team", "Salary", "status", "proj", "optimal_rate", "field_own") if c in players.columns]
    out = players[cols].set_index("Name")
    out["lineups"] = names.reindex(out.index).fillna(0).astype(int)
    out["exposure"] = out["lineups"] / len(lineups)
    if "field_own" in out.columns:
        out["leverage"] = out["exposure"] - out["field_own"]
    return out[out["lineups"] > 0].sort_values("exposure", ascending=False).reset_index()


def read_lineup_ids(path: Path, players: pd.DataFrame) -> list[tuple[int, ...]]:
    """Lineups from an earlier lineups.csv (its ``*_id`` columns), as pool indices; lineups with a player not in the pool are skipped."""
    df = pd.read_csv(path)
    pos = {int(pid): i for i, pid in enumerate(players["ID"].to_numpy())}
    cols = [c for c in df.columns if c.endswith("_id")]
    rows = [tuple(pos.get(int(v), -1) for v in row) for row in df[cols].to_numpy()]
    kept = [tuple(sorted(r)) for r in rows if min(r) >= 0]
    if len(kept) < len(rows):
        logger.warning(f"{path}: skipped {len(rows) - len(kept)} lineups with players not in tonight's pool")
    return kept


def candidate_pool(stats: pd.DataFrame, size: int, cands: list[tuple[int, ...]] | None = None, required: dict[int, int] | None = None) -> np.ndarray:
    """Indices of the candidates the portfolio is chosen from: half the best by EV, half by top-0.1% rate.

    A player with a minimum exposure (``required``: pool index to lineups owed) is also
    guaranteed his best lineups by EV, four per lineup owed and at least 50.
    """
    half = max(size // 2, 1)
    order_ev = stats["ev"].to_numpy().argsort()[::-1]
    by_top = stats["top01"].to_numpy().argsort()[::-1]
    chosen = list(dict.fromkeys([*order_ev[:half].tolist(), *by_top.tolist()]))[:size]
    for pl, owed in (required or {}).items():
        holding = [int(j) for j in order_ev if pl in cands[j]][: max(4 * owed, 50)]
        if len(holding) < owed:
            logger.warning(f"only {len(holding)} candidate lineups hold player {pl}; his minimum may not be met")
        chosen = list(dict.fromkeys([*chosen, *holding]))
    return np.array(chosen, dtype=int)


def player_limits(specs: list[str] | None, players: pd.DataFrame, flag: str) -> dict[int, float]:
    """Parse ``"Name=share"`` limits into pool index to share (fractions or percents).

    Example:
        ``["Cooper Flagg=0.25", "Franz Wagner=10"]`` gives Flagg's index 0.25 and Wagner's
        0.10. An unknown name stops the run with the closest matches.
    """
    from difflib import get_close_matches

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


def field_means(res: SimResult) -> np.ndarray:
    """What the public projects: questionable players as playing, discounted by half their risk.

    Public projections usually post a questionable player's full number with a haircut,
    rather than the simulation's mix of full games and zeros.
    """
    mean = res.fp.mean(axis=0).astype(float)
    scratch = res.players["scratch"].fillna(0.0).to_numpy(dtype=float)
    q = (res.players["status"] == QUESTIONABLE).to_numpy() & (scratch > 0) & (scratch < 1)
    played = np.where(q, mean / np.maximum(1.0 - scratch, 1e-9), mean)
    return np.where(q, played * (1.0 - 0.5 * scratch), mean)


def context_tables(model: SlateModel, top_games: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``context.csv`` (key players and scenario samples per team) and ``matched_games.csv`` (the heaviest games per scenario)."""
    ctx_rows, game_rows = [], []
    for team, plan in model.plans.items():
        names = {k.key: k.name for k in plan.ctx.keys}
        for kp in plan.ctx.keys:
            ctx_rows.append({"team": team, "row": "key", "player": kp.name, "impact_fp": round(kp.impact, 1), "minutes": round(kp.minutes, 1), "games_for_team": kp.games, "tonight": "gone" if kp.departed else kp.tonight, "sit_prob": kp.scratch})
        for sc, gw in zip(plan.scenarios, plan.weights):
            ctx_rows.append({"team": team, "row": "scenario", "player": sc.label(names), "sit_prob": round(1 - sc.prob, 4), "exact_games": int(gw.exact.sum()), "weighted_games": round(gw.total, 2), "effective_games": round(gw.ess, 1), "released": "; ".join(f"{n} ({why})" for n, why in gw.released)})
            g = plan.ctx.describe(sc, gw).head(top_games)
            g.insert(0, "scenario", sc.label(names))
            g.insert(0, "team", team)
            game_rows.append(g)
    games = pd.concat(game_rows, ignore_index=True) if game_rows else pd.DataFrame()
    return pd.DataFrame(ctx_rows), games


def run(args: argparse.Namespace) -> pd.DataFrame:
    """Run the slate and write every output; returns the selected lineups."""
    cfg = SimConfig(salaries_path=args.salaries, boxscores=args.boxscores, out_dir=args.out, lines_path=args.lines, calibration_path=args.calibration, n_sims=args.sims, workers=args.workers, seed=args.seed)
    cfg.scenario.q_scratch, cfg.scenario.d_scratch = args.q_scratch, args.d_scratch
    if args.tau is not None:
        cfg.similarity.tau = args.tau
    cfg.similarity.strict = args.strict
    cfg.pool.min_projection = args.min_projection
    cfg.pool.absent_games = args.absent_games
    cfg.volatility = load_calibration(args.calibration, cfg.volatility)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    sal, date = read_salaries(args.salaries, cfg.scenario, args.out_player, args.active, args.questionable)
    lines = (read_lines(args.lines) if args.lines else []) + [parse_line_spec(s) for s in args.line or []]
    slate = build_slate(sal, date, lines)
    box = BoxHistory(args.boxscores, set(sal["key"]))
    model = build_model(slate, box, cfg)
    resid = box_residuals(box)
    rel = player_relative_volatility(resid, cfg.volatility.rel_shrink_games)
    script = fit_game_script(resid)
    ctx_table, games_table = context_tables(model, args.matched_games)
    ctx_table.to_csv(cfg.out_dir / "context.csv", index=False)
    games_table.to_csv(cfg.out_dir / "matched_games.csv", index=False)
    model.summary.drop(columns=["key"]).sort_values("proj", ascending=False).to_csv(cfg.out_dir / "projections.csv", index=False)

    eng = HistoryEngine(model, cfg, script, rel)
    pins = eng.fit(args.pilot_sims)
    res = eng.run()
    players_df = res.players
    q = (players_df["status"] == QUESTIONABLE).to_numpy()
    if q.any():
        logger.info("questionable (sit share): " + ", ".join(f"{n} {s:.0%}" for n, s in zip(players_df.loc[q, "Name"], players_df.loc[q, "scratch"])))
    mean = res.fp.mean(axis=0)
    rules = ClassicRules(cfg.salary_cap, 7, cfg.prune_top_k)
    opt = ClassicOptimizer(players_df, rules, cfg.workers)
    entries = args.contest_size or args.field + 1
    payout = PayoutCurve(field_size=entries - 1, paid_fraction=args.paid_fraction, first_share=args.first_share, rake=args.rake)
    logger.info(f"building field of {args.field} lineups ({1 - args.casual_share:.0%} at noise {args.field_noise}, {args.casual_share:.0%} at {args.casual_noise}) for a {entries:,}-entry contest")
    field = field_lineups(opt, field_means(res), args.field, args.field_noise, cfg.seed + 7, args.field_solves, args.casual_share, args.casual_noise)
    scale = (entries - 1) / len(field)
    own = ownership(field, len(mean))
    n_opt = min(args.opt_sims, len(res.fp) // 2)
    logger.info(f"candidates: {n_opt} per-draw optimal + {n_opt} blended")
    pure = opt.run(res.fp[:n_opt])
    blend = opt.run(blended_scores(res.fp[n_opt : 2 * n_opt], mean, args.blend_low, args.blend_high, cfg.seed + 11))
    cands = list(dict.fromkeys([*pure.lineups, *blend.lineups]))
    screen_fp = eng.draw(cfg.seed + 3, args.search_sims).fp
    screen = evaluate_contest(cands, screen_fp, field, payout, workers=cfg.workers, scale=scale)
    if args.improve > 0:
        seeds = [cands[i] for i in screen["ev"].to_numpy().argsort()[::-1][: args.improve]]
        known = set(cands)
        better = [lu for lu in improve_by_swaps(seeds, screen_fp, field, payout, pool_arrays(players_df), cfg.salary_cap, workers=cfg.workers, scale=scale) if lu not in known]
        if better:
            cands = [*cands, *better]
            screen = pd.concat([screen, evaluate_contest(better, screen_fp, field, payout, workers=cfg.workers, scale=scale)], ignore_index=True)
    p_max = player_limits(args.max_player, players_df, "--max-player")
    p_min = player_limits(args.min_player, players_df, "--min-player")
    for label, lim in (("at most", p_max), ("at least", p_min)):
        if lim:
            logger.info(f"player limits ({label}): " + ", ".join(f"{players_df.loc[i, 'Name']} {s:.0%}" for i, s in lim.items()))
    owed = {i: int(np.ceil(s * args.top - 1e-9)) for i, s in p_min.items()}
    keep = candidate_pool(screen, args.pool_size, cands, owed)
    pool_lineups = [cands[i] for i in keep]
    logger.info(f"screened {len(cands)} candidates to a pool of {len(pool_lineups)}")
    if len(pool_lineups) < args.top:
        logger.warning(f"only {len(pool_lineups)} distinct candidates for {args.top} lineups; raise --opt-sims")
    sel_fp = eng.draw(cfg.seed + 1, args.eval_sims).fp
    pm = payout_matrix(pool_lineups, sel_fp, field, payout, scale, workers=cfg.workers)
    sweep = sorted({0.0, 0.25, 0.5, 0.75, 1.0, float(args.diversity)}) if args.sweep else [float(args.diversity)]
    picks = {lam: select_coverage(pm, pool_lineups, args.top, lam, len(mean), args.cap_exposure, args.cap_pair, p_max, p_min) for lam in sweep}
    if args.sweep and any([args.cap_exposure is not None, args.cap_pair is not None]):
        picks[-1.0] = select_coverage(pm, pool_lineups, args.top, args.diversity, len(mean), player_max=p_max, player_min=p_min)
    audit_fp = eng.draw(cfg.seed + 5, args.audit_sims).fp
    report: dict[str, object] = {}
    others = [(path, read_lineup_ids(Path(path), players_df)) for path in args.compare or []]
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
        diff, se = paired_difference(stats.attrs["totals"] * args.top / len(other), ref, args.top)
        metrics |= {"roi_vs_chosen": diff, "roi_vs_chosen_se": se}
        report[f"compare:{path}"] = metrics
        logger.info(f"audit {path} ({len(other)} lineups): ROI {metrics['roi']:+.1%} [vs chosen {diff:+.1%} ± {se:.1%}], P(any top 1%) {metrics['p_any_top1']:.1%}, P(any top 0.1%) {metrics['p_any_top01']:.1%}")
    sel = picks[float(args.diversity)]
    chosen = [pool_lineups[j] for j in sel.picks]
    stats = audited[float(args.diversity)][1]
    metrics_df = stats.assign(pick=np.arange(1, len(chosen) + 1, dtype=int), select_ev=sel.ev_gain, new_upside=sel.cover_gain)
    lineups = format_lineups(chosen, players_df, metrics_df[["pick", "ev", "top1", "top01", "win", "mean", "sd", "p90", "p99", "select_ev", "new_upside"]], own)
    lineups["pick"] = lineups["pick"].astype(int)
    players = res.summary().join(pure.player_rates()[["optimal_rate"]])
    players["field_own"] = pd.Series(own, index=players_df.index).reindex(players.index)

    players.to_csv(cfg.out_dir / "players.csv", index=False)
    lineups.to_csv(cfg.out_dir / "lineups.csv", index=False)
    exposure = exposure_table(lineups, players)
    exposure.to_csv(cfg.out_dir / "exposure.csv", index=False)
    log_pairs(lineups)
    logger.info(f"selected {len(lineups)} lineups; top exposures: " + ", ".join(f"{n} {e:.0%}" for n, e in zip(exposure["Name"].head(8), exposure["exposure"].head(8))))
    lineups[[f"{s}_id" for s in CLASSIC_SLOTS]].set_axis(list(CLASSIC_SLOTS), axis=1).to_csv(cfg.out_dir / "dk_upload.csv", index=False)
    diag = {
        "slate_date": str(date.date()),
        "box_scores_through": str(box.last_date.date()),
        "settings": json.loads(cfg.model_dump_json()),
        "lines": {k: {"home_spread": g.home_spread, "total": g.total, "source": g.source} for k, g in slate.lines.items()},
        "game_script": script.as_dict(),
        "pins": {"median": float(pins["pin"].median()) if len(pins) else None, "p05": float(pins["pin"].quantile(0.05)) if len(pins) else None, "p95": float(pins["pin"].quantile(0.95)) if len(pins) else None},
        "pool": {"eligible": len(model.pool), "excluded": model.summary["excluded"].value_counts().to_dict()},
        "selection": {"method": "portfolio", "diversity": args.diversity, "contest_size": entries, "field": len(field), "candidates": len(cands), "pool": len(pool_lineups), "audit": report},
    }
    (cfg.out_dir / "diagnostics.json").write_text(json.dumps(diag, indent=2, default=str))
    with open(cfg.out_dir / "sims.pkl", "wb") as fh:
        pickle.dump({"players": res.players, "fp": res.fp.astype(np.float32), "margins": res.margins, "scenario": res.scenario, "games": res.games, "teams": res.teams}, fh)
    logger.info(f"wrote {cfg.out_dir}: lineups.csv, dk_upload.csv, players.csv, projections.csv, exposure.csv, context.csv, matched_games.csv, diagnostics.json, sims.pkl")
    return lineups


def log_pairs(lineups: pd.DataFrame, top: int = 5) -> None:
    """Report the player pairs that appear together most often across the selected lineups."""
    counts: Counter[tuple[str, str]] = Counter()
    for _, row in lineups.iterrows():
        names = sorted(str(row[s]) for s in CLASSIC_SLOTS)
        counts.update((a, b) for k, a in enumerate(names) for b in names[k + 1 :])
    n = max(len(lineups), 1)
    logger.info("top pairs: " + ", ".join(f"{a} + {b} {c / n:.0%}" for (a, b), c in counts.most_common(top)))


def build_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options."""
    ap = argparse.ArgumentParser(description="History-based (with/without) NBA DK Classic slate simulator")
    io = ap.add_argument_group("inputs and outputs")
    io.add_argument("--salaries", type=Path, default=Path("DKSalaries.csv"))
    io.add_argument("--boxscores", type=Path, nargs="+", default=[Path("2025-boxscores.csv"), Path("2026-boxscores.csv")], help="box score CSVs, one per season (pass every season you have)")
    io.add_argument("--lines", type=Path, default=None, help="game lines: lines_live.json from nba-market-sim's fetch_props.py or hist-fetch-lines, or a CSV (away, home, home_spread, total)")
    io.add_argument("--line", action="append", default=None, metavar="AWAY@HOME=SPREAD/TOTAL", help="one game's line (home spread), repeatable, overrides --lines, e.g. 'NYK@CHA=-3.5/228.5'")
    io.add_argument("--calibration", type=Path, default=Path("calibration.json"), help="fitted spread/skew/level curves from hist-backtest --calibrate")
    io.add_argument("--out", type=Path, default=Path("out"))
    io.add_argument("--matched-games", type=int, default=25, help="heaviest historical games listed per team scenario in matched_games.csv")
    st = ap.add_argument_group("statuses (override DraftKings)")
    st.add_argument("--out-player", action="append", default=None, metavar="NAME", help="rule a player out (repeatable)")
    st.add_argument("--active", action="append", default=None, metavar="NAME", help="treat a player as playing (repeatable)")
    st.add_argument("--questionable", action="append", default=None, metavar="NAME[=P]", help="player sits with probability P (default --q-scratch), repeatable, e.g. 'OG Anunoby=0.5'")
    st.add_argument("--q-scratch", type=float, default=0.25, help="chance a Q/GTD player sits; a key player branches his team's history")
    st.add_argument("--d-scratch", type=float, default=0.75, help="chance a doubtful (D) player sits")
    md = ap.add_argument_group("history model")
    md.add_argument("--tau", type=float, default=None, help="context similarity scale (default 25 from the backtest; smaller = stricter matching)")
    md.add_argument("--strict", action="store_true", help="use only games matching every key player's status (releasing the least impactful until 6 remain)")
    md.add_argument("--min-projection", type=float, default=8.0, help="projected DK points to enter the lineup pool")
    md.add_argument("--absent-games", type=int, default=5, help="treat a player with no DK status as out if he sat each of his last N roster games (0 to disable; --active overrides)")
    md.add_argument("--sims", type=int, default=20_000)
    md.add_argument("--pilot-sims", type=int, default=20_000, help="draws used to pin each player's average to his projection")
    ct = ap.add_argument_group("contest and portfolio")
    ct.add_argument("--top", type=int, default=50, help="number of lineups to select")
    ct.add_argument("--contest-size", type=int, default=None, help="entries in the real contest (default: --field + 1); payouts and ranks are scaled to it")
    ct.add_argument("--first-share", type=float, default=0.10, help="share of the prize pool paid to first place")
    ct.add_argument("--paid-fraction", type=float, default=0.20, help="share of entries that cash")
    ct.add_argument("--rake", type=float, default=0.15, help="share of entry fees kept by the site")
    ct.add_argument("--diversity", type=float, default=0.25, help="0 = highest-EV lineups however clustered, 1 = only the best lineup in each scenario counts")
    ct.add_argument("--cap-exposure", type=float, default=0.5, help="cap on any player's share of lineups")
    ct.add_argument("--cap-pair", type=float, default=0.3, help="cap on the share of lineups holding the same two players")
    ct.add_argument("--max-player", action="append", default=None, metavar="NAME=SHARE", help="cap one player's share of lineups (repeatable)")
    ct.add_argument("--min-player", action="append", default=None, metavar="NAME=SHARE", help="guarantee one player a share of lineups (repeatable)")
    ct.add_argument("--compare", nargs="*", default=None, help="earlier lineups.csv files to score on the same audit draws")
    ct.add_argument("--no-sweep", dest="sweep", action="store_false", help="skip the audit of other diversity settings")
    ct.add_argument("--pool-size", type=int, default=5000, help="candidates kept after screening")
    ct.add_argument("--field", type=int, default=1_000, help="simulated field lineups")
    ct.add_argument("--field-noise", type=float, default=0.25, help="spread of the field's projection disagreement")
    ct.add_argument("--casual-share", type=float, default=0.3, help="share of the simulated field built from looser projections")
    ct.add_argument("--casual-noise", type=float, default=0.5, help="projection noise of the casual share of the field")
    ct.add_argument("--field-solves", type=int, default=None, help="solve this many field lineups and resample to --field")
    ct.add_argument("--opt-sims", type=int, default=4_000, help="draws per candidate type (per-draw optimal and blended)")
    ct.add_argument("--blend-low", type=float, default=0.35)
    ct.add_argument("--blend-high", type=float, default=0.75)
    ct.add_argument("--improve", type=int, default=150, help="top candidates refined by swap search (0 to skip)")
    ct.add_argument("--search-sims", type=int, default=5_000, help="draws used by screening and the swap search")
    ct.add_argument("--eval-sims", type=int, default=30_000, help="draws the portfolio is selected on")
    ct.add_argument("--audit-sims", type=int, default=20_000, help="fresh draws used to report the final numbers")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261210)
    return ap.parse_args(argv)


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(build_args())


if __name__ == "__main__":
    main()
