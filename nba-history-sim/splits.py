"""With/without explorer for one team: its key players, the matched games, and each player's split.

    uv run hist-splits --team NYK
    uv run hist-splits --team NYK --out-player "Karl-Anthony Towns"          # what if Towns sits
    uv run hist-splits --team NYK --out-player "Karl-Anthony Towns" --strict --csv nyk.csv

Statuses come from ``DKSalaries.csv`` and the same overrides as ``hist-run-slate``. For
every scenario it prints the exact-match games (every key player in or out as tonight)
and, per player, the plain averages in those exact games next to his baseline and the
projection the slate run uses (which weighs near-matches too and shrinks thin samples).
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from nba_hist.box import PLAYED, BoxHistory, season_of
from nba_hist.config import SimConfig
from nba_hist.context import TeamContext, Tonight
from nba_hist.model import match_slate_keys, rule_out_long_absences
from nba_hist.project import Baselines, ProjectionInputs, opponent_factors, project_team
from nba_hist.slate import OUT, TEAM_ALIASES, build_slate, read_lines, read_salaries
from nba_hist.volatility import load_calibration

logger = logging.getLogger("splits")


def player_splits(ctx: TeamContext, gw, proj: pd.DataFrame, names: pd.Series) -> pd.DataFrame:  # noqa: ANN001 (GameWeights)
    """Per player: plain averages in exact-match games vs all his games this season, and the projection."""
    h, t = ctx.hist, ctx.upto
    this = h.games["season"].to_numpy()[:t] == ctx.season
    rows = []
    for i, r in proj.iterrows():
        col = h.column(r["key"])
        row = {"player": names[i]}
        if col is not None:
            pl = h.status[:t, col] == PLAYED
            ex = pl & gw.exact
            se = pl & this
            row |= {
                "exact_games": int(ex.sum()), "exact_min": _avg(h.mp[:t, col], ex), "exact_fp": _avg(h.fpts[:t, col], ex),
                "season_games": int(se.sum()), "season_min": _avg(h.mp[:t, col], se), "season_fp": _avg(h.fpts[:t, col], se),
            }
        row |= {"weighted_games": r.get("n_ctx_games"), "proj_min": r.get("minutes"), "base_min": r.get("base_minutes"), "proj_fp_play": r.get("fp_play"), "base_fp_play": r.get("base_fp_play"), "dnp": r.get("dnp"), "proj": r.get("proj")}
        rows.append(row)
    out = pd.DataFrame(rows)
    if "exact_fp" in out.columns:
        out["exact_vs_season_fp"] = out["exact_fp"] - out["season_fp"]
    return out.sort_values("proj", ascending=False)


def _avg(x: np.ndarray, mask: np.ndarray) -> float:
    return float(x[mask].mean()) if mask.any() else np.nan


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="With/without splits for one team in tonight's context")
    ap.add_argument("--team", required=True, help="DK team code, e.g. NYK")
    ap.add_argument("--salaries", type=Path, default=Path("DKSalaries.csv"))
    ap.add_argument("--boxscores", type=Path, nargs="+", default=[Path("2025-boxscores.csv"), Path("2026-boxscores.csv")])
    ap.add_argument("--lines", type=Path, default=None)
    ap.add_argument("--calibration", type=Path, default=Path("calibration.json"))
    ap.add_argument("--out-player", action="append", default=None, metavar="NAME")
    ap.add_argument("--active", action="append", default=None, metavar="NAME")
    ap.add_argument("--questionable", action="append", default=None, metavar="NAME[=P]")
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--strict", action="store_true", help="exact matches only (releasing the least impactful constraints until 6 games remain)")
    ap.add_argument("--games", type=int, default=20, help="matched games to list per scenario")
    ap.add_argument("--csv", type=Path, default=None, help="also write the player splits here")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(name)s %(message)s")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cfg = SimConfig(salaries_path=args.salaries, boxscores=args.boxscores)
    if args.tau is not None:
        cfg.similarity.tau = args.tau
    cfg.similarity.strict = args.strict
    cfg.volatility = load_calibration(args.calibration, cfg.volatility)
    team = TEAM_ALIASES.get(args.team.upper(), args.team.upper())
    sal, date = read_salaries(args.salaries, cfg.scenario, args.out_player, args.active, args.questionable)
    if team not in set(sal["team"]):
        raise SystemExit(f"{team} is not on the slate ({', '.join(sorted(sal['team'].unique()))})")
    slate = build_slate(sal, date, read_lines(args.lines) if args.lines else [])
    box = BoxHistory(args.boxscores, set(sal["key"]))
    season = int(season_of(pd.Series([date]))[0])
    players = rule_out_long_absences(match_slate_keys(slate.players, box), box, date, cfg.pool.absent_games, season)
    rows = players[players["team"] == team]
    base = Baselines(box, date, season, cfg.recency, cfg.shrink)
    inp = ProjectionInputs(base, opponent_factors(box, date, season, base, cfg.opponent, cfg.recency), cfg.shrink, cfg.environment, cfg.volatility)
    ctx = TeamContext.build(box.team(team), date, season, {r.key: Tonight(r.status, r.scratch) for r in rows.itertuples()}, cfg.keys, cfg.recency, cfg.scenario.max_branch_players)
    print(f"\n{team} vs {slate.opponent(team)} on {date.date()}, history through {box.last_date.date()} ({ctx.upto} team games)\n")
    keys = pd.DataFrame([{"player": k.name, "impact_fp": round(k.impact, 1), "minutes": round(k.minutes, 1), "games": k.games, "tonight": "gone" if k.departed else k.tonight, "sit_prob": k.scratch} for k in ctx.keys])
    print("Key players:\n" + (keys.to_string(index=False) if len(keys) else "  none"))
    names = {k.key: k.name for k in ctx.keys}
    frames = []
    for sc in ctx.scenarios:
        gw = ctx.weights(sc, cfg.similarity)
        print(f"\n=== {sc.label(names)} (probability {sc.prob:.2f}): {int(gw.exact.sum())} exact games, weight {gw.total:.1f}, effective {gw.ess:.1f}")
        if gw.released:
            print("released: " + "; ".join(f"{n} ({why})" for n, why in gw.released))
        g = ctx.describe(sc, gw)
        print(g[g["exact"]].head(args.games).assign(date=lambda x: x["date"].dt.date).round(3).to_string(index=False) if gw.exact.any() else "no exact matches; heaviest games:\n" + g.head(args.games).assign(date=lambda x: x["date"].dt.date).round(3).to_string(index=False))
        playing = rows[(rows["status"] != OUT) & ~rows["key"].isin(sc.sits)]
        proj = project_team(ctx, sc, gw, playing, slate.line_for(team), slate.opponent(team), inp)
        sp = player_splits(ctx, gw, proj.join(playing[["key"]], rsuffix="_r") if "key" not in proj.columns else proj, playing["Name"])
        print("\nPlayers (exact = plain averages in exact-match games; proj = the slate run's projection):")
        print(sp.round(2).to_string(index=False))
        frames.append(sp.assign(scenario=sc.label(names), probability=sc.prob))
    if args.csv:
        pd.concat(frames).to_csv(args.csv, index=False)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
