"""Walk-forward validation and calibration, and scoring of lineup files on actual results.

    uv run hist-backtest --calibrate                      # validate, fit, write calibration.json
    uv run hist-backtest --lineups out/lineups.csv --actual 2026-12-10-box.csv
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from nba_hist.box import BoxHistory
from nba_hist.config import SimConfig, VolatilityConfig
from nba_hist.names import normalize_name
from nba_hist.optimizer import CLASSIC_SLOTS, ClassicRules, pool_arrays, solve_one
from nba_hist.volatility import fit_calibration, save_calibration, upside_check
from nba_hist.walkforward import score, walk_forward

logger = logging.getLogger("backtest")


def regular_season_windows(box: BoxHistory, warmup_days: int, playoffs_from: str) -> list[tuple[str, str]]:
    """One window per season: ``warmup_days`` after its first game to the day before the playoffs (``MM-DD``)."""
    out = []
    for season, g in box.team_games.groupby("season"):
        lo = g["date"].min() + pd.Timedelta(days=warmup_days)
        hi = min(g["date"].max(), pd.Timestamp(f"{season + 1}-{playoffs_from}") - pd.Timedelta(days=1))
        if lo <= hi:
            out.append((str(lo.date()), str(hi.date())))
    return out


def calibrate(args: argparse.Namespace) -> None:
    """Walk-forward projections, accuracy against the naive baseline, and the fitted calibration."""
    cfg = SimConfig(salaries_path=Path("DKSalaries.csv"), boxscores=args.boxscores)
    if args.tau is not None:
        cfg.similarity.tau = args.tau
    cfg.volatility = VolatilityConfig()
    box = BoxHistory(args.boxscores)
    windows = [tuple(w.split(":")) for w in args.windows] if args.windows else regular_season_windows(box, args.warmup_days, args.playoffs_from)
    logger.info(f"walk-forward windows: {windows}")
    wf = pd.concat([walk_forward(box, cfg, a, b or None) for a, b in windows], ignore_index=True)
    s = score(wf)
    logger.info(f"{s['n']:,} player-games played: RMSE {s['rmse']:.2f} vs naive {s['naive_rmse']:.2f} ({s['skill_vs_naive']:.1%} lower MSE); MAE {s['mae']:.2f} vs {s['naive_mae']:.2f}; minutes MAE {s['minutes_mae']:.2f} vs {s['naive_minutes_mae']:.2f}")
    logger.info(f"with a key teammate out ({s['n_keys_out']:,}): MAE {s['mae_keys_out']:.2f} vs naive {s['naive_mae_keys_out']:.2f}")
    fit = fit_calibration(wf)
    vol = VolatilityConfig(**{k: fit[k] for k in ("c", "p", "skew0", "skew1", "bias_a", "bias_b")})
    up = upside_check(wf, vol)
    logger.info("upside check (share above the model's p75 / p90 / p97; targets 25% / 10% / 3%):\n" + up.round(3).to_string(index=False))
    meta = {"windows": windows, "tau": cfg.similarity.tau, "score": s, "upside": up.round(4).to_dict("records")}
    if args.write:
        save_calibration(fit, args.calibration, meta)
        logger.info(f"wrote {args.calibration}")
    if args.save_projections:
        wf.to_csv(args.save_projections, index=False)
        logger.info(f"wrote {args.save_projections}")


def actual_points(salaries: Path, box: Path) -> pd.DataFrame:
    """DK salary rows with each player's actual DK points that night (0 if he did not play)."""
    dk = pd.read_csv(salaries, encoding="utf-8-sig")
    b = BoxHistory([box]).frame
    pts = b.groupby("key")["fpts"].max()
    dk["key"] = dk["Name"].map(normalize_name)
    dk["actual"] = dk["key"].map(pts).fillna(0.0)
    dk["game"] = dk["Game Info"].str.split(" ").str[0]
    return dk


def score_lineups(args: argparse.Namespace) -> None:
    """Actual DK scores of each lineups.csv next to the hindsight-optimal lineup."""
    dk = actual_points(args.salaries, args.actual)
    pool = pool_arrays(dk.reset_index(drop=True))
    best_lu = solve_one(dk["actual"].to_numpy(dtype=float), pool, ClassicRules(prune_top_k=60))
    best = float(dk["actual"].to_numpy()[list(best_lu)].sum())
    by_id = dk.set_index("ID")
    rows = []
    for path in args.lineups:
        lu = pd.read_csv(path)
        ids = lu[[f"{s}_id" for s in CLASSIC_SLOTS]].to_numpy()
        actual = np.array([by_id.loc[row, "actual"].sum() for row in ids])
        sal = np.array([by_id.loc[row, "Salary"].to_numpy() for row in ids])
        rows.append({"set": str(path), "n": len(actual), "mean": actual.mean(), "median": float(np.median(actual)), "best": actual.max(), "top3_mean": float(np.sort(actual)[-3:].mean()), "best_vs_optimal": actual.max() / best, "avg_salary_sd": float(sal.std(axis=1).mean())})
    logger.info(f"hindsight optimal: {best:.1f}")
    logger.info("\n" + pd.DataFrame(rows).round(3).to_string(index=False))


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Validate and calibrate history-based projections, or score lineup files on actual results")
    ap.add_argument("--boxscores", type=Path, nargs="+", default=[Path("2025-boxscores.csv"), Path("2026-boxscores.csv")])
    ap.add_argument("--calibrate", action="store_true", help="walk-forward validation and calibration fit")
    ap.add_argument("--windows", nargs="*", default=None, help="START:END date windows (default: each regular season after --warmup-days)")
    ap.add_argument("--warmup-days", type=int, default=40)
    ap.add_argument("--playoffs-from", default="04-14", help="MM-DD; later dates are left out")
    ap.add_argument("--tau", type=float, default=None, help="similarity tau to validate (default: config)")
    ap.add_argument("--calibration", type=Path, default=Path("calibration.json"))
    ap.add_argument("--no-write", dest="write", action="store_false", help="report only; leave calibration.json alone")
    ap.add_argument("--save-projections", type=Path, default=None, help="write every walk-forward projection to this CSV")
    ap.add_argument("--lineups", type=Path, nargs="*", default=None, help="lineups.csv files to score on --actual")
    ap.add_argument("--actual", type=Path, default=None, help="box scores of the slate's date")
    ap.add_argument("--salaries", type=Path, default=Path("DKSalaries.csv"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.calibrate:
        calibrate(args)
    if args.lineups:
        if args.actual is None:
            raise SystemExit("--lineups needs --actual (box scores for the slate's date)")
        score_lineups(args)
    if not args.calibrate and not args.lineups:
        ap.print_help()


if __name__ == "__main__":
    main()
