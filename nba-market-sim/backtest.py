from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from nba_sim.market import normalize_name
from nba_sim.optimizer import CLASSIC_SLOTS, ClassicRules, pool_arrays, solve_one

logger = logging.getLogger("backtest")


def actual_points(salaries: Path, box: Path) -> pd.DataFrame:
    """DK salary rows with each player's actual DK points that night (0 if he did not play)."""
    dk = pd.read_csv(salaries, encoding="utf-8-sig")
    b = pd.read_csv(box)
    pts = b.assign(key=b["name"].map(normalize_name)).groupby("key")["fpts"].max()
    dk["key"] = dk["Name"].map(normalize_name)
    dk["actual"] = dk["key"].map(pts).fillna(0.0)
    dk["game"] = dk["Game Info"].str.split(" ").str[0]
    return dk


def hindsight_optimal(dk: pd.DataFrame) -> float:
    """Best legal Classic score with perfect knowledge of the night's results."""
    pool = pool_arrays(dk.reset_index(drop=True))
    lu = solve_one(dk["actual"].to_numpy(dtype=float), pool, ClassicRules(prune_top_k=60))
    return float(dk["actual"].to_numpy()[list(lu)].sum())


def score_lineups(lineups: Path, dk: pd.DataFrame) -> pd.DataFrame:
    """Actual DK score and build profile of each lineup in a ``lineups.csv``."""
    lu = pd.read_csv(lineups)
    by_id = dk.set_index("ID")
    ids = lu[[f"{s}_id" for s in CLASSIC_SLOTS]].to_numpy()
    out = pd.DataFrame({"actual": [by_id.loc[row, "actual"].sum() for row in ids]})
    sal = np.array([by_id.loc[row, "Salary"].to_numpy() for row in ids])
    out["cheap"] = (sal <= 4500).sum(axis=1)
    out["salary_sd"] = sal.std(axis=1)
    out["stars"] = (sal >= 9000).sum(axis=1)
    return out


def main() -> None:
    """Compare lineup sets on a past slate's actual results."""
    ap = argparse.ArgumentParser(description="Score lineup sets on a past slate")
    ap.add_argument("--salaries", type=Path, default=Path("DKSalaries.csv"))
    ap.add_argument("--actual", type=Path, required=True, help="box scores for the slate date")
    ap.add_argument("lineups", type=Path, nargs="+", help="lineups.csv files to compare")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    dk = actual_points(args.salaries, args.actual)
    best = hindsight_optimal(dk)
    rows = []
    for path in args.lineups:
        s = score_lineups(path, dk)
        rows.append({"set": str(path.parent.name), "n": len(s), "mean": s["actual"].mean(), "median": s["actual"].median(), "best": s["actual"].max(), "top3_mean": s["actual"].nlargest(3).mean(), "pct_of_optimal_best": s["actual"].max() / best, "avg_cheap(<=4.5k)": s["cheap"].mean(), "avg_stars(>=9k)": s["stars"].mean(), "avg_salary_sd": s["salary_sd"].mean()})
    logger.info(f"hindsight optimal: {best:.1f}")
    logger.info("\n" + pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
