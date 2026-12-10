"""Pull tonight's game lines (spread and total) for the DK slate from The Odds API.

    uv run hist-fetch-lines --dry-run          # list slate events, spend nothing
    uv run hist-fetch-lines                    # writes lines_live.json (about 3 credits)

The slate's games and date come from ``DKSalaries.csv``. ``lines_live.json`` written by
``nba-market-sim``'s ``fetch_props.py`` is the same format and works too.
"""

import argparse
import logging
from pathlib import Path

from nba_hist.config import ScenarioConfig
from nba_hist.odds import NbaOddsClient, write_lines
from nba_hist.slate import read_salaries

logger = logging.getLogger("fetch_lines")


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Fetch NBA game lines for the DK slate from The Odds API")
    ap.add_argument("--salaries", type=Path, default=Path("DKSalaries.csv"))
    ap.add_argument("--out", type=Path, default=Path("lines_live.json"))
    ap.add_argument("--archive", type=Path, default=Path("data/odds"))
    ap.add_argument("--regions", default="us")
    ap.add_argument("--bookmakers", default=None, help="e.g. draftkings,fanduel,betmgm (overrides --regions)")
    ap.add_argument("--dry-run", action="store_true", help="list events, fetch nothing paid")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    sal, date = read_salaries(args.salaries, ScenarioConfig())
    games = set(sal["game"])
    client = NbaOddsClient(args.archive, regions=args.regions, bookmakers=args.bookmakers)
    events = [e for e in client.events(date.date()) if e.key in games]
    missing = sorted(games - {e.key for e in events})
    if missing:
        logger.warning(f"slate games not in the feed: {missing}")
    logger.info(f"{len(events)} of {len(games)} slate games found for {date.date()}; game lines cost about {3 * client.region_units} credits")
    if args.dry_run or not events:
        return
    lines = client.game_lines(events)
    write_lines(lines, args.out)
    for g in lines:
        logger.info(f"{g.key}: home spread {g.home_spread:+.1f}, total {g.total} ({g.source})")
    logger.info(f"wrote {args.out}")


if __name__ == "__main__":
    main()
