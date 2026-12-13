from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from nba_sim.config import GameLine
from nba_sim.odds import (
    PROP_MARKETS,
    BookQuote,
    NbaOddsClient,
    assign_teams,
    compare_consensus,
    consensus_props,
    parse_book_weights,
    from_archive,
    merge_into_history,
    slate_date_from_salaries,
    write_lines,
)

logger = logging.getLogger("fetch_props")


def pull_live(args: argparse.Namespace, slate_date: date, slate_games: set[str]) -> tuple[list[GameLine], list[BookQuote]] | None:
    """Pull game lines and props from the API (``None`` on a dry run)."""
    client = NbaOddsClient(args.archive, regions=args.regions, bookmakers=args.bookmakers)
    events = [e for e in client.events(slate_date) if e.key in slate_games]
    missing = sorted(slate_games - {e.key for e in events})
    if missing:
        logger.warning(f"slate games not in the feed: {missing}")
    markets = tuple(m.strip() for m in args.markets.split(",") if m.strip())
    cost = 3 + len(events) * len(markets) * (1 if args.bookmakers else len(args.regions.split(",")))
    logger.info(f"{len(events)} events on {slate_date}; this pull costs about {cost} credits")
    if args.dry_run:
        return None
    lines = client.game_lines(events)
    return lines, client.props(events, markets)


def main() -> None:
    """Pull current NBA props and game lines for the DK slate and merge them into the props history."""
    ap = argparse.ArgumentParser(description="Fetch live NBA props and game lines from The Odds API")
    ap.add_argument("--salaries", type=Path, default=Path("DKSalaries.csv"))
    ap.add_argument("--history", type=Path, default=Path("props.csv"), help="season props history (name, team, opp, date, stat, value, moneyline_over, moneyline_under, result)")
    ap.add_argument("--out", type=Path, default=Path("props_live.csv"), help="merged history + today's props")
    ap.add_argument("--lines-out", type=Path, default=Path("lines_live.json"))
    ap.add_argument("--archive", type=Path, default=Path("data/odds"))
    ap.add_argument("--regions", default="us")
    ap.add_argument("--bookmakers", default=None, help="e.g. draftkings,fanduel,betmgm (overrides --regions)")
    ap.add_argument("--book-weights", default=None, help="count some books more in the consensus, e.g. fanduel=3,betonlineag=2,circasports=2 (others count 1)")
    ap.add_argument("--markets", default=",".join(PROP_MARKETS))
    ap.add_argument("--dry-run", action="store_true", help="list events and the credit cost, fetch nothing paid")
    ap.add_argument("--from-archive", action="store_true", help="re-parse the newest saved responses in --archive instead of calling the API (0 credits)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    if all([not args.dry_run, not args.history.exists()]):
        logger.error(f"history file {args.history} not found; pass --history PATH (nothing was pulled)")
        sys.exit(1)
    salaries = pd.read_csv(args.salaries, encoding="utf-8-sig")
    slate_date = slate_date_from_salaries(salaries)
    slate_games = set(salaries["Game Info"].str.split(" ").str[0])

    if args.from_archive:
        _, lines, quotes = from_archive(args.archive, slate_date, slate_games)
    else:
        pulled = pull_live(args, slate_date, slate_games)
        if pulled is None:
            return
        lines, quotes = pulled

    write_lines(lines, args.lines_out)
    for g in lines:
        logger.info(f"{g.key}: home spread {g.home_spread:+.1f}, total {g.total} ({g.source})")
    weights = parse_book_weights(args.book_weights)
    today = assign_teams(consensus_props(quotes, slate_date, weights), salaries)
    if weights:
        seen = {q.book.lower() for q in quotes}
        unknown = sorted(set(weights) - seen)
        if unknown:
            logger.warning(f"weighted books with no quotes in this pull (check spelling or plan): {', '.join(unknown)}")
        diff = compare_consensus(assign_teams(consensus_props(quotes, slate_date), salaries), today)
        logger.info(f"book weights {weights}: {diff['line_changed']:.1%} of {diff['props']} props moved to a different line; where the line held, the over probability moved {diff['mean_abs_p_shift']:.2%} on average ({diff['share_shifted_2pct']:.1%} by more than 2 points)")
    if today.empty:
        logger.error("no props returned; history left unchanged")
        return
    today.to_csv(args.out.with_name(f"props_{slate_date.isoformat()}.csv"), index=False)
    merge_into_history(args.history, today, args.out)
    logger.info(f"{today['name'].nunique()} players, {len(today)} props; median {today['books'].median():.0f} books per prop")


if __name__ == "__main__":
    main()
