from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from nba_sim.history import Budget, HistoryBuilder, HistoryCache, HistoryFetcher, merge_histories
from nba_sim.odds import EASTERN, PROP_MARKETS, NbaOddsClient

logger = logging.getLogger("fetch_history")

CORE_MARKETS = "player_points,player_rebounds,player_assists,player_threes"


def load_box(paths: list[Path]) -> pd.DataFrame:
    """Concatenate box-score files (one per season)."""
    try:
        return pd.concat([pd.read_csv(p, low_memory=False) for p in paths], ignore_index=True)
    except (OSError, pd.errors.ParserError) as exc:
        logger.error(f"could not read box scores: {exc}")
        raise


def build_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options."""
    yesterday = (datetime.now(EASTERN) - timedelta(days=1)).date()
    ap = argparse.ArgumentParser(description="Backfill closing NBA player props from the Odds API historical endpoints")
    ap.add_argument("--start", type=date.fromisoformat, required=True, help="first date (YYYY-MM-DD, Eastern)")
    ap.add_argument("--end", type=date.fromisoformat, default=yesterday, help="last date (default: yesterday)")
    ap.add_argument("--markets", default=",".join(PROP_MARKETS), help=f"comma-separated prop markets (core four: {CORE_MARKETS})")
    ap.add_argument("--regions", default="us")
    ap.add_argument("--bookmakers", default=None, help="named books instead of regions; every 10 count as one region for billing")
    ap.add_argument("--lead-minutes", type=int, default=10, help="snapshot this many minutes before tip-off")
    ap.add_argument("--max-credits", type=int, default=0, help="most credits this run may spend (required unless --dry-run or --build-only)")
    ap.add_argument("--keep-credits", type=int, default=3_000, help="stop before the account drops below this many credits")
    ap.add_argument("--oldest-first", action="store_true", help="fill oldest dates first (default: newest first)")
    ap.add_argument("--cache", type=Path, default=Path("data/odds_history"))
    ap.add_argument("--dry-run", action="store_true", help="count games and estimate cost; fetches only the 1-credit event lists")
    ap.add_argument("--build-only", action="store_true", help="make the CSV from the cache without calling the API")
    ap.add_argument("--boxscores", type=Path, nargs="+", default=None, help="box scores covering the dates, for teams and results")
    ap.add_argument("--out", type=Path, default=Path("props_api_history.csv"))
    ap.add_argument("--merge-with", type=Path, default=None, help="another props file to combine with (API rows win)")
    ap.add_argument("--merged-out", type=Path, default=Path("props_history_merged.csv"))
    return ap.parse_args(argv)


def fetch(args: argparse.Namespace, cache: HistoryCache) -> bool:
    """Run the dry-run or the paid backfill. Returns whether to go on to building."""
    client = NbaOddsClient(Path("data/odds"), regions=args.regions, bookmakers=args.bookmakers)
    markets = tuple(m.strip() for m in args.markets.split(",") if m.strip())
    fetcher = HistoryFetcher(client, cache, markets, args.lead_minutes)
    if args.dry_run:
        games, calls, credits = fetcher.estimate(args.start, args.end)
        logger.info(f"{args.start} to {args.end}: {games} games; {calls} event lists fetched for this estimate (1 credit each)")
        logger.info(f"uncached props would cost about {credits} credits ({fetcher.game_cost} per game for {len(markets)} markets); account has {client.remaining} left")
        return False
    if args.max_credits <= 0:
        logger.error("set --max-credits for a paid run (nothing was fetched)")
        sys.exit(1)
    rep = fetcher.run(args.start, args.end, Budget(args.max_credits, args.keep_credits), newest_first=not args.oldest_first)
    logger.info(f"{rep.days} days, {rep.events} games: {rep.fetched} fetched, {rep.cached} already cached, {len(rep.failed)} failed")
    if rep.skipped_budget:
        logger.info("stopped at the credit limit; rerun later with the same dates to continue where it left off")
    if rep.failed:
        logger.warning(f"failed (rerun to retry): {rep.failed[:10]}")
    return True


def build(args: argparse.Namespace, cache: HistoryCache) -> None:
    """Write the props-history CSV from the cache, and the merged file if asked."""
    if args.boxscores is None:
        logger.error("pass --boxscores so teams and results can be attached")
        sys.exit(1)
    api = HistoryBuilder(cache, load_box(args.boxscores)).build(args.start, args.end)
    api.to_csv(args.out, index=False)
    logger.info(f"wrote {args.out}")
    if args.merge_with is not None:
        other = pd.read_csv(args.merge_with)
        merge_histories(api, other).to_csv(args.merged_out, index=False)
        logger.info(f"wrote {args.merged_out}")


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = build_args()
    cache = HistoryCache(args.cache)
    if not args.build_only:
        if not fetch(args, cache):
            return
    build(args, cache)


if __name__ == "__main__":
    main()
