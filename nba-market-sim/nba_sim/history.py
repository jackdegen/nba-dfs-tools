from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nba_sim.config import TEAM_ALIASES
from nba_sim.market import normalize_name
from nba_sim.odds import EASTERN, PROP_MARKETS, SPORT, TEAM_CODES, BookQuote, Event, NbaOddsClient, consensus_props, parse_props

logger = logging.getLogger(__name__)

HIST = f"/historical/sports/{SPORT}"
CREDITS_PER_MARKET = 10
BOX_STATS: dict[str, str] = {"points": "pts", "rebounds": "trb", "assists": "ast", "3 pointers": "fg3", "steals": "stl", "blocks": "blk", "turnovers": "tov"}
COLUMNS: list[str] = ["name", "team", "opp", "date", "stat", "value", "moneyline_over", "moneyline_under", "result", "books", "snapshot"]


def iso_z(ts: datetime) -> str:
    """UTC ISO-8601 with a ``Z`` suffix, as the historical endpoints expect."""
    return ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def day_range(start: date, end: date, newest_first: bool) -> list[date]:
    """Every date from ``start`` to ``end`` inclusive, newest first when asked."""
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    return days[::-1] if newest_first else days


@dataclass(slots=True)
class Budget:
    """Credit guard for one backfill run.

    Each request's cost is estimated before it is sent and the run stops rather than
    go over ``limit``; the actual cost (``x-requests-last``) is what gets counted.

    Attributes:
        limit: Most credits this run may spend.
        spent: Credits spent so far.
        floor: Stop when the account's remaining credits would drop below this.
    """

    limit: int
    floor: int = 0
    spent: int = 0

    def allows(self, estimate: int, remaining: int | None) -> bool:
        """Whether a request estimated at ``estimate`` credits fits the run and the account floor."""
        within_run = self.spent + estimate <= self.limit
        within_account = remaining is None or remaining - estimate >= self.floor
        return all([within_run, within_account])

    def charge(self, cost: int) -> None:
        """Record what a request actually cost."""
        self.spent += cost


@dataclass(slots=True)
class FetchReport:
    """What a backfill run did."""

    days: int = 0
    events: int = 0
    fetched: int = 0
    cached: int = 0
    skipped_budget: int = 0
    failed: list[str] = field(default_factory=list)


class HistoryCache:
    """On-disk cache of historical responses: one folder per date, one file per request.

    ``<root>/<YYYY-MM-DD>/events.json`` holds the day's event list and
    ``<root>/<YYYY-MM-DD>/<AWAY>-<HOME>_<event id>.json`` each game's props snapshot.
    A file that exists is never requested again, so a rerun, a crash or a run split
    across several months pays for each response once.
    """

    def __init__(self, root: Path) -> None:
        self._root = root
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        """Cache folder."""
        return self._root

    def events_path(self, day: date) -> Path:
        """Where a day's event list is kept."""
        return self._root / day.isoformat() / "events.json"

    def props_path(self, day: date, ev: Event) -> Path:
        """Where one game's props snapshot is kept."""
        return self._root / day.isoformat() / f"{ev.away}-{ev.home}_{ev.event_id}.json"

    def read(self, path: Path) -> object | None:
        """Cached body, or ``None`` when absent or unreadable."""
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(f"ignoring unreadable cache file {path}: {exc}")
            return None

    def write(self, path: Path, body: object) -> None:
        """Store a body atomically (temp file, then rename)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(body))
        tmp.replace(path)

    def days(self) -> list[date]:
        """Dates with a cached event list."""
        return sorted(date.fromisoformat(p.parent.name) for p in self._root.glob("*/events.json"))


def events_for_day(body: object, day: date) -> list[Event]:
    """Games that tip off on ``day`` (Eastern) from a historical events response.

    Historical responses wrap the payload: ``{"timestamp", "previous_timestamp",
    "next_timestamp", "data": [...]}``; the events are under ``data``.
    """
    data = body.get("data", []) if isinstance(body, dict) else []
    out = []
    for e in data:
        away, home = TEAM_CODES.get(e.get("away_team", "")), TEAM_CODES.get(e.get("home_team", ""))
        if any([away is None, home is None]):
            continue
        tip = datetime.fromisoformat(str(e["commence_time"]).replace("Z", "+00:00"))
        if tip.astimezone(EASTERN).date() == day:
            out.append(Event(str(e["id"]), away, home, tip))
    return out


class HistoryFetcher:
    """Backfills closing player props from the Odds API's historical endpoints.

    For each date: one call to the historical events endpoint (1 credit) taken at
    10 AM Eastern, before even a matinee tip-off, so all that day's games are listed; then, for each game,
    one historical event-odds call at ``lead_minutes`` before tip-off, the closing
    board. That call costs 10 credits per market per region, so seven markets in one
    region cost 70 credits a game.

    Args:
        client: Odds API client (key, regions or bookmakers).
        cache: Response cache.
        markets: Prop markets to request.
        lead_minutes: Minutes before tip-off for the closing snapshot.

    Example:
        >>> client = NbaOddsClient(Path("data/odds"))
        >>> fetcher = HistoryFetcher(client, HistoryCache(Path("data/odds_history")), tuple(PROP_MARKETS), 10)
        >>> report = fetcher.run(date(2026, 10, 20), date(2026, 11, 16), Budget(limit=15_000))
    """

    def __init__(self, client: NbaOddsClient, cache: HistoryCache, markets: tuple[str, ...], lead_minutes: int = 10) -> None:
        self._client = client
        self._cache = cache
        self._markets = markets
        self._lead = timedelta(minutes=lead_minutes)

    @property
    def game_cost(self) -> int:
        """Estimated credits for one game's props snapshot."""
        return CREDITS_PER_MARKET * len(self._markets) * self._client.region_units

    def day_events(self, day: date, budget: Budget | None) -> list[Event] | None:
        """The day's games, from cache or one 1-credit call; ``None`` if the budget is spent."""
        path = self._cache.events_path(day)
        body = self._cache.read(path)
        if body is None:
            if budget is not None:
                if not budget.allows(1, self._client.remaining):
                    return None
            morning = datetime.combine(day, time(10, 0), tzinfo=EASTERN)
            body = self._client.get(f"{HIST}/events", {"date": iso_z(morning)})
            self._cache.write(path, body)
            if budget is not None:
                budget.charge(self._client.last_cost)
        return events_for_day(body, day)

    def game_props(self, day: date, ev: Event, budget: Budget) -> str:
        """Fetch one game's closing props unless cached; returns ``cached``, ``fetched``, ``budget`` or ``failed``."""
        path = self._cache.props_path(day, ev)
        if path.exists():
            return "cached"
        if not budget.allows(self.game_cost, self._client.remaining):
            return "budget"
        params = {"date": iso_z(ev.tipoff - self._lead), "regions": self._client.regions, "markets": ",".join(self._markets), "oddsFormat": "american"}
        try:
            body = self._client.get(f"{HIST}/events/{ev.event_id}/odds", params)
        except Exception as exc:
            logger.error(f"{day} {ev.key}: {exc}")
            return "failed"
        budget.charge(self._client.last_cost)
        self._cache.write(path, body)
        return "fetched"

    def estimate(self, start: date, end: date) -> tuple[int, int, int]:
        """Games, event-list calls still needed, and credits for the uncached props, for a date range.

        Event lists not yet cached are fetched (1 credit each) so the game count is exact.
        """
        games, calls, credits = 0, 0, 0
        for day in day_range(start, end, newest_first=False):
            calls += int(not self._cache.events_path(day).exists())
            evs = self.day_events(day, None) or []
            games += len(evs)
            credits += self.game_cost * sum(not self._cache.props_path(day, ev).exists() for ev in evs)
        return games, calls, credits

    def run(self, start: date, end: date, budget: Budget, newest_first: bool = True) -> FetchReport:
        """Backfill a date range until done or until the budget would be exceeded."""
        rep = FetchReport()
        for day in day_range(start, end, newest_first):
            evs = self.day_events(day, budget)
            if evs is None:
                logger.warning(f"budget reached before the event list for {day}")
                rep.skipped_budget += 1
                break
            rep.days += 1
            rep.events += len(evs)
            for ev in evs:
                status = self.game_props(day, ev, budget)
                if status == "fetched":
                    rep.fetched += 1
                elif status == "cached":
                    rep.cached += 1
                elif status == "budget":
                    rep.skipped_budget += 1
                else:
                    rep.failed.append(f"{day} {ev.key}")
            logger.info(f"{day}: {len(evs)} games; spent {budget.spent} of {budget.limit} credits this run; {self._client.remaining} left on the account")
            if rep.skipped_budget:
                break
        return rep


def snapshot_quotes(body: object, ev: Event) -> tuple[list[BookQuote], str]:
    """Two-way quotes and the snapshot time from one cached historical event-odds response."""
    if not isinstance(body, dict):
        return [], ""
    return parse_props(body.get("data", {}), ev), str(body.get("timestamp", ""))


class HistoryBuilder:
    """Turns the cache into the props-history CSV the simulator reads, with results attached.

    Each player and stat gets the consensus closing line (the line most books quote,
    de-vigged and medianed, as in the live pull). Team and opponent come from the box
    scores: the player's row for that date names his team, which must be one of the two
    in the game. ``result`` is his actual stat, left empty when he did not play (the
    prop would have been voided).

    Args:
        cache: Response cache.
        box: Box scores covering the dates (``date, name, team, mp`` and the stat columns).
    """

    def __init__(self, cache: HistoryCache, box: pd.DataFrame) -> None:
        self._cache = cache
        b = box.assign(key=box["name"].map(normalize_name), team=box["team"].replace(TEAM_ALIASES), date=pd.to_datetime(box["date"]).dt.date)
        self._box = b.sort_values("mp", ascending=False).drop_duplicates(["key", "date"]).set_index(["key", "date"])

    def day_rows(self, day: date) -> pd.DataFrame:
        """Consensus closing props for every cached game on one date."""
        body = self._cache.read(self._cache.events_path(day))
        if body is None:
            return pd.DataFrame(columns=COLUMNS)
        frames = []
        for ev in events_for_day(body, day):
            snap = self._cache.read(self._cache.props_path(day, ev))
            if snap is None:
                continue
            quotes, stamp = snapshot_quotes(snap, ev)
            rows = consensus_props(quotes, day)
            if len(rows):
                frames.append(rows.assign(snapshot=stamp))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)

    def attach(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Set team, opponent and result from the box scores; drop players not found in either team's box."""
        if rows.empty:
            return rows
        idx = list(zip(rows["name"].map(normalize_name), pd.to_datetime(rows["date"]).dt.date))
        team = np.array([self._box["team"].get(i, None) for i in idx], dtype=object)
        mp = np.array([self._box["mp"].get(i, np.nan) for i in idx], dtype=float)
        result = np.array([self._box[BOX_STATS[s]].get(i, np.nan) if s in BOX_STATS else np.nan for s, i in zip(rows["stat"], idx)], dtype=float)
        in_game = (team == rows["team"].to_numpy()) | (team == rows["opp"].to_numpy())
        out = rows.assign(team_box=team, mp=mp, res=result).loc[in_game].copy()
        out["opp"] = np.where(out["team_box"] == out["team"], out["opp"], out["team"])
        out["team"] = out["team_box"]
        out["result"] = np.where(out["mp"].fillna(0) > 0, out["res"], np.nan)
        dropped = int((~in_game).sum())
        if dropped:
            logger.info(f"{dropped} prop rows had no matching box-score player and were dropped")
        return out.drop(columns=["team_box", "mp", "res"])

    def build(self, start: date | None = None, end: date | None = None) -> pd.DataFrame:
        """Every cached date in range, as one props-history frame."""
        days = [d for d in self._cache.days() if all([start is None or d >= start, end is None or d <= end])]
        parts = [self.attach(self.day_rows(d)) for d in days]
        parts = [p for p in parts if len(p)]
        if not parts:
            return pd.DataFrame(columns=COLUMNS)
        out = pd.concat(parts, ignore_index=True)[COLUMNS]
        logger.info(f"built {len(out)} props for {out['name'].nunique()} players over {len(days)} dates; {int(out['result'].notna().sum())} with results")
        return out


def merge_histories(api: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Combine API history with another props file; API rows win for the same player, date and stat.

    Lines kept from the other file are the ones the API has nothing for (dates before
    the backfill, players or stats it didn't return), so scraped data only fills gaps.
    """
    def keyed(df: pd.DataFrame) -> pd.Series:
        return df["name"].map(normalize_name) + "|" + df["date"].astype(str) + "|" + df["stat"].astype(str)

    keep = other.loc[~keyed(other).isin(set(keyed(api)))]
    cols = ["name", "team", "opp", "date", "stat", "value", "moneyline_over", "moneyline_under", "result"]
    merged = pd.concat([keep[cols], api[cols]], ignore_index=True).sort_values(["date", "name", "stat"])
    logger.info(f"merged: {len(api)} API rows + {len(keep)} rows kept from the other file = {len(merged)}")
    return merged
