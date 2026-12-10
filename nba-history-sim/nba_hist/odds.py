"""Game lines from The Odds API (spreads, totals, moneylines): about 3 credits for a whole slate.

Ported from ``nba-market-sim``'s ``odds.py`` (game lines only; props are not needed
here). Uses the same key: ``ODDS_API_KEY`` or ``~/.config/tnf_sim/odds_api_key``.
"""

import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy import optimize

from nba_hist.config import GameLine

logger = logging.getLogger(__name__)

ODDS_API = "https://api.the-odds-api.com/v4"
SPORT = "basketball_nba"
KEY_FILE: Path = Path.home() / ".config" / "tnf_sim" / "odds_api_key"
EASTERN = ZoneInfo("America/New_York")

TEAM_CODES: dict[str, str] = {
    "Atlanta Hawks": "ATL",
    "Boston Celtics": "BOS",
    "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL",
    "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW",
    "Houston Rockets": "HOU",
    "Indiana Pacers": "IND",
    "Los Angeles Clippers": "LAC",
    "LA Clippers": "LAC",
    "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR",
    "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
}


def american_to_prob(odds: np.ndarray | float) -> np.ndarray:
    """Implied probability of American odds, vig included (+150 -> 0.40, -120 -> 0.545)."""
    o = np.asarray(odds, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(o > 0, 100.0 / (o + 100.0), -o / (-o + 100.0))


def devig_power_pair(p_over: float, p_under: float) -> float:
    """No-vig over probability by the power method.

    Finds ``k`` with ``p_over**k + p_under**k = 1``. Raising both sides to a common
    power shades the longshot more than the favorite, matching how books load margin.

    Example:
        -150 / +125 implies 0.600 + 0.444 = 1.044; the power method gives 0.580 over.
    """
    if abs(p_over + p_under - 1.0) < 1e-9:
        return p_over
    try:
        k = optimize.brentq(lambda k: p_over**k + p_under**k - 1.0, 0.2, 8.0)
    except ValueError:
        return p_over / (p_over + p_under)
    return float(p_over**k)


def _key_from_file() -> str:
    """API key from ``~/.config/tnf_sim/odds_api_key`` (shared with the NFL project)."""
    try:
        return KEY_FILE.read_text().strip() if KEY_FILE.exists() else ""
    except OSError as exc:
        logger.warning(f"could not read {KEY_FILE}: {exc}")
        return ""


@dataclass(frozen=True, slots=True)
class Event:
    """One upcoming NBA game in the Odds API feed."""

    event_id: str
    away: str
    home: str
    tipoff: datetime

    @property
    def key(self) -> str:
        """``AWAY@HOME`` in DK abbreviations."""
        return f"{self.away}@{self.home}"


class NbaOddsClient:
    """Live NBA odds from The Odds API: events and game lines.

    Uses the same key as the NFL project: ``ODDS_API_KEY`` or
    ``~/.config/tnf_sim/odds_api_key``. Raw responses are archived under
    ``archive_dir`` so every pull can be audited or re-parsed without paying again.

    Credit cost per pull: events 0, game lines ``3 x regions``, props
    ``len(markets) x regions`` per event (7 markets x 11 games = 77).

    Args:
        archive_dir: Folder for raw JSON responses.
        api_key: Key; defaults to the environment variable, then the key file.
        regions: Bookmaker regions.
        bookmakers: Optional comma-separated book keys (overrides ``regions`` in the API).

    Example:
        >>> client = NbaOddsClient(Path("data/odds"))
        >>> events = client.events(date(2026, 11, 4))
        >>> lines = client.game_lines(events)
    """

    def __init__(self, archive_dir: Path, api_key: str | None = None, regions: str = "us", bookmakers: str | None = None) -> None:
        self._key = api_key or os.environ.get("ODDS_API_KEY", "") or _key_from_file()
        if not self._key:
            raise RuntimeError(f"No Odds API key: set ODDS_API_KEY or put the key in {KEY_FILE}")
        self._archive = archive_dir
        self._archive.mkdir(parents=True, exist_ok=True)
        self._regions = regions
        self._books = bookmakers
        self._last_cost = 0
        self._remaining: int | None = None

    @property
    def last_cost(self) -> int:
        """Credits the most recent request used (from the ``x-requests-last`` header)."""
        return self._last_cost

    @property
    def remaining(self) -> int | None:
        """Credits left this month, as of the most recent request."""
        return self._remaining

    @property
    def regions(self) -> str:
        """Bookmaker regions requested (ignored by the API when bookmakers are named)."""
        return self._regions

    @property
    def region_units(self) -> int:
        """How many regions a request is billed for (every 10 named bookmakers count as one)."""
        if self._books:
            return max(1, -(-len([b for b in self._books.split(",") if b.strip()]) // 10))
        return len([r for r in self._regions.split(",") if r.strip()])

    def get(self, path: str, params: dict[str, str]) -> object:
        """Raw GET against the API (used by the history backfill); no archiving."""
        return self._get(path, params)

    def _get(self, path: str, params: dict[str, str], archive_as: str | None = None) -> object:
        query = {**params, "apiKey": self._key}
        if self._books:
            query = {k: v for k, v in query.items() if k != "regions"} | {"bookmakers": self._books}
        url = f"{ODDS_API}{path}?{urllib.parse.urlencode(query)}"
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=60) as resp:
                    body = json.loads(resp.read())
                    self._last_cost = int(float(resp.headers.get("x-requests-last") or 0))
                    left = resp.headers.get("x-requests-remaining")
                    self._remaining = int(float(left)) if left is not None else self._remaining
                    logger.info(f"{path}: used {self._last_cost} credits, {left} left")
                if archive_as:
                    stamp = time.strftime("%Y%m%dT%H%M%S")
                    (self._archive / f"{stamp}_{archive_as}.json").write_text(json.dumps(body))
                return body
            except urllib.error.HTTPError as exc:
                logger.error(f"{path} HTTP {exc.code}: {exc.read()[:300]!r}")
                if exc.code in (401, 403, 404, 422):
                    raise
                if exc.code == 429:
                    time.sleep(5 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError) as exc:
                logger.warning(f"{path} attempt {attempt + 1} failed: {exc}")
            time.sleep(2**attempt)
        raise RuntimeError(f"giving up on {path}")

    def events(self, slate_date: date) -> list[Event]:
        """Games tipping off on ``slate_date`` (Eastern time). Free endpoint."""
        body = self._get(f"/sports/{SPORT}/events", {})
        return parse_events(body, slate_date)

    def game_lines(self, events: list[Event]) -> list[GameLine]:
        """Consensus spread and total for each event (one call for the whole slate)."""
        ids = ",".join(e.event_id for e in events)
        body = self._get(f"/sports/{SPORT}/odds", {"regions": self._regions, "markets": "h2h,spreads,totals", "oddsFormat": "american", "eventIds": ids}, archive_as="game_lines")
        return parse_game_lines(body, events)


def parse_events(body: object, slate_date: date) -> list[Event]:
    """Events whose tip-off falls on ``slate_date`` in Eastern time."""
    out = []
    for e in body if isinstance(body, list) else []:
        tip = datetime.fromisoformat(str(e["commence_time"]).replace("Z", "+00:00"))
        away, home = TEAM_CODES.get(e.get("away_team", "")), TEAM_CODES.get(e.get("home_team", ""))
        if any([away is None, home is None]):
            logger.warning(f"unknown team in event {e.get('away_team')} @ {e.get('home_team')}")
            continue
        if tip.astimezone(EASTERN).date() == slate_date:
            out.append(Event(str(e["id"]), away, home, tip))
    logger.info(f"{len(out)} events on {slate_date}")
    return out


def _median_line(points: list[float]) -> float:
    return float(np.median(points))


def parse_game_lines(body: object, events: list[Event]) -> list[GameLine]:
    """Median home spread and total across books, with the moneyline as a fallback for the spread.

    When no book hangs a spread, the de-vigged home win probability ``p`` gives one
    from ``spread = -12.5 * Φ⁻¹(p)`` (margin ~ Normal with SD 12.5): 65% -> -4.8.
    """
    from scipy.stats import norm

    by_id = {e.event_id: e for e in events}
    out: list[GameLine] = []
    for g in body if isinstance(body, list) else []:
        ev = by_id.get(str(g.get("id")))
        if ev is None:
            continue
        spreads, totals, p_home = [], [], []
        for book in g.get("bookmakers", []):
            for mkt in book.get("markets", []):
                outs = {TEAM_CODES.get(o.get("name", ""), str(o.get("name", "")).lower()): o for o in mkt.get("outcomes", [])}
                if all([mkt.get("key") == "spreads", ev.home in outs]):
                    spreads.append(float(outs[ev.home]["point"]))
                if all([mkt.get("key") == "totals", "over" in outs]):
                    totals.append(float(outs["over"]["point"]))
                if all([mkt.get("key") == "h2h", ev.home in outs, ev.away in outs]):
                    p_home.append(devig_power_pair(float(american_to_prob(outs[ev.home]["price"])), float(american_to_prob(outs[ev.away]["price"]))))
        if spreads:
            spread, src = _median_line(spreads), f"Odds API median of {len(spreads)} books"
        elif p_home:
            spread, src = round(-12.5 * float(norm.ppf(np.median(p_home))) * 2) / 2, f"Odds API moneyline ({len(p_home)} books)"
        else:
            logger.warning(f"no spread or moneyline for {ev.key}")
            continue
        total = _median_line(totals) if totals else None
        out.append(GameLine(ev.away, ev.home, spread, total, src))
    return out


def write_lines(lines: list[GameLine], path: Path) -> None:
    """Save game lines as JSON for ``run_slate.py --lines``."""
    path.write_text(json.dumps([{"away": g.away, "home": g.home, "home_spread": g.home_spread, "total": g.total, "source": g.source} for g in lines], indent=2))


def today_eastern() -> date:
    """Today's date in US Eastern time (the DK slate date)."""
    return datetime.now(UTC).astimezone(EASTERN).date()
