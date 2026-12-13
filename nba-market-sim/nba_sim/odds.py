from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nba_sim.config import GameLine
from nba_sim.market import american_to_prob, devig_power_pair, normalize_name

logger = logging.getLogger(__name__)

ODDS_API = "https://api.the-odds-api.com/v4"
SPORT = "basketball_nba"
KEY_FILE: Path = Path.home() / ".config" / "tnf_sim" / "odds_api_key"
EASTERN = ZoneInfo("America/New_York")

PROP_MARKETS: dict[str, str] = {
    "player_points": "points",
    "player_rebounds": "rebounds",
    "player_assists": "assists",
    "player_threes": "3 pointers",
    "player_steals": "steals",
    "player_blocks": "blocks",
    "player_turnovers": "turnovers",
}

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


def prob_to_american(p: float) -> int:
    """Fair American odds for a probability (0.6 -> -150, 0.4 -> +150)."""
    p = float(np.clip(p, 1e-4, 1 - 1e-4))
    return int(round(-100.0 * p / (1.0 - p))) if p >= 0.5 else int(round(100.0 * (1.0 - p) / p))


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


@dataclass(frozen=True, slots=True)
class BookQuote:
    """One book's two-way price on one player prop."""

    event: str
    player: str
    stat: str
    line: float
    over: float
    under: float
    book: str

    @property
    def p_over(self) -> float:
        """No-vig over probability (power method)."""
        return devig_power_pair(float(american_to_prob(self.over)), float(american_to_prob(self.under)))


class NbaOddsClient:
    """Live NBA odds from The Odds API: events, game lines and player props.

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
        >>> props = client.props(events)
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

    def props(self, events: list[Event], markets: tuple[str, ...] = tuple(PROP_MARKETS)) -> list[BookQuote]:
        """Every book's two-way player-prop prices for each event."""
        quotes: list[BookQuote] = []
        for ev in events:
            try:
                body = self._get(f"/sports/{SPORT}/events/{ev.event_id}/odds", {"regions": self._regions, "markets": ",".join(markets), "oddsFormat": "american"}, archive_as=f"props_{ev.away}-{ev.home}")
            except (RuntimeError, urllib.error.HTTPError) as exc:
                logger.error(f"props for {ev.key} failed: {exc}")
                continue
            got = parse_props(body, ev)
            logger.info(f"{ev.key}: {len(got)} book quotes")
            quotes.extend(got)
        return quotes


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


def parse_props(body: object, event: Event) -> list[BookQuote]:
    """Two-way quotes from one event's props response (one-sided quotes are skipped)."""
    data = body if isinstance(body, dict) else {}
    quotes: list[BookQuote] = []
    for book in data.get("bookmakers", []):
        for mkt in book.get("markets", []):
            stat = PROP_MARKETS.get(mkt.get("key", ""))
            if stat is None:
                continue
            sides: dict[tuple[str, float], dict[str, float]] = {}
            for o in mkt.get("outcomes", []):
                if o.get("point") is None:
                    continue
                sides.setdefault((str(o.get("description", "")), float(o["point"])), {})[str(o.get("name", "")).lower()] = float(o["price"])
            quotes.extend(
                BookQuote(event.key, player, stat, point, s["over"], s["under"], str(book.get("key", "")))
                for (player, point), s in sides.items()
                if all(["over" in s, "under" in s])
            )
    return quotes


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


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Median of ``values`` where each value counts ``weights`` times (ties split at the midpoint).

    Example:
        Values 0.50, 0.52, 0.58 with weights 1, 1, 3: the cumulative weight passes half
        of 5 at 0.58, so the weighted median is 0.58; unweighted it would be 0.52.
    """
    order = np.argsort(values)
    v, w = np.asarray(values, dtype=float)[order], np.asarray(weights, dtype=float)[order]
    cum = np.cumsum(w)
    half = cum[-1] / 2.0
    i = int(np.searchsorted(cum, half))
    if all([np.isclose(cum[i], half), i + 1 < len(v)]):
        return float((v[i] + v[i + 1]) / 2.0)
    return float(v[i])


def parse_book_weights(spec: str | None) -> dict[str, float]:
    """``"fanduel=3,betonlineag=2"`` to ``{"fanduel": 3.0, "betonlineag": 2.0}``; unnamed books weigh 1.

    Raises:
        ValueError: If an entry is not ``book=weight`` with a positive weight.
    """
    out: dict[str, float] = {}
    for part in [p.strip() for p in (spec or "").split(",") if p.strip()]:
        book, sep, w = part.partition("=")
        if not all([sep, book.strip(), w.strip()]):
            raise ValueError(f"book weight {part!r} is not book=weight")
        weight = float(w)
        if weight <= 0:
            raise ValueError(f"book weight for {book.strip()} must be positive")
        out[book.strip().lower()] = weight
    return out


def consensus_props(quotes: list[BookQuote], slate_date: date, book_weights: dict[str, float] | None = None) -> pd.DataFrame:
    """One row per player and stat in the props-history schema.

    For each player and stat, the line with the most book weight behind it is kept
    (ties go to the one nearest the weighted median line); the books' no-vig over
    probabilities at that line are combined by weighted median and written back as fair
    American odds, so the history loader's de-vig leaves them unchanged. With no
    ``book_weights`` every book counts once, which is the plain consensus.

    Weighting sharp books:
        ``book_weights={"fanduel": 3}`` makes FanDuel count as three books. It decides
        a line when the field is split (FanDuel at 24.5 beats two books at 23.5) and
        pulls the price toward its own at the chosen line. It does not move a line that
        most books agree on: FanDuel alone at 24.5 against four books at 23.5 still
        gives 23.5, priced by the books quoting 23.5.

    Example:
        Four books quote 23.5: no-vig overs 0.50, 0.51, 0.52, and FanDuel 0.58. Plain
        median 0.515; with FanDuel at 3 the weights are 1, 1, 1, 3, the cumulative
        weight passes half of 6 at 0.52 exactly, so the median is (0.52 + 0.58) / 2 = 0.55.

    Returns:
        Columns ``name, team, opp, date, stat, value, moneyline_over, moneyline_under,
        result, books`` (``team``/``opp`` hold the event's away/home until
        :func:`assign_teams` sets them).
    """
    if not quotes:
        return pd.DataFrame(columns=["name", "team", "opp", "date", "stat", "value", "moneyline_over", "moneyline_under", "result", "books"])
    weights = {k.lower(): v for k, v in (book_weights or {}).items()}
    f = pd.DataFrame([{"event": q.event, "player": q.player, "key": normalize_name(q.player), "stat": q.stat, "line": q.line, "book": q.book, "p_over": q.p_over} for q in quotes])
    f = f.drop_duplicates(["event", "key", "stat", "line", "book"])
    f["w"] = f["book"].str.lower().map(weights).fillna(1.0)
    rows = []
    for (event, _, stat), g in f.groupby(["event", "key", "stat"]):
        player = str(g["player"].mode().iloc[0])
        support = g.groupby("line")["w"].sum()
        med = _weighted_median(g["line"].to_numpy(), g["w"].to_numpy())
        best = support[np.isclose(support, support.max())].index
        line = float(min(best, key=lambda x: abs(x - med)))
        at = g[g["line"] == line]
        p = _weighted_median(at["p_over"].to_numpy(), at["w"].to_numpy())
        away, home = event.split("@")
        rows.append({"name": player, "team": away, "opp": home, "date": slate_date.isoformat(), "stat": stat, "value": line, "moneyline_over": prob_to_american(p), "moneyline_under": prob_to_american(1 - p), "result": np.nan, "books": int(at["book"].nunique())})
    return pd.DataFrame(rows)


def compare_consensus(plain: pd.DataFrame, weighted: pd.DataFrame) -> dict[str, float]:
    """How much book weights changed the consensus: share of props on a different line, and the average shift in no-vig over probability where the line is the same."""
    keys = ["name", "team", "opp", "stat"]
    m = plain.merge(weighted, on=keys, suffixes=("_plain", "_w"))
    if m.empty:
        return {"props": 0, "line_changed": 0.0, "mean_abs_p_shift": 0.0}
    same = m[m["value_plain"] == m["value_w"]]
    p = lambda col: american_to_prob(same[col].to_numpy(dtype=float))
    shift = np.abs(p("moneyline_over_w") - p("moneyline_over_plain"))
    return {"props": len(m), "line_changed": float((m["value_plain"] != m["value_w"]).mean()), "mean_abs_p_shift": float(shift.mean()) if len(shift) else 0.0, "share_shifted_2pct": float((shift > 0.02).mean()) if len(shift) else 0.0}


def short_name_match(key: str, teams: set[str], dk: pd.DataFrame) -> str:
    """DK key for a book's short or long form of a name ("herb jones" -> "herbert jones").

    Matches only within the two teams in the event, on the same last name, when one
    first name is a prefix of the other and exactly one DK player qualifies. Anything
    ambiguous is left unmatched.
    """
    parts = key.split()
    if len(parts) < 2:
        return key
    first, last = parts[0], " ".join(parts[1:])
    hits = [
        k
        for k, team in dk["TeamAbbrev"].items()
        if all([team in teams, " ".join(k.split()[1:]) == last, any([k.split()[0].startswith(first), first.startswith(k.split()[0])])])
    ]
    if len(hits) == 1:
        logger.info(f"matched '{key}' to DK '{hits[0]}'")
        return hits[0]
    return key


def assign_teams(props: pd.DataFrame, salaries: pd.DataFrame) -> pd.DataFrame:
    """Set each player's DK name, team and opponent from the salary file (props carry no team).

    Players not on the slate, or whose DK team is not in the event they were quoted
    in, are dropped and logged.
    """
    dk = salaries.assign(key=salaries["Name"].map(normalize_name)).drop_duplicates("key").set_index("key")
    p = props.assign(key=props["name"].map(normalize_name))
    p["key"] = [k if k in dk.index else short_name_match(k, {a, h}, dk) for k, a, h in zip(p["key"], p["team"], p["opp"])]
    p["dk_team"] = p["key"].map(dk["TeamAbbrev"])
    p["name"] = p["key"].map(dk["Name"]).fillna(p["name"])
    missing = sorted(p.loc[p["dk_team"].isna(), "name"].unique())
    if missing:
        logger.warning(f"{len(missing)} prop players not on the DK slate: {missing[:15]}")
    in_event = (p["dk_team"] == p["team"]) | (p["dk_team"] == p["opp"])
    wrong = sorted(p.loc[p["dk_team"].notna() & ~in_event, "name"].unique())
    if wrong:
        logger.warning(f"{len(wrong)} prop players quoted in a game their DK team is not in: {wrong[:15]}")
    p = p[p["dk_team"].notna() & in_event].copy()
    p["opp"] = np.where(p["dk_team"] == p["team"], p["opp"], p["team"])
    p["team"] = p["dk_team"]
    return p.drop(columns=["key", "dk_team"])


def merge_into_history(history_path: Path, today: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """Append today's props to the season history, replacing any earlier pull for the same date.

    Today's rows go in with an empty ``result``. Re-running later in the day replaces
    the earlier snapshot for that date, so line moves are picked up without
    double-counting a game in the recency weighting.
    """
    try:
        hist = pd.read_csv(history_path)
    except (OSError, pd.errors.ParserError) as exc:
        logger.error(f"could not read history {history_path}: {exc}")
        raise
    cols = ["name", "team", "opp", "date", "stat", "value", "moneyline_over", "moneyline_under", "result"]
    dates = set(today["date"])
    merged = pd.concat([hist[~hist["date"].isin(dates)][cols], today[cols]], ignore_index=True)
    merged.to_csv(out_path, index=False)
    logger.info(f"history {len(hist)} rows -> {len(merged)} rows ({len(today)} for {sorted(dates)}) in {out_path}")
    return merged


def _newest(archive_dir: Path, suffix: str) -> Path | None:
    files = sorted(archive_dir.glob(f"*_{suffix}.json"))
    return files[-1] if files else None


def from_archive(archive_dir: Path, slate_date: date, slate_games: set[str]) -> tuple[list[Event], list[GameLine], list[BookQuote]]:
    """Rebuild events, game lines and prop quotes from the newest archived responses (no credits).

    The game-lines response carries each event's id, teams and tip-off, so it doubles
    as the event list; each game's newest ``props_AWAY-HOME`` file supplies its quotes.

    Raises:
        FileNotFoundError: No archived game-lines response in ``archive_dir``.
    """
    lines_file = _newest(archive_dir, "game_lines")
    if lines_file is None:
        raise FileNotFoundError(f"no archived game lines in {archive_dir}")
    body = json.loads(lines_file.read_text())
    events = [e for e in parse_events(body, slate_date) if e.key in slate_games]
    quotes: list[BookQuote] = []
    for ev in events:
        f = _newest(archive_dir, f"props_{ev.away}-{ev.home}")
        if f is None:
            logger.warning(f"no archived props for {ev.key}")
            continue
        quotes.extend(parse_props(json.loads(f.read_text()), ev))
        logger.info(f"{ev.key}: re-parsed {f.name}")
    return events, parse_game_lines(body, events), quotes


def write_lines(lines: list[GameLine], path: Path) -> None:
    """Save game lines as JSON for ``run_slate.py --lines``."""
    path.write_text(json.dumps([{"away": g.away, "home": g.home, "home_spread": g.home_spread, "total": g.total, "source": g.source} for g in lines], indent=2))


def read_lines(path: Path) -> tuple[GameLine, ...]:
    """Load game lines written by :func:`write_lines`."""
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        logger.error(f"could not read lines {path}: {exc}")
        raise
    return tuple(GameLine(r["away"], r["home"], float(r["home_spread"]), None if r["total"] is None else float(r["total"]), r["source"]) for r in raw)


def today_eastern() -> date:
    """Today's date in US Eastern time (the DK slate date)."""
    return datetime.now(timezone.utc).astimezone(EASTERN).date()


def slate_date_from_salaries(salaries: pd.DataFrame) -> date:
    """Slate date from the DK ``Game Info`` column (``"TOR@DEN 11/04/2026 09:00PM ET"``)."""
    d = salaries["Game Info"].str.split(" ").str[1].mode().iloc[0]
    return datetime.strptime(d, "%m/%d/%Y").date()

