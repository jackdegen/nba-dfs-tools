"""Tonight's slate: DraftKings salaries and statuses, plus game lines."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nba_hist.config import TEAM_ALIASES, GameLine, ScenarioConfig
from nba_hist.names import normalize_name, resolve_names

logger = logging.getLogger(__name__)

ACTIVE, QUESTIONABLE, OUT = "active", "questionable", "out"

DK_STATUS: dict[str, str] = {"": ACTIVE, "NAN": ACTIVE, "Q": QUESTIONABLE, "GTD": QUESTIONABLE, "D": QUESTIONABLE, "O": OUT, "OUT": OUT, "IL": OUT, "INJ": OUT, "NA": OUT, "SUSP": OUT}


@dataclass(frozen=True, slots=True)
class Slate:
    """Players and games on one DraftKings Classic slate.

    Attributes:
        players: One row per DK player: ``Name, ID, key, team, opp, game, home, Salary,
            Roster Position, dk_status, status`` (active / questionable / out),
            ``scratch`` (chance he sits, 0 for active, 1 for out), ``tip`` and ``dk_avg``.
        date: Slate date.
        lines: Game lines keyed ``AWAY@HOME``.
    """

    players: pd.DataFrame
    date: pd.Timestamp
    lines: dict[str, GameLine]

    @property
    def teams(self) -> list[str]:
        """Teams on the slate."""
        return sorted(self.players["team"].unique())

    @property
    def games(self) -> list[str]:
        """Games on the slate, ``AWAY@HOME``."""
        return sorted(self.players["game"].unique())

    def opponent(self, team: str) -> str:
        """Tonight's opponent of ``team``."""
        return str(self.players.loc[self.players["team"] == team, "opp"].iloc[0])

    def line_for(self, team: str) -> GameLine:
        """Tonight's line for the game ``team`` plays in."""
        return self.lines[str(self.players.loc[self.players["team"] == team, "game"].iloc[0])]


def read_salaries(path: Path, scenario: ScenarioConfig, out: list[str] | None = None, active: list[str] | None = None, questionable: list[str] | None = None) -> tuple[pd.DataFrame, pd.Timestamp]:
    """DK salary file with statuses, tonight's opponents and tip times.

    Statuses come from DK's ``Status`` column (blank active; Q and GTD questionable, sit
    in ``q_scratch`` of draws; D doubtful, ``d_scratch``; O/OUT out), then the overrides:
    ``out`` and ``active`` names are forced, ``questionable`` takes ``Name=prob``
    (``Name`` alone uses ``q_scratch``).

    Example:
        ``questionable=["Evan Mobley=0.5"]`` has Mobley sit in half the draws, and his
        teammates follow their without-Mobley history in exactly those draws.
    """
    try:
        dk = pd.read_csv(path, encoding="utf-8-sig", dtype={"Status": str})
    except (OSError, pd.errors.ParserError) as exc:
        logger.error(f"could not read salaries {path}: {exc}")
        raise
    need = ("Name", "ID", "Roster Position", "Salary", "Game Info", "TeamAbbrev")
    missing = [c for c in need if c not in dk.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    info = dk["Game Info"].str.extract(r"^(?P<away>\w+)@(?P<home>\w+)\s+(?P<tip>\d{2}/\d{2}/\d{4} \d{1,2}:\d{2}[AP]M)")
    if info["away"].isna().any():
        bad = dk.loc[info["away"].isna(), "Game Info"].unique()[:3]
        raise ValueError(f"unrecognized Game Info values (postponed games?): {list(bad)}")
    df = pd.DataFrame({
        "Name": dk["Name"],
        "ID": dk["ID"].astype(int),
        "key": dk["Name"].map(normalize_name),
        "team": dk["TeamAbbrev"].replace(TEAM_ALIASES),
        "Salary": dk["Salary"].astype(int),
        "Roster Position": dk["Roster Position"],
        "away": info["away"].replace(TEAM_ALIASES),
        "home_team": info["home"].replace(TEAM_ALIASES),
        "tip": pd.to_datetime(info["tip"], format="%m/%d/%Y %I:%M%p"),
        "dk_status": dk["Status"].fillna("").astype(str).str.strip().str.upper() if "Status" in dk.columns else "",
        "dk_avg": pd.to_numeric(dk.get("AvgPointsPerGame", np.nan), errors="coerce"),
    })
    df["game"] = df["away"] + "@" + df["home_team"]
    df["home"] = df["team"] == df["home_team"]
    df["opp"] = np.where(df["home"], df["away"], df["home_team"])
    bad_team = ~df["team"].isin(df["away"]) & ~df["team"].isin(df["home_team"])
    if bad_team.any():
        raise ValueError(f"players whose team is not in their game: {df.loc[bad_team, 'Name'].tolist()[:5]}")
    unknown = sorted(set(df["dk_status"]) - set(DK_STATUS))
    if unknown:
        logger.warning(f"unrecognized DK statuses {unknown}; treated as active")
    df["status"] = df["dk_status"].map(DK_STATUS).fillna(ACTIVE)
    df["override"] = False
    df["scratch"] = np.select([df["status"] == OUT, df["dk_status"] == "D", df["status"] == QUESTIONABLE], [1.0, scenario.d_scratch, scenario.q_scratch], 0.0)
    names = df["Name"].tolist()
    for i in resolve_names(out or [], names, "--out"):
        df.loc[i, ["status", "scratch", "override"]] = [OUT, 1.0, True]
    for i in resolve_names(active or [], names, "--active"):
        df.loc[i, ["status", "scratch", "override"]] = [ACTIVE, 0.0, True]
    for spec in questionable or []:
        name, sep, prob = spec.rpartition("=")
        name, p = (name, float(prob)) if sep else (spec, scenario.q_scratch)
        p = p / 100.0 if p > 1.0 else p
        i = resolve_names([name], names, "--questionable")[0]
        df.loc[i, ["status", "scratch", "override"]] = [QUESTIONABLE, min(max(p, 0.0), 1.0), True]
    dupes = df["key"].duplicated(keep=False)
    if dupes.any():
        logger.warning(f"duplicate name keys on the slate: {df.loc[dupes, 'Name'].tolist()}; history matching uses the first")
    date = df["tip"].dt.normalize().mode().iloc[0]
    return df.drop(columns=["away", "home_team"]), date


def read_lines(path: Path) -> list[GameLine]:
    """Game lines from ``lines_live.json`` (the market simulator's format) or a CSV.

    The CSV needs ``away, home, home_spread`` and optionally ``total`` and ``source``.
    """
    try:
        if path.suffix.lower() == ".json":
            raw = json.loads(path.read_text())
        else:
            raw = pd.read_csv(path).to_dict("records")
    except (OSError, json.JSONDecodeError, pd.errors.ParserError) as exc:
        logger.error(f"could not read lines {path}: {exc}")
        raise
    out = []
    for r in raw:
        total = r.get("total")
        total = None if total is None or (isinstance(total, float) and np.isnan(total)) else float(total)
        out.append(GameLine(TEAM_ALIASES.get(r["away"], r["away"]), TEAM_ALIASES.get(r["home"], r["home"]), float(r["home_spread"]), total, str(r.get("source", path.name))))
    return out


def parse_line_spec(spec: str) -> GameLine:
    """``AWAY@HOME=SPREAD/TOTAL`` (home spread; total optional) from the command line.

    Example:
        ``"NYK@CHA=-3.5/228.5"``: Charlotte favored by 3.5, total 228.5.
        ``"POR@DAL=2"``: Portland favored by 2, no total.
    """
    game, sep, rest = spec.partition("=")
    away, at, home = game.strip().upper().partition("@")
    if not all([sep, at, away, home, rest]):
        raise SystemExit(f"--line expects AWAY@HOME=SPREAD/TOTAL, got {spec!r}")
    spread, _, total = rest.partition("/")
    try:
        return GameLine(TEAM_ALIASES.get(away, away), TEAM_ALIASES.get(home, home), float(spread), float(total) if total else None, "command line")
    except ValueError as exc:
        raise SystemExit(f"--line {spec!r}: {exc}") from exc


def build_slate(salaries: pd.DataFrame, date: pd.Timestamp, lines: list[GameLine], default_home_spread: float = -1.5) -> Slate:
    """Attach a line to every game; a game without one gets a home-court spread and no total.

    A line listed with home and away reversed is flipped. Lines for games not on the
    slate are ignored.
    """
    by_key = {g.key: g for g in lines}
    attached: dict[str, GameLine] = {}
    for game in sorted(salaries["game"].unique()):
        away, home = game.split("@")
        if game in by_key:
            attached[game] = by_key[game]
        elif f"{home}@{away}" in by_key:
            g = by_key[f"{home}@{away}"]
            attached[game] = GameLine(away, home, -g.home_spread, g.total, g.source + " (flipped)")
        else:
            attached[game] = GameLine(away, home, default_home_spread, None, "no line: home-court default")
    missing = [k for k, g in attached.items() if g.total is None]
    if missing:
        logger.warning(f"no game total for {missing}: those teams get no implied-total adjustment and the opponent factor sets their level; pass --lines or --line")
    return Slate(salaries, date, attached)
