"""Season box scores as per-team game-by-player arrays.

Each row of a box-score file is one player on one team in one game, DNPs included:
``mp > 0`` means he played, ``mp == 0`` with ``injury == 0`` is a healthy DNP (coach's
decision), and ``injury == 1`` means inactive (always with ``mp == 0``). A player with no
row for a team-game was not on that roster. Those four states are what the with/without
matching works from.
"""

import logging
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from nba_hist.config import BONUS_STATS, BOX_COLUMNS, DK_WEIGHTS, STATS, TEAM_ALIASES
from nba_hist.names import normalize_name, similar

logger = logging.getLogger(__name__)

NONE, INACTIVE, DNP, PLAYED = 0, 1, 2, 3
STATUS_LABELS: dict[int, str] = {NONE: "not on roster", INACTIVE: "inactive", DNP: "healthy DNP", PLAYED: "played"}

REQUIRED_COLUMNS: tuple[str, ...] = ("date", "name", "starter", "team", "opp", "home", "score", "opp_score", "mp", "pts", "trb", "ast", "fg3", "stl", "blk", "tov", "injury", "game_id")


def season_of(d: pd.Series) -> pd.Series:
    """NBA season by its starting year: October 2025 through June 2026 is 2025."""
    return np.where(d.dt.month >= 8, d.dt.year, d.dt.year - 1)


def dk_points(stats: np.ndarray) -> np.ndarray:
    """DK Classic points from stat counts in :data:`STATS` order (last axis), with bonuses.

    A double-double adds 1.5 and a triple-double 3 more (4.5 in all), the same
    convention as the box files' ``fpts`` and the market simulator.
    """
    w = np.array([DK_WEIGHTS[s] for s in STATS])
    tens = (stats[..., [STATS.index(s) for s in BONUS_STATS]] >= 10).sum(axis=-1)
    return stats @ w + 1.5 * (tens >= 2) + 3.0 * (tens >= 3)


@dataclass(frozen=True, slots=True)
class TeamHistory:
    """One team's games in time order, with every player who appeared on its roster.

    Attributes:
        team: DK team code.
        games: One row per team-game: ``game_id, date, season, opp, home, score,
            opp_score, margin, ot``.
        keys: Player name keys, the column order of the arrays.
        names: Display names, same order.
        status: ``(games, players)`` codes: 0 not on roster, 1 inactive, 2 healthy DNP,
            3 played.
        mp: Minutes.
        stats: ``(games, players, 7)`` counts in :data:`STATS` order.
        fpts: DK points.
        starter: 1 when he started.
    """

    team: str
    games: pd.DataFrame
    keys: tuple[str, ...]
    names: tuple[str, ...]
    status: np.ndarray
    mp: np.ndarray
    stats: np.ndarray
    fpts: np.ndarray
    starter: np.ndarray

    def before(self, when: pd.Timestamp) -> int:
        """Number of team-games strictly before ``when`` (history visible on that date)."""
        return int(np.searchsorted(self.games["date"].to_numpy(), np.datetime64(when), side="left"))

    def column(self, key: str) -> int | None:
        """Array column of a player key, or ``None`` if he never appeared for this team."""
        try:
            return self.keys.index(key)
        except ValueError:
            return None

    def recency(self, upto: int, half_life: float, prior_season_weight: float, season: int) -> np.ndarray:
        """Weight of each of the first ``upto`` games: ``0.5 ** (games_ago / half_life)`` times a per-season discount.

        Example:
            With half-life 30, the most recent game weighs 1, the game 30 back 0.5; a game
            from last season also carries ``prior_season_weight``.
        """
        ago = np.arange(upto - 1, -1, -1, dtype=float)
        gap = np.maximum(season - self.games["season"].to_numpy()[:upto], 0)
        return 0.5 ** (ago / half_life) * prior_season_weight**gap


@dataclass(frozen=True, slots=True)
class PlayerLog:
    """One player's rows across every team, in time order (one row per date)."""

    key: str
    date: np.ndarray
    season: np.ndarray
    team: np.ndarray
    status: np.ndarray
    mp: np.ndarray
    stats: np.ndarray
    fpts: np.ndarray

    def before(self, when: pd.Timestamp) -> int:
        """Rows strictly before ``when``."""
        return int(np.searchsorted(self.date, np.datetime64(when), side="left"))


class BoxHistory:
    """Box scores from one or more seasons, cleaned and indexed for context matching.

    Args:
        paths: Box-score CSVs (any order; seasons are read from the dates).

    Example:
        >>> box = BoxHistory([Path("2025-boxscores.csv"), Path("2026-boxscores.csv")])
        >>> nyk = box.team("NYK")
        >>> nyk.games.tail()
    """

    def __init__(self, paths: list[Path], preferred: set[str] | None = None) -> None:
        frames = [self._load(p) for p in paths]
        df = pd.concat(frames, ignore_index=True)
        df = self._merge_variants(df, preferred or set())
        n0 = len(df)
        df = df.sort_values("mp", ascending=False).drop_duplicates(["key", "team", "game_id"]).sort_values(["date", "game_id", "team"]).reset_index(drop=True)
        if len(df) < n0:
            logger.info(f"dropped {n0 - len(df)} duplicate player rows (same player, team and game)")
        self._frame = df
        self._teams: dict[str, TeamHistory] = {}
        self._logs: dict[str, PlayerLog] = {}
        logger.info(f"box scores: {len(df):,} rows, {df['key'].nunique():,} players, {df['game_id'].nunique():,} games, {df['date'].min().date()} to {df['date'].max().date()}")

    @staticmethod
    def _load(path: Path) -> pd.DataFrame:
        try:
            raw = pd.read_csv(path)
        except (OSError, pd.errors.ParserError) as exc:
            logger.error(f"could not read box scores {path}: {exc}")
            raise
        missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
        if missing:
            raise ValueError(f"{path} is missing columns {missing}")
        df = raw.rename(columns=BOX_COLUMNS)
        df["key"] = df["name"].map(normalize_name)
        df["team"] = df["team"].replace(TEAM_ALIASES)
        df["opp"] = df["opp"].replace(TEAM_ALIASES)
        df["date"] = pd.to_datetime(df["date"])
        df["season"] = season_of(df["date"])
        for c in ("mp", *STATS):
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        df["status"] = np.select([df["mp"] > 0, df["injury"].fillna(0).astype(int) == 1], [PLAYED, INACTIVE], DNP).astype(np.int8)
        df["fpts"] = dk_points(df[list(STATS)].to_numpy(dtype=float))
        if "fpts" in raw.columns:
            off = (pd.to_numeric(raw["fpts"], errors="coerce").fillna(0.0).to_numpy() - df["fpts"].to_numpy())
            n_off = int((np.abs(off) > 0.01).sum())
            if n_off:
                logger.warning(f"{path}: {n_off} rows where the file's fpts differs from DK scoring of its stats; using the recomputed value")
        logger.info(f"{path.name}: {len(df):,} rows, {df['date'].min().date()} to {df['date'].max().date()}")
        return df

    @staticmethod
    def _merge_variants(df: pd.DataFrame, preferred: set[str]) -> pd.DataFrame:
        """Unify one player's spellings: same team, never in the same game, and similar keys.

        Every roster row is listed in a box score (DNPs and inactives included), so two
        different teammates share games; two keys on one team that never do, and whose
        names are near-identical or one cuts the other short, are one player written two
        ways. The key in ``preferred`` (DK's spelling) wins, else the one seen most
        recently.

        Example:
            ``"tristan da"`` (ORL, 2025) and ``"tristan da silva"`` (ORL, 2025-26) merge into
            ``"tristan da silva"``; ``"ej harkless"`` and ``"elijah harkless"`` merge into
            DK's ``"ej harkless"``.
        """
        last_seen = df.groupby("key")["date"].max()
        mapping: dict[str, str] = {}
        for _, g in df.groupby("team"):
            games = g.groupby("key")["game_id"].apply(frozenset)
            ks = sorted(games.index)
            for i, a in enumerate(ks):
                for b in ks[i + 1 :]:
                    if games[a] & games[b] or not similar(a, b):
                        continue
                    win, lose = (a, b) if (a in preferred, last_seen[a]) >= (b in preferred, last_seen[b]) else (b, a)
                    mapping[lose] = mapping.get(win, win)
        if not mapping:
            return df
        for lose, win in list(mapping.items()):
            while win in mapping and mapping[win] != win:
                win = mapping[win]
            mapping[lose] = win
        logger.info("merged name variants: " + ", ".join(f"{a!r} -> {b!r}" for a, b in sorted(mapping.items())))
        return df.assign(key=df["key"].replace(mapping))

    @property
    def frame(self) -> pd.DataFrame:
        """All cleaned rows: ``key``, DK team codes, :data:`STATS`, ``status``, ``fpts``, ``season``."""
        return self._frame

    @property
    def last_date(self) -> pd.Timestamp:
        """Date of the newest game in the files."""
        return self._frame["date"].max()

    @cached_property
    def team_games(self) -> pd.DataFrame:
        """One row per team-game with score, margin and overtime flag (team minutes above 245)."""
        f = self._frame
        g = f.groupby(["team", "game_id"], sort=False).agg(date=("date", "first"), season=("season", "first"), opp=("opp", "first"), home=("home", "first"), score=("score", "first"), opp_score=("opp_score", "first"), minutes=("mp", "sum")).reset_index()
        g["margin"] = g["score"] - g["opp_score"]
        g["ot"] = g["minutes"] > 245.0
        return g.sort_values(["team", "date", "game_id"]).reset_index(drop=True)

    def team(self, team: str) -> TeamHistory:
        """Game-by-player arrays for one team (built once, then cached)."""
        if team not in self._teams:
            self._teams[team] = self._build_team(team)
        return self._teams[team]

    def _build_team(self, team: str) -> TeamHistory:
        games = self.team_games[self.team_games["team"] == team].reset_index(drop=True)
        rows = self._frame[self._frame["team"] == team]
        if games.empty:
            raise KeyError(f"no box scores for team {team}")
        g_idx = pd.Series(np.arange(len(games)), index=games["game_id"])
        first = rows.drop_duplicates("key", keep="last")
        keys = tuple(first["key"])
        names = tuple(first["name"])
        p_idx = pd.Series(np.arange(len(keys)), index=list(keys))
        gi = g_idx.reindex(rows["game_id"]).to_numpy()
        pi = p_idx.reindex(rows["key"]).to_numpy()
        shape = (len(games), len(keys))
        status = np.zeros(shape, dtype=np.int8)
        mp = np.zeros(shape, dtype=np.float32)
        fp = np.zeros(shape, dtype=np.float32)
        st = np.zeros(shape, dtype=np.int8)
        stats = np.zeros((*shape, len(STATS)), dtype=np.float32)
        status[gi, pi] = rows["status"].to_numpy()
        mp[gi, pi] = rows["mp"].to_numpy()
        fp[gi, pi] = rows["fpts"].to_numpy()
        st[gi, pi] = rows["starter"].fillna(0).astype(int).to_numpy()
        stats[gi, pi, :] = rows[list(STATS)].to_numpy(dtype=np.float32)
        return TeamHistory(team, games, keys, names, status, mp, stats, fp, st)

    def player(self, key: str) -> PlayerLog | None:
        """A player's rows across all teams (``None`` if he has none)."""
        if key not in self._logs:
            idx = self._player_index.get(key)
            if idx is None:
                return None
            r = self._frame.iloc[idx].sort_values(["date", "mp"]).drop_duplicates("date", keep="last")
            self._logs[key] = PlayerLog(key, r["date"].to_numpy(), r["season"].to_numpy(), r["team"].to_numpy(), r["status"].to_numpy(), r["mp"].to_numpy(dtype=float), r[list(STATS)].to_numpy(dtype=float), r["fpts"].to_numpy(dtype=float))
        return self._logs[key]

    @cached_property
    def _player_index(self) -> dict[str, np.ndarray]:
        return {k: v for k, v in self._frame.groupby("key").indices.items()}

    def latest_team(self, key: str) -> str | None:
        """Team of the player's most recent row."""
        log = self.player(key)
        return None if log is None else str(log.team[-1])
