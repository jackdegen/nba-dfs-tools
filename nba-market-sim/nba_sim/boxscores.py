from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from nba_sim.config import DK_WEIGHTS, STATS, TEAM_ALIASES
from nba_sim.market import normalize_name

logger = logging.getLogger(__name__)

BOX_COLUMNS: dict[str, str] = {"pts": "pts", "trb": "reb", "ast": "ast", "fg3": "fg3", "stl": "stl", "blk": "blk", "tov": "tov"}


class BoxHistory:
    """Season box scores, used for roles and stat mix, never as the price level.

    The market (props, or the salary curve fitted to props) sets how many fantasy
    points a player is worth. Box scores answer what the market file cannot:
    who is in the rotation, how a player's production splits across stats (Jokic's
    assists, a center's blocks), and who just dropped out of a lineup.

    Args:
        path: One or more CSVs with ``date, name, team, mp, pts, trb, ast, fg3, stl,
            blk, tov, fpts`` (one row per player per team game, DNPs included), e.g. this
            season plus the last two.
        half_life_games: Recency half-life in games played.

    Example:
        >>> box = BoxHistory(Path("boxscores.csv"))
        >>> box.profiles().sort_values("fp", ascending=False).head()
    """

    def __init__(self, path: Path | list[Path], half_life_games: float = 4.0) -> None:
        self._half_life = half_life_games
        paths = path if isinstance(path, list) else [path]
        self._frame = pd.concat([self._load(p) for p in paths], ignore_index=True).sort_values("date").reset_index(drop=True)

    @property
    def raw(self) -> pd.DataFrame:
        """Rows with the original column names needed by the volatility fit."""
        cols = [c for c in ("name", "date", "team", "fpts", "mp", "starter", "score", "opp_score", "game_id") if c in self._frame.columns]
        return self._frame[cols]

    @property
    def frame(self) -> pd.DataFrame:
        """Cleaned box scores (``key``, ``team`` in DK codes, stats renamed to :data:`STATS`)."""
        return self._frame

    def _load(self, path: Path) -> pd.DataFrame:
        try:
            raw = pd.read_csv(path)
        except (OSError, pd.errors.ParserError) as exc:
            logger.error(f"could not read box scores {path}: {exc}")
            raise
        df = raw.rename(columns=BOX_COLUMNS).assign(
            key=raw["name"].map(normalize_name),
            team=raw["team"].replace(TEAM_ALIASES),
            opp=raw["opp"].replace(TEAM_ALIASES),
            date=pd.to_datetime(raw["date"]),
        )
        df = df.sort_values("mp", ascending=False).drop_duplicates(["key", "team", "date"]).sort_values("date")
        logger.info(f"box scores: {len(df)} rows, {df['key'].nunique()} players, {df['date'].min().date()} to {df['date'].max().date()}")
        return df.reset_index(drop=True)

    def team_dates(self) -> pd.Series:
        """Game dates per team, newest first."""
        return self._frame.groupby("team")["date"].apply(lambda d: sorted(d.unique(), reverse=True))

    def profiles(self) -> pd.DataFrame:
        """Recency-weighted per-game line for each player and team, from games he played.

        Returns:
            One row per ``key, team`` with weighted means of :data:`STATS` and minutes,
            ``fp`` (DK linear points), ``games`` played, ``played_last`` (played in the
            team's latest game), ``recent_minutes`` (mean minutes over the team's last
            three games, DNPs counted as 0) and ``last_played``.
        """
        df = self._frame
        played = df[df["mp"] > 0].copy()
        played["ago"] = played.groupby(["key", "team"])["date"].rank(ascending=False, method="first") - 1
        played["w"] = 0.5 ** (played["ago"] / self._half_life)
        cols = [*STATS, "mp"]
        wsum = played.groupby(["key", "team"])["w"].sum()
        prof = played[cols].mul(played["w"], axis=0).groupby([played["key"], played["team"]]).sum().div(wsum, axis=0)
        prof["games"] = played.groupby(["key", "team"]).size()
        prof["last_played"] = played.groupby(["key", "team"])["date"].max()
        dates = self.team_dates()
        last3 = {t: set(d[:3]) for t, d in dates.items()}
        latest = {t: d[0] for t, d in dates.items()}
        recent = df[[d in last3[t] for d, t in zip(df["date"], df["team"])]]
        prof["recent_minutes"] = recent.groupby(["key", "team"])["mp"].sum() / 3.0
        prof = prof.reset_index()
        prof["recent_minutes"] = prof["recent_minutes"].fillna(0.0)
        prof["played_last"] = [lp == latest.get(t) for lp, t in zip(prof["last_played"], prof["team"])]
        if "starter" in played.columns:
            last_row = played.sort_values("date").groupby(["key", "team"]).tail(1).set_index(["key", "team"])["starter"]
            prof["starter"] = [float(last_row.get((k, t), np.nan)) for k, t in zip(prof["key"], prof["team"])]
        prof["fp"] = sum(prof[s] * w for s, w in DK_WEIGHTS.items())
        return prof
