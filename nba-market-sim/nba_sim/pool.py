from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from nba_sim.boxscores import BoxHistory
from nba_sim.config import DK_WEIGHTS, STATS, GameLine, SimConfig
from nba_sim.market import PropHistory, normalize_name
from nba_sim.showdown import is_showdown, split_showdown

logger = logging.getLogger(__name__)

PRIMARY_POSITIONS: tuple[str, ...] = ("PG", "SG", "SF", "PF", "C")
SHARE_STATS: tuple[str, ...] = ("pts", "reb", "ast", "fg3", "stl", "blk")
MISSING_LINE_FACTOR: dict[str, float] = {"fg3": 0.5, "blk": 0.5}
MAX_BOOST: float = 0.5


def turnover_mean(pts: np.ndarray, ast: np.ndarray) -> np.ndarray:
    """Expected turnovers from points and assists (no turnover props in the history).

    ``0.3 + 0.22 * ast + 0.045 * pts``: a 15-point, 3-assist role player turns it over
    about 1.6 times; a 28-point, 8-assist creator about 3.3 times, close to league norms.
    """
    return 0.3 + 0.22 * np.asarray(ast) + 0.045 * np.asarray(pts)


def linear_fp(frame: pd.DataFrame) -> np.ndarray:
    """DK fantasy points from stat means, bonuses excluded."""
    return sum(frame[s].to_numpy() * w for s, w in DK_WEIGHTS.items())


@dataclass(frozen=True, slots=True)
class SalaryCurve:
    """Market fantasy points as a function of DK salary, fitted on players with props.

    ``fp = a + b * (salary / 1000)``; ``shares`` holds each primary position's average
    split of fantasy points across stats, used to turn a filled total back into stat
    means.
    """

    a: float
    b: float
    r2: float
    n: int
    shares: dict[str, dict[str, float]] = field(default_factory=dict)

    def fp(self, salary: np.ndarray) -> np.ndarray:
        """Filled market fantasy points at these salaries (floored at 4)."""
        return np.maximum(self.a + self.b * np.asarray(salary) / 1000.0, 4.0)


class SlatePool:
    """DK Classic player pool priced from the props market.

    Steps: parse DK salaries; price players with props history from their own
    recency-weighted lines; adjust for tonight's opponent and implied team total;
    fill everyone else from a salary curve fitted on the props-priced players; hand the
    stat lines of props players ruled out after their team's latest game to active
    teammates.

    Args:
        config: Run settings.
        lines: Market lines for the slate's games.

    Example:
        >>> pool = SlatePool(cfg, SLATE_2026_11_04).build()
        >>> pool.players.sort_values("mean_fp", ascending=False).head(10)
    """

    def __init__(self, config: SimConfig, lines: tuple[GameLine, ...]) -> None:
        self._cfg = config
        self._lines = {g.key: g for g in lines}
        self._history = PropHistory(config.props_path, config.dispersion)
        self._box = BoxHistory(config.boxscores_path, config.box.half_life_games) if config.boxscores_path is not None else None
        self._blend: dict[str, float] = {}
        self._players: pd.DataFrame | None = None
        self._curve: SalaryCurve | None = None
        self._vacated: pd.DataFrame | None = None
        self._format = "classic"

    @property
    def contest_format(self) -> str:
        """``"showdown"`` when the salary file lists Captain rows, else ``"classic"`` (set by :meth:`build`)."""
        return self._format

    @property
    def history(self) -> PropHistory:
        """The props history behind the market means."""
        return self._history

    @property
    def players(self) -> pd.DataFrame:
        """Active, priced players (call :meth:`build` first)."""
        if self._players is None:
            raise RuntimeError("call build() first")
        return self._players

    @property
    def curve(self) -> SalaryCurve:
        """Fitted salary curve."""
        if self._curve is None:
            raise RuntimeError("call build() first")
        return self._curve

    @property
    def vacated(self) -> pd.DataFrame:
        """Props players ruled out whose stat lines were redistributed."""
        return self._vacated if self._vacated is not None else pd.DataFrame()

    @property
    def box_raw(self) -> pd.DataFrame | None:
        """All box-score rows (every season passed), for the volatility fit."""
        return self._box.raw if self._box is not None else None

    @property
    def blend(self) -> dict[str, float]:
        """Fitted weights of the no-props price on salary curve and box-score lines (empty without box scores)."""
        return self._blend

    @property
    def lines(self) -> dict[str, GameLine]:
        """Game lines by ``AWAY@HOME``."""
        return self._lines

    def _load_salaries(self, path: Path) -> pd.DataFrame:
        try:
            dk = pd.read_csv(path, encoding="utf-8-sig")
        except (OSError, pd.errors.ParserError) as exc:
            logger.error(f"could not read salaries {path}: {exc}")
            raise
        if is_showdown(dk):
            self._format = "showdown"
            dk = split_showdown(dk)
            logger.info(f"showdown salary file detected ({dk['Game Info'].str.split(' ').str[0].iloc[0]}): {len(dk)} players, each with a Captain copy")
        game = dk["Game Info"].str.split(" ").str[0]
        dk = dk.assign(
            key=dk["Name"].map(normalize_name),
            team=dk["TeamAbbrev"],
            game=game,
            opp=[g.replace(t, "").replace("@", "") for g, t in zip(game, dk["TeamAbbrev"])],
            slots=dk["Roster Position"].str.split("/"),
            primary=dk["Position"].str.split("/").str[0],
            status=dk["Status"].fillna(""),
        )
        unknown = sorted(set(dk["game"]) - set(self._lines))
        if unknown:
            logger.warning(f"no game line for {unknown}; using a pick'em with the league total")
            for g in unknown:
                away, home = g.split("@")
                self._lines[g] = GameLine(away, home, 0.0, None, "missing")
        return dk

    def _tonight_multiplier(self, frame: pd.DataFrame, stat: str) -> np.ndarray:
        eff = self._history.opponent_effects(self._cfg.opp_shrink_games).set_index(["stat", "opp"])["effect"]
        opp = np.array([np.exp(eff.get((stat, o), 0.0)) for o in frame["opp"]])
        if stat not in ("pts", "fg3", "ast"):
            return opp
        env = []
        for g, t in zip(frame["game"], frame["team"]):
            line = self._lines[g]
            implied = line.implied_points(t, self._cfg.league_total)
            env.append((implied / (self._cfg.league_total / 2.0)) ** self._cfg.total_exponent if line.total is not None else 1.0)
        return opp * np.array(env)

    def _price_props_players(self, dk: pd.DataFrame) -> pd.DataFrame:
        est = self._history.player_estimates(self._cfg.half_life_games, self._cfg.opp_shrink_games)
        wide = est.pivot_table(index=["key", "team"], columns="stat", values="base_mu").reset_index()
        n = est.groupby(["key", "team"])["n_games"].max().rename("n_prop_games").reset_index()
        last = est.groupby(["key", "team"])["last_date"].max().rename("last_prop_date").reset_index()
        wide = wide.merge(n, on=["key", "team"]).merge(last, on=["key", "team"])
        return dk.merge(wide, on=["key", "team"], how="left")

    def _fill_missing_props_stats(self, df: pd.DataFrame, has: pd.Series) -> pd.DataFrame:
        ratios = {s: df.loc[has & df[s].notna()].groupby("primary").apply(lambda g, s=s: float((g[s] / g["pts"]).median()), include_groups=False) for s in SHARE_STATS if s != "pts"}
        for s, r in ratios.items():
            miss = has & df[s].isna()
            df.loc[miss, s] = df.loc[miss, "pts"] * df.loc[miss, "primary"].map(r).fillna(float(r.median())) * 0.5
        return df

    def _fit_curve(self, priced: pd.DataFrame) -> SalaryCurve:
        x, y = priced["Salary"].to_numpy() / 1000.0, priced["mean_fp_linear"].to_numpy()
        b, a = np.polyfit(x, y, 1)
        r2 = 1.0 - float(((y - (a + b * x)) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        contrib = priced.assign(**{s: priced[s] * DK_WEIGHTS[s] for s in SHARE_STATS})
        tot = contrib[list(SHARE_STATS)].sum(axis=1)
        shares = {pos: {s: float((g[s] / tot.loc[g.index]).mean()) for s in SHARE_STATS} for pos, g in contrib.groupby("primary")}
        logger.info(f"salary curve on {len(priced)} props players: fp = {a:.2f} + {b:.2f} * salary_k (R^2 {r2:.2f})")
        return SalaryCurve(float(a), float(b), r2, len(priced), shares)

    def _fill_stats(self, df: pd.DataFrame, curve: SalaryCurve) -> pd.DataFrame:
        fp = curve.fp(df["Salary"].to_numpy())
        out = pd.DataFrame(index=df.index)
        for s in SHARE_STATS:
            share = df["primary"].map(lambda p, s=s: curve.shares.get(p, curve.shares.get("SF", {})).get(s, 0.0)).to_numpy()
            out[s] = fp * share / DK_WEIGHTS[s]
        out["tov"] = turnover_mean(out["pts"], out["ast"])
        scale = fp / linear_fp(out)
        for s in SHARE_STATS:
            out[s] = out[s] * scale
        return out

    def _props_weight(self, df: pd.DataFrame) -> np.ndarray:
        """Weight on a player's own props vs the salary curve.

        ``n / (n + prior_games) * stale_decay ** missed``: ``n`` is the number of games
        with lines and ``missed`` the number of later team game dates on which the
        player had no line. A player priced once, two weeks ago, leans on salary; one
        priced in each of his team's last six games keeps his own market. A player
        with a line for the slate's own date gets at least ``live_weight``: tonight's
        price is the market's current view, whatever came before it.
        """
        dates = self._history.frame.groupby("team")["date"].unique()
        n = df["n_prop_games"].fillna(0).to_numpy()
        missed = np.array([int((dates.get(t, np.array([], dtype="datetime64[ns]")) > d).sum()) if pd.notna(d) else 0 for t, d in zip(df["team"], df["last_prop_date"])])
        fc = self._cfg.fill
        w = n / (n + fc.prior_games) * fc.stale_decay**missed
        return np.where(self._line_today(df), np.maximum(w, fc.live_weight), w)

    @staticmethod
    def _line_today(df: pd.DataFrame) -> np.ndarray:
        """Whether each player has a props line dated the slate's own day."""
        slate_day = pd.to_datetime(df["Game Info"].str.split(" ").str[1], format="%m/%d/%Y")
        return (df["last_prop_date"] == slate_day).to_numpy()

    def _fresh_absences(self, df: pd.DataFrame) -> pd.DataFrame:
        """Players ruled out tonight who played their team's latest game.

        With box scores, anyone who logged ``box.min_vacated_minutes`` in the team's
        latest game; without, props players whose last line was on the team's latest
        props date. Their roles are not yet in teammates' older lines.
        """
        out = df[df["status"] == "OUT"]
        if self._box is not None:
            return out[out["b_played_last"].fillna(False).astype(bool) & (out["b_last_mp"].fillna(0) >= self._cfg.box.min_vacated_minutes)]
        team_last = self._history.team_last_dates()
        return out[out["last_prop_date"].notna() & (out["last_prop_date"] == out["team"].map(team_last))]

    def _redistribute(self, df: pd.DataFrame, fresh: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Share 80% of each fresh absence's stat lines across all his teammates, by their own lines.

        Every active teammate's share is worked out over the whole roster. Teammates
        priced from a line posted for tonight keep their line as it is, since it already
        knows who is out, so their share is simply not added again. The rest get only
        their own share, and no stat rises more than ``MAX_BOOST`` above where it started.

        Example:
            Two absences vacate 18 rebounds. A box-score-priced backup holding 5% of
            the team's rebounds gets 0.8 * 18 * 0.05 = 0.7 more, not all 14.4 that
            the players without fresh lines would otherwise split between them.
        """
        rate = 0.8
        start = df[list(SHARE_STATS)].copy()
        for _, row in fresh.iterrows():
            roster = (df["team"] == row["team"]) & df["in_pool"]
            gets = roster & ~df["live_line"]
            for s in SHARE_STATS:
                vac = row[s] if np.isfinite(row[s]) else 0.0
                total = df.loc[roster, s].sum()
                if total > 0:
                    df.loc[gets, s] = df.loc[gets, s] + rate * vac * df.loc[gets, s] / total
            logger.info(f"redistributed {row['Name']} ({row['team']}): shared over {int(roster.sum())} teammates, added to {int(gets.sum())} without a line tonight")
        for s in SHARE_STATS:
            df[s] = np.minimum(df[s], start[s] * (1.0 + MAX_BOOST))
        return df, fresh[["Name", "team", *SHARE_STATS]]

    def _attach_box(self, df: pd.DataFrame) -> pd.DataFrame:
        prof = self._box.profiles().rename(columns=lambda c: c if c in ("key", "team") else f"b_{c}")
        latest = self._box.frame.groupby("team")["date"].max()
        last_game = self._box.frame[self._box.frame["date"] == self._box.frame["team"].map(latest)]
        prof = prof.merge(last_game[["key", "team", "mp"]].rename(columns={"mp": "b_last_mp"}), on=["key", "team"], how="left")
        out = df.merge(prof, on=["key", "team"], how="left")
        logger.info(f"box scores matched {int(out['b_games'].notna().sum())} of {len(out)} DK players")
        return out

    def _box_features(self, df: pd.DataFrame, curve: SalaryCurve) -> np.ndarray:
        ok = (df["b_games"].fillna(0) >= self._cfg.box.min_games).to_numpy()
        box_fp = np.where(ok, df["b_fp"].fillna(0.0), 0.0)
        role = np.clip(df["b_recent_minutes"].fillna(0.0) / df["b_mp"].replace(0, np.nan).fillna(1.0), 0.0, 1.5)
        return np.column_stack([curve.fp(df["Salary"].to_numpy()), box_fp, box_fp * role, ok.astype(float)])

    def _fit_blend(self, df: pd.DataFrame, target: pd.Series, curve: SalaryCurve) -> np.ndarray:
        """Non-negative weights that best reproduce market fantasy points from salary and box scores.

        Fitted where the market is visible (players with a well-supported props
        price) and applied where it is not. Features: the salary curve, the
        recency-weighted box-score line, and that line scaled by the share of usual
        minutes played over the team's last three games (role changes, rest, minutes
        restrictions). The market is the target, so box scores only enter to the extent
        they reproduce it.
        """
        from scipy.optimize import nnls

        x = self._box_features(df, curve)
        rows = x[:, 3] > 0
        beta, _ = nnls(x[rows, :3], target.to_numpy()[rows])
        pred = x[rows, :3] @ beta
        y = target.to_numpy()[rows]
        r2 = 1.0 - float(((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        r2_curve = 1.0 - float(((y - x[rows, 0]) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        self._blend = {"salary": float(beta[0]), "box": float(beta[1]), "box_x_role": float(beta[2]), "r2": r2, "r2_salary_only": r2_curve, "n": int(rows.sum())}
        logger.info(f"no-props price = {beta[0]:.2f}*salary + {beta[1]:.2f}*box + {beta[2]:.2f}*box*role on {int(rows.sum())} props players (R^2 {r2:.2f} vs {r2_curve:.2f} salary only)")
        return beta

    def _box_fill_stats(self, df: pd.DataFrame, fs: pd.DataFrame, beta: np.ndarray, curve: SalaryCurve) -> pd.DataFrame:
        """Salary-fill stats replaced, for players with box scores, by the blended level in their own stat mix."""
        x = self._box_features(df, curve)
        ok = x[:, 3] > 0
        level = np.maximum(x[:, :3] @ beta, 2.0)
        scale = np.where(ok, level / df["b_fp"].where(df["b_fp"] > 0, np.nan).fillna(1.0), np.nan)
        out = fs.copy()
        for s in STATS:
            out.loc[ok, s] = (df.loc[ok, f"b_{s}"] * scale[ok]).to_numpy()
        return out

    def _in_rotation(self, df: pd.DataFrame) -> pd.Series:
        bc = self._cfg.box
        recent = df["b_recent_minutes"].fillna(0) >= bc.min_recent_minutes
        usual = (df["b_mp"].fillna(0) >= bc.min_usual_minutes) & (df["b_games"].fillna(0) >= bc.min_games)
        return pd.concat([recent, usual], axis=1).any(axis=1)

    def build(self) -> SlatePool:
        """Price the pool. Returns ``self`` for chaining."""
        dk = self._load_salaries(self._cfg.salaries_path)
        df = self._price_props_players(dk)
        if self._box is not None:
            df = self._attach_box(df)
        has = df[list(SHARE_STATS)].notna().any(axis=1)
        missing = df[list(SHARE_STATS)].isna() & has.to_numpy()[:, None]
        core = df[["pts", "reb", "ast"]].notna().all(axis=1)
        df = self._fill_missing_props_stats(df, core)
        df["mean_fp_linear"] = np.nan
        df.loc[core, "tov"] = turnover_mean(df.loc[core, "pts"], df.loc[core, "ast"])
        df.loc[core, "mean_fp_linear"] = linear_fp(df.loc[core])
        active = df["status"] != "OUT"
        self._curve = self._fit_curve(df[core & active])
        df["props_weight"] = np.where(has, self._props_weight(df), 0.0)
        df["live_line"] = self._line_today(df)
        fill = ~has
        fs = self._fill_stats(df, self._curve)
        if self._box is not None:
            clean = core & active & (df["props_weight"] >= 0.8)
            beta = self._fit_blend(df[clean], df.loc[clean, "mean_fp_linear"], self._curve)
            fs = self._box_fill_stats(df, fs, beta, self._curve)
        for s in SHARE_STATS:
            df.loc[missing[s], s] = fs.loc[missing[s], s] * (1.0 if self._box is not None else MISSING_LINE_FACTOR.get(s, 1.0))
        w = df["props_weight"].to_numpy()
        for s in SHARE_STATS:
            df[s] = w * df[s].fillna(0.0).to_numpy() + (1.0 - w) * fs[s].to_numpy()
        df["base_fp"] = linear_fp(df.assign(tov=turnover_mean(df["pts"], df["ast"])))
        for s in SHARE_STATS:
            df[s] = df[s] * self._tonight_multiplier(df, s)
        df["source"] = np.where(has, "props", "box_fill" if self._box is not None else "salary_fill")
        if self._box is not None:
            df.loc[fill & df["b_games"].isna(), "source"] = "salary_fill"
            excluded = fill & ~self._in_rotation(df)
        else:
            excluded = fill & any_excluded(df, self._cfg)
        df["in_pool"] = active & ~excluded
        df, self._vacated = self._redistribute(df, self._fresh_absences(df))
        df["tov"] = self._turnovers(df)
        df["mean_fp_linear"] = linear_fp(df)
        keep = df["in_pool"] & (df["source"] == "props") if self._cfg.fill.props_only else df["in_pool"]
        if self._cfg.fill.props_only:
            logger.info(f"props only: dropped {int((df['in_pool'] & ~keep).sum())} fill players from the pool")
        if self._cfg.fill.require_line:
            live = keep & df["live_line"]
            if live.sum() < 8:
                raise ValueError(f"--require-line: only {int(live.sum())} players have a line dated the slate's day; run fetch_props.py for tonight first")
            gone = df.loc[keep & ~live].sort_values("Salary", ascending=False)
            logger.info(f"require line: dropped {len(gone)} players without a line today: " + ", ".join(f"{n} ({s})" for n, s in zip(gone["Name"], gone["Salary"])))
            keep = live
        players = df[keep].reset_index(drop=True)
        logger.info(f"pool: {len(players)} players ({players['source'].value_counts().to_dict()})")
        self._players = players
        return self

    def _turnovers(self, df: pd.DataFrame) -> np.ndarray:
        """Formula turnovers, or the player's own box-score rate scaled to tonight's points and assists."""
        formula = np.asarray(turnover_mean(df["pts"], df["ast"]))
        if self._box is None:
            return formula
        ok = (df["b_games"].fillna(0) >= self._cfg.box.min_games).to_numpy()
        base = (df["b_pts"] + df["b_ast"]).where(lambda x: x > 0, np.nan)
        own = (df["b_tov"] * (df["pts"] + df["ast"]) / base).to_numpy()
        return np.where(ok & np.isfinite(own), 0.5 * own + 0.5 * formula, formula)


def any_excluded(df: pd.DataFrame, cfg: SimConfig) -> pd.Series:
    """Fill players kept out of the pool: below the fill salary floor, or no DK games this season."""
    low = df["Salary"] < cfg.fill.min_salary
    zero = (df["AvgPointsPerGame"].fillna(0) <= 0) & cfg.fill.drop_zero_avg
    return pd.concat([low, zero], axis=1).any(axis=1)
