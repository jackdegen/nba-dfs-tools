from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

from nba_sim.config import PROP_STAT_MAP, TEAM_ALIASES, DispersionConfig

logger = logging.getLogger(__name__)


NAME_ALIASES: dict[str, str] = {"gg jackson": "gregory jackson", "herb jones": "herbert jones", "alex sarr": "alexandre sarr"}


def normalize_name(name: str) -> str:
    """Lower-case ASCII key for matching names across sources ("Luka Dončić Jr." -> "luka doncic").

    Known nicknames map to DK's spelling through :data:`NAME_ALIASES`.
    """
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", s)
    key = " ".join(re.sub(r"[^a-z ]", "", s).split())
    return NAME_ALIASES.get(key, key)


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


def nb_sf(threshold: np.ndarray, mean: np.ndarray, size: float) -> np.ndarray:
    """``P(X >= threshold)`` for a negative binomial with the given mean and size."""
    return stats.nbinom.sf(np.asarray(threshold) - 1, size, size / (size + np.asarray(mean)))


def mean_from_line(line: float, p_over: float, size: float) -> float:
    """Market mean of a count stat from its line and no-vig over probability.

    The over on line ``L`` wins when ``X >= floor(L) + 1``. The mean is the value at
    which a negative binomial of the stat's fitted size puts exactly ``p_over`` there.

    Example:
        Points 14.5 at a 50% over with size 8 implies a mean near 15.2: the median is
        14.5, and the right skew lifts the mean above it.
    """
    k = np.floor(line) + 1.0
    p = float(np.clip(p_over, 1e-4, 1 - 1e-4))
    try:
        return float(optimize.brentq(lambda m: nb_sf(k, m, size) - p, 1e-4, 250.0))
    except ValueError:
        logger.warning(f"no mean for line {line} at p_over {p_over:.3f}; using the line")
        return float(max(line, 0.05))


@dataclass(slots=True)
class DispersionFit:
    """Log-likelihood of realized results by candidate size, for one stat."""

    stat: str
    sizes: np.ndarray
    loglik: np.ndarray

    @property
    def best(self) -> float:
        """Maximum-likelihood size."""
        return float(self.sizes[int(np.argmax(self.loglik))])


class PropHistory:
    """Season props with closing prices and results, turned into market means.

    Args:
        path: CSV with ``name, team, opp, date, stat, value, moneyline_over,
            moneyline_under, result``.
        dispersion: Negative-binomial sizes per stat.

    Example:
        >>> hist = PropHistory(Path("props.csv"), DispersionConfig())
        >>> hist.frame[["name", "stat", "value", "p_over", "mu"]].head()
    """

    def __init__(self, path: Path, dispersion: DispersionConfig) -> None:
        self._dispersion = dispersion
        self._frame = self._load(path)

    @property
    def frame(self) -> pd.DataFrame:
        """One row per prop, with ``p_over`` (no vig) and ``mu`` (market mean)."""
        return self._frame

    def _load(self, path: Path) -> pd.DataFrame:
        try:
            raw = pd.read_csv(path)
        except (OSError, pd.errors.ParserError) as exc:
            logger.error(f"could not read props {path}: {exc}")
            raise
        df = raw.assign(
            stat=raw["stat"].map(PROP_STAT_MAP),
            team=raw["team"].replace(TEAM_ALIASES),
            opp=raw["opp"].replace(TEAM_ALIASES),
            date=pd.to_datetime(raw["date"]),
            key=raw["name"].map(normalize_name),
        ).dropna(subset=["stat", "value", "moneyline_over", "moneyline_under"])
        po, pu = american_to_prob(df["moneyline_over"]), american_to_prob(df["moneyline_under"])
        df["p_over"] = [devig_power_pair(a, b) for a, b in zip(po, pu)]
        sizes = df["stat"].map(self._dispersion.model_dump())
        df["mu"] = [mean_from_line(v, p, s) for v, p, s in zip(df["value"], df["p_over"], sizes)]
        logger.info(f"props: {len(df)} lines, {df['key'].nunique()} players, {df['date'].dt.date.nunique()} dates")
        return df.reset_index(drop=True)

    def calibration(self) -> pd.DataFrame:
        """Market no-vig over probability vs realized hit rate, by probability bucket and stat."""
        d = self._frame.dropna(subset=["result"]).assign(hit=lambda x: (x["result"] > x["value"]).astype(float))
        d["bucket"] = pd.cut(d["p_over"], [0, 0.2, 0.35, 0.45, 0.55, 0.65, 0.8, 1.0])
        by_bucket = d.groupby("bucket", observed=True).agg(n=("hit", "size"), market=("p_over", "mean"), realized=("hit", "mean"))
        by_stat = d.groupby("stat").agg(n=("hit", "size"), market=("p_over", "mean"), realized=("hit", "mean"), mean_mu=("mu", "mean"), mean_result=("result", "mean"))
        return pd.concat({"bucket": by_bucket, "stat": by_stat})

    def fit_dispersion(self, stat: str, sizes: tuple[float, ...] = (2, 3, 5, 8, 12, 20, 40, 100, 1000)) -> DispersionFit:
        """Profile likelihood of the negative-binomial size for one stat.

        For each candidate size the mean of every prop is re-solved from its line and
        price, and realized results are scored. The best size is the one under which the
        market's own lines best explain what happened.
        """
        d = self._frame[(self._frame["stat"] == stat) & self._frame["result"].notna()]
        ll = []
        for r in sizes:
            mus = np.array([mean_from_line(v, p, r) for v, p in zip(d["value"], d["p_over"])])
            ll.append(float(stats.nbinom.logpmf(d["result"].astype(int), r, r / (r + mus)).sum()))
        return DispersionFit(stat, np.array(sizes, dtype=float), np.array(ll))

    def normal_scores(self, seed: int = 0) -> pd.DataFrame:
        """Randomized-PIT normal score of each result under its market distribution.

        A result ``x`` under a discrete CDF ``F`` maps to ``u ~ U(F(x-1), F(x))`` and
        then ``z = Φ⁻¹(u)``. If the market is calibrated these are standard normal, and
        their correlations measure dependence net of what the lines already knew.
        """
        d = self._frame[self._frame["result"].notna()].copy()
        rng = np.random.default_rng(seed)
        size = d["stat"].map(self._dispersion.model_dump()).to_numpy()
        x = d["result"].astype(int).to_numpy()
        p = size / (size + d["mu"].to_numpy())
        lo, hi = stats.nbinom.cdf(x - 1, size, p), stats.nbinom.cdf(x, size, p)
        d["z"] = stats.norm.ppf(np.clip(lo + rng.uniform(size=len(d)) * (hi - lo), 1e-6, 1 - 1e-6))
        return d

    def dependence(self, seed: int = 0) -> dict[str, pd.DataFrame | float]:
        """Within-player, teammate and opponent correlations of result normal scores."""
        z = self.normal_scores(seed)
        wide = z.pivot_table(index=["key", "team", "opp", "date"], columns="stat", values="z").reset_index()
        stat_cols = [c for c in ("pts", "reb", "ast", "fg3", "stl", "blk") if c in wide.columns]
        mates = wide.merge(wide, on=["team", "date"]).query("key_x < key_y")
        opps = wide.merge(wide, left_on=["team", "date"], right_on=["opp", "date"])
        out: dict[str, pd.DataFrame | float] = {"within_player": wide[stat_cols].corr()}
        for s in stat_cols:
            out[f"teammate_{s}"] = float(mates[[f"{s}_x", f"{s}_y"]].corr().iloc[0, 1])
            out[f"opponent_{s}"] = float(opps[[f"{s}_x", f"{s}_y"]].corr().iloc[0, 1])
        out["n_player_games"] = float(len(wide))
        out["n_teammate_pairs"] = float(len(mates))
        return out

    def opponent_effects(self, shrink_games: float) -> pd.DataFrame:
        """Shrunk log-mean shift the market applies against each opponent, per stat.

        Each line's log mean is demeaned within player and stat; the average by
        opponent is then shrunk by ``n / (n + shrink_games)``. A value of -0.04 for
        points against OKC means the market sets opponents' points lines about 4% lower.
        """
        d = self._frame.assign(lmu=np.log(self._frame["mu"]))
        d["dm"] = d["lmu"] - d.groupby(["key", "stat"])["lmu"].transform("mean")
        g = d.groupby(["stat", "opp"])["dm"].agg(["mean", "count"])
        g["effect"] = g["mean"] * g["count"] / (g["count"] + shrink_games)
        return g.reset_index()

    def player_estimates(self, half_life_games: float, shrink_games: float) -> pd.DataFrame:
        """Recency-weighted, opponent-neutral market mean per player and stat.

        Each past line is first stripped of its opponent effect, then the log means are
        averaged with weights ``0.5 ** (games_ago / half_life_games)`` so a role change
        shows up within a few games.

        Returns:
            Columns ``key, name, team, stat, base_mu, n_games, last_date``.
        """
        eff = self.opponent_effects(shrink_games).set_index(["stat", "opp"])["effect"]
        d = self._frame.copy()
        d["adj"] = np.log(d["mu"]) - [eff.get((s, o), 0.0) for s, o in zip(d["stat"], d["opp"])]
        d = d.sort_values("date")
        d["ago"] = d.groupby(["key", "stat"])["date"].rank(ascending=False, method="first") - 1
        d["w"] = 0.5 ** (d["ago"] / half_life_games)
        agg = d.groupby(["key", "stat"]).apply(
            lambda g: pd.Series({"base_mu": float(np.exp((g["adj"] * g["w"]).sum() / g["w"].sum())), "n_games": len(g), "last_date": g["date"].max(), "name": g["name"].iloc[-1], "team": g["team"].iloc[-1]}),
            include_groups=False,
        )
        return self._carry_role_change(agg.reset_index(), d)

    @staticmethod
    def _carry_role_change(est: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
        """Rescale stats whose latest line is older than the player's latest lines.

        Scraped or partial boards often post only points for a player on a given night.
        His rebounds and assists would otherwise keep the level of an older line set when
        his role was different. The fix: compare the stats he has on both dates and move
        the stale ones by the same (geometric mean) ratio, clipped to [0.3, 3].

        Example:
            11/02: points 13.5, rebounds 4.5, assists 4.5 (starting). 11/04: points 7.5
            only. Points fell to about 0.55x, so rebounds and assists drop to about 2.5
            each instead of staying at 4.5.
        """
        latest = est.groupby("key")["last_date"].transform("max")
        stale = est[est["last_date"] < latest]
        if stale.empty:
            return est
        mu = d.groupby(["key", "date", "stat"])["adj"].mean()
        factors = []
        for _, row in stale.iterrows():
            key, then, now = row["key"], row["last_date"], latest.loc[row.name]
            try:
                a, b = mu.loc[(key, now)], mu.loc[(key, then)]
            except KeyError:
                factors.append(1.0)
                continue
            common = a.index.intersection(b.index)
            factors.append(float(np.clip(np.exp((a[common] - b[common]).mean()), 0.3, 3.0)) if len(common) else 1.0)
        est.loc[stale.index, "base_mu"] = est.loc[stale.index, "base_mu"].to_numpy() * np.array(factors)
        moved = int((np.abs(np.log(factors)) > 0.1).sum())
        logger.info(f"rescaled {moved} stale stat lines by their player's latest role change")
        return est

    def team_last_dates(self) -> pd.Series:
        """Most recent props date per team (a proxy for the team's latest game)."""
        return self._frame.groupby("team")["date"].max()
