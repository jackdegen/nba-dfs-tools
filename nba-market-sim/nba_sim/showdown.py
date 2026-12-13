from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from nba_sim.optimizer import OptimalSet, PoolArrays

logger = logging.getLogger(__name__)

SHOWDOWN_SLOTS: tuple[str, ...] = ("CPT", "UTIL1", "UTIL2", "UTIL3", "UTIL4", "UTIL5")
DK_SHOWDOWN_HEADER: tuple[str, ...] = ("CPT", "UTIL", "UTIL", "UTIL", "UTIL", "UTIL")


@dataclass(frozen=True, slots=True)
class ShowdownRules:
    """DraftKings NBA Showdown Captain Mode roster rules.

    Attributes:
        salary_cap: Total salary allowed (Captain counted at his Captain salary).
        n_util: UTIL slots besides the Captain.
        cpt_mult: Captain points multiplier (his salary multiplier is read from the file).
        max_per_team: Most players from one team, so both teams are used.

    Example:
        ``ShowdownRules()`` is 1 Captain at 1.5x plus 5 UTIL under $50,000, with at
        least one player from each team.
    """

    salary_cap: int = 50_000
    n_util: int = 5
    cpt_mult: float = 1.5
    max_per_team: int = 5


def is_showdown(dk: pd.DataFrame) -> bool:
    """Whether a DraftKings salary file is a Showdown slate (it lists ``CPT`` roster rows)."""
    return bool(dk["Roster Position"].astype(str).str.upper().eq("CPT").any())


def split_showdown(dk: pd.DataFrame) -> pd.DataFrame:
    """UTIL rows of a Showdown salary file, each carrying its Captain row's ID and salary.

    DraftKings lists every Showdown player twice: once as ``CPT`` (1.5x salary, its own
    ID) and once as ``UTIL``. The simulation works on players, so the UTIL rows form
    the pool and the Captain ID and salary ride along as ``cpt_id`` and ``cpt_salary``.

    Example:
        Rows ``Wembanyama CPT 17550 id=1`` and ``Wembanyama UTIL 11700 id=2`` become one
        row with ``ID=2, Salary=11700, cpt_id=1, cpt_salary=17550``.
    """
    rp = dk["Roster Position"].astype(str).str.upper()
    util = dk[rp != "CPT"].copy()
    cpt = dk[rp == "CPT"][["Name", "TeamAbbrev", "ID", "Salary"]].rename(columns={"ID": "cpt_id", "Salary": "cpt_salary"})
    out = util.merge(cpt, on=["Name", "TeamAbbrev"], how="left")
    missing = out["cpt_id"].isna()
    if missing.any():
        logger.warning(f"showdown: no Captain row for {', '.join(out.loc[missing, 'Name'])}; priced at 1.5x UTIL")
        out.loc[missing, "cpt_salary"] = out.loc[missing, "Salary"] * 1.5
        out.loc[missing, "cpt_id"] = -1
    out["cpt_id"] = out["cpt_id"].astype(np.int64)
    out["cpt_salary"] = out["cpt_salary"].astype(float)
    out["Roster Position"] = "UTIL"
    return out.reset_index(drop=True)


def expand(fp: np.ndarray, cpt_mult: float = 1.5) -> np.ndarray:
    """Draws over UTIL then Captain copies: ``[fp, cpt_mult * fp]``, shape ``(draws, 2 * players)``.

    Every Showdown lineup is a set of columns of this matrix (five UTIL columns and one
    Captain column), so its score is a plain column sum and all of the contest,
    payout and audit code that works on Classic lineups works unchanged.

    Example:
        A player with 40 points in a draw is worth 40 in column ``i`` and 60 in column
        ``n_players + i``.
    """
    fp = np.asarray(fp)
    return np.concatenate([fp, cpt_mult * fp], axis=-1)


def base_index(n_players: int) -> np.ndarray:
    """Player behind each expanded column (UTIL copies first, then Captain copies)."""
    return np.r_[np.arange(n_players), np.arange(n_players)]


def expanded_players(players: pd.DataFrame) -> pd.DataFrame:
    """Pool rows doubled into UTIL and Captain copies, with each copy's DK ID, salary and slot."""
    util = players.assign(slot="UTIL", **{"Roster Position": "UTIL"})
    cpt = players.assign(slot="CPT", **{"Roster Position": "CPT", "Salary": players["cpt_salary"], "ID": players["cpt_id"]})
    return pd.concat([util, cpt], ignore_index=True)


def showdown_arrays(players: pd.DataFrame, rules: ShowdownRules) -> PoolArrays:
    """Salary, team code, slot eligibility and player index for every expanded column.

    ``game`` holds the team code, so the swap search's "lineup must span two games"
    check becomes "lineup must use both teams". Eligibility has one column for the
    Captain slot and one per UTIL slot: Captain copies fit only the first, UTIL copies
    only the rest, so a swap can never leave a lineup with zero or two Captains.
    """
    n = len(players)
    team = pd.factorize(players["team"])[0]
    salary = np.r_[players["Salary"].to_numpy(dtype=float), players["cpt_salary"].to_numpy(dtype=float)]
    elig = np.zeros((2 * n, 1 + rules.n_util), dtype=bool)
    elig[:n, 1:] = True
    elig[n:, 0] = True
    return PoolArrays(salary, np.r_[team, team], elig, base_index(n))


def solve_showdown(score: np.ndarray, salary: np.ndarray, cpt_salary: np.ndarray, team: np.ndarray, rules: ShowdownRules) -> tuple[int, ...]:
    """Highest-scoring legal Showdown lineup for one draw, as expanded column indices (sorted).

    Binaries ``u_i`` (player ``i`` at UTIL) and ``c_i`` (player ``i`` at Captain):
    exactly ``n_util`` UTIL and one Captain, ``u_i + c_i <= 1``, salary (Captain at his
    Captain salary) under the cap, and at most ``max_per_team`` from either team. The
    objective is ``score_i * u_i + cpt_mult * score_i * c_i``. A Showdown pool is small
    (20 to 30 players), so the MILP is solved whole, without pruning.

    Returns:
        ``i`` for a UTIL pick and ``n_players + i`` for the Captain, or ``()`` if no
        lineup is feasible.
    """
    n = len(score)
    obj = -np.r_[score, rules.cpt_mult * score]
    rows: list[np.ndarray] = [np.r_[np.ones(n), np.zeros(n)], np.r_[np.zeros(n), np.ones(n)], np.r_[salary, cpt_salary]]
    lo: list[float] = [float(rules.n_util), 1.0, 0.0]
    hi: list[float] = [float(rules.n_util), 1.0, float(rules.salary_cap)]
    for t in np.unique(team):
        m = (team == t).astype(float)
        rows.append(np.r_[m, m])
        lo.append(0.0)
        hi.append(float(rules.max_per_team))
    once = np.hstack([np.eye(n), np.eye(n)])
    a = np.vstack([np.vstack(rows), once])
    lo_all = np.r_[lo, np.zeros(n)]
    hi_all = np.r_[hi, np.ones(n)]
    res = milp(obj, constraints=LinearConstraint(a, lo_all, hi_all), integrality=np.ones(2 * n), bounds=Bounds(0, 1), options={"disp": False})
    if res.x is None:
        logger.error(f"no feasible showdown lineup: {res.message}")
        return ()
    return tuple(sorted(int(p) for p in np.flatnonzero(res.x > 0.5)))


def _solve_block(args: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, ShowdownRules]) -> list[tuple[int, ...]]:
    scores, salary, cpt_salary, team, rules = args
    return [solve_showdown(row, salary, cpt_salary, team, rules) for row in scores]


class ShowdownOptimizer:
    """Solve the optimal DK Showdown lineup in many simulated draws.

    Same interface as :class:`nba_sim.optimizer.ClassicOptimizer`: ``run`` takes player
    scores (draws x players) and returns an :class:`OptimalSet`. Its lineups index the
    expanded columns (``i`` UTIL, ``n_players + i`` Captain), so score them on
    ``expand(fp)``; ``OptimalSet.players`` holds the matching expanded rows.

    Args:
        players: Pool rows with ``cpt_salary`` and ``cpt_id``, in the column order of ``fp``.
        rules: Roster rules.
        workers: Processes to use.

    Example:
        >>> opt = ShowdownOptimizer(res.players, ShowdownRules(), workers=2)
        >>> optimal = opt.run(res.fp[:3000])
        >>> optimal.player_rates().head(10)
    """

    def __init__(self, players: pd.DataFrame, rules: ShowdownRules, workers: int = 2) -> None:
        self._players = players.reset_index(drop=True)
        self._expanded = expanded_players(self._players)
        self._salary = self._players["Salary"].to_numpy(dtype=float)
        self._cpt_salary = self._players["cpt_salary"].to_numpy(dtype=float)
        self._team = pd.factorize(self._players["team"])[0]
        self._rules = rules
        self._workers = workers

    @property
    def expanded(self) -> pd.DataFrame:
        """UTIL then Captain rows, indexed as the lineups."""
        return self._expanded

    def run(self, fp: np.ndarray, block: int = 200) -> OptimalSet:
        """Optimal lineup in each row of ``fp`` (player scores, not expanded)."""
        blocks = [(fp[i : i + block], self._salary, self._cpt_salary, self._team, self._rules) for i in range(0, len(fp), block)]
        lineups: list[tuple[int, ...]] = []
        try:
            with ProcessPoolExecutor(max_workers=self._workers) as ex:
                for i, part in enumerate(ex.map(_solve_block, blocks)):
                    lineups.extend(part)
                    if (i + 1) % 5 == 0:
                        logger.info(f"optimized {len(lineups)}/{len(fp)} draws")
        except (OSError, RuntimeError) as exc:
            logger.warning(f"process pool failed ({exc}); solving serially")
            lineups = [lu for b in blocks for lu in _solve_block(b)]
        return OptimalSet([lu for lu in lineups if lu], self._expanded)


def captain_rates(lineups: list[tuple[int, ...]], n_players: int) -> tuple[np.ndarray, np.ndarray]:
    """Share of lineups holding each player at all, and as Captain.

    Example:
        Lineups ``(0, 1, 2, 3, 4, 10)`` and ``(0, 2, 3, 4, 5, 11)`` with 6 players:
        player 0 is in both (rate 1.0) and never Captain; player 4 is Captain in the
        first (index 10) and UTIL in the second, so rate 1.0 and Captain rate 0.5.
    """
    total = np.zeros(n_players)
    cpt = np.zeros(n_players)
    for lu in lineups:
        for p in lu:
            total[p % n_players] += 1
            if p >= n_players:
                cpt[p - n_players] += 1
    n = max(len(lineups), 1)
    return total / n, cpt / n


def slot_order(lineup: tuple[int, ...], n_players: int, salary: np.ndarray) -> list[int]:
    """Captain column first, then UTIL columns by salary, highest first."""
    cpt = [p for p in lineup if p >= n_players]
    util = sorted((p for p in lineup if p < n_players), key=lambda p: -salary[p])
    return [*cpt, *util]


def enumerate_lineups(players: pd.DataFrame, rules: ShowdownRules, max_lineups: int = 30_000_000) -> np.ndarray:
    """Every legal Showdown lineup, as rows of sorted expanded column indices (Captain last).

    A Showdown pool is small enough to list every roster: with 22 players there are
    22 Captains x C(21, 5) UTIL sets, about 450,000 before the salary cap and the
    both-teams rule remove the rest. For each Captain the UTIL sets that exclude him,
    fit the remaining salary and use both teams are kept with one vectorized mask.

    Args:
        players: Pool rows with ``Salary``, ``cpt_salary`` and ``team``.
        rules: Roster rules.
        max_lineups: Skip enumeration (return an empty array) when the raw count would
            exceed this, to bound memory on unusually large pools.

    Returns:
        ``(n_lineups, n_util + 1)`` int32 array; UTIL columns are ``i``, the Captain is
        ``n_players + i``.
    """
    from itertools import combinations
    from math import comb

    n = len(players)
    if n * comb(max(n - 1, 0), rules.n_util) > max_lineups:
        logger.warning(f"showdown: {n} players would give over {max_lineups:,} lineups; skipping enumeration")
        return np.empty((0, rules.n_util + 1), dtype=np.int32)
    sal = players["Salary"].to_numpy(dtype=float)
    cpt_sal = players["cpt_salary"].to_numpy(dtype=float)
    team = pd.factorize(players["team"])[0]
    util = np.array(list(combinations(range(n), rules.n_util)), dtype=np.int32)
    util_sal = sal[util].sum(axis=1)
    util_team = team[util]
    one_team = (util_team == util_team[:, :1]).all(axis=1)
    parts = []
    for c in range(n):
        ok = ~(util == c).any(axis=1) & (util_sal + cpt_sal[c] <= rules.salary_cap) & ~(one_team & (util_team[:, 0] == team[c]))
        if ok.any():
            parts.append(np.hstack([util[ok], np.full((int(ok.sum()), 1), n + c, dtype=np.int32)]))
    out = np.vstack(parts) if parts else np.empty((0, rules.n_util + 1), dtype=np.int32)
    logger.info(f"showdown: {len(out):,} legal lineups")
    return out


def promising_lineups(lineups: np.ndarray, fp: np.ndarray, k: int, upside: float = 2.0, per_player: int = 300, core_players: int = 8, chunk: int = 500_000) -> list[tuple[int, ...]]:
    """The ``k`` enumerated lineups with the highest mean and the ``k`` with the highest upside.

    The per-draw optimizer only proposes lineups that were the single best in some draw,
    which in Showdown is a few hundred distinct rosters, too narrow a pool for a
    portfolio of 20+ entries under exposure caps. Listing every roster and keeping the
    best by mean (steady builds) and by ``mean + upside * sd`` (builds whose players rise
    together: same-team stacks, a Captain with his teammates) fills the pool with
    strong alternatives; the contest screen then ranks them against the field.

    The mean and spread come from the draws: a lineup's variance is the sum of the
    covariance entries over its columns, so correlation between players (Captain and
    teammates, game script) is included.

    Both lists favor rosters built on the same few stars, so for every player the best
    ``per_player`` rosters without him (by mean and by upside) are added too, and the
    same for every pair of the ``core_players`` players most common in the top list.
    Exposure caps then have strong rosters to fall back on once a star, or two stars,
    reach their caps: with three stars in nearly every top roster, the last lineups of
    a capped portfolio must leave out one star and break up the pair of the other two.

    Example:
        With ``k=10_000`` up to 20,000 rosters come from the two lists (fewer when they
        overlap), plus at most ``2 * per_player`` per player from the exclusion lists.
    """
    if not len(lineups):
        return []
    mu = fp.mean(axis=0)
    cov = np.cov(fp, rowvar=False)
    mean = np.empty(len(lineups))
    sd = np.empty(len(lineups))
    for i in range(0, len(lineups), chunk):
        lu = lineups[i : i + chunk]
        mean[i : i + chunk] = mu[lu].sum(axis=1)
        sd[i : i + chunk] = np.sqrt(np.maximum(cov[lu[:, :, None], lu[:, None, :]].sum(axis=(1, 2)), 0.0))
    k = min(k, len(lineups))
    up = mean + upside * sd
    picks = [np.argpartition(-mean, k - 1)[:k], np.argpartition(-up, k - 1)[:k]]
    n_players = fp.shape[1] // 2
    player = lineups % n_players
    has = np.zeros((len(lineups), n_players), dtype=bool)
    np.put_along_axis(has, player, True, axis=1)
    core = np.argsort(-has[picks[0]].mean(axis=0))[:core_players]
    groups = [(p,) for p in range(n_players)] + [(p, q) for i, p in enumerate(core) for q in core[i + 1 :]]
    for g in groups:
        without = np.flatnonzero(~has[:, list(g)].any(axis=1))
        m = min(per_player, len(without))
        if m:
            picks += [without[np.argpartition(-mean[without], m - 1)[:m]], without[np.argpartition(-up[without], m - 1)[:m]]]
    keep = np.unique(np.concatenate(picks))
    return [tuple(int(x) for x in sorted(row)) for row in lineups[keep]]
