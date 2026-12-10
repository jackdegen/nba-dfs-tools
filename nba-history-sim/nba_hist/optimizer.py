from __future__ import annotations

import logging
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

logger = logging.getLogger(__name__)

CLASSIC_SLOTS: tuple[str, ...] = ("PG", "SG", "SF", "PF", "C", "G", "F", "UTIL")


@dataclass(frozen=True, slots=True)
class ClassicRules:
    """DraftKings NBA Classic roster rules, plus an optional limit on cheap players.

    Attributes:
        salary_cap: Total salary allowed.
        max_per_game: Most players from one game (forces at least two games).
        prune_top_k: Players kept per slot before solving (see :func:`prune`).
        max_cheap: Most players at or below ``cheap_salary`` in one lineup, enforced
            inside the solve (``None`` for no limit).
        cheap_salary: Salary at or below which a player counts as cheap.
    """

    salary_cap: int = 50_000
    max_per_game: int = 7
    prune_top_k: int = 14
    max_cheap: int | None = None
    cheap_salary: int = 4_500


@dataclass(frozen=True, slots=True)
class PoolArrays:
    """Pool data the optimizer needs, as plain arrays (cheap to send to workers)."""

    salary: np.ndarray
    game: np.ndarray
    eligible: np.ndarray


def pool_arrays(players: pd.DataFrame) -> PoolArrays:
    """Salary, game index and an ``(n_players, 8)`` slot-eligibility mask from DK roster positions."""
    elig = np.array([[slot in rp.split("/") for slot in CLASSIC_SLOTS] for rp in players["Roster Position"]], dtype=bool)
    game = players["game"].map({g: i for i, g in enumerate(sorted(players["game"].unique()))}).to_numpy()
    return PoolArrays(players["Salary"].to_numpy(dtype=float), game, elig)


def prune(score: np.ndarray, pool: PoolArrays, k: int, extra: bool = False) -> np.ndarray:
    """Players that could plausibly be in this draw's optimal lineup.

    For every slot, keep the ``k`` best eligible players by points and the ``k`` best
    by points per dollar. A player outside both lists for every slot he can fill is
    beaten on points and on value by many interchangeable options, so dropping him
    almost never changes the optimum while shrinking the MILP several-fold.
    """
    keep = np.zeros(len(score), dtype=bool)
    value = score / pool.salary
    kk = int(k * 1.5) if extra else k
    for j in range(len(CLASSIC_SLOTS)):
        idx = np.flatnonzero(pool.eligible[:, j])
        for metric in (score, value):
            keep[idx[np.argsort(-metric[idx])[:kk]]] = True
    return np.flatnonzero(keep)


def _hall_rows(eligible: np.ndarray) -> list[tuple[np.ndarray, int]]:
    """Slot-coverage rows that make a set of 8 players fillable into the 8 Classic slots.

    By Hall's theorem, 8 chosen players can fill the 8 slots exactly when every group
    of slots ``T`` has at least ``|T|`` chosen players eligible for one of them. UTIL
    takes anyone, so only groups of the other seven slots matter, and groups with the
    same set of eligible players keep only their largest size.

    Example:
        {PG, SG, G} gives "at least 3 chosen players are PG- or SG-eligible", the
        familiar three-guard rule; {C} gives "at least one center".
    """
    slots = [j for j, s in enumerate(CLASSIC_SLOTS) if s != "UTIL"]
    best: dict[bytes, int] = {}
    for r in range(1, len(slots) + 1):
        for group in combinations(slots, r):
            key = eligible[:, list(group)].any(axis=1).tobytes()
            best[key] = max(best.get(key, 0), r)
    return [(np.frombuffer(k, dtype=bool), v) for k, v in best.items()]


def solve_one(score: np.ndarray, pool: PoolArrays, rules: ClassicRules) -> tuple[int, ...]:
    """Highest-scoring legal Classic lineup for one draw (player indices, sorted).

    One binary per player: exactly 8 chosen, salary under the cap, no game supplying
    more than ``max_per_game`` (so at least two games are used), and the slot-coverage
    rows from ``_hall_rows`` that guarantee the 8 can be placed in PG/SG/SF/PF/C/G/F/UTIL.
    This gives the same optimum as assigning players to slots directly, with about a
    fifth of the variables, and solves several times faster. With ``max_cheap`` set,
    one more row caps the players at or below ``cheap_salary``, so the solver finds the
    best lineup that obeys the limit rather than one that is later thrown away.

    Example:
        With ``max_cheap=2`` and ``cheap_salary=5000``, a $12,200 star still fits if
        the solver can fill the rest with at most two $5,000-or-less players; when it
        can't, the star loses his slot to the best affordable alternative instead of
        every lineup containing him disappearing.
    """
    cand = prune(score, pool, rules.prune_top_k, extra=rules.max_cheap is not None)
    sal, game = pool.salary[cand], pool.game[cand]
    rows: list[np.ndarray] = [np.ones(len(cand)), sal]
    lo: list[float] = [8.0, 0.0]
    hi: list[float] = [8.0, float(rules.salary_cap)]
    for g in np.unique(game):
        rows.append((game == g).astype(float))
        lo.append(0.0)
        hi.append(float(rules.max_per_game))
    for mask, need in _hall_rows(pool.eligible[cand]):
        rows.append(mask.astype(float))
        lo.append(float(need))
        hi.append(np.inf)
    if rules.max_cheap is not None:
        rows.append((sal <= rules.cheap_salary).astype(float))
        lo.append(0.0)
        hi.append(float(rules.max_cheap))
    res = milp(-score[cand], constraints=LinearConstraint(np.vstack(rows), lo, hi), integrality=np.ones(len(cand)), bounds=Bounds(0, 1), options={"disp": False})
    if res.x is None:
        logger.error(f"no feasible lineup: {res.message}")
        return ()
    return tuple(sorted(int(p) for p in cand[np.flatnonzero(res.x > 0.5)]))


def _solve_block(args: tuple[np.ndarray, PoolArrays, ClassicRules]) -> list[tuple[int, ...]]:
    scores, pool, rules = args
    return [solve_one(row, pool, rules) for row in scores]


@dataclass(slots=True)
class OptimalSet:
    """Optimal lineup per draw and summaries.

    Attributes:
        lineups: One optimal lineup (player indices) per optimized draw.
        players: Pool rows, indexed as in the lineups.
    """

    lineups: list[tuple[int, ...]]
    players: pd.DataFrame

    @property
    def counts(self) -> Counter[tuple[int, ...]]:
        """How often each exact lineup was optimal."""
        return Counter(self.lineups)

    def player_rates(self) -> pd.DataFrame:
        """Share of optimized draws in which each player was in the optimal lineup."""
        n = len(self.lineups)
        hits = Counter(p for lu in self.lineups for p in lu)
        cols = [c for c in ("Name", "team", "Salary", "Roster Position", "status") if c in self.players.columns]
        out = self.players[cols].copy()
        out["optimal_rate"] = [hits.get(i, 0) / n for i in range(len(out))]
        return out.sort_values("optimal_rate", ascending=False)


class ClassicOptimizer:
    """Solve the optimal DK Classic lineup in many simulated draws.

    Args:
        players: Pool rows, in the column order of ``fp``.
        rules: Roster rules.
        workers: Processes to use.

    Example:
        >>> opt = ClassicOptimizer(res.players, ClassicRules(), workers=2)
        >>> optimal = opt.run(res.fp[:3000])
        >>> optimal.player_rates().head(20)
    """

    def __init__(self, players: pd.DataFrame, rules: ClassicRules, workers: int = 2) -> None:
        self._players = players.reset_index(drop=True)
        self._pool = pool_arrays(self._players)
        self._rules = rules
        self._workers = workers

    def run(self, fp: np.ndarray, block: int = 100) -> OptimalSet:
        """Optimal lineup in each row of ``fp``."""
        blocks = [(fp[i : i + block], self._pool, self._rules) for i in range(0, len(fp), block)]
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
        return OptimalSet([lu for lu in lineups if lu], self._players)
