from __future__ import annotations

import logging
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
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
    """Pool data the optimizer needs, as plain arrays (cheap to send to workers).

    Attributes:
        salary: Salary of each column.
        game: Game code of each column (team code in Showdown, where both teams must be used).
        eligible: Slot eligibility, one column per roster slot.
        base: Player behind each column when one player has several columns (Showdown's
            UTIL and Captain copies); ``None`` when every column is its own player.
    """

    salary: np.ndarray
    game: np.ndarray
    eligible: np.ndarray
    base: np.ndarray | None = None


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
        out = self.players[["Name", "team", "Salary", "Roster Position", "source", "status"]].copy()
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


def evaluate_lineups(lineups: list[tuple[int, ...]], fp: np.ndarray, chunk: int = 2_000) -> pd.DataFrame:
    """Score candidate lineups in every draw and estimate how often each is the best.

    ``win_share`` is the share of draws in which the lineup outscores every other
    candidate: an estimate of its chance of being the slate's optimal lineup. Pass
    fresh draws (not the ones the candidates were optimized on), otherwise every
    candidate is credited with the draw that produced it.
    """
    idx = np.array(lineups)
    wins = np.zeros(len(idx))
    total = np.zeros(len(idx))
    sq = np.zeros(len(idx))
    qs = []
    for i in range(0, len(fp), chunk):
        s = fp[i : i + chunk][:, idx].sum(axis=2)
        wins += np.bincount(s.argmax(axis=1), minlength=len(idx))
        total += s.sum(axis=0)
        sq += (s**2).sum(axis=0)
        qs.append(np.percentile(s, [90, 99], axis=0))
    n = len(fp)
    mean = total / n
    q = np.mean(qs, axis=0)
    return pd.DataFrame({"win_share": wins / n, "wins": wins, "mean": mean, "sd": np.sqrt(np.maximum(sq / n - mean**2, 0.0)), "p90": q[0], "p99": q[1]})


@dataclass(frozen=True, slots=True)
class PortfolioRules:
    """Diversification limits for a set of entries.

    Exposure is counted against the fixed number of lineups requested (a player in 15 of
    30 lineups is at 50%), so the caps mean the same thing however the greedy pass
    goes.

    Attributes:
        n_lineups: Lineups to select.
        max_exposure: Largest share of lineups any one player may appear in.
        max_cheap_exposure: Tighter cap for players at or below ``cheap_salary``.
        cheap_salary: Salary at or below which a player counts as a cheap play.
        max_overlap: Most players any two selected lineups may share.
        relax_step: How much each cap loosens (overlap by one player) when the
            candidates cannot fill ``n_lineups`` under the current limits.
        max_cheap_per_lineup: Most players at or below ``cheap_salary`` in any one
            lineup (``None`` leaves it to the ranking). Never loosened.
        max_unpriced_exposure: Cap for players whose projection is not backed by a
            current market line (``None`` for no extra cap). Never loosened.
        unpriced_weight: Props weight below which a player counts as unpriced.
            Box-score fills have weight 0; a player whose only lines are a few games
            old sits around 0.2; anyone with a line tonight is at 0.9 or more.
        max_q_exposure: Cap for players listed as questionable (``Status`` Q) on the
            salary file (``None`` for no extra cap). Never loosened. Which Q players it
            covers is decided by the caller (see ``run_slate.capped_questionable``).
        max_game_players: Most players one lineup may take from a single game
            (``None`` for DraftKings' own limit of 7). Never loosened.
        joint: Choose the whole set at once by integer programming (best total score
            under every cap) instead of walking the ranking greedily.
        joint_pool: Top-ranked candidates the joint selection chooses from.
        joint_seconds: Time limit for one joint solve.
        max_pair_exposure: Largest share of lineups any two players may appear in
            together (``None`` for no pair cap). Loosens with the other caps.
    """

    n_lineups: int = 30
    max_exposure: float = 0.5
    max_cheap_exposure: float = 0.3
    cheap_salary: int = 4_500
    max_overlap: int = 5
    relax_step: float = 0.1
    max_cheap_per_lineup: int | None = None
    max_unpriced_exposure: float | None = None
    unpriced_weight: float = 0.5
    max_pair_exposure: float | None = None
    max_q_exposure: float | None = None
    max_game_players: int | None = None
    joint: bool = True
    joint_pool: int = 3_000
    joint_seconds: float = 60.0


def unpriced_mask(players: pd.DataFrame, rules: PortfolioRules) -> np.ndarray:
    """Players whose projection rests on salary and box scores rather than a current line."""
    if "props_weight" not in players.columns:
        return np.zeros(len(players), dtype=bool)
    return players["props_weight"].fillna(0.0).to_numpy() < rules.unpriced_weight


def _pairs(lu: tuple[int, ...]) -> list[tuple[int, int]]:
    s = sorted(lu)
    return [(a, b) for k, a in enumerate(s) for b in s[k + 1 :]]


def questionable_mask(players: pd.DataFrame) -> np.ndarray:
    """Players DraftKings lists as questionable tonight."""
    if "status" not in players.columns:
        return np.zeros(len(players), dtype=bool)
    return players["status"].fillna("").astype(str).str.strip().str.upper().eq("Q").to_numpy()


def _caps(salary: np.ndarray, rules: PortfolioRules, exp: float, cheap_exp: float, unpriced: np.ndarray | None, questionable: np.ndarray | None) -> np.ndarray:
    n = rules.n_lineups
    caps = np.where(salary <= rules.cheap_salary, np.floor(cheap_exp * n + 1e-9), np.floor(exp * n + 1e-9)).astype(int)
    if all([unpriced is not None, rules.max_unpriced_exposure is not None]):
        caps = np.where(unpriced, np.minimum(caps, int(np.floor((rules.max_unpriced_exposure or 0.0) * n + 1e-9))), caps)
    if all([questionable is not None, rules.max_q_exposure is not None]):
        caps = np.where(questionable, np.minimum(caps, int(np.floor((rules.max_q_exposure or 0.0) * n + 1e-9))), caps)
    return np.maximum(caps, 1)


def _lineup_ok(lu: tuple[int, ...], salary: np.ndarray, rules: PortfolioRules, games: np.ndarray | None) -> bool:
    cheap_ok = any([rules.max_cheap_per_lineup is None, int((salary[list(lu)] <= rules.cheap_salary).sum()) <= (rules.max_cheap_per_lineup or 0)])
    game_ok = any([rules.max_game_players is None, games is None]) or max(Counter(games[list(lu)].tolist()).values()) <= (rules.max_game_players or 8)
    return all([cheap_ok, game_ok])


def _joint(ranked: list[tuple[int, ...]], scores: np.ndarray, salary: np.ndarray, rules: PortfolioRules, exp: float, cheap_exp: float, overlap: int, unpriced: np.ndarray | None, pair_exp: float | None, questionable: np.ndarray | None, games: np.ndarray | None = None) -> list[int] | None:
    """Best-total-score set of ``n_lineups`` under every cap, chosen in one integer program.

    One binary per candidate (the top ``joint_pool`` by score), and rows for:
    exactly ``n`` picked; each player at most his cap; each pair at most the pair cap;
    and, for overlap, every group of ``overlap + 1`` players shared by two or more
    candidates appears in at most one pick. Two lineups share more than ``overlap``
    players exactly when they share such a group, so those rows enforce the overlap
    limit with far fewer constraints than one per clashing pair of lineups.

    Example:
        With ``overlap=4``, any two picks may share at most 4 players, so each set of 5
        players appears in at most one picked lineup. A lineup holds 56 such sets.

    Returns:
        Indices into ``ranked`` in score order, or ``None`` when no full set exists
        under these limits or none was found within the time limit.
    """
    n = rules.n_lineups
    pool = [i for i in range(min(len(ranked), rules.joint_pool)) if _lineup_ok(ranked[i], salary, rules, games)]
    if len(pool) < n:
        return None
    caps = _caps(salary, rules, exp, cheap_exp, unpriced, questionable)
    rows: list[list[int]] = [list(range(len(pool)))]
    lo: list[float] = [float(n)]
    hi: list[float] = [float(n)]
    by_player: dict[int, list[int]] = {}
    for j, i in enumerate(pool):
        for p in ranked[i]:
            by_player.setdefault(p, []).append(j)
    for p, js in by_player.items():
        if len(js) > caps[p]:
            rows.append(js)
            lo.append(0.0)
            hi.append(float(caps[p]))
    if pair_exp is not None:
        pair_cap = max(int(np.floor(pair_exp * n + 1e-9)), 1)
        by_pair: dict[tuple[int, int], list[int]] = {}
        for j, i in enumerate(pool):
            for pr in _pairs(ranked[i]):
                by_pair.setdefault(pr, []).append(j)
        for js in by_pair.values():
            if len(js) > pair_cap:
                rows.append(js)
                lo.append(0.0)
                hi.append(float(pair_cap))
    if overlap < 8:
        by_group: dict[tuple[int, ...], list[int]] = {}
        for j, i in enumerate(pool):
            for g in combinations(sorted(ranked[i]), overlap + 1):
                by_group.setdefault(g, []).append(j)
        for js in by_group.values():
            if len(js) > 1:
                rows.append(js)
                lo.append(0.0)
                hi.append(1.0)
    data = np.ones(sum(len(r) for r in rows))
    ri = np.repeat(np.arange(len(rows)), [len(r) for r in rows])
    ci = np.concatenate([np.asarray(r) for r in rows])
    a = csr_matrix((data, (ri, ci)), shape=(len(rows), len(pool)))
    c = -np.asarray(scores, dtype=float)[pool]
    res = milp(c, constraints=LinearConstraint(a, lo, hi), integrality=np.ones(len(pool)), bounds=Bounds(0, 1), options={"disp": False, "time_limit": rules.joint_seconds, "mip_rel_gap": 1e-3})
    if res.x is None:
        return None
    return sorted(pool[j] for j in np.flatnonzero(res.x > 0.5))


def _greedy(ranked: list[tuple[int, ...]], salary: np.ndarray, rules: PortfolioRules, exp: float, cheap_exp: float, overlap: int, unpriced: np.ndarray | None = None, pair_exp: float | None = None, questionable: np.ndarray | None = None, games: np.ndarray | None = None) -> list[int]:
    n = rules.n_lineups
    caps = _caps(salary, rules, exp, cheap_exp, unpriced, questionable)
    used = np.zeros(len(salary), dtype=int)
    pair_cap = None if pair_exp is None else max(int(np.floor(pair_exp * n + 1e-9)), 1)
    pair_used: Counter[tuple[int, int]] = Counter()
    chosen: list[int] = []
    chosen_sets: list[set[int]] = []
    for i, lu in enumerate(ranked):
        if any(used[p] >= caps[p] for p in lu):
            continue
        if not _lineup_ok(lu, salary, rules, games):
            continue
        pairs = _pairs(lu) if pair_cap is not None else []
        if any(pair_used[pr] >= (pair_cap or 0) for pr in pairs):
            continue
        s = set(lu)
        if any(len(s & c) > overlap for c in chosen_sets):
            continue
        chosen.append(i)
        chosen_sets.append(s)
        used[list(lu)] += 1
        pair_used.update(pairs)
        if len(chosen) == n:
            break
    return chosen


def select_portfolio(ranked: list[tuple[int, ...]], salary: np.ndarray, rules: PortfolioRules, unpriced: np.ndarray | None = None, questionable: np.ndarray | None = None, scores: np.ndarray | None = None, games: np.ndarray | None = None) -> tuple[list[int], dict[str, float]]:
    """Pick ``n_lineups`` from best-first candidates under exposure and overlap caps.

    Walks the ranking from the top and keeps a lineup only if every player in it is
    under his cap and it shares at most ``max_overlap`` players with each lineup kept
    so far. If the candidates run out first, all caps loosen by one step and the pass
    reruns, so the result always fills when enough candidates exist; the limits that
    were actually used are returned.

    Example:
        With 30 lineups, ``max_exposure=0.5`` and ``max_cheap_exposure=0.3``, a $3,800
        punt can appear in at most 9 lineups and a $9,000 star in at most 15. With
        ``max_unpriced_exposure=0.1`` and ``unpriced`` flagging a box-score fill, that
        player is held to 3 lineups whatever his salary.

    With ``scores`` given and ``rules.joint`` on, each pass instead solves for the set
    with the highest total score under the same limits (see ``_joint``): the greedy walk
    takes the best lineup first even when it blocks several good ones that would have
    fit together, so the joint set is never worse and is usually better at the bottom.

    Returns:
        Indices into ``ranked`` and the limits used.
    """
    exp, cheap, overlap, pair = rules.max_exposure, rules.max_cheap_exposure, rules.max_overlap, rules.max_pair_exposure
    while True:
        picked = _greedy(ranked, salary, rules, exp, cheap, overlap, unpriced, pair, questionable, games)
        if all([scores is not None, rules.joint]):
            joint = _joint(ranked, np.asarray(scores), salary, rules, exp, cheap, overlap, unpriced, pair, questionable, games)
            if joint is not None:
                sc = np.asarray(scores, dtype=float)
                tail = lambda idx: float(np.sort(sc[idx])[: max(1, len(idx) // 4)].mean()) if idx else float("nan")
                logger.info(f"joint selection: total {sc[joint].sum():.2f} (bottom quarter {tail(joint):.2f}) vs greedy {sc[picked].sum():.2f} (bottom quarter {tail(picked):.2f})" if len(picked) == len(joint) else f"joint selection filled {len(joint)} where greedy filled {len(picked)}")
                picked = joint
        done = any([len(picked) >= rules.n_lineups, all([exp >= 1.0, cheap >= 1.0, overlap >= 7, any([pair is None, (pair or 0.0) >= 1.0])])])
        if done:
            used = {"max_exposure": round(exp, 2), "max_cheap_exposure": round(cheap, 2), "max_overlap": overlap, "max_pair_exposure": None if pair is None else round(pair, 2), "selected": len(picked)}
            if any([exp > rules.max_exposure, cheap > rules.max_cheap_exposure, overlap > rules.max_overlap, all([pair is not None, (pair or 0.0) > (rules.max_pair_exposure or 0.0)])]):
                logger.warning(f"caps loosened to fill {rules.n_lineups} lineups: {used}")
            return picked, used
        exp, cheap, overlap = min(exp + rules.relax_step, 1.0), min(cheap + rules.relax_step, 1.0), min(overlap + 1, 7)
        pair = None if pair is None else min(pair + rules.relax_step, 1.0)
