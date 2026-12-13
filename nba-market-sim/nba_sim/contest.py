from __future__ import annotations

import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nba_sim.optimizer import CLASSIC_SLOTS, ClassicOptimizer, PoolArrays

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PayoutCurve:
    """Top-heavy GPP payouts by finishing rank, as multiples of the entry fee.

    ``payout(k) = A * k**(-beta)`` for ranks ``1..paid``, zero below. ``A`` and
    ``beta`` are solved so first place takes ``first_share`` of the prize pool and all
    payouts add up to the pool (entries x fee x (1 - rake)).

    Example:
        A 1,000-entry contest paying the top 20% with 15% rake and 10% of the pool to
        first gives first 85x, about 13x for 10th, 2x for 100th and about 1.2x at the min-cash line.
    """

    field_size: int = 1_000
    paid_fraction: float = 0.2
    first_share: float = 0.10
    rake: float = 0.15

    def multiples(self) -> np.ndarray:
        """Payout multiple for ranks ``1..field_size + 1`` (index 0 is first place)."""
        n = self.field_size + 1
        paid = max(int(self.paid_fraction * n), 1)
        pool = n * (1.0 - self.rake)
        first = self.first_share * pool
        ranks = np.arange(1, paid + 1, dtype=float)
        lo, hi = 0.0, 5.0
        for _ in range(80):
            beta = 0.5 * (lo + hi)
            total = first * (ranks**-beta).sum()
            lo, hi = (beta, hi) if total > pool else (lo, beta)
        out = np.zeros(n + 1)
        out[:paid] = first * ranks ** -(0.5 * (lo + hi))
        return out

    def cumulative(self) -> np.ndarray:
        """Running total of the multiples, starting at 0 (``cum[k]`` = sum of the top ``k`` payouts)."""
        return np.concatenate([[0.0], np.cumsum(self.multiples())])


def field_lineups(optimizer: ClassicOptimizer, mean: np.ndarray, n_field: int, sigma: float, seed: int, n_solves: int | None = None, casual_share: float = 0.0, casual_sigma: float | None = None) -> list[tuple[int, ...]]:
    """A simulated contest field: optimal lineups on noisy copies of the mean projections.

    Every field entrant sees the same market means with their own multiplicative
    noise ``exp(sigma * z)``: different projection sources, tweaks and taste. Value plays
    that every source agrees on end up in most field lineups, just as they are highly
    owned in real contests; that is what makes a player "chalk" here.

    With ``n_solves`` below ``n_field``, only that many entrants are solved and the
    field is filled by drawing from them with replacement. Ownership is unchanged on
    average and the solve count drops by ``n_field / n_solves``; the field simply holds
    more duplicate lineups, as real large-field contests do.

    With ``casual_share`` above 0, that share of entrants uses ``casual_sigma`` instead:
    players who build from looser opinions than a projection model. Compared with
    actual DraftKings ownership (11/13 and 11/20), a single noise level put too much of
    the field on the projected-optimal stars; a looser segment spreads ownership the
    way real fields do.

    Example:
        ``n_field=12_000, n_solves=4_000`` solves 4,000 lineups and returns 12,000,
        each solved lineup appearing three times on average.
    """
    rng = np.random.default_rng(seed)
    k = n_field if n_solves is None else max(1, min(n_solves, n_field))
    n_casual = int(round(min(max(casual_share, 0.0), 1.0) * k)) if casual_sigma is not None else 0
    sig = np.r_[np.full(k - n_casual, sigma), np.full(n_casual, casual_sigma if casual_sigma is not None else sigma)][:, None]
    noisy = mean[None, :] * np.exp(sig * rng.standard_normal((k, len(mean))))
    solved = optimizer.run(noisy).lineups
    if k >= n_field:
        return solved
    pick = rng.integers(0, len(solved), size=n_field)
    return [solved[i] for i in pick]


def ownership(lineups: list[tuple[int, ...]], n_players: int) -> np.ndarray:
    """Share of field lineups containing each player."""
    c = Counter(p for lu in lineups for p in lu)
    return np.array([c.get(i, 0) / max(len(lineups), 1) for i in range(n_players)])


def blended_scores(fp: np.ndarray, mean: np.ndarray, lam_low: float, lam_high: float, seed: int) -> np.ndarray:
    """Candidate-generation targets between the mean and a single draw.

    ``mean + lambda * (draw - mean)`` with ``lambda ~ U(lam_low, lam_high)`` per row.
    Pure draws (``lambda = 1``) find the lineup that would have been best in one
    outcome, which over-rewards whichever cheap player boomed in it; shrinking toward
    the mean asks for lineups that are strong in that scenario *and* sensible on
    average, which fills the pool with more balanced builds.
    """
    lam = np.random.default_rng(seed).uniform(lam_low, lam_high, size=(len(fp), 1))
    return mean[None, :] + lam * (fp - mean[None, :])


def evaluate_contest(cands: list[tuple[int, ...]], fp: np.ndarray, field: list[tuple[int, ...]], payout: PayoutCurve, chunk: int = 1_000, workers: int = 1, scale: float = 1.0) -> pd.DataFrame:
    """Expected payout of each candidate against the simulated field, plus tail metrics.

    In each draw every field lineup is scored, and each candidate's rank among them
    gives its payout multiple. ``ev`` is the mean multiple over draws (1.0 is break-even
    before rake), ``top1``/``top01`` are the shares of draws finishing in the top 1% /
    0.1% of the field, ``win`` the share finishing first.

    Ownership enters here, not as a penalty: when a chalky cheap player booms, most of
    the field has him too, so his boom barely moves a candidate's rank. Upside the field
    lacks moves it a lot.

    A candidate that ties field lineups shares the prizes for the ranks they occupy
    together (see ``tie_payouts``), as DraftKings splits them: on small slates popular
    lineups are duplicated many times, and counting a tie as a win would overrate them.

    ``scale`` is how many real entries each simulated field lineup stands for
    (contest entries / field lineups); see ``_split``.

    Blocks of draws are scored on up to 6 threads (sorting, ranking and percentiles
    release the GIL) and their totals added in block order, so the result is the same
    for any thread count.
    """
    mult = payout.multiples()
    cum = np.concatenate([[0.0], np.cumsum(mult)])
    n_field = len(field)
    cinc, finc = incidence(cands, fp.shape[1]), incidence(field, fp.shape[1])

    def score(i: int) -> tuple[np.ndarray, ...]:
        block = fp[i : i + chunk]
        fs = np.round(np.sort(block @ finc, axis=1), TIE_DECIMALS)
        cs = np.round(block @ cinc, TIE_DECIMALS)
        pay, beaten_by = tie_payouts(fs, cs, cum, scale)
        return (pay.sum(axis=0), (beaten_by < 0.01 * n_field).sum(axis=0), (beaten_by < max(0.001 * n_field, 1)).sum(axis=0), (beaten_by == 0).sum(axis=0), cs.sum(axis=0), (cs**2).sum(axis=0), np.percentile(cs, [90, 99], axis=0))

    starts = range(0, len(fp), chunk)
    threads = max(1, min(workers, 6))
    if threads == 1:
        parts = [score(i) for i in starts]
    else:
        with ThreadPoolExecutor(max_workers=threads) as ex:
            parts = list(ex.map(score, starts))
    ev, top1, top01, win, tot, sq = (np.zeros(len(cands)) for _ in range(6))
    for part in parts:
        for acc, val in zip((ev, top1, top01, win, tot, sq), part[:6]):
            acc += val
    n = len(fp)
    mean = tot / n
    qq = np.mean([part[6] for part in parts], axis=0)
    return pd.DataFrame({"ev": ev / n, "top1": top1 / n, "top01": top01 / n, "win": win / n, "mean": mean, "sd": np.sqrt(np.maximum(sq / n - mean**2, 0)), "p90": qq[0], "p99": qq[1]})


def incidence(lineups: list[tuple[int, ...]], n_players: int) -> np.ndarray:
    """Players x lineups 0/1 matrix, so ``fp @ incidence`` scores every lineup in every draw.

    One matrix product replaces gathering eight columns per lineup and summing them:
    the gather builds a draws x lineups x 8 array (gigabytes for a 12,000-lineup field),
    while the product runs in BLAS on all cores with no intermediate.
    """
    inc = np.zeros((n_players, len(lineups)))
    for j, lu in enumerate(lineups):
        inc[list(lu), j] = 1.0
    return inc


def sorted_field(fp: np.ndarray, field: list[tuple[int, ...]], chunk: int = 2_000) -> np.ndarray:
    """Each draw's field scores, sorted, computed a block of draws at a time."""
    finc = incidence(field, fp.shape[1])
    return np.vstack([np.sort(fp[i : i + chunk] @ finc, axis=1) for i in range(0, len(fp), chunk)])


class FieldIndex:
    """Sorted field scores flattened once, so each rank lookup is a single ``searchsorted``.

    ``beaten_counts`` offsets and flattens the field on every call; the swap search makes
    that call thousands of times on the same field, so here the offset copy is built once
    and reused.
    """

    def __init__(self, field_sorted: np.ndarray) -> None:
        self._d, self._n = field_sorted.shape
        self._offset = (np.arange(self._d) * 10_000.0)[:, None]
        self._flat = (np.round(field_sorted, TIE_DECIMALS) + self._offset).ravel()
        self._base = np.arange(self._d)[:, None] * self._n

    def payouts(self, scores: np.ndarray, cum: np.ndarray, scale: float = 1.0) -> np.ndarray:
        """Payout multiple of each column of ``scores`` in each draw, splitting ties (see ``tie_payouts``)."""
        q = (np.round(scores, TIE_DECIMALS) + self._offset).ravel()
        right = np.searchsorted(self._flat, q, side="right").reshape(scores.shape) - self._base
        left = np.searchsorted(self._flat, q, side="left").reshape(scores.shape) - self._base
        return _split(self._n - right, right - left, cum, scale)

    def beaten(self, scores: np.ndarray) -> np.ndarray:
        """Field lineups outscoring each column of ``scores`` (draws x candidates) in each draw."""
        pos = np.searchsorted(self._flat, (scores + self._offset).ravel(), side="right").reshape(scores.shape)
        return self._n - (pos - np.arange(self._d)[:, None] * self._n)


TIE_DECIMALS = 6


def _split(beaten: np.ndarray, ties: np.ndarray, cum: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Average payout over the ranks a lineup shares with the field lineups it ties.

    With ``scale = 1`` the field is the contest: beaten by ``b`` and tied with ``t``, the
    lineup shares ranks ``b+1 .. b+t+1``. With ``scale = k`` each simulated field lineup
    stands for ``k`` real entries. Between two neighbouring simulated scores sit ``k``
    real ones, so a lineup beaten by ``b`` simulated lineups has anywhere from ``b*k`` to
    ``(b+1)*k`` real entries above it, and ``t`` simulated duplicates stand for ``t*k``
    real ones sharing its prize. It gets the average payout over ranks
    ``[b*k, (b+t+1)*k)``, read off the cumulative payouts by linear interpolation; with
    ``k = 1`` that is exactly the tie split above.

    Example:
        A 150,000-entry contest simulated with 15,000 field lineups (``k = 10``): beating
        every simulated lineup averages ranks 1-10, the expected payout of a score above
        all 15,000 sampled entries but not necessarily above all 150,000 real ones.
    """
    if scale == 1.0:
        top = len(cum) - 1
        return (cum[np.minimum(beaten + ties + 1, top)] - cum[np.minimum(beaten, top)]) / (ties + 1)
    lo = beaten * scale
    hi = (beaten + ties + 1) * scale
    x = np.arange(len(cum), dtype=float)
    return (np.interp(hi, x, cum) - np.interp(lo, x, cum)) / (hi - lo)


def tie_payouts(field_sorted: np.ndarray, scores: np.ndarray, cum: np.ndarray, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Payout multiple per candidate and draw, with prizes split among tied lineups.

    A candidate beaten by ``b`` field lineups and tied with ``t`` occupies ranks
    ``b+1 .. b+t+1`` together with them, and each gets the average payout of those
    ranks. Scores are rounded to ``TIE_DECIMALS`` first, so the same eight players score
    the same however the sum was taken. ``cum`` is the running total of the payout
    multiples, starting at 0.

    Example:
        A lineup that would finish first but is duplicated by 3 field entries shares
        ranks 1-4 with them and gets the average of those four payouts, about half of
        first-place money on a typical top-heavy GPP.

    Returns:
        Payout multiples and the beaten-by counts, both draws x candidates.
    """
    d, n_field = field_sorted.shape
    offset = (np.arange(d) * 10_000.0)[:, None]
    flat = (field_sorted + offset).ravel()
    q = (scores + offset).ravel()
    base = np.arange(d)[:, None] * n_field
    right = np.searchsorted(flat, q, side="right").reshape(scores.shape) - base
    left = np.searchsorted(flat, q, side="left").reshape(scores.shape) - base
    beaten = n_field - right
    return _split(beaten, right - left, cum, scale), beaten


def beaten_counts(field_sorted: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """How many field lineups outscore each candidate in each draw, in one vectorized search.

    Row ``d`` of ``field_sorted`` is offset by ``d * 10_000`` so the flattened array is
    globally sorted; candidates get the same offset, one ``searchsorted`` handles every
    draw, and subtracting ``d * n_field`` recovers the within-draw position.
    """
    d, n_field = field_sorted.shape
    offset = (np.arange(d) * 10_000.0)[:, None]
    pos = np.searchsorted((field_sorted + offset).ravel(), (scores + offset).ravel(), side="right").reshape(scores.shape)
    return n_field - (pos - np.arange(d)[:, None] * n_field)


def can_fill_slots(eligible: np.ndarray) -> bool:
    """Whether the chosen players can be assigned one-to-one to the roster slots (bitmask search over the eligibility columns)."""
    reachable = {0}
    for row in eligible:
        options = [s for s in range(eligible.shape[1]) if row[s]]
        reachable = {m | (1 << s) for m in reachable for s in options if not m & (1 << s)}
        if not reachable:
            return False
    return True


def improve_by_swaps(seeds: list[tuple[int, ...]], fp: np.ndarray, field: list[tuple[int, ...]], payout: PayoutCurve, pool: PoolArrays, salary_cap: int, rounds: int = 3, min_gain: float = 0.02, max_cheap: int | None = None, cheap_salary: int = 4_500, workers: int = 1, scale: float = 1.0) -> list[tuple[int, ...]]:
    """Hill-climb each seed lineup on expected payout by single-player swaps.

    The optimizer only ever proposes lineups that maximize points in some scenario;
    nothing in that asks "which lineup pays the most against this field". Here every
    legal one-player swap of a seed (any slot, any affordable replacement) is scored
    against the field on the search draws, the best is taken if it raises expected
    payout by at least ``min_gain`` (relative), and the step repeats up to ``rounds``
    times. Picking the best of ~1,500 swaps on a finite sample flatters the winner, so
    the improved lineups must be re-ranked on fresh draws afterwards. With
    ``max_cheap`` set, a swap that would push the lineup over the cheap limit is skipped.

    Seeds are independent, so they climb in parallel threads (NumPy's sorting search
    and arithmetic release the GIL); the field is sorted and flattened once and shared.
    Threads are capped at 6 because each holds a draws x swaps score matrix.

    Returns:
        Improved lineups that differ from their seeds.
    """
    ctx = _SwapContext(fp, FieldIndex(sorted_field(fp, field)), payout.cumulative(), pool, salary_cap, rounds, min_gain, max_cheap, cheap_salary, scale)
    threads = max(1, min(workers, 6))
    if threads == 1:
        results = [ctx.climb(seed) for seed in seeds]
    else:
        with ThreadPoolExecutor(max_workers=threads) as ex:
            results = list(ex.map(ctx.climb, seeds))
    out = [r for r, seed in zip(results, seeds) if r != tuple(sorted(seed))]
    logger.info(f"swap search improved {len(out)} of {len(seeds)} seed lineups")
    return list(dict.fromkeys(out))


@dataclass(frozen=True, slots=True)
class _SwapContext:
    fp: np.ndarray
    index: FieldIndex
    cum: np.ndarray
    pool: PoolArrays
    salary_cap: int
    rounds: int
    min_gain: float
    max_cheap: int | None
    cheap_salary: int
    scale: float = 1.0

    def _ev(self, scores: np.ndarray) -> np.ndarray:
        return self.index.payouts(scores, self.cum, self.scale).mean(axis=0)

    def _swaps(self, cur: list[int]) -> list[tuple[int, int]]:
        pool = self.pool
        pairs: list[tuple[int, int]] = []
        for i, gone in enumerate(cur):
            rest = [p for p in cur if p != gone]
            in_lineup = {gone, *rest} if pool.base is None else {int(b) for b in pool.base[rest]}
            budget = self.salary_cap - pool.salary[rest].sum()
            cheap_full = all([self.max_cheap is not None, int((pool.salary[rest] <= self.cheap_salary).sum()) >= (self.max_cheap or 0)])
            one_game = len(set(pool.game[rest])) == 1
            ok_pattern: dict[tuple[bool, ...], bool] = {}
            for q in np.flatnonzero(pool.salary <= budget):
                taken = int(q) in in_lineup if pool.base is None else any([int(pool.base[q]) in in_lineup, int(q) == gone])
                if any([taken, all([one_game, pool.game[q] == pool.game[rest[0]]]), all([cheap_full, pool.salary[q] <= self.cheap_salary])]):
                    continue
                pat = tuple(pool.eligible[int(q)])
                if pat not in ok_pattern:
                    ok_pattern[pat] = can_fill_slots(np.vstack([pool.eligible[rest], pool.eligible[q][None, :]]))
                if ok_pattern[pat]:
                    pairs.append((i, int(q)))
        return pairs

    def climb(self, seed: tuple[int, ...]) -> tuple[int, ...]:
        cur = list(seed)
        cur_scores = self.fp[:, cur].sum(axis=1)
        cur_ev = float(self._ev(cur_scores[:, None])[0])
        for _ in range(self.rounds):
            pairs = self._swaps(cur)
            if not pairs:
                break
            ii = np.array([p[0] for p in pairs])
            qq = np.array([p[1] for p in pairs])
            scores = cur_scores[:, None] - self.fp[:, np.array(cur)][:, ii] + self.fp[:, qq]
            evs = self._ev(scores)
            best = int(np.argmax(evs))
            if evs[best] < cur_ev * (1.0 + self.min_gain):
                break
            cur[ii[best]] = int(qq[best])
            cur_scores, cur_ev = scores[:, best], float(evs[best])
        return tuple(sorted(cur))
