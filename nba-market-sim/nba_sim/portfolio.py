from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix

from nba_sim.contest import TIE_DECIMALS, PayoutCurve, incidence, tie_payouts

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PayoutMatrix:
    """Every candidate's payout in every draw, plus per-candidate summaries.

    Attributes:
        pay: Draws x candidates payout multiples (sparse: most lineups cash in a
            minority of draws).
        stats: One row per candidate: ``ev`` (mean multiple), ``top1``/``top01`` (share
            of draws in the top 1% / 0.1% of the contest), ``win`` (estimated chance of
            first place), ``mean``/``sd``/``p90``/``p99`` of its DK points.
    """

    pay: csc_matrix
    stats: pd.DataFrame


@dataclass(frozen=True, slots=True)
class Selection:
    """Lineups chosen by ``select_coverage``, in the order they were picked.

    Attributes:
        picks: Candidate indices.
        ev_gain: Each pick's own expected payout.
        cover_gain: Each pick's expected payout above the best lineup already chosen,
            per draw: the part of its upside the portfolio did not have yet.
        objective: Final value of the selection objective.
    """

    picks: list[int]
    ev_gain: list[float]
    cover_gain: list[float]
    objective: float


def payout_matrix(cands: list[tuple[int, ...]], fp: np.ndarray, field: list[tuple[int, ...]], payout: PayoutCurve, scale: float, chunk: int = 500, workers: int = 1) -> PayoutMatrix:
    """Score every candidate against the simulated field in every draw and keep the payouts.

    For each draw the field is scored and sorted once; each candidate's rank among the
    field gives its payout through ``tie_payouts`` (prizes split with duplicates, ranks
    scaled to the real contest size by ``scale``). Unlike ``evaluate_contest``, which
    keeps only averages, the per-draw payouts are kept, because a portfolio's value
    depends on *which* draws each lineup pays in, not only on how much it pays on average.

    Example:
        Two lineups each with expected payout 2.0x: if both cash big in the same 1% of
        draws (both need the same three players to boom), a portfolio of the two is far
        more fragile than one where they win in different draws. The matrix makes that
        visible; the averages do not.

    Returns:
        The payout matrix and per-candidate statistics.
    """
    cum = payout.cumulative()
    n_field = len(field)
    cinc, finc = incidence(cands, fp.shape[1]), incidence(field, fp.shape[1])
    k = max(scale, 1.0)

    def score(i: int) -> tuple[np.ndarray, ...]:
        block = fp[i : i + chunk]
        fs = np.round(np.sort(block @ finc, axis=1), TIE_DECIMALS)
        cs = np.round(block @ cinc, TIE_DECIMALS)
        pay, beaten = tie_payouts(fs, cs, cum, scale)
        rows, cols = np.nonzero(pay > 0)
        win = np.where(beaten == 0, 1.0 / (k * (1.0 + _ties_at_top(fs, cs))), 0.0)
        return (rows.astype(np.int32) + np.int32(i), cols.astype(np.int32), pay[rows, cols].astype(np.float32), pay.sum(axis=0), (beaten < 0.01 * n_field).sum(axis=0), (beaten < max(0.001 * n_field, 1)).sum(axis=0), win.sum(axis=0), cs.sum(axis=0), (cs**2).sum(axis=0), np.percentile(cs, [90, 99], axis=0))

    starts = range(0, len(fp), chunk)
    threads = max(1, min(workers, 6))
    if threads == 1:
        parts = [score(i) for i in starts]
    else:
        with ThreadPoolExecutor(max_workers=threads) as ex:
            parts = list(ex.map(score, starts))
    n = len(fp)
    rows = np.concatenate([p[0] for p in parts])
    cols = np.concatenate([p[1] for p in parts])
    vals = np.concatenate([p[2] for p in parts])
    mat = csc_matrix((vals, (rows, cols)), shape=(n, len(cands)), dtype=np.float32)
    ev, top1, top01, win, tot, sq = (np.sum([p[j] for p in parts], axis=0) for j in range(3, 9))
    mean = tot / n
    qq = np.mean([p[9] for p in parts], axis=0)
    stats = pd.DataFrame({"ev": ev / n, "top1": top1 / n, "top01": top01 / n, "win": win / n, "mean": mean, "sd": np.sqrt(np.maximum(sq / n - mean**2, 0.0)), "p90": qq[0], "p99": qq[1]})
    logger.info(f"payout matrix: {n} draws x {len(cands)} lineups, {mat.nnz / max(n * len(cands), 1):.0%} of entries cash")
    return PayoutMatrix(mat, stats)


def _ties_at_top(field_sorted: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Field lineups tied with each candidate's score when it is at the very top of a draw."""
    top = field_sorted[:, -1][:, None]
    return (scores == top) * (field_sorted == top).sum(axis=1, keepdims=True)


def _counts(limits: dict[int, float] | None, n_lineups: int, ceil: bool) -> dict[int, int]:
    """Per-player limits as lineup counts (shares of ``n_lineups``, rounded down for caps and up for minimums)."""
    rnd = np.ceil if ceil else np.floor
    return {p: int(rnd(share * n_lineups - 1e-9)) for p, share in (limits or {}).items()}


def select_coverage(pm: PayoutMatrix, cands: list[tuple[int, ...]], n_lineups: int, diversity: float, n_players: int, max_exposure: float | None = None, max_pair_exposure: float | None = None, player_max: dict[int, float] | None = None, player_min: dict[int, float] | None = None, player_of: np.ndarray | None = None) -> Selection:
    """Choose lineups that together win in as many different scenarios as possible.

    The objective, averaged over draws, is

        (1 - diversity) * (sum of the portfolio's payouts) + diversity * (its best payout)

    With ``diversity = 0`` this is plain expected payout: the lineups with the highest
    individual EV, however much they overlap. With ``diversity = 1`` only the best
    lineup in each draw counts, so a lineup that wins in the same draws as one already
    chosen adds nothing, and the pick goes to one that wins somewhere new. In between,
    every lineup is worth its expected payout, but one that only duplicates upside the
    portfolio already has is worth less than one that brings new upside.

    The objective is monotone submodular: a lineup's gain can only shrink as others are
    added. Greedy selection is therefore within (1 - 1/e) of the best set, and it can be
    run lazily: each candidate keeps its last computed gain as an upper bound, and only
    the candidate at the top of the queue is recomputed. If its fresh gain still beats
    every other bound, it is the true best and is taken without touching the rest. This
    gives the same picks as recomputing every candidate each step, at a small fraction
    of the cost.

    Limits:
        ``max_exposure`` caps every player's share of lineups and ``max_pair_exposure``
        any two players' shared share. ``player_max`` replaces the general cap for the
        named players (lower or higher). ``player_min`` guarantees named players a share:
        once the lineups still owed to them would fill every remaining slot, only
        lineups holding one of them are eligible.

    Example:
        Lineups A and B each pay 40x in the same 100 of 20,000 draws (they share six
        players), and C pays 30x in 100 different draws. Each has EV 0.2x. At
        ``diversity = 0.5``, after A is chosen B adds 0.5 x 0.2 = 0.10, while C adds
        0.10 + 0.5 x 0.15 = 0.175, so C comes next.

        ``player_max={luka: 0.25}`` with 50 lineups allows Luka in at most 12;
        ``player_min={wemby: 0.10}`` puts Wembanyama in at least 5.

    Args:
        pm: Payout matrix of the candidates.
        cands: Candidate lineups, matching the matrix columns.
        n_lineups: Lineups to choose.
        diversity: Weight on the best-lineup term, between 0 and 1.
        n_players: Size of the player pool.
        max_exposure: Optional cap on any player's share of lineups.
        max_pair_exposure: Optional cap on the share of lineups holding any two given
            players together.
        player_max: Optional per-player caps (pool index to share), overriding
            ``max_exposure`` for those players.
        player_min: Optional per-player minimum shares (pool index to share).
        player_of: Player behind each lineup index, when a player has several (Showdown:
            UTIL column ``i`` and Captain column ``n_players + i`` are both player ``i``).
            Every limit then counts players, so a 50% cap covers UTIL and Captain uses
            together. ``None`` when lineup indices are players.

    Returns:
        The chosen lineups and each pick's contribution.
    """
    if player_of is not None:
        cands = [tuple(int(player_of[p]) for p in lu) for lu in cands]
    lam = float(np.clip(diversity, 0.0, 1.0))
    pay = pm.pay
    n_draws, n_cands = pay.shape
    data, idx, ptr = pay.data, pay.indices, pay.indptr
    ev = pm.stats["ev"].to_numpy(dtype=float)
    best = np.zeros(n_draws, dtype=np.float32)
    blocked = np.zeros(n_cands, dtype=bool)
    general = n_lineups + 1 if max_exposure is None else max(int(np.floor(max_exposure * n_lineups + 1e-9)), 1)
    cap = np.full(n_players, general, dtype=int)
    for pl, c in _counts(player_max, n_lineups, ceil=False).items():
        cap[pl] = max(c, 0)
    need = _counts(player_min, n_lineups, ceil=True)
    pair_cap = None if max_pair_exposure is None else max(int(np.floor(max_pair_exposure * n_lineups + 1e-9)), 1)
    by_player: dict[int, set[int]] = {}
    for j, lu in enumerate(cands):
        for pl in lu:
            by_player.setdefault(pl, set()).add(j)
    for pl in np.flatnonzero(cap == 0):
        blocked[list(by_player.get(int(pl), ()))] = True
    used = np.zeros(n_players, dtype=int)
    pair_used: dict[tuple[int, int], int] = {}

    def gain(j: int) -> tuple[float, float]:
        lo, hi = ptr[j], ptr[j + 1]
        cover = float(np.maximum(data[lo:hi] - best[idx[lo:hi]], 0.0).sum()) / n_draws if lam > 0 else 0.0
        return (1.0 - lam) * ev[j] + lam * cover, cover

    bound = (1.0 - lam) * ev + lam * np.asarray(pay.sum(axis=0)).ravel() / n_draws
    fresh = np.full(n_cands, -1, dtype=int)
    picks: list[int] = []
    ev_gain: list[float] = []
    cover_gain: list[float] = []
    for step in range(min(n_lineups, n_cands)):
        deficit = {pl: c - used[pl] for pl, c in need.items() if used[pl] < c}
        forced = sum(deficit.values()) >= n_lineups - step and len(deficit) > 0
        allowed = ~blocked
        if forced:
            eligible = np.zeros(n_cands, dtype=bool)
            eligible[list(set().union(*(by_player.get(pl, set()) for pl in deficit)))] = True
            if (allowed & eligible).any():
                allowed = allowed & eligible
            else:
                logger.warning(f"no remaining candidate holds {', '.join(map(str, deficit))}; minimum exposure cannot be met")
                need = {}
        order = np.flatnonzero(allowed)
        if not len(order):
            break
        b = bound[order]
        heap_order = order[np.argsort(-b, kind="stable")]
        j_best, g_best, c_best = -1, -np.inf, 0.0
        for j in heap_order:
            if bound[j] <= g_best:
                break
            if fresh[j] != step:
                g, c = gain(int(j))
                bound[j], fresh[j] = g, step
            else:
                g, c = bound[j], 0.0
            if g > g_best:
                j_best, g_best, c_best = int(j), g, c
        if j_best < 0:
            break
        picks.append(j_best)
        ev_gain.append(float(ev[j_best]))
        cover_gain.append(float(c_best))
        blocked[j_best] = True
        lo, hi = ptr[j_best], ptr[j_best + 1]
        best[idx[lo:hi]] = np.maximum(best[idx[lo:hi]], data[lo:hi])
        for pl in cands[j_best]:
            used[pl] += 1
            if used[pl] >= cap[pl]:
                blocked[list(by_player[pl])] = True
        if pair_cap is not None:
            lu = sorted(cands[j_best])
            for a_i, a in enumerate(lu):
                for bb in lu[a_i + 1 :]:
                    pair_used[(a, bb)] = pair_used.get((a, bb), 0) + 1
                    if pair_used[(a, bb)] >= pair_cap:
                        blocked[list(by_player[a] & by_player[bb])] = True
    objective = (1.0 - lam) * float(ev[picks].sum()) + lam * float(best.mean())
    return Selection(picks, ev_gain, cover_gain, objective)


def audit(lineups: list[tuple[int, ...]], fp: np.ndarray, field: list[tuple[int, ...]], payout: PayoutCurve, scale: float, workers: int = 1) -> tuple[dict[str, float], pd.DataFrame]:
    """Score a finished portfolio on draws it was not chosen on.

    Choosing the best of thousands of candidates on one set of draws flatters the
    winners (they partly won on luck in those draws), so every number reported for the
    final lineups comes from a separate set of draws.

    Returns:
        Portfolio metrics and per-lineup statistics on the audit draws:
        ``roi`` (expected return per dollar entered), ``p_profit`` (chance total payouts
        exceed total entry fees), ``p_any_top1``/``p_any_top01`` (chance at least one
        lineup finishes in the top 1% / 0.1%), ``p_any_win`` (estimated chance of at
        least one first place), ``best_payout`` (average best single payout).
    """
    return audit_many([lineups], fp, field, payout, scale, workers)[0]


def audit_many(portfolios: list[list[tuple[int, ...]]], fp: np.ndarray, field: list[tuple[int, ...]], payout: PayoutCurve, scale: float, workers: int = 1) -> list[tuple[dict[str, float], pd.DataFrame]]:
    """``audit`` for several portfolios at once: each distinct lineup is scored once.

    The portfolios compared in a run (diversity settings, uncapped, earlier files)
    share most of their lineups, so scoring the union and slicing it per portfolio
    gives identical numbers for a fraction of the work.
    """
    union = list(dict.fromkeys(lu for lineups in portfolios for lu in lineups))
    pos = {lu: i for i, lu in enumerate(union)}
    pm = payout_matrix(union, fp, field, payout, scale, workers=workers)
    pay = pm.pay.tocsc()
    out = []
    for lineups in portfolios:
        cols = [pos[lu] for lu in lineups]
        out.append(_portfolio_metrics(pay[:, cols].toarray(), pm.stats.iloc[cols].reset_index(drop=True), payout))
    return out


def _portfolio_metrics(dense: np.ndarray, lineup_stats: pd.DataFrame, payout: PayoutCurve) -> tuple[dict[str, float], pd.DataFrame]:
    """Portfolio metrics from its lineups' payouts on the audit draws (draws x lineups)."""
    n = dense.shape[1]
    total = dense.sum(axis=1)
    cash_line = payout.multiples()
    top1_cut = cash_line[max(int(0.01 * (payout.field_size + 1)) - 1, 0)]
    top01_cut = cash_line[max(int(0.001 * (payout.field_size + 1)) - 1, 0)]
    win_p = lineup_stats["win"].to_numpy()
    metrics = {
        "lineups": n,
        "roi": float(total.mean() / n - 1.0),
        "p_profit": float((total >= n).mean()),
        "p_any_top1": float((dense >= top1_cut - 1e-9).any(axis=1).mean()),
        "p_any_top01": float((dense >= top01_cut - 1e-9).any(axis=1).mean()),
        "p_any_win": float(1.0 - np.prod(1.0 - np.clip(win_p, 0, 1))),
        "best_payout": float(dense.max(axis=1).mean()),
        "roi_se": float(total.std(ddof=1) / np.sqrt(len(total)) / n),
    }
    stats = lineup_stats.copy()
    stats.attrs["totals"] = total
    return metrics, stats


def paired_difference(totals_a: np.ndarray, totals_b: np.ndarray, n_lineups: int) -> tuple[float, float]:
    """ROI of portfolio A minus portfolio B on the same draws, with its standard error.

    Both portfolios are scored on identical draws, so most of the luck (which players
    hit) is shared and cancels in the difference; the paired standard error is far
    smaller than either portfolio's own. A gap within about two standard errors is
    not distinguishable from simulation noise.

    Example:
        Two portfolios at ROI +95% (se 12%) and +90% (se 12%) look tied, but if their
        per-draw totals move together the difference may be +5% with se 1.5%: a real gap.
    """
    d = (np.asarray(totals_a, dtype=float) - np.asarray(totals_b, dtype=float)) / n_lineups
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def apply_scratch(fp: np.ndarray, mask: np.ndarray, prob: float, seed: int) -> np.ndarray:
    """Zero a questionable player's points in a share of draws, as if he were ruled out.

    A Q player in an early game who sits after lineups lock scores 0 for every lineup
    holding him. Instead of a hard cap on his exposure, each draw independently rules
    him out with probability ``prob``, so lineups pay for that risk in proportion to how
    much they lean on him, and the selection weighs it like any other downside.

    Example:
        ``prob = 0.25``: in a quarter of draws the player scores 0. A lineup that needs
        his ceiling loses that much of its upside; one that uses him as a minor piece
        barely changes.
    """
    if any([prob <= 0, not mask.any()]):
        return fp
    out = fp.copy()
    rng = np.random.default_rng(seed)
    cols = np.flatnonzero(mask)
    out[:, cols] = np.where(rng.random((len(fp), len(cols))) < prob, 0.0, out[:, cols])
    return out
