from __future__ import annotations

import csv
import io
import logging
import re
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from nba_sim.market import normalize_name
from nba_sim.optimizer import CLASSIC_SLOTS
from nba_sim.portfolio import PayoutMatrix

logger = logging.getLogger(__name__)

GAME_MINUTES: float = 48.0
GAME_CLOCK_MINUTES: float = 140.0
ENTRY_HEAD: tuple[str, ...] = ("Entry ID", "Contest Name", "Contest ID", "Entry Fee")
STANDINGS_HEAD: tuple[str, ...] = ("EntryId", "TimeRemaining", "Lineup", "Player", "%Drafted", "FPTS")
_CELL = re.compile(r"^\s*(?P<name>.*?)\s*\((?P<id>\d+)\)")
_SLOT_TOKEN = re.compile(r"(?:^|\s)(PG|SG|SF|PF|C|G|F|UTIL)\s")
_CONTEST_ID = re.compile(r"contest-standings-(\d+)")


@dataclass(frozen=True, slots=True)
class Entry:
    """One of your DraftKings entries, as listed in the entries file.

    Attributes:
        entry_id: DK entry ID.
        contest_name: Contest name.
        contest_id: Contest ID.
        fee: Entry fee as DK prints it.
        ids: DK player ID in each Classic slot (``CLASSIC_SLOTS`` order); ``None`` for an
            empty slot.
        marked: Whether DK marked the slot as locked.
    """

    entry_id: str
    contest_name: str
    contest_id: str
    fee: str
    ids: tuple[int | None, ...]
    marked: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class FieldEntry:
    """An opponent's entry from a contest standings export.

    Attributes:
        entry_id: DK entry ID.
        time_left: DK's ``TimeRemaining``: game minutes left summed over the eight players.
        names: Player in each Classic slot; ``None`` where DK hides him because his game
            has not started (shown as ``LOCKED`` in the export).
    """

    entry_id: str
    time_left: float
    names: tuple[str | None, ...]


@dataclass(frozen=True, slots=True)
class Standings:
    """A DraftKings contest standings export, taken after the contest started.

    Attributes:
        entries: Every entry whose lineup could be read.
        live: Fantasy points so far by normalized player name (players someone drafted
            whose game has started).
        drafted: Share of entries holding each visible player, all slots together.
        contest_id: Contest ID from the file name, when it has one.
    """

    entries: tuple[FieldEntry, ...]
    live: dict[str, float]
    drafted: dict[str, float]
    contest_id: str | None


@dataclass(frozen=True, slots=True)
class OpenSpec:
    """The part of a lineup still to be filled.

    Attributes:
        slots: Open slots, as indices into ``CLASSIC_SLOTS``.
        budget: Salary left for them.
    """

    slots: tuple[int, ...]
    budget: float


@dataclass(frozen=True, slots=True)
class SwapPlan:
    """Lineups chosen by ``select_late_swap``.

    Attributes:
        choice: Candidate index for each entry.
        forced: Entries filled ignoring the exposure limits because no allowed candidate was left.
        objective: Final value of the selection objective.
    """

    choice: tuple[int, ...]
    forced: tuple[int, ...]
    objective: float


def _cell(text: str) -> tuple[int | None, bool]:
    """Player ID and lock mark from an entries-file cell such as ``"Jalen Brunson (41234567) (LOCKED)"``."""
    raw = (text or "").strip()
    locked = "LOCKED" in raw.upper()
    m = _CELL.match(raw)
    if m is not None:
        return int(m["id"]), locked
    return (int(raw) if raw.isdigit() else None), locked


def _read_rows(path: Path) -> tuple[list[list[str]], str]:
    """CSV rows of a file, or of the first CSV inside a zip; also returns the CSV's name."""
    try:
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as zf:
                name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
                text = zf.read(name).decode("utf-8-sig")
        else:
            name, text = path.name, path.read_text(encoding="utf-8-sig")
    except (OSError, StopIteration, zipfile.BadZipFile, UnicodeDecodeError) as exc:
        logger.error(f"could not read {path}: {exc}")
        raise
    return list(csv.reader(io.StringIO(text))), name


def _columns(head: list[str], need: tuple[str, ...], path: Path, what: str) -> dict[str, int]:
    """Position of each needed column in a header, or a clear error naming the missing ones."""
    clean = [h.strip() for h in head]
    missing = [c for c in need if c not in clean]
    if missing:
        raise ValueError(f"{path}: not a DraftKings {what} (missing columns {missing})")
    return {c: clean.index(c) for c in need}


def read_entries(path: Path) -> list[Entry]:
    """Your entries from DraftKings' entries file (Upcoming > Edit Entries > Export, ``DKEntries.csv``).

    Only rows whose first cell is an entry ID are read; the player list DK appends to the
    right and below is ignored. Cells may be ``Name (ID)``, ``Name (ID) (LOCKED)`` or a bare
    ID. Showdown entries files (``CPT`` column) are rejected.

    Example:
        A row ``4512345678,NBA $10K ...,187654321,$5,Jalen Brunson (41234567) (LOCKED),...``
        gives an ``Entry`` with ``ids[0] = 41234567`` and ``marked[0] = True``.
    """
    rows, _ = _read_rows(path)
    if not rows:
        raise ValueError(f"{path} is empty")
    if "CPT" in [h.strip() for h in rows[0]]:
        raise ValueError(f"{path}: Showdown entries; late swap applies to Classic only (every Showdown player locks at the single tip)")
    col = _columns(rows[0], (*ENTRY_HEAD, *CLASSIC_SLOTS), path, "Classic entries file")
    out: list[Entry] = []
    for r in rows[1:]:
        r = r + [""] * (len(rows[0]) - len(r))
        eid = r[col["Entry ID"]].strip()
        if not eid.isdigit():
            continue
        cells = [_cell(r[col[s]]) for s in CLASSIC_SLOTS]
        out.append(Entry(eid, r[col["Contest Name"]].strip(), r[col["Contest ID"]].strip(), r[col["Entry Fee"]].strip(), tuple(c[0] for c in cells), tuple(c[1] for c in cells)))
    logger.info(f"{path}: {len(out)} entries in {len({e.contest_id for e in out})} contest(s)")
    return out


def write_entries(entries: list[Entry], lineups: list[tuple[int, ...]], path: Path) -> None:
    """Write entries in DraftKings' upload format (Entry ID, contest columns, one player ID per slot)."""
    rows = [[*ENTRY_HEAD, *CLASSIC_SLOTS]] + [[e.entry_id, e.contest_name, e.contest_id, e.fee, *map(str, ids)] for e, ids in zip(entries, lineups)]
    try:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)
    except OSError as exc:
        logger.error(f"could not write {path}: {exc}")
        raise


def parse_lineup(text: str) -> tuple[str | None, ...] | None:
    """Slot-by-slot players from a standings ``Lineup`` cell, in ``CLASSIC_SLOTS`` order.

    DK writes ``"C Nikola Jokic F LOCKED G Jalen Brunson ..."``, slots alphabetically,
    ``LOCKED`` standing for a player hidden until his game starts.

    Returns:
        The eight names (``None`` for hidden), or ``None`` if the cell is not a full
        Classic lineup.
    """
    parts = _SLOT_TOKEN.split(f" {text.strip()} ")
    found = {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    if set(found) != set(CLASSIC_SLOTS):
        return None
    return tuple(None if found[s].upper() == "LOCKED" else found[s] for s in CLASSIC_SLOTS)


def _number(text: str) -> float:
    """A number from a standings cell (``"17.15%"`` reads as 17.15), 0 when blank."""
    try:
        return float(text.strip().rstrip("%") or 0.0)
    except ValueError:
        return 0.0


def read_standings(path: Path) -> Standings:
    """Opponents' lineups and live player points from a DK contest standings export (CSV or the zip DK gives).

    The export lists every entry with its lineup and ``TimeRemaining``, and beside it a
    table of drafted players with ownership and fantasy points so far. Players whose
    game has not started appear as ``LOCKED``; DK only reveals them at their tip.
    """
    rows, name = _read_rows(path)
    if not rows:
        raise ValueError(f"{path} is empty")
    col = _columns(rows[0], STANDINGS_HEAD, path, "contest standings export")
    entries: list[FieldEntry] = []
    live: dict[str, float] = {}
    drafted: dict[str, float] = defaultdict(float)
    bad = 0
    for r in rows[1:]:
        r = r + [""] * (len(rows[0]) - len(r))
        eid = r[col["EntryId"]].strip()
        if eid:
            names = parse_lineup(r[col["Lineup"]])
            if names is None:
                bad += 1
            else:
                entries.append(FieldEntry(eid, _number(r[col["TimeRemaining"]]), names))
        player = r[col["Player"]].strip()
        if player:
            key = normalize_name(player)
            live[key] = _number(r[col["FPTS"]])
            drafted[key] += _number(r[col["%Drafted"]]) / 100.0
    m = _CONTEST_ID.search(name) or _CONTEST_ID.search(path.name)
    hidden = sum(n is None for e in entries for n in e.names) / max(8 * len(entries), 1)
    logger.info(f"{path}: {len(entries):,} entries ({bad} unreadable), {hidden:.0%} of roster spots still hidden, live points for {len(live)} players")
    return Standings(tuple(entries), live, dict(drafted), m.group(1) if m else None)


def minutes_left_from_standings(standings: Standings, game_of: dict[str, str], max_rows: int = 20_000) -> dict[str, float]:
    """Game minutes left in every started game, solved from the standings' ``TimeRemaining``.

    Each entry's ``TimeRemaining`` is the sum over its eight players of the minutes left
    in their games: 48 for a hidden (not started) player, the game's remaining minutes
    for a visible one. That gives one linear equation per entry in the unknown minutes
    left per started game; thousands of entries pin them down by least squares. Rows
    off the first fit by a minute or more (a stale or odd entry) are dropped and the
    fit repeated.

    Example:
        An entry with 6 hidden players, 1 visible from ATL@CHA and 1 from MIN@PHX, and
        ``TimeRemaining`` 330 gives ``left(ATL@CHA) + left(MIN@PHX) = 330 - 6 * 48 = 42``.
    """
    step = max(len(standings.entries) // max_rows, 1)
    sample = standings.entries[::step]
    games = sorted({game_of[k] for e in sample for n in e.names if n is not None and (k := normalize_name(n)) in game_of})
    if not games:
        return {}
    pos = {g: i for i, g in enumerate(games)}
    a_rows: list[np.ndarray] = []
    b: list[float] = []
    for e in sample:
        row = np.zeros(len(games))
        keys = [normalize_name(n) for n in e.names if n is not None]
        if not all(k in game_of for k in keys):
            continue
        for k in keys:
            row[pos[game_of[k]]] += 1.0
        a_rows.append(row)
        b.append(e.time_left - GAME_MINUTES * sum(n is None for n in e.names))
    if not a_rows:
        return {}
    a, rhs = np.vstack(a_rows), np.asarray(b)
    sol, *_ = np.linalg.lstsq(a, rhs, rcond=None)
    fits = np.abs(a @ sol - rhs) < 1.0
    if all([fits.sum() >= len(games), not fits.all()]):
        sol, *_ = np.linalg.lstsq(a[fits], rhs[fits], rcond=None)
    return {g: float(np.clip(v, 0.0, GAME_MINUTES)) for g, v in zip(games, sol)}


def minutes_left_from_clock(elapsed: dict[str, float]) -> dict[str, float]:
    """Game minutes left from real minutes since each tip, taking a game as about 140 real minutes.

    Example:
        70 minutes after tip-off is about halftime: 24 minutes left.
    """
    return {g: GAME_MINUTES * float(np.clip(1.0 - t / GAME_CLOCK_MINUTES, 0.0, 1.0)) for g, t in elapsed.items()}


def condition_draws(fp: np.ndarray, cols: np.ndarray, live: np.ndarray, frac_left: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Simulated final points given what has already happened in started games.

    For a player with ``live`` points and a share ``r`` of his game left, the final is
    ``live + max(r * mean + sqrt(r) * (draw - mean), 0)``: the rest of the game is worth
    ``r`` of his projection on average, and its spread shrinks like the square root of
    the time left (a sum of roughly independent stretches of play). The draw keeps its
    correlation with teammates and the opponent, so game script still moves them
    together. Players in unstarted games are unchanged.

    Example:
        Projection 40, 30 points at halftime (``r = 0.5``): a draw of 52 finishes at
        30 + 20 + 0.71 * 12 = 58.5; a draw of 28 at 30 + 20 - 8.5 = 41.5.

    Args:
        fp: Draws x players, pre-game simulation.
        cols: Players in started games.
        live: Their points so far.
        frac_left: Share of their game left (0 when final).
        mean: Pre-game mean of every player.

    Returns:
        A conditioned copy of ``fp``.
    """
    out = np.array(fp, dtype=float, copy=True)
    if len(cols) == 0:
        return out
    m = mean[cols]
    rest = frac_left * m + np.sqrt(frac_left) * (out[:, cols] - m)
    out[:, cols] = live + np.maximum(rest, 0.0)
    return out


def hall_rows(eligible: np.ndarray, slots: tuple[int, ...]) -> list[tuple[np.ndarray, int]]:
    """Rows guaranteeing the chosen players can fill exactly these open slots.

    The open-slot version of the optimizer's ``_hall_rows``: for every group of open
    slots, at least as many chosen players must be eligible for one of them (Hall's
    theorem), so with exactly ``len(slots)`` players chosen a slot assignment exists.

    Example:
        Open ``SG`` and ``UTIL``: one row "at least 1 chosen player is SG-eligible" and,
        from the pair, "at least 2 chosen players are eligible for SG or UTIL", which
        everyone is.
    """
    best: dict[bytes, int] = {}
    for r in range(1, len(slots) + 1):
        for group in combinations(slots, r):
            key = eligible[:, list(group)].any(axis=1).tobytes()
            best[key] = max(best.get(key, 0), r)
    return [(np.frombuffer(k, dtype=bool), v) for k, v in best.items()]


def _prune(score: np.ndarray, open_idx: np.ndarray, eligible: np.ndarray, salary: np.ndarray, slots: tuple[int, ...], k: int) -> np.ndarray:
    """Open players among the ``k`` best by points or by points per dollar for some open slot."""
    keep: set[int] = set()
    value = score / np.maximum(salary, 1.0)
    for s in slots:
        idx = open_idx[eligible[open_idx, s]]
        for metric in (score, value):
            keep.update(idx[np.argsort(-metric[idx])[:k]].tolist())
    return np.array(sorted(keep), dtype=int)


def _solve(score: np.ndarray, cand: np.ndarray, spec: OpenSpec, salary: np.ndarray, rows: list[tuple[np.ndarray, int]]) -> tuple[int, ...] | None:
    """Best set of ``cand`` players for the open slots, or ``None`` if none fits."""
    if len(cand) < len(spec.slots):
        return None
    a = [np.ones(len(cand)), salary[cand]]
    lo = [float(len(spec.slots)), 0.0]
    hi = [float(len(spec.slots)), float(spec.budget)]
    for mask, need in rows:
        a.append(mask[cand].astype(float))
        lo.append(float(need))
        hi.append(np.inf)
    res = milp(-score[cand], constraints=LinearConstraint(np.vstack(a), lo, hi), integrality=np.ones(len(cand)), bounds=Bounds(0, 1), options={"disp": False})
    if res.x is None:
        return None
    return tuple(sorted(int(p) for p in cand[np.flatnonzero(res.x > 0.5)]))


def solve_completion(score: np.ndarray, spec: OpenSpec, salary: np.ndarray, eligible: np.ndarray, open_idx: np.ndarray, rows: list[tuple[np.ndarray, int]], k: int = 14) -> tuple[int, ...]:
    """Highest-scoring players for a lineup's open slots, within the salary left.

    The same MILP as the Classic optimizer restricted to the open slots and to players
    whose games have not started. It is solved on the ``k``-per-slot shortlist first and,
    if that leaves no feasible fill (a tight budget), on every open player.

    Returns:
        Chosen column indices (sorted), or ``()`` if nothing fits.
    """
    if not spec.slots:
        return ()
    got = _solve(score, _prune(score, open_idx, eligible, salary, spec.slots, k), spec, salary, rows)
    if got is None:
        got = _solve(score, open_idx, spec, salary, rows)
    return got or ()


def _complete_block(args: tuple[OpenSpec, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]) -> list[tuple[int, ...]]:
    spec, scores, salary, eligible, open_idx, k = args
    rows = hall_rows(eligible, spec.slots)
    return [solve_completion(row, spec, salary, eligible, open_idx, rows, k) for row in scores]


class CompletionSolver:
    """Fill the open slots of partly locked lineups, for many score vectors at once.

    Args:
        salary: Salary of every column.
        eligible: Columns x 8 Classic slot eligibility.
        open_idx: Columns that may be added (players whose games have not started).
        prune_k: Shortlist size per slot.
        workers: Processes to use.

    Example:
        >>> solver = CompletionSolver(salary, eligible, open_idx, workers=2)
        >>> fills = solver.run([(OpenSpec((1, 7), 9_800.0), draws[:200])])
        >>> fills[0][:3]
    """

    def __init__(self, salary: np.ndarray, eligible: np.ndarray, open_idx: np.ndarray, prune_k: int = 14, workers: int = 2) -> None:
        self._salary = np.asarray(salary, dtype=float)
        self._eligible = np.asarray(eligible, dtype=bool)
        self._open = np.asarray(open_idx, dtype=int)
        self._k = prune_k
        self._workers = workers

    def run(self, tasks: list[tuple[OpenSpec, np.ndarray]], block: int = 100) -> list[list[tuple[int, ...]]]:
        """One fill per score row of every task, in task order."""
        jobs = [(t, (spec, scores[i : i + block], self._salary, self._eligible, self._open, self._k)) for t, (spec, scores) in enumerate(tasks) for i in range(0, len(scores), block)]
        out: list[list[tuple[int, ...]]] = [[] for _ in tasks]
        try:
            with ProcessPoolExecutor(max_workers=self._workers) as ex:
                parts = list(ex.map(_complete_block, [j for _, j in jobs]))
        except (OSError, RuntimeError) as exc:
            logger.warning(f"process pool failed ({exc}); solving serially")
            parts = [_complete_block(j) for _, j in jobs]
        for (t, _), part in zip(jobs, parts):
            out[t].extend(part)
        return out


def match_slots(players: list[int], slots: list[int], eligible: np.ndarray) -> dict[int, int] | None:
    """Assign players to slots (slot index to player) by augmenting paths, or ``None`` if impossible."""
    match: dict[int, int] = {}

    def place(p: int, seen: set[int]) -> bool:
        for s in slots:
            if all([eligible[p, s], s not in seen]):
                seen.add(s)
                if any([s not in match, s in match and place(match.get(s, -1), seen)]):
                    match[s] = p
                    return True
        return False

    for p in players:
        if not place(p, set()):
            return None
    return match


class _Limits:
    """Exposure and pair counts for ``select_late_swap``; only players still open are ever limited."""

    def __init__(self, n_cols: int, n_entries: int, max_exposure: float | None, max_pair_exposure: float | None, player_max: dict[int, float] | None) -> None:
        general = n_entries + 1 if max_exposure is None else max(int(np.floor(max_exposure * n_entries + 1e-9)), 1)
        self.cap = np.full(n_cols, general, dtype=int)
        for p, share in (player_max or {}).items():
            self.cap[p] = max(int(np.floor(share * n_entries + 1e-9)), 0)
        self.pair_cap = None if max_pair_exposure is None else max(int(np.floor(max_pair_exposure * n_entries + 1e-9)), 1)
        self.used = np.zeros(n_cols, dtype=int)
        self.pairs: Counter[tuple[int, int]] = Counter()

    def allowed(self, lineup: tuple[int, ...], open_part: tuple[int, ...]) -> bool:
        if any(self.used[p] >= self.cap[p] for p in open_part):
            return False
        if self.pair_cap is None:
            return True
        return all(self.pairs[(min(p, q), max(p, q))] < self.pair_cap for p in open_part for q in lineup if q != p)

    def update(self, lineup: tuple[int, ...], open_part: tuple[int, ...], sign: int) -> None:
        for p in open_part:
            self.used[p] += sign
        opened = set(open_part)
        for i, p in enumerate(lineup):
            for q in lineup[i + 1 :]:
                if any([p in opened, q in opened]):
                    self.pairs[(min(p, q), max(p, q))] += sign


def select_late_swap(pm: PayoutMatrix, cands: list[tuple[int, ...]], cand_group: np.ndarray, entry_group: list[int], locked: dict[int, frozenset[int]], diversity: float, n_cols: int, max_exposure: float | None = None, max_pair_exposure: float | None = None, player_max: dict[int, float] | None = None, passes: int = 3) -> SwapPlan:
    """Choose one lineup per entry so the portfolio covers as many winning scenarios as possible.

    The objective is ``select_coverage``'s, averaged over draws:
    ``(1 - diversity) * (sum of payouts) + diversity * (best payout)``. The difference is
    that every entry already has locked players, so each entry may only take a candidate
    built on its own locked core (entries with the same core and open slots form a
    group and share candidates).

    1. Greedy: repeatedly take the (candidate, entry) pair with the largest gain, with
       lazy re-evaluation as in ``select_coverage`` (gains only shrink).
    2. Exchange passes: revisit each entry and give it the best candidate of its group
       given every other entry's choice. With ``diversity > 0`` a lineup's worth depends
       on the others, so the greedy order can leave an entry with a pick that a later
       one made redundant; these passes fix that.

    Limits count every entry's open players (the locked ones are settled): a player's
    share of entries, and the share holding any pair that includes an open player.

    Example:
        Ten entries all locked into Jokic, five of them also into Murray. The five with
        Murray choose among completions built on Jokic + Murray; the others on Jokic
        alone. If the late game's best value play is already in seven entries and the
        cap is 50%, the remaining entries look elsewhere.

    Args:
        pm: Payout matrix of the candidates.
        cands: Candidate lineups (column indices), matching the matrix columns.
        cand_group: Group of each candidate.
        entry_group: Group of each entry.
        locked: Locked columns of each group.
        diversity: Weight on the best-payout term, 0 to 1.
        n_cols: Number of columns (players).
        max_exposure: Optional cap on an open player's share of entries.
        max_pair_exposure: Optional cap on the share of entries holding a pair with an open player.
        player_max: Optional per-player caps, overriding ``max_exposure``.
        passes: Exchange passes after the greedy.

    Returns:
        The candidate chosen for each entry.
    """
    lam = float(np.clip(diversity, 0.0, 1.0))
    pay = pm.pay.tocsc()
    data, idx, ptr = pay.data, pay.indices, pay.indptr
    n_draws, n_cands = pay.shape
    ev = pm.stats["ev"].to_numpy(dtype=float)
    n_entries = len(entry_group)
    open_of = [tuple(p for p in lu if p not in locked[int(g)]) for lu, g in zip(cands, cand_group)]
    lim = _Limits(n_cols, n_entries, max_exposure, max_pair_exposure, player_max)
    by_group: dict[int, list[int]] = defaultdict(list)
    for j, g in enumerate(cand_group):
        by_group[int(g)].append(j)
    waiting: dict[int, list[int]] = defaultdict(list)
    for e, g in enumerate(entry_group):
        waiting[g].append(e)

    def gain(j: int, floor: np.ndarray) -> float:
        lo, hi = ptr[j], ptr[j + 1]
        cover = float(np.maximum(data[lo:hi] - floor[idx[lo:hi]], 0.0).sum()) / n_draws if lam > 0 else 0.0
        return (1.0 - lam) * ev[j] + lam * cover

    best = np.zeros(n_draws)
    bound = (1.0 - lam) * ev + lam * np.asarray(pay.sum(axis=0)).ravel() / n_draws
    dead = np.zeros(n_cands, dtype=bool)
    choice = [-1] * n_entries
    for _ in range(n_entries):
        open_groups = np.array([len(waiting[int(g)]) > 0 for g in cand_group])
        order = np.flatnonzero(open_groups & ~dead)
        j_best, g_best = -1, -np.inf
        for j in order[np.argsort(-bound[order], kind="stable")]:
            if bound[j] <= g_best:
                break
            if not lim.allowed(cands[j], open_of[j]):
                dead[j] = True
                continue
            bound[j] = gain(int(j), best)
            if bound[j] > g_best:
                j_best, g_best = int(j), float(bound[j])
        if j_best < 0:
            break
        e = waiting[int(cand_group[j_best])].pop(0)
        choice[e] = j_best
        dead[j_best] = True
        lim.update(cands[j_best], open_of[j_best], 1)
        lo, hi = ptr[j_best], ptr[j_best + 1]
        best[idx[lo:hi]] = np.maximum(best[idx[lo:hi]], data[lo:hi])
    forced = [e for e in range(n_entries) if choice[e] < 0]
    for e in forced:
        taken = set(choice)
        pool = [j for j in by_group[entry_group[e]] if j not in taken] or by_group[entry_group[e]]
        choice[e] = max(pool, key=lambda j: ev[j])
        lim.update(cands[choice[e]], open_of[choice[e]], 1)
    if forced:
        logger.warning(f"{len(forced)} entries had no candidate left within the exposure limits; given their best lineup by EV regardless")
    dense = np.zeros((n_draws, n_entries))
    for e, j in enumerate(choice):
        dense[idx[ptr[j] : ptr[j + 1]], e] = data[ptr[j] : ptr[j + 1]]
    for _ in range(passes):
        moved = 0
        for e in range(n_entries):
            j_old = choice[e]
            floor = np.delete(dense, e, axis=1).max(axis=1) if n_entries > 1 else np.zeros(n_draws)
            lim.update(cands[j_old], open_of[j_old], -1)
            taken = set(choice) - {j_old}
            options = [j for j in by_group[entry_group[e]] if all([j not in taken, any([j == j_old, lim.allowed(cands[j], open_of[j])])])]
            j_new = max(options, key=lambda j: gain(j, floor))
            if gain(j_new, floor) <= gain(j_old, floor) + 1e-12:
                j_new = j_old
            lim.update(cands[j_new], open_of[j_new], 1)
            if j_new != j_old:
                choice[e] = j_new
                dense[:, e] = 0.0
                dense[idx[ptr[j_new] : ptr[j_new + 1]], e] = data[ptr[j_new] : ptr[j_new + 1]]
                moved += 1
        if moved == 0:
            break
    objective = (1.0 - lam) * float(ev[choice].sum()) + lam * float(dense.max(axis=1).mean())
    return SwapPlan(tuple(choice), tuple(forced), objective)
