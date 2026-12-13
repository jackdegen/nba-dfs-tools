from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nba_sim.contest import PayoutCurve, blended_scores, evaluate_contest, field_lineups, ownership
from nba_sim.lateswap import CompletionSolver, Entry, OpenSpec, Standings, condition_draws, match_slots, minutes_left_from_clock, minutes_left_from_standings, read_entries, read_standings, select_late_swap, write_entries
from nba_sim.market import normalize_name
from nba_sim.optimizer import CLASSIC_SLOTS, ClassicOptimizer, ClassicRules
from nba_sim.pool import SlatePool
from nba_sim.portfolio import apply_scratch, audit_many, paired_difference, payout_matrix
from run_slate import DEFAULT_CAPS, build_parser, market_engine, player_limits, sim_config, slate_lines

logger = logging.getLogger("late_swap")

EASTERN = ZoneInfo("America/New_York")
TIME_FORMATS: tuple[str, ...] = ("%Y-%m-%d %H:%M", "%Y-%m-%d %I:%M%p", "%H:%M", "%I:%M%p", "%I:%M %p", "%I%p")


@dataclass(slots=True)
class Columns:
    """Simulation columns: the pool's players, then fixed-value extras.

    An extra is a player who matters but has no simulation: a locked player outside the
    pool (left out by ``--require-line``, ruled out, or simply unpriced) whose live points
    are known, or a player in one of your entries who is no longer in the pool. Extras
    score their fixed value in every draw and are never added to a lineup.

    Attributes:
        names: Player name of each column.
        ids: DK ID of each column.
        salary: Salary of each column.
        eligible: Classic slot eligibility of each column.
        game: Game of each column.
        n_pool: Columns that are pool players.
        values: Fixed points of each extra, in order.
        by_id: Column of each DK ID.
        by_key: Column of each normalized name.
    """

    names: list[str]
    ids: list[int]
    salary: list[float]
    eligible: list[np.ndarray]
    game: list[str]
    n_pool: int
    values: list[float] = field(default_factory=list)
    by_id: dict[int, int] = field(default_factory=dict)
    by_key: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_pool(cls, players: pd.DataFrame) -> Columns:
        """Columns for the pool players, in simulation order."""
        elig = [np.array([s in rp.split("/") for s in CLASSIC_SLOTS]) for rp in players["Roster Position"]]
        cols = cls(players["Name"].tolist(), players["ID"].astype(int).tolist(), players["Salary"].astype(float).tolist(), elig, players["game"].tolist(), len(players))
        cols.by_id = {pid: i for i, pid in enumerate(cols.ids)}
        cols.by_key = {normalize_name(n): i for i, n in enumerate(cols.names)}
        return cols

    def get(self, row: pd.Series, value: float) -> int:
        """Column of a salary-file player, adding an extra worth ``value`` if he has none."""
        pid = int(row["ID"])
        if pid in self.by_id:
            return self.by_id[pid]
        j = len(self.ids)
        self.names.append(str(row["Name"]))
        self.ids.append(pid)
        self.salary.append(float(row["Salary"]))
        self.eligible.append(np.array([s in str(row["Roster Position"]).split("/") for s in CLASSIC_SLOTS]))
        self.game.append(str(row["game"]))
        self.values.append(float(value))
        self.by_id[pid] = j
        self.by_key.setdefault(str(row["key"]), j)
        return j

    @property
    def size(self) -> int:
        """Total columns."""
        return len(self.ids)

    @property
    def salary_array(self) -> np.ndarray:
        """Salaries as an array."""
        return np.asarray(self.salary, dtype=float)

    @property
    def eligible_array(self) -> np.ndarray:
        """Slot eligibility as a columns x 8 array."""
        return np.vstack(self.eligible)

    def widen(self, fp: np.ndarray) -> np.ndarray:
        """Pool draws with the extras' fixed points appended."""
        if not self.values:
            return fp
        return np.hstack([fp, np.broadcast_to(np.asarray(self.values, dtype=float), (len(fp), len(self.values)))])


@dataclass(frozen=True, slots=True)
class EntryState:
    """One of your entries as late swap sees it.

    Attributes:
        entry: The entry as read.
        locked_slots: Slots whose player's game has started.
        locked: Columns of those players.
        spec: Open slots and the salary left for them.
        keep: The entry's current lineup as columns (``None`` if it has empty slots).
    """

    entry: Entry
    locked_slots: tuple[int, ...]
    locked: tuple[int, ...]
    spec: OpenSpec
    keep: tuple[int, ...] | None

    @property
    def group_key(self) -> tuple[tuple[int, ...], OpenSpec]:
        """Entries with the same locked core and open slots share candidates."""
        return tuple(sorted(self.locked)), self.spec


def build_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Late swap options: the slate run's, plus the entries, standings and clock."""
    ap = build_parser()
    ap.description = "Late swap for DraftKings NBA Classic entries"
    ap.add_argument("--entries", type=Path, required=True, help="DraftKings entries file (Upcoming > Edit Entries > Export, DKEntries.csv)")
    ap.add_argument("--standings", type=Path, default=None, help="contest standings export (CSV or zip) downloaded after the first tip: real opponents' locked players and live points")
    ap.add_argument("--contest-id", default=None, help="contest to swap when the entries file has several (default: the standings' contest, else the one with most entries)")
    ap.add_argument("--now", default=None, help="current time, Eastern ('19:45', '7:45PM' or '2026-12-12 19:45'); games tipped by then count as started (default: only what the entries file and standings show, or this machine's clock if they show nothing)")
    ap.add_argument("--game-left", action="append", default=None, metavar="TEAM=MINUTES", help="game minutes left in a started game, overriding the estimate (repeatable), e.g. 'DEN=12' or 'DEN=0' when final")
    ap.add_argument("--swap-solves", type=int, default=400, help="lineup fills solved per locked core (half single-draw optimal, half blended)")
    ap.add_argument("--swap-pool", type=int, default=150, help="candidates kept per locked core after screening")
    return ap.parse_args(argv)


def salary_table(path: Path) -> pd.DataFrame:
    """Every player on the salary file with his name key, game and tip time (Eastern)."""
    try:
        dk = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, pd.errors.ParserError) as exc:
        logger.error(f"could not read {path}: {exc}")
        raise
    if (dk["Roster Position"] == "CPT").any():
        raise SystemExit("late swap is Classic only: every Showdown player locks at the single tip")
    tip = pd.to_datetime(dk["Game Info"].str.extract(r"(\d{2}/\d{2}/\d{4} \d{1,2}:\d{2}[AP]M)")[0], format="%m/%d/%Y %I:%M%p", errors="coerce")
    status = dk["Status"].fillna("") if "Status" in dk.columns else pd.Series("", index=dk.index)
    return dk.assign(key=dk["Name"].map(normalize_name), game=dk["Game Info"].str.split(" ").str[0], tip=tip, status=status)


def parse_now(text: str | None, slate_day: pd.Timestamp) -> datetime | None:
    """``--now`` as a naive Eastern time on the slate's day (or the date given)."""
    if text is None:
        return None
    for fmt in TIME_FORMATS:
        try:
            t = datetime.strptime(text.strip().upper() if "%p" in fmt else text.strip(), fmt)
        except ValueError:
            continue
        return t if "%Y" in fmt else datetime.combine(slate_day.date(), t.time())
    raise SystemExit(f"--now: could not read {text!r}; use '19:45', '7:45PM' or '2026-12-12 19:45'")


def pick_contest(entries: list[Entry], standings: Standings | None, contest_id: str | None) -> list[Entry]:
    """Entries of the contest to swap."""
    by_contest: dict[str, list[Entry]] = defaultdict(list)
    for e in entries:
        by_contest[e.contest_id].append(e)
    from_standings = standings.contest_id if standings is not None else None
    want = contest_id or (from_standings if from_standings in by_contest else None) or max(by_contest, key=lambda c: len(by_contest[c]))
    if want not in by_contest:
        raise SystemExit(f"--contest-id {want}: not in the entries file (contests: {', '.join(by_contest)})")
    chosen = by_contest[want]
    others = {c: len(v) for c, v in by_contest.items() if c != want}
    logger.info(f"contest {want} ({chosen[0].contest_name}): {len(chosen)} entries" + (f"; left unchanged: {others}" if others else ""))
    if all([from_standings is not None, from_standings != want]):
        logger.warning(f"the standings are for contest {from_standings}, not {want}; its field and live points are used anyway")
    return chosen


def started_games(dk: pd.DataFrame, entries: list[Entry], standings: Standings | None, now: datetime | None) -> tuple[set[str], datetime | None]:
    """Games that have tipped, from DK's lock marks, the standings' revealed players and ``--now``.

    Without any of these the machine clock (Eastern) is used, and said so in the log;
    pass ``--now`` if this machine's clock is off.
    """
    game_of_id = dict(zip(dk["ID"].astype(int), dk["game"]))
    game_of_key = dict(zip(dk["key"], dk["game"]))
    marked = {game_of_id[i] for e in entries for i, m in zip(e.ids, e.marked) if all([m, i in game_of_id])}
    seen = {game_of_key[k] for fe in (standings.entries if standings is not None else ()) for n in fe.names if n is not None and (k := normalize_name(n)) in game_of_key}
    if all([now is None, not marked, not seen]):
        now = datetime.now(EASTERN).replace(tzinfo=None)
        logger.info(f"no lock marks or standings: using this machine's clock, {now:%H:%M} Eastern (pass --now if it is off)")
    by_clock = set(dk.loc[dk["tip"] <= now, "game"]) if now is not None else set()
    started = marked | seen | by_clock
    tips = dk.groupby("game")["tip"].min()
    logger.info(f"started: {', '.join(f'{g} ({tips[g]:%H:%M})' for g in sorted(started, key=lambda g: tips[g])) or 'none'}; still open: {', '.join(f'{g} ({tips[g]:%H:%M})' for g in sorted(set(tips.index) - started, key=lambda g: tips[g])) or 'none'}")
    return started, now


def minutes_left(started: set[str], dk: pd.DataFrame, standings: Standings | None, now: datetime | None, overrides: list[str] | None) -> dict[str, float]:
    """Game minutes left in each started game: ``--game-left``, else the standings, else the clock, else a full game."""
    left = {g: 48.0 for g in started}
    tips = dk.groupby("game")["tip"].min()
    if now is not None:
        left |= minutes_left_from_clock({g: (now - tips[g]).total_seconds() / 60.0 for g in started})
    if standings is not None:
        fitted = minutes_left_from_standings(standings, dict(zip(dk["key"], dk["game"])))
        left |= {g: v for g, v in fitted.items() if g in started}
    team_game = dict(zip(dk["TeamAbbrev"], dk["game"]))
    for spec in overrides or []:
        team, sep, value = spec.partition("=")
        game = team_game.get(team.strip().upper())
        if any([not sep, game is None]):
            raise SystemExit(f"--game-left expects TEAM=MINUTES with a team on the slate, got {spec!r}")
        left[game] = float(np.clip(float(value), 0.0, 48.0))
    if left:
        logger.info("game minutes left: " + ", ".join(f"{g} {v:.1f}" for g, v in sorted(left.items())))
    return left


def entry_states(entries: list[Entry], dk: pd.DataFrame, cols: Columns, started: set[str], live: dict[str, float], salary_cap: int) -> list[EntryState]:
    """Locked slots, open slots, salary left and current lineup of each entry."""
    row_of = {int(i): r for i, r in zip(dk["ID"].astype(int), dk.to_dict("records"))}
    unknown = sorted({i for e in entries for i in e.ids if all([i is not None, i not in row_of])})
    if unknown:
        raise SystemExit(f"player IDs {unknown[:5]} in the entries file are not on {len(row_of)}-player salary file; download DKSalaries.csv for this contest")
    states: list[EntryState] = []
    for e in entries:
        locked_slots = tuple(s for s, (i, m) in enumerate(zip(e.ids, e.marked)) if all([i is not None, any([m, i is not None and row_of[i]["game"] in started])]))
        locked = tuple(cols.get(pd.Series(row_of[e.ids[s]]), live.get(row_of[e.ids[s]]["key"], 0.0)) for s in locked_slots)
        open_slots = tuple(s for s in range(len(CLASSIC_SLOTS)) if s not in locked_slots)
        budget = salary_cap - sum(cols.salary[c] for c in locked)
        current = [cols.get(pd.Series(row_of[e.ids[s]]), 0.0) for s in open_slots if e.ids[s] is not None]
        keep = tuple(sorted([*locked, *current])) if len(current) == len(open_slots) else None
        states.append(EntryState(e, locked_slots, locked, OpenSpec(open_slots, float(budget)), keep))
    n_locked = [len(s.locked_slots) for s in states]
    logger.info(f"your entries: {np.mean(n_locked):.1f} of 8 players locked on average ({min(n_locked)} to {max(n_locked)}); {sum(s.keep is None for s in states)} with empty slots")
    return states


def noisy_means(mean: np.ndarray, n: int, sigma: float, casual_share: float, casual_sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Field projections: the pre-game means with each entrant's own multiplicative noise (as ``field_lineups``)."""
    n_casual = int(round(min(max(casual_share, 0.0), 1.0) * n))
    sig = np.r_[np.full(n - n_casual, sigma), np.full(n_casual, casual_sigma)][rng.permutation(n)][:, None]
    return mean[None, :] * np.exp(sig * rng.standard_normal((n, len(mean))))


def field_cores(standings: Standings, own: set[str], dk: pd.DataFrame, cols: Columns, args: argparse.Namespace, salary_cap: int) -> dict[tuple[tuple[int, ...], OpenSpec], int]:
    """Opponents' revealed players and open slots, grouped: locked core and open slots to number of opponents.

    Every opponent's players in started games are known exactly. Up to ``--field``
    opponents are kept, chosen at random; your own entries are left out.
    """
    rng = np.random.default_rng(args.seed + 41)
    rows = {k: r for k, r in zip(dk["key"], dk.to_dict("records"))}
    opp = [e for e in standings.entries if e.entry_id not in own]
    keep = [opp[i] for i in sorted(rng.choice(len(opp), size=min(args.field, len(opp)), replace=False))]
    groups: dict[tuple[tuple[int, ...], OpenSpec], int] = defaultdict(int)
    dropped = 0
    for fe in keep:
        keys = [normalize_name(n) for n in fe.names if n is not None]
        if not all(k in rows for k in keys):
            dropped += 1
            continue
        vis = tuple(sorted(cols.get(pd.Series(rows[k]), standings.live.get(k, 0.0)) for k in keys))
        spec = OpenSpec(tuple(s for s, n in enumerate(fe.names) if n is None), float(salary_cap - sum(cols.salary[c] for c in vis)))
        groups[(vis, spec)] += 1
    if dropped:
        logger.warning(f"{dropped} opponent lineups name players not on the salary file; left out of the field")
    logger.info(f"real field: {sum(groups.values()):,} of {len(opp):,} opponents kept, {len(groups):,} distinct locked cores")
    return dict(groups)


def real_field(groups: dict[tuple[tuple[int, ...], OpenSpec], int], solver: CompletionSolver, mean: np.ndarray, args: argparse.Namespace) -> list[tuple[int, ...]]:
    """Opponents' lineups: revealed players as entered, hidden ones filled by the field model.

    The hidden players were picked before lock, so they are filled the way the
    simulated field is built: the best fit for that entry's open slots and salary left,
    on the pre-game projections with the entrant's own noise (``--field-noise``, with a
    ``--casual-share`` at ``--casual-noise``). With ``--field-solves`` below the field
    size, cores share fills in proportion to how many opponents hold them.
    """
    rng = np.random.default_rng(args.seed + 42)
    n_solve = sum(groups.values()) if args.field_solves is None else max(args.field_solves, len(groups))
    total = sum(groups.values())
    plan = [(key, n, min(n, max(1, int(np.ceil(n_solve * n / total))))) for key, n in groups.items()]
    tasks = [(key[1], noisy_means(mean, k, args.field_noise, args.casual_share, args.casual_noise, rng)) for key, _, k in plan if key[1].slots]
    fills = iter(solver.run(tasks))
    field_out: list[tuple[int, ...]] = []
    for (vis, spec), n, k in plan:
        got = [f for f in next(fills) if f] if spec.slots else [()]
        if not got:
            continue
        field_out.extend(tuple(sorted([*vis, *got[i % len(got)]])) for i in rng.permutation(n))
    logger.info(f"real field: {len(field_out):,} lineups, {sum(k for _, _, k in plan):,} hidden-player fills solved")
    return field_out


def generate_candidates(states: list[EntryState], groups: list[tuple[tuple[int, ...], OpenSpec]], solver: CompletionSolver, gen_fp: np.ndarray, mean: np.ndarray, args: argparse.Namespace) -> list[list[tuple[int, ...]]]:
    """Candidate lineups for every locked core: fills optimal in single draws and in blends of a draw with the mean, plus the current lineups."""
    rng = np.random.default_rng(args.seed + 43)
    half = max(args.swap_solves // 2, 1)
    tasks = []
    for _, spec in groups:
        rows = rng.choice(len(gen_fp), size=min(2 * half, len(gen_fp)), replace=False)
        pure = gen_fp[rows[:half]]
        blend = blended_scores(gen_fp[rows[half:]], mean, args.blend_low, args.blend_high, int(rng.integers(1 << 31)))
        tasks.append((spec, np.vstack([pure, blend])))
    fills = solver.run(tasks)
    out: list[list[tuple[int, ...]]] = []
    for (locked, spec), got in zip(groups, fills):
        keeps = [s.keep for s in states if all([s.group_key == (locked, spec), s.keep is not None])]
        out.append(list(dict.fromkeys([*keeps, *(tuple(sorted([*locked, *f])) for f in got if f)])))
    logger.info(f"candidates: {sum(map(len, out)):,} across {len(groups)} locked cores ({args.swap_solves} fills solved per core)")
    return out


def screen(cands: list[list[tuple[int, ...]]], keeps: set[tuple[int, ...]], fp: np.ndarray, field_list: list[tuple[int, ...]], payout: PayoutCurve, scale: float, args: argparse.Namespace) -> list[list[tuple[int, ...]]]:
    """Each core's best ``--swap-pool`` candidates, half by expected payout and half by top-0.1% rate, plus the current lineups."""
    flat = [lu for group in cands for lu in group]
    stats = evaluate_contest(flat, fp, field_list, payout, workers=args.workers, scale=scale)
    out: list[list[tuple[int, ...]]] = []
    start = 0
    half = max(args.swap_pool // 2, 1)
    for group in cands:
        part = stats.iloc[start : start + len(group)]
        start += len(group)
        by_ev = part["ev"].to_numpy().argsort()[::-1][:half]
        by_top = part["top01"].to_numpy().argsort()[::-1]
        chosen = list(dict.fromkeys([*by_ev.tolist(), *by_top.tolist()]))[: args.swap_pool]
        out.append(list(dict.fromkeys([*(lu for lu in group if lu in keeps), *(group[i] for i in chosen)])))
    return out


def slot_ids(state: EntryState, lineup: tuple[int, ...], cols: Columns) -> tuple[int, ...]:
    """DK player ID per slot: locked players where they are, the rest placed in the open slots."""
    if lineup == state.keep:
        return tuple(int(i) for i in state.entry.ids)
    open_players = [c for c in lineup if c not in set(state.locked)]
    match = match_slots(open_players, list(state.spec.slots), cols.eligible_array)
    if match is None:
        raise RuntimeError(f"entry {state.entry.entry_id}: chosen players do not fit the open slots")
    ids = list(state.entry.ids)
    for s, c in match.items():
        ids[s] = cols.ids[c]
    return tuple(int(i) for i in ids)


def changes_table(states: list[EntryState], new_ids: list[tuple[int, ...]], swap_stats: pd.DataFrame, keep_stats: pd.DataFrame, names: dict[int, str]) -> pd.DataFrame:
    """One row per entry: players before and after per slot, slots changed, and both lineups' audit numbers."""
    rows = []
    for k, (st, ids) in enumerate(zip(states, new_ids)):
        row: dict[str, object] = {"entry_id": st.entry.entry_id}
        for s, slot in enumerate(CLASSIC_SLOTS):
            before = names.get(st.entry.ids[s], "") if st.entry.ids[s] is not None else ""
            after = names.get(ids[s], str(ids[s]))
            row[slot] = after if before == after else f"{before} -> {after}"
        row["locked"] = len(st.locked_slots)
        row["changed"] = sum(a != b for a, b in zip(st.entry.ids, ids))
        for label, stats in (("keep", keep_stats), ("swap", swap_stats)):
            row |= {f"{label}_{m}": float(stats.iloc[k][m]) for m in ("ev", "top1", "top01", "mean", "p99")}
        rows.append(row)
    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> pd.DataFrame:
    """Late swap: re-fill every entry's open slots for the best portfolio given what has happened."""
    cfg = sim_config(args)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    dk = salary_table(args.salaries)
    standings = read_standings(args.standings) if args.standings is not None else None
    entries = pick_contest(read_entries(args.entries), standings, args.contest_id)
    started, now = started_games(dk, entries, standings, parse_now(args.now, dk["tip"].min()))
    left = minutes_left(started, dk, standings, now, args.game_left)
    pool = SlatePool(cfg, slate_lines(args.lines)).build()
    if pool.contest_format != "classic":
        raise SystemExit("late swap is Classic only")
    eng, res, _, _ = market_engine(cfg, pool)
    players = res.players
    cols = Columns.from_pool(players)
    live = standings.live if standings is not None else {}
    pool_games = players["game"].to_numpy()
    in_started = np.isin(pool_games, sorted(started))
    known = np.array([k in live for k in players["key"]])
    cond = np.flatnonzero(in_started & known)
    if all([in_started.any(), standings is None]):
        logger.warning("games have started but no --standings were given: locked players are simulated from their pre-game projections")
    live_pts = np.array([live.get(k, 0.0) for k in players.loc[cond, "key"]])
    frac = np.array([left.get(g, 48.0) / 48.0 for g in pool_games[cond]])
    pre_mean = res.fp.mean(axis=0)
    open_idx = np.flatnonzero(~in_started & (players["status"].to_numpy() != "OUT"))
    tips = players["ID"].map(dict(zip(dk["ID"], dk["tip"])))
    next_tip = tips[~in_started].min() if (~in_started).any() else None
    q = np.zeros(len(players), dtype=bool)
    if all([args.q_scratch > 0, next_tip is not None]):
        q = (players["status"].to_numpy() == "Q") & ~in_started & ((tips - next_tip).dt.total_seconds().fillna(1e9).to_numpy() / 60.0 <= args.q_window)
        if q.any():
            logger.info(f"questionable in the next window, ruled out in {args.q_scratch:.0%} of draws: {', '.join(players.loc[q, 'Name'])}")

    states = entry_states(entries, dk, cols, started, live, cfg.salary_cap)
    own = {e.entry_id for e in entries}
    cores = field_cores(standings, own, dk, cols, args, cfg.salary_cap) if standings is not None else {}

    def draws(fp: np.ndarray, seed: int) -> np.ndarray:
        return cols.widen(condition_draws(apply_scratch(fp, q, args.q_scratch, seed), cond, live_pts, frac, pre_mean))

    solver = CompletionSolver(cols.salary_array, cols.eligible_array, open_idx, cfg.prune_top_k, cfg.workers)
    if standings is not None:
        field_list = real_field(cores, solver, np.r_[pre_mean, np.zeros(cols.size - len(pre_mean))], args)
        entries_total = args.contest_size or len(standings.entries)
    else:
        logger.info(f"no standings: simulated field of {args.field} lineups from pre-game projections")
        field_mean = pre_mean * np.where(q, 1.0 - 0.5 * args.q_scratch, 1.0)
        opt = ClassicOptimizer(players, ClassicRules(cfg.salary_cap, 7, cfg.prune_top_k), cfg.workers)
        field_list = field_lineups(opt, field_mean, args.field, args.field_noise, cfg.seed + 7, args.field_solves, args.casual_share, args.casual_noise)
        entries_total = args.contest_size or args.field + 1
    scale = (entries_total - 1) / len(field_list)
    payout = PayoutCurve(field_size=entries_total - 1, paid_fraction=args.paid_fraction, first_share=args.first_share, rake=args.rake)

    gen_fp = draws(res.fp, cfg.seed + 21)
    groups = list(dict.fromkeys(s.group_key for s in states))
    gidx = {g: i for i, g in enumerate(groups)}
    widen_mean = gen_fp.mean(axis=0)
    cands = generate_candidates(states, groups, solver, gen_fp, widen_mean, args)
    keeps = {s.keep for s in states if s.keep is not None}
    cands = screen(cands, keeps, draws(eng.draw(cfg.seed + 3, args.search_sims).fp, cfg.seed + 23), field_list, payout, scale, args)
    flat = [lu for group in cands for lu in group]
    cand_group = np.array([g for g, group in enumerate(cands) for _ in group])
    sel_fp = draws(eng.draw(cfg.seed + 1, args.eval_sims).fp, cfg.seed + 25)
    pm = payout_matrix(flat, sel_fp, field_list, payout, scale, workers=cfg.workers)
    cap_exp = DEFAULT_CAPS["classic"][0] if args.cap_exposure is None else args.cap_exposure
    cap_pair = DEFAULT_CAPS["classic"][1] if args.cap_pair is None else args.cap_pair
    p_max = player_limits(args.max_player, players, "--max-player")
    if args.min_player:
        logger.warning("--min-player is not applied in late swap")
    plan = select_late_swap(pm, flat, cand_group, [gidx[s.group_key] for s in states], {i: frozenset(g[0]) for i, g in enumerate(groups)}, args.diversity, cols.size, cap_exp, cap_pair, p_max)
    swap = [flat[j] for j in plan.choice]
    keep = [s.keep if s.keep is not None else lu for s, lu in zip(states, swap)]

    audit_fp = draws(eng.draw(cfg.seed + 5, args.audit_sims).fp, cfg.seed + 27)
    (m_swap, s_swap), (m_keep, s_keep) = audit_many([swap, keep], audit_fp, field_list, payout, scale, workers=cfg.workers)
    diff, se = paired_difference(s_swap.attrs["totals"], s_keep.attrs["totals"], len(states))
    logger.info(f"audit on {len(audit_fp):,} fresh draws: keep ROI {m_keep['roi']:+.1%}, late swap ROI {m_swap['roi']:+.1%} [gain {diff:+.1%} ± {se:.1%}]; P(any top 1%) {m_keep['p_any_top1']:.1%} -> {m_swap['p_any_top1']:.1%}, P(any top 0.1%) {m_keep['p_any_top01']:.1%} -> {m_swap['p_any_top01']:.1%}")

    new_ids = [slot_ids(s, lu, cols) for s, lu in zip(states, swap)]
    names = dict(zip(dk["ID"].astype(int), dk["Name"]))
    changes = changes_table(states, new_ids, s_swap, s_keep, names)
    n_changed = int((changes["changed"] > 0).sum())
    logger.info(f"{n_changed} of {len(states)} entries changed, {int(changes['changed'].sum())} slots in all")
    exposure = exposure_change(states, new_ids, names, field_list, cols)
    if len(exposure):
        logger.info("open players (entries before -> after, field own): " + ", ".join(f"{r.Name} {r.before}->{r.after} ({r.field_own:.0%})" for r in exposure.head(12).itertuples()))
    write_entries([s.entry for s in states], new_ids, cfg.out_dir / "DKEntries_lateswap.csv")
    changes.to_csv(cfg.out_dir / "lateswap.csv", index=False)
    exposure.to_csv(cfg.out_dir / "lateswap_exposure.csv", index=False)
    report = {"contest_id": entries[0].contest_id, "entries": len(states), "started": sorted(started), "minutes_left": left, "contest_size": entries_total, "field": len(field_list), "real_field": standings is not None, "keep": m_keep, "swap": m_swap, "gain": diff, "gain_se": se, "forced": len(plan.forced)}
    (cfg.out_dir / "lateswap.json").write_text(json.dumps(report, indent=2, default=str))
    logger.info(f"wrote {cfg.out_dir}: DKEntries_lateswap.csv (upload this), lateswap.csv, lateswap_exposure.csv, lateswap.json")
    return changes


def exposure_change(states: list[EntryState], new_ids: list[tuple[int, ...]], names: dict[int, str], field_list: list[tuple[int, ...]], cols: Columns) -> pd.DataFrame:
    """Entries holding each open player before and after, with his ownership in the field."""
    before: dict[int, int] = defaultdict(int)
    after: dict[int, int] = defaultdict(int)
    for st, ids in zip(states, new_ids):
        for s in st.spec.slots:
            if st.entry.ids[s] is not None:
                before[st.entry.ids[s]] += 1
            after[ids[s]] += 1
    own = ownership(field_list, cols.size)
    rows = [{"Name": names.get(pid, str(pid)), "ID": pid, "before": before.get(pid, 0), "after": after.get(pid, 0), "field_own": float(own[cols.by_id[pid]]) if pid in cols.by_id else 0.0} for pid in set(before) | set(after)]
    if not rows:
        return pd.DataFrame(columns=["Name", "ID", "before", "after", "field_own"])
    return pd.DataFrame(rows).sort_values(["after", "before"], ascending=False).reset_index(drop=True)


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(build_args())


if __name__ == "__main__":
    main()
