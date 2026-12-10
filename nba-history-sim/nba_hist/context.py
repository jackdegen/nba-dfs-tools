"""Which historical team-games look like tonight: key players, scenarios and similarity weights.

For each team, the impactful players (keys) define its context. Tonight each key is in,
out, or uncertain. A historical team-game matches when every key who is in tonight
played in it and every key who is out did not. Matching games are what the rest of the
team's projections and joint draws are built from; near-misses count less, in
proportion to how impactful the mismatched player is (see ``SimilarityConfig``).

Example:
    Knicks tonight: Towns out; Brunson, Anunoby, Hart and Bridges in. Exact matches are
    the Knicks games Towns missed while those four played. A game where Towns sat and
    Bridges also sat still counts, at a discount for Bridges' impact; a game where Towns
    played counts almost nothing.
"""

import logging
from dataclasses import dataclass, field
from itertools import product

import numpy as np
import pandas as pd

from nba_hist.box import PLAYED, TeamHistory
from nba_hist.config import KeyPlayerConfig, RecencyConfig, SimilarityConfig
from nba_hist.slate import OUT, QUESTIONABLE

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Tonight:
    """One player's status tonight for his team.

    Attributes:
        status: active, questionable or out.
        scratch: Chance he sits (0 active, 1 out).
    """

    status: str
    scratch: float


@dataclass(frozen=True, slots=True)
class KeyPlayer:
    """An impactful player whose presence defines the team's context.

    Attributes:
        key: Name key.
        name: Display name.
        col: Column in the team's history arrays.
        impact: Recency-weighted DK points per game he played for this team.
        minutes: Recency-weighted minutes per game played.
        games: Games played for this team in the window.
        tonight: Status tonight (``out`` for departed players).
        scratch: Chance he sits tonight.
        departed: No longer on this team's roster.
    """

    key: str
    name: str
    col: int
    impact: float
    minutes: float
    games: int
    tonight: str
    scratch: float
    departed: bool


@dataclass(frozen=True, slots=True)
class Scenario:
    """One world for a team: which uncertain key players sit, and how likely it is."""

    sits: frozenset[str]
    prob: float

    def label(self, names: dict[str, str]) -> str:
        """Readable description, e.g. ``"Giannis Antetokounmpo sits"`` or ``"all play"``."""
        return "all play" if not self.sits else ", ".join(sorted(names.get(k, k) for k in self.sits)) + " sit"


@dataclass(frozen=True, slots=True)
class GameWeights:
    """Each visible team-game's weight for one scenario.

    Attributes:
        weight: Recency times similarity.
        similarity: Product of mismatch penalties (1 for an exact match).
        exact: Games matching every active constraint.
        required: Key name key to True (must have played) / False (must have been absent).
        penalty: Key name key to his per-game factor (1 where he matched, his penalty
            where he did not; 0 in strict mode).
        recency: The recency part of ``weight``.
        released: Constraints dropped because no game could satisfy them, or released by
            strict mode, with the reason.
    """

    weight: np.ndarray
    similarity: np.ndarray
    exact: np.ndarray
    required: dict[str, bool]
    penalty: dict[str, np.ndarray]
    recency: np.ndarray
    released: list[tuple[str, str]]

    def without(self, key: str) -> np.ndarray:
        """Weights with one key's own constraint removed.

        A player's own estimate should not be judged on whether he himself played (his
        healthy DNPs are part of his outcome), only on his teammates' statuses.
        """
        if key not in self.penalty:
            return self.weight
        w = self.recency.copy()
        for k, f in self.penalty.items():
            if k != key:
                w = w * f
        return w

    @property
    def total(self) -> float:
        """Sum of weights (equivalent recent, fully matching games)."""
        return float(self.weight.sum())

    @property
    def ess(self) -> float:
        """Kish effective sample size of the weighted games."""
        w = self.weight
        return float(w.sum() ** 2 / max((w**2).sum(), 1e-12))


@dataclass(slots=True)
class TeamContext:
    """A team's history as of one date, its key players and tonight's scenarios.

    Build with :meth:`build`; then :meth:`weights` gives each scenario's game weights.
    """

    team: str
    hist: TeamHistory
    upto: int
    season: int
    keys: list[KeyPlayer]
    recency: np.ndarray
    scenarios: list[Scenario]
    roster: dict[str, Tonight]
    notes: list[str] = field(default_factory=list)

    @classmethod
    def build(cls, hist: TeamHistory, when: pd.Timestamp, season: int, roster: dict[str, Tonight], key_cfg: KeyPlayerConfig, rec_cfg: RecencyConfig, max_branch: int) -> TeamContext:
        """Context for ``hist.team`` on ``when`` from games strictly before it.

        Args:
            hist: The team's history arrays.
            when: Date of the game being projected.
            season: That game's season.
            roster: Tonight's roster, name key to status. Players in the history but not
                here are no longer on the team.
            key_cfg: Key-player thresholds.
            rec_cfg: Recency weights.
            max_branch: Most uncertain key players to branch scenarios on.
        """
        upto = hist.before(when)
        rec = hist.recency(upto, rec_cfg.team_half_life, rec_cfg.prior_season_weight, season)
        ctx = cls(hist.team, hist, upto, season, [], rec, [], roster)
        ctx.keys = ctx._find_keys(key_cfg)
        ctx.scenarios = ctx._scenarios(max_branch)
        return ctx

    def _find_keys(self, cfg: KeyPlayerConfig) -> list[KeyPlayer]:
        h, t = self.hist, self.upto
        if t == 0:
            self.notes.append("no history for this team before tonight")
            return []
        lo = max(0, t - cfg.departed_window)
        played = h.status[lo:t] == PLAYED
        w = self.recency[lo:t, None] * played
        wsum = w.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            impact = np.where(wsum > 0, (w * h.fpts[lo:t]).sum(axis=0) / wsum, 0.0)
            minutes = np.where(wsum > 0, (w * h.mp[lo:t]).sum(axis=0) / wsum, 0.0)
        games = played.sum(axis=0)
        ok = (impact >= cfg.min_fp) & (minutes >= cfg.min_minutes) & (games >= cfg.min_games)
        keys: list[KeyPlayer] = []
        for c in np.flatnonzero(ok):
            k = h.keys[c]
            tn = self.roster.get(k)
            departed = tn is None
            status, scratch = (OUT, 1.0) if departed else (tn.status, tn.scratch)
            keys.append(KeyPlayer(k, h.names[c], int(c), float(impact[c]), float(minutes[c]), int(games[c]), status, scratch, departed))
        keys.sort(key=lambda kp: -kp.impact)
        if len(keys) > cfg.max_keys:
            self.notes.append(f"kept the top {cfg.max_keys} of {len(keys)} key players by impact")
            keys = keys[: cfg.max_keys]
        return keys

    def _scenarios(self, max_branch: int) -> list[Scenario]:
        unsure = [kp for kp in self.keys if kp.tonight == QUESTIONABLE and 0.0 < kp.scratch < 1.0]
        branch = unsure[:max_branch]
        if len(unsure) > max_branch:
            self.notes.append(f"{len(unsure) - max_branch} more uncertain key players are not branched (zeroed in their share of draws)")
        out: list[Scenario] = []
        for sits in product((False, True), repeat=len(branch)):
            prob = float(np.prod([kp.scratch if s else 1.0 - kp.scratch for kp, s in zip(branch, sits)])) if branch else 1.0
            out.append(Scenario(frozenset(kp.key for kp, s in zip(branch, sits) if s), prob))
        return out

    @property
    def branching(self) -> list[KeyPlayer]:
        """Uncertain key players that define the scenarios."""
        keys = set().union(*(s.sits for s in self.scenarios)) if self.scenarios else set()
        return [kp for kp in self.keys if kp.key in keys]

    def required(self, scenario: Scenario) -> dict[str, bool]:
        """Each key's requirement in a scenario: True = must have played, False = must have been absent.

        An uncertain key who is not branched is required to play when he is more likely
        to play than not.
        """
        req: dict[str, bool] = {}
        for kp in self.keys:
            if kp.key in scenario.sits:
                req[kp.key] = False
            elif any(kp.key in s.sits for s in self.scenarios):
                req[kp.key] = True
            else:
                req[kp.key] = kp.tonight != OUT and kp.scratch < 0.5
        return req

    def weights(self, scenario: Scenario, cfg: SimilarityConfig) -> GameWeights:
        """Recency-times-similarity weight of every visible team-game in one scenario.

        Constraints no visible game can satisfy (a newly arrived player who must have
        played; a player who never missed a game who must be absent) are released: they
        would penalize every game equally and only shrink the effective sample.
        """
        t = self.upto
        req = self.required(scenario)
        released: list[tuple[str, str]] = []
        played = {kp.key: self.hist.status[:t, kp.col] == PLAYED for kp in self.keys}
        active = []
        for kp in self.keys:
            ok = played[kp.key] == req[kp.key]
            if not ok.any():
                released.append((kp.name, "no game satisfies it"))
            else:
                active.append(kp)
        if cfg.strict:
            return self._strict(active, played, req, released, cfg)
        log_sim = np.zeros(t)
        penalty: dict[str, np.ndarray] = {}
        for kp in active:
            miss = played[kp.key] != req[kp.key]
            factor = np.where(miss, np.exp(-kp.impact / max(cfg.tau, 1e-6)), 1.0)
            penalty[kp.key] = factor
            log_sim += np.log(factor)
        sim = np.exp(log_sim)
        exact = log_sim == 0.0
        return GameWeights(self.recency * sim, sim, exact, req, penalty, self.recency, released)

    def _strict(self, active: list[KeyPlayer], played: dict[str, np.ndarray], req: dict[str, bool], released: list[tuple[str, str]], cfg: SimilarityConfig) -> GameWeights:
        """Hard filter; releases the least impactful constraints until ``strict_min_games`` games remain."""
        t = self.upto
        keep = sorted(active, key=lambda kp: -kp.impact)
        while True:
            mask = np.ones(t, dtype=bool)
            for kp in keep:
                mask &= played[kp.key] == req[kp.key]
            if mask.sum() >= cfg.strict_min_games or not keep:
                break
            gone = keep.pop()
            released.append((gone.name, f"strict mode: only {int(mask.sum())} games matched"))
        penalty = {kp.key: np.where(played[kp.key] == req[kp.key], 1.0, 0.0) for kp in keep}
        sim = mask.astype(float)
        return GameWeights(self.recency * sim, sim, mask, req, penalty, self.recency, released)

    def team_points(self, w: np.ndarray) -> float:
        """Weighted points the team scored in the given games."""
        s = self.hist.games["score"].to_numpy(dtype=float)[: self.upto]
        return float((w * s).sum() / max(w.sum(), 1e-12))

    def describe(self, scenario: Scenario, gw: GameWeights) -> pd.DataFrame:
        """The matched games for a scenario, heaviest first, with each key's status in them.

        Example:
            A Knicks scenario returns one row per visible game: date, opponent, score,
            margin, weight, similarity, an exact-match flag, and a column per key marked
            ``in`` / ``out`` with ``*`` where it breaks tonight's requirement.
        """
        t = self.upto
        g = self.hist.games.iloc[:t][["date", "opp", "home", "score", "opp_score", "margin", "ot"]].copy()
        g["weight"] = gw.weight
        g["similarity"] = gw.similarity
        g["exact"] = gw.exact
        for kp in self.keys:
            p = self.hist.status[:t, kp.col] == PLAYED
            need = gw.required.get(kp.key)
            g[kp.name] = np.where(p, "in", "out") + np.where(p != need, "*", "")
        return g.sort_values("weight", ascending=False)
