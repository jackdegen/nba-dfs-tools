"""Correlated draws of the slate by replaying matched historical team-games.

Each draw:

1. Every game's home margin ~ ``Normal(-home_spread, margin_sd)``.
2. Every team picks a scenario (which uncertain key players sit), each independently
   with its probability.
3. The team replays one historical team-game from that scenario's weighted history,
   chosen with probability ``weight * exp(-0.5 * ((margin_hist - margin_tonight) / h) ** 2)``:
   a draw where tonight's game is a blowout replays the team's blowouts, with their
   rotations. Two opponents are linked through the shared margin.
4. Each teammate takes his percentile in that game (where it ranked among his own
   weighted games, with a random draw inside his rank so ties and short histories
   still give a continuous value) and reads it off his calibrated distribution: a
   Pearson III with his projection as the mean, his tier's spread and skew, and his own
   volatility. A player who was not available in that game (injured, or not yet on the
   team) draws independently. A healthy DNP in the replayed game is 0 points, kept only
   at the rate his projection gives (``dnp_keep``), so one rest day in a short history
   does not become a frequent zero.
5. Each player's average is pinned to his projection (times the game-script factor for
   tonight's spread), so the replay shapes who does well together while the projection
   decides how much.

Example:
    Knicks with Towns out: a draw that replays a Knicks game Towns missed in which
    Brunson had a big night and Hart a quiet one gives tonight's Brunson a high
    percentile and Hart a low one, each scaled to tonight's projection for him.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from nba_hist.box import DNP, PLAYED
from nba_hist.config import SimConfig
from nba_hist.model import SlateModel, TeamPlan
from nba_hist.volatility import GameScript, pearson3_ppf, skewness

logger = logging.getLogger(__name__)

GRID = 1024
PLAYED_CODE, DNP_CODE, ABSENT_CODE = 0, 1, 2


def temper(w: np.ndarray, min_ess: float) -> tuple[np.ndarray, float]:
    """``w ** alpha`` with the largest ``alpha`` in [0, 1] whose effective sample size reaches ``min_ess``.

    Replaying from a history whose weight sits on one or two games would give every
    draw the same teammate ranks. Tempering flattens the weights just enough, keeping
    their order (the closest matches still come up most), so the dependence is drawn
    from a reasonable number of games. Zero weights stay zero.

    Example:
        Weights 1, 0.05, 0.05, ... (ESS about 1.5) at ``min_ess = 12`` become roughly
        1, 0.3, 0.3, ...
    """
    def ess(x: np.ndarray) -> float:
        return float(x.sum() ** 2 / max((x**2).sum(), 1e-300))

    pos = w > 0
    if ess(w) >= min_ess or pos.sum() <= 1:
        return w, 1.0
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if ess(np.where(pos, w, 0.0) ** mid * pos) >= min_ess:
            lo = mid
        else:
            hi = mid
    return np.where(pos, w, 0.0) ** lo * pos, lo


@dataclass(slots=True)
class _ScenarioSampler:
    """Arrays for replaying one team scenario."""

    prob: float
    weight: np.ndarray
    margin: np.ndarray
    members: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    code: np.ndarray
    target: np.ndarray
    script: np.ndarray
    alpha: float
    pin: np.ndarray
    q: np.ndarray
    sd: np.ndarray
    skew: np.ndarray
    dnp_keep: np.ndarray


@dataclass(slots=True)
class _TeamSampler:
    team: str
    game: int
    side: float
    scenarios: list[_ScenarioSampler]
    loose: np.ndarray
    loose_p: np.ndarray


@dataclass(slots=True)
class SimResult:
    """Simulated slate.

    Attributes:
        players: Pool rows, in column order of ``fp``.
        fp: DK points, ``(draws, players)``.
        margins: Home margin per game, ``(draws, games)``.
        scenario: Scenario index per team, ``(draws, teams)``.
        games: Game keys in column order of ``margins``.
        teams: Team codes in column order of ``scenario``.
    """

    players: pd.DataFrame
    fp: np.ndarray
    margins: np.ndarray
    scenario: np.ndarray
    games: list[str]
    teams: list[str]

    def summary(self) -> pd.DataFrame:
        """Mean, spread and percentiles of each player's simulated DK points."""
        q = np.percentile(self.fp, [10, 25, 50, 75, 90, 99], axis=0)
        cols = [c for c in ("Name", "ID", "team", "opp", "game", "Salary", "Roster Position", "status", "scratch", "proj", "fp_play", "minutes", "dnp", "n_ctx_games", "n_exact_games", "base_fp_play", "base_minutes", "starter", "dd", "td", "opp_level", "env_level", "script", "target_sd", "skew", "rel_vol", *(f"{s}_mean" for s in ("pts", "reb", "ast", "fg3", "stl", "blk", "tov"))) if c in self.players.columns]
        out = self.players[cols].copy()
        out["mean"] = self.fp.mean(axis=0)
        out["sd"] = self.fp.std(axis=0)
        for lab, row in zip(("p10", "p25", "p50", "p75", "p90", "p99"), q):
            out[lab] = row
        out["zero_rate"] = (self.fp <= 0.0).mean(axis=0)
        out["value"] = out["mean"] / (out["Salary"] / 1000.0)
        return out.sort_values("mean", ascending=False)


class HistoryEngine:
    """Replay-based Monte Carlo of the slate's pool players.

    Args:
        model: Projections and team plans.
        cfg: Settings (copula, volatility).
        script: Game-script multipliers by role.
        rel: Player relative volatility by name key.

    Example:
        >>> eng = HistoryEngine(model, cfg, script, rel)
        >>> eng.fit()
        >>> res = eng.run()
        >>> res.summary().head(20)
    """

    def __init__(self, model: SlateModel, cfg: SimConfig, script: GameScript, rel: pd.Series) -> None:
        self._cfg = cfg
        self._model = model
        self._script = script
        pool = model.summary.loc[model.pool].copy()
        pool["row"] = pool.index
        self.players = pool.reset_index(drop=True)
        self._pos = {int(r): p for p, r in enumerate(self.players["row"])}
        self.games = sorted(model.slate.games)
        self.teams = sorted(model.plans)
        self._spread = np.array([model.slate.lines[g].home_spread for g in self.games])
        self.players["rel_vol"] = self.players["key"].map(rel).fillna(1.0).clip(0.8, 1.25)
        self._samplers = [self._team_sampler(model.plans[t]) for t in self.teams]
        self._report_columns()
        self._fitted = False

    def _team_sampler(self, plan: TeamPlan) -> _TeamSampler:
        cc = self._cfg.copula
        hist, t = plan.ctx.hist, plan.ctx.upto
        margin = plan.ctx.hist.games["margin"].to_numpy(dtype=float)[:t]
        team_spread = self._model.slate.lines[plan.game].team_spread(plan.team)
        quad = -team_spread + cc.margin_sd * stats.norm.ppf((np.arange(64) + 0.5) / 64)
        scens = []
        for sc, gw, pr in zip(plan.scenarios, plan.weights, plan.projections):
            members = [int(i) for i in pr.index if int(i) in self._pos and np.isfinite(pr.at[i, "proj"])]
            w, alpha = temper(gw.weight, cc.min_ess)
            m = len(members)
            lo = np.zeros((t, m))
            hi = np.ones((t, m))
            code = np.full((t, m), ABSENT_CODE, dtype=np.int8)
            target = np.zeros(m)
            scr = np.ones(m)
            keep = np.zeros(m)
            for j, row in enumerate(members):
                key = self.players.at[self._pos[row], "key"]
                col = hist.column(key)
                starter = bool(pr.at[row, "starter"] >= 0.5) if np.isfinite(pr.at[row, "starter"]) else False
                tonight = float(self._script.multiplier(quad, np.full(quad.shape, starter)).mean())
                past = float((gw.weight * self._script.multiplier(margin, np.full(margin.shape, starter))).sum() / max(gw.weight.sum(), 1e-12)) if t else tonight
                scr[j] = float(np.clip(tonight / max(past, 1e-9), 0.93, 1.07))
                target[j] = float(pr.at[row, "proj"]) * scr[j]
                if col is None or t == 0:
                    continue
                st = hist.status[:t, col]
                pl = st == PLAYED
                code[st == DNP, j] = DNP_CODE
                wp = w * pl
                if wp.sum() <= 1e-12:
                    continue
                code[pl, j] = PLAYED_CODE
                dn = st == DNP
                replay_dnp = float((w * dn).sum() / max((w * (pl | dn)).sum(), 1e-12))
                keep[j] = min(1.0, float(pr.at[row, "dnp"]) / replay_dnp) if replay_dnp > 0 else 0.0
                x = hist.fpts[:t, col].astype(float)
                order = np.flatnonzero(pl)[np.argsort(x[pl], kind="stable")]
                cum = np.cumsum(wp[order]) / wp.sum()
                xs = x[order]
                hi_v = np.empty(len(order))
                lo_v = np.empty(len(order))
                k = 0
                while k < len(order):
                    e = k
                    while e + 1 < len(order) and xs[e + 1] == xs[k]:
                        e += 1
                    lo_v[k : e + 1] = cum[k - 1] if k > 0 else 0.0
                    hi_v[k : e + 1] = cum[e]
                    k = e + 1
                lo[order, j] = lo_v
                hi[order, j] = hi_v
            pos = np.array([self._pos[r] for r in members], dtype=int)
            play = np.array([float(pr.at[r, "fp_play"]) for r in members]) * scr
            q, sd, sk = self._marginals(play, self.players["rel_vol"].to_numpy(dtype=float)[pos])
            scens.append(_ScenarioSampler(sc.prob, w, margin, pos, lo, hi, code, target, scr, alpha, np.ones(m), q, sd, sk, keep))
            if alpha < 1.0:
                logger.info(f"{plan.team} {sc.label({k.key: k.name for k in plan.ctx.keys})}: replay weights flattened (alpha {alpha:.2f}) to {cc.min_ess:.0f} effective games (context weights had {gw.ess:.1f})")
        loose = np.array([self._pos[r] for r in plan.loose if r in self._pos], dtype=int)
        loose_p = np.array([plan.loose[r] for r in plan.loose if r in self._pos], dtype=float)
        return _TeamSampler(plan.team, self.games.index(plan.game), plan.side, scens, loose, loose_p)

    def _marginals(self, m_play: np.ndarray, rel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """DK-points quantiles when playing, ``(players, GRID)``, with mean ``m_play``; plus sd and skew.

        Pearson III with ``sd = c * m ** p * rel`` and the tier skew, floored at 0 and
        rescaled so the floor does not move the mean.
        """
        vol = self._cfg.volatility
        u = (np.arange(GRID) + 0.5) / GRID
        m = np.maximum(np.asarray(m_play, dtype=float), 0.5)
        sd = vol.c * m**vol.p * rel
        sk = skewness(m, vol)
        y = np.maximum(m[:, None] + sd[:, None] * pearson3_ppf(u[None, :], sk[:, None]), 0.0)
        y *= (m / np.maximum(y.mean(axis=1), 1e-9))[:, None]
        return y, sd, sk

    def _report_columns(self) -> None:
        """Probability-weighted game-script factor, spread and skew per pool player (for players.csv)."""
        acc = np.zeros((3, len(self.players)))
        wsum = np.zeros(len(self.players))
        for ts in self._samplers:
            for sc in ts.scenarios:
                acc[:, sc.members] += sc.prob * np.vstack([sc.script, sc.sd, sc.skew])
                wsum[sc.members] += sc.prob
        for j, col in enumerate(("script", "target_sd", "skew")):
            self.players[col] = np.where(wsum > 0, acc[j] / np.maximum(wsum, 1e-12), np.nan)

    @staticmethod
    def _lookup(q: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Linear interpolation of each column's quantile grid at ``u`` (draws x members)."""
        x = np.clip(u * GRID - 0.5, 0.0, GRID - 1.0)
        i0 = np.minimum(x.astype(int), GRID - 2)
        f = x - i0
        cols = np.arange(q.shape[0])[None, :]
        return q[cols, i0] * (1.0 - f) + q[cols, i0 + 1] * f

    def _simulate(self, rng: np.random.Generator, n: int, chunk: int = 2_500) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = self._cfg.copula.bandwidth
        fps, mgs, scs = [], [], []
        for start in range(0, n, chunk):
            k = min(chunk, n - start)
            mg = rng.normal(-self._spread, self._cfg.copula.margin_sd, size=(k, len(self.games)))
            fp = np.zeros((k, len(self.players)), dtype=np.float32)
            sc_idx = np.zeros((k, len(self.teams)), dtype=np.int8)
            for ti, ts in enumerate(self._samplers):
                probs = np.array([s.prob for s in ts.scenarios])
                pick = rng.choice(len(probs), size=k, p=probs / probs.sum()) if len(probs) > 1 else np.zeros(k, dtype=int)
                sc_idx[:, ti] = pick
                team_margin = ts.side * mg[:, ts.game]
                for si, sc in enumerate(ts.scenarios):
                    rows = np.flatnonzero(pick == si)
                    if not len(rows) or not len(sc.members):
                        continue
                    if len(sc.weight) == 0 or sc.weight.sum() <= 0:
                        u = rng.random((len(rows), len(sc.members)))
                        code = np.zeros_like(u, dtype=np.int8)
                    else:
                        logp = np.log(np.maximum(sc.weight, 1e-300))[None, :] - 0.5 * ((sc.margin[None, :] - team_margin[rows, None]) / h) ** 2
                        logp -= logp.max(axis=1, keepdims=True)
                        p = np.exp(logp)
                        cum = np.cumsum(p, axis=1)
                        g = (cum < rng.random(len(rows))[:, None] * cum[:, -1:]).sum(axis=1)
                        g = np.minimum(g, len(sc.weight) - 1)
                        v = rng.random((len(rows), len(sc.members)))
                        lo, hi, code = sc.lo[g], sc.hi[g], sc.code[g]
                        thin = (code == DNP_CODE) & (rng.random(code.shape) >= sc.dnp_keep[None, :])
                        code = np.where(thin, ABSENT_CODE, code).astype(np.int8)
                        u = np.where(code == PLAYED_CODE, lo + v * (hi - lo), v)
                    u = np.clip(u, 1e-6, 1 - 1e-6)
                    vals = np.where(code == DNP_CODE, 0.0, self._lookup(sc.q, u) * sc.pin[None, :])
                    fp[np.ix_(rows, sc.members)] = vals
                if len(ts.loose):
                    sit = rng.random((k, len(ts.loose))) < ts.loose_p[None, :]
                    fp[:, ts.loose] = np.where(sit, 0.0, fp[:, ts.loose])
            fps.append(fp)
            mgs.append(mg)
            scs.append(sc_idx)
        return np.concatenate(fps), np.concatenate(mgs), np.concatenate(scs)

    def fit(self, n: int = 20_000) -> pd.DataFrame:
        """Pin every player's simulated average in each scenario to his projection.

        A pilot run measures each player's mean per scenario before pinning (replaying
        margin-matched games and healthy DNPs moves it slightly off the projection); the
        ratio of target to measured mean becomes a fixed multiplier used in every later
        draw, so all draw sets share one model.

        Returns:
            Per player and scenario: target, pilot mean and the pin factor.
        """
        for ts in self._samplers:
            for sc in ts.scenarios:
                sc.pin = np.ones(len(sc.members))
        fp, _, scen = self._simulate(np.random.default_rng(self._cfg.seed + 500), n)
        rows = []
        for ti, ts in enumerate(self._samplers):
            loose_keep = {int(p): 1.0 - q for p, q in zip(ts.loose, ts.loose_p)}
            for si, sc in enumerate(ts.scenarios):
                d = scen[:, ti] == si
                if not d.any() or not len(sc.members):
                    continue
                got = fp[np.ix_(d, sc.members)].mean(axis=0) / np.array([loose_keep.get(int(p), 1.0) for p in sc.members])
                sc.pin = np.clip(np.where(got > 1e-6, sc.target / np.maximum(got, 1e-6), 1.0), 0.5, 2.0)
                rows += [{"team": ts.team, "scenario": si, "Name": self.players.at[p, "Name"], "target": t, "pilot_mean": g, "pin": f} for p, t, g, f in zip(sc.members, sc.target, got, sc.pin)]
        self._fitted = True
        pins = pd.DataFrame(rows)
        if len(pins):
            logger.info(f"pinned {len(pins)} player-scenarios to their projections: median pin {pins['pin'].median():.3f}, 5-95% {pins['pin'].quantile(0.05):.3f}-{pins['pin'].quantile(0.95):.3f}")
        return pins

    def draw(self, seed: int, n: int) -> SimResult:
        """An independent set of ``n`` draws from the fitted model."""
        if not self._fitted:
            self.fit()
        fp, mg, sc = self._simulate(np.random.default_rng(seed), n)
        return SimResult(self.players, fp, mg, sc, self.games, self.teams)

    def run(self) -> SimResult:
        """``n_sims`` draws at the configured seed."""
        return self.draw(self._cfg.seed, self._cfg.n_sims)
