from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from nba_sim.calibration import GameScript
from nba_sim.config import DK_WEIGHTS, STATS, GameLine, SimConfig

logger = logging.getLogger(__name__)

BONUS_STATS: tuple[str, ...] = ("pts", "reb", "ast", "stl", "blk")
SCORING_STATS: frozenset[str] = frozenset({"pts", "fg3", "ast"})


@dataclass(slots=True)
class SimResult:
    """Simulated slate.

    Attributes:
        players: Pool rows, in column order of the arrays.
        fp: DK points, shape ``(n_sims, n_players)``.
        box: Stat counts, shape ``(n_sims, n_players, len(STATS))``.
        margins: Home margin per game, shape ``(n_sims, n_games)``.
        games: Game keys in column order of ``margins``.
    """

    players: pd.DataFrame
    fp: np.ndarray
    box: np.ndarray
    margins: np.ndarray
    games: list[str]

    def summary(self) -> pd.DataFrame:
        """Mean, spread and percentiles of each player's DK points, plus bonus rates."""
        q = np.percentile(self.fp, [10, 25, 50, 75, 90, 99], axis=0)
        bonus = (self.box[:, :, [STATS.index(s) for s in BONUS_STATS]] >= 10).sum(axis=2)
        cols = [c for c in ("Name", "ID", "team", "opp", "game", "Salary", "Roster Position", "source", "props_weight", "n_prop_games", "status") if c in self.players.columns]
        out = self.players[cols].copy()
        out["mean"] = self.fp.mean(axis=0)
        out["sd"] = self.fp.std(axis=0)
        for lab, row in zip(("p10", "p25", "p50", "p75", "p90", "p99"), q):
            out[lab] = row
        out["dd_rate"] = (bonus >= 2).mean(axis=0)
        out["td_rate"] = (bonus >= 3).mean(axis=0)
        out["value"] = out["mean"] / (out["Salary"] / 1000.0)
        for i, s in enumerate(STATS):
            out[f"{s}_mean"] = self.box[:, :, i].mean(axis=0)
        return out.sort_values("mean", ascending=False)


def nearest_psd(c: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Closest correlation matrix by eigenvalue clipping and rescaling to unit diagonal."""
    w, v = np.linalg.eigh((c + c.T) / 2.0)
    m = v @ np.diag(np.maximum(w, eps)) @ v.T
    d = np.sqrt(np.diag(m))
    return m / np.outer(d, d)


class SlateEngine:
    """Correlated Monte Carlo of every game on the slate.

    Each draw:

    1. Home margin per game ~ Normal(-spread, margin_sd).
    2. Each player's counting stats scale by a mean-preserving blowout multiplier:
       starters lose minutes in lopsided games, the bench gains them.
    3. Each player's seven stats get Gaussian normal scores with the within-player
       correlation measured from realized props results; teammates' scores are
       partly centered (shots and rebounds are zero-sum); a game-pace factor and a
       team shooting factor are mixed in.
    4. Scores map to counts through the negative-binomial quantile at the player's
       market mean, so each player's marginal matches the market and the dependence
       comes from the copula.

    Args:
        config: Run settings.
        players: Pool from :class:`~nba_sim.pool.SlatePool`.
        lines: Game lines keyed ``AWAY@HOME``.

    Example:
        >>> res = SlateEngine(cfg, pool.players, pool.lines).run()
        >>> res.summary().head(15)
    """

    def __init__(self, config: SimConfig, players: pd.DataFrame, lines: dict[str, GameLine], script: GameScript | None = None) -> None:
        self._cfg = config
        self._script = script
        self._p = players.reset_index(drop=True)
        self._lines = lines
        self._games = sorted(self._p["game"].unique())
        self._game_idx = self._p["game"].map({g: i for i, g in enumerate(self._games)}).to_numpy()
        self._teams = sorted(self._p["team"].unique())
        self._team_idx = self._p["team"].map({t: i for i, t in enumerate(self._teams)}).to_numpy()
        self._mu = self._p[list(STATS)].to_numpy(dtype=float)
        self._size = np.array([getattr(config.dispersion, s) for s in STATS])
        self._corr = self._within_corr()
        self._beta = self._betas()
        self._k = np.ones(len(self._p))
        self._starter = self._starters()
        self._side = np.array([1.0 if t == self._lines[g].home else -1.0 for t, g in zip(self._p["team"], self._p["game"])])
        self._script_norm = self._script_expectation() if script is not None else None
        self._map_x: np.ndarray | None = None
        self._map_y: np.ndarray | None = None

    def _starters(self) -> np.ndarray:
        """Five starters per team: those who started their latest game first, then by market points."""
        bc = self._cfg.blowout
        rank = self._p.groupby("team")["base_fp"].rank(ascending=False, method="first") <= bc.n_starters
        if "b_starter" not in self._p.columns:
            return rank.to_numpy()
        score = self._p["base_fp"] + 1_000.0 * (self._p["b_starter"].fillna(0) > 0.5)
        return (score.groupby(self._p["team"]).rank(ascending=False, method="first") <= bc.n_starters).to_numpy()

    def _ot_prob(self) -> np.ndarray:
        spread = np.array([self._lines[g].home_spread for g in self._games])
        return self._script.ot_rate * np.exp(-0.5 * (spread / self._cfg.blowout.margin_sd) ** 2)

    def _script_draw(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Home margins and each player's game-script multiplier (before normalization).

        Margin ~ Normal(-spread, margin_sd). Overtime is drawn per game with a
        probability that peaks for pick'em spreads; overtime games finish close, so
        their margin is shrunk. The multiplier is read off the role's margin table at the
        player's own team margin and lifted by the overtime factor.
        """
        sc = self._script
        mg = self._margins(rng, n)
        ot = rng.random((n, len(self._games))) < self._ot_prob()[None, :]
        mg = np.where(ot, 0.35 * mg, mg)
        signed = mg[:, self._game_idx] * self._side[None, :]
        knots = np.array(sc.knots)
        mult = np.where(self._starter[None, :], np.interp(signed, knots, np.array(sc.starter)), np.interp(signed, knots, np.array(sc.bench)))
        mult = mult * np.where(ot[:, self._game_idx], np.where(self._starter, sc.ot_starter, sc.ot_bench)[None, :], 1.0)
        return mg, mult

    def _script_expectation(self) -> np.ndarray:
        _, mult = self._script_draw(np.random.default_rng(self._cfg.seed + 99), 60_000)
        return mult.mean(axis=0)

    def _within_corr(self) -> np.ndarray:
        c = np.eye(len(STATS))
        for pair, r in self._cfg.correlation.within_player.items():
            a, b = pair.split("|")
            i, j = STATS.index(a), STATS.index(b)
            c[i, j] = c[j, i] = r
        return nearest_psd(c)

    def _betas(self) -> np.ndarray:
        bc = self._cfg.blowout
        rank = self._p.groupby("team")["base_fp"].rank(ascending=False, method="first")
        return np.where(rank <= bc.n_starters, bc.beta_starter, bc.beta_bench)

    def _h(self, margin: np.ndarray) -> np.ndarray:
        bc = self._cfg.blowout
        return np.maximum(np.abs(margin) - bc.knee, 0.0) / bc.scale

    def _h_ref(self, rng: np.random.Generator) -> float:
        bc = self._cfg.blowout
        return float(self._h(rng.normal(bc.reference_spread, bc.margin_sd, 400_000)).mean())

    def _margins(self, rng: np.random.Generator, n: int) -> np.ndarray:
        loc = np.array([-self._lines[g].home_spread for g in self._games])
        return rng.normal(loc, self._cfg.blowout.margin_sd, size=(n, len(self._games)))

    def _scores(self, rng: np.random.Generator, n: int) -> np.ndarray:
        cc = self._cfg.correlation
        n_p, n_s = len(self._p), len(STATS)
        chol = np.linalg.cholesky(self._corr)
        z = rng.standard_normal((n, n_p, n_s)) @ chol.T
        kappa = np.array([cc.teammate_centering.get(s, 0.0) for s in STATS]) * (cc.centering_scale if self._script is not None else 1.0)
        groups = [self._team_idx == t for t in range(len(self._teams))]
        if self._script is not None:
            groups = [m & role for m in groups for role in (self._starter, ~self._starter)]
        for m in groups:
            k = int(m.sum())
            if k < 2:
                continue
            zbar = z[:, m, :].mean(axis=1, keepdims=True)
            var = 1.0 - 2.0 * kappa / k + kappa**2 / k
            z[:, m, :] = (z[:, m, :] - kappa * zbar) / np.sqrt(var)
        g = rng.standard_normal((n, len(self._games)))[:, self._game_idx]
        t = rng.standard_normal((n, len(self._teams)))[:, self._team_idx]
        scoring = np.array([s in SCORING_STATS for s in STATS])
        a = cc.script_game_factor if self._script is not None else cc.game_factor
        b = np.where(scoring, cc.team_factor, 0.0)
        z = np.sqrt(1.0 - a - b) * z + np.sqrt(a) * g[:, :, None] + np.sqrt(b) * t[:, :, None]
        if self._script is None:
            return z
        role = rng.standard_normal((n, len(self._teams)))[:, self._team_idx]
        load = np.where(self._starter, cc.role_factor_starter, -cc.role_factor_bench)
        return np.sqrt(1.0 - load**2)[None, :, None] * z + (load[None, :] * role)[:, :, None]

    def _counts(self, u: np.ndarray, mult: np.ndarray) -> np.ndarray:
        n, n_p, n_s = u.shape
        out = np.empty((n, n_p, n_s), dtype=np.int16)
        level = np.round(mult / 0.02) * 0.02
        for j in range(n_s):
            r = self._size[j] * self._k[None, :]
            mean = self._mu[None, :, j] * level
            p = r / (r + mean)
            out[:, :, j] = stats.nbinom.ppf(u[:, :, j], r, p).astype(np.int16)
        return out

    @staticmethod
    def dk_points(box: np.ndarray) -> np.ndarray:
        """DK Classic points from stat counts, including double- and triple-double bonuses."""
        w = np.array([DK_WEIGHTS[s] for s in STATS])
        fp = box.astype(np.float32) @ w.astype(np.float32)
        tens = (box[:, :, [STATS.index(s) for s in BONUS_STATS]] >= 10).sum(axis=2)
        return fp + 1.5 * (tens >= 2) + 3.0 * (tens >= 3)

    def _remap(self, fp: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self._map_x is None:
            return fp
        x = fp + rng.uniform(-0.125, 0.125, size=fp.shape)
        out = np.empty_like(fp, dtype=np.float32)
        for i in range(fp.shape[1]):
            out[:, i] = np.interp(x[:, i], self._map_x[i], self._map_y[i])
        return out

    def fit_marginals(self, target_sd: np.ndarray, skew: np.ndarray, n: int = 12_000, grid: int = 2_000) -> pd.DataFrame:
        """Give every player the DK-points distribution real outcomes show, keeping the sim's dependence.

        The raw simulation decides *who does well together* (margin, overtime, pace,
        zero-sum minutes and shots). Its per-player distribution is then replaced,
        rank for rank, by a Pearson III (shifted gamma) with the player's simulated
        mean, his target standard deviation and the skewness of his price tier:

            x = mean + sd * (G - k) / sqrt(k),   G ~ Gamma(k),   k = 4 / skew**2

        A draw at the player's 97th raw percentile becomes the 97th percentile of the
        target, so correlations between players survive while each player's ceiling
        matches measured outcomes (at skew 0 it is a normal; at 0.75 the 99th percentile
        sits about 2.9 sd above the mean instead of 2.3).

        Returns:
            Per-player mean, target spread, skew and the resulting 90th/99th percentiles.
        """
        self._map_x = self._map_y = None
        raw = self._simulate(np.random.default_rng(self._cfg.seed + 500), n, log=False).fp
        rng = np.random.default_rng(self._cfg.seed + 501)
        x = np.sort(raw + rng.uniform(-0.125, 0.125, size=raw.shape), axis=0)
        u = (np.arange(grid) + 0.5) / grid
        mean = raw.mean(axis=0)
        xs = np.empty((raw.shape[1], grid))
        ys = np.empty((raw.shape[1], grid))
        for i in range(raw.shape[1]):
            xs[i] = np.quantile(x[:, i], u)
            g = float(skew[i])
            z = stats.norm.ppf(u) if g < 0.02 else (stats.gamma.ppf(u, 4.0 / g**2) - 4.0 / g**2) / (2.0 / g)
            y = np.maximum(mean[i] + target_sd[i] * z, 0.0)
            ys[i] = y * mean[i] / max(y.mean(), 1e-9)
        self._map_x, self._map_y = xs, ys
        return pd.DataFrame({"Name": self._p["Name"], "mean": mean, "target_sd": target_sd, "skew": skew, "p90": ys[:, int(0.9 * grid)], "p99": ys[:, int(0.99 * grid)], "starter": self._starter})

    @property
    def size_multiplier(self) -> np.ndarray:
        """Per-player multiplier on every stat's negative-binomial size (1 = uncalibrated)."""
        return self._k

    def calibrate(self, target_sd: np.ndarray, n: int = 3_000, iterations: int = 5) -> pd.DataFrame:
        """Tune each player's dispersion until his simulated DK-points spread matches ``target_sd``.

        Each stat's variance is ``mu + mu**2 / (size * k)``, so raising ``k`` narrows a
        player toward the Poisson floor and lowering it widens him. After each short
        run, ``k <- k * (sd_sim / sd_target)**2``; four or five rounds land within a few
        percent. Players whose target sits below the Poisson floor stop at ``k = 200``
        and keep the narrowest spread their stat mix allows.

        Returns:
            Per-player target and achieved standard deviation, with the final ``k``.
        """
        target = np.asarray(target_sd, dtype=float)
        sd = np.zeros_like(target)
        for it in range(iterations):
            res = self._simulate(np.random.default_rng(self._cfg.seed + 1000 + it), n, log=False)
            sd = res.fp.std(axis=0)
            self._k = np.clip(self._k * (sd / target) ** 2, 0.05, 200.0)
            logger.info(f"dispersion round {it + 1}: median |sd/target - 1| = {np.median(np.abs(sd / target - 1)):.3f}")
        return pd.DataFrame({"Name": self._p["Name"], "mean": self._p["mean_fp_linear"] if "mean_fp_linear" in self._p else np.nan, "target_sd": target, "sim_sd": sd, "k": self._k})

    def _simulate(self, rng: np.random.Generator, n_total: int, chunk: int = 2_500, log: bool = True) -> SimResult:
        h_ref = self._h_ref(rng)
        fps, boxes, margins = [], [], []
        for start in range(0, n_total, chunk):
            n = min(chunk, n_total - start)
            if self._script is not None:
                mg, mult = self._script_draw(rng, n)
                mult = mult / self._script_norm[None, :]
            else:
                mg = self._margins(rng, n)
                h = self._h(mg)[:, self._game_idx]
                mult = np.clip(1.0 + self._beta[None, :] * (h - h_ref), 0.45, 1.7)
            u = np.clip(stats.norm.cdf(self._scores(rng, n)), 1e-9, 1 - 1e-9)
            box = self._counts(u, mult)
            boxes.append(box)
            fps.append(self._remap(self.dk_points(box), rng))
            margins.append(mg)
            if log:
                logger.info(f"simulated {start + n}/{n_total}")
        return SimResult(self._p, np.concatenate(fps), np.concatenate(boxes), np.concatenate(margins), self._games)

    def draw(self, seed: int, n: int) -> SimResult:
        """Another independent set of ``n`` draws with the same (calibrated) model."""
        return self._simulate(np.random.default_rng(seed), n)

    def run(self, chunk: int = 2_500) -> SimResult:
        """Simulate ``config.n_sims`` draws of the slate."""
        return self._simulate(np.random.default_rng(self._cfg.seed), self._cfg.n_sims, chunk)
