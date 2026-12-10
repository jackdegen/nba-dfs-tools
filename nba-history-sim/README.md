# nba-history-sim: with/without box-score history for NBA DK Classic

The project is named `nba-history-sim`; the Python package inside it is `nba_hist`.

Sister project to `nba-market-sim`. Same lineup machinery (simulated field, scenario-coverage portfolio, audit on fresh draws), but player outcomes come from **past games played under the same roster circumstances** instead of from betting props. When Karl-Anthony Towns is out and Brunson, Anunoby, Hart and Bridges are in, the Knicks' projections and joint draws come from the Knicks games that looked like that.

## Setup (uv, Python 3.15)

    cd nba-history-sim
    uv sync                         # creates .venv on Python 3.15 and installs the locked versions

`.python-version` pins 3.15; uv downloads it if needed. Commands run through `uv run` from this folder (inputs and outputs are relative to it).

- **Notebook:** `uv sync --group notebook`, then `uv run --group notebook python -m ipykernel install --user --name nba-history-sim`.
- **Tests and lint:** `uv sync --group dev`, then `uv run pytest` and `uv run ruff check .`.
- **Git:** `.gitignore` keeps out `.venv/`, `out/`, `data/odds/` and simulation pickles.

## Daily workflow

    uv run hist-fetch-lines                                  # lines_live.json for the DK slate, ~3 credits
    uv run hist-run-slate --lines lines_live.json \
        --boxscores 2025-boxscores.csv 2026-boxscores.csv \
        --contest-size 150000 --top 50 --workers 15 \
        --sims 30000 --opt-sims 8000 --field 8000 --improve 200 --eval-sims 30000 --audit-sims 40000 --pool-size 6000

1. **Refresh the box scores first.** History is only as current as the newest box score: anything since (a returning player's minutes, a new starter, a trade) is unknown. The run warns when the files end more than 3 days before the slate.
2. **Game lines.** `lines_live.json` from `nba-market-sim`'s `fetch_props.py` works unchanged, or use `hist-fetch-lines` (game lines only). Single games: `--line "NYK@CHA=-3.5/228.5"` (home spread / total). Without a total a team gets no implied-total adjustment (logged).
3. **Statuses** come from DK's `Status` column: blank plays; `Q`/`GTD` sit in `--q-scratch` (25%) of draws; `D` in `--d-scratch` (75%); `OUT` is out. Override with `--out-player NAME`, `--active NAME`, `--questionable "NAME=0.5"` (all repeatable). Rerun close to lock.
4. **Long absences.** A player DK lists without a status who sat each of his last 5 roster games is ruled out *if he has no regular role this season* (G-League assignments, end-of-bench players DK never flags). Regulars in that spot are kept and reported as returning, since DK's status is newer than the box scores. Both lists are logged; `--active` / `--out-player` override, `--absent-games 0` disables.

Defaults are smaller than the command above (`--sims 20000 --opt-sims 4000 --field 1000 --improve 150 --top 50`). The optimizer solves dominate run time; `--workers` parallelizes them.

## How it works

### 1. Context: which past games look like tonight (`nba_hist/context.py`)

- **Key players.** For each team, players averaging at least 20 DK points and 18 minutes in their games for that team (at least 3 games, at most 9 keys, by impact). Players who were keys for this team but are no longer on its DK roster (traded, released) are keys too, and out by definition, so the old roster's games separate from the new one's. Example: Milwaukee's history after the Giannis trade.
- **Requirements.** Tonight each key is in (the game should have him playing) or out (the game should have him absent). A historical team-game is an **exact match** when every key's status matches.
- **Similarity weights.** Every team-game gets `recency × similarity`. Each broken constraint multiplies similarity by `exp(-impact / tau)`: breaking a 45-point star costs ×0.17, a 30-point starter ×0.30, a 20-point role player ×0.45 (tau = 25). Recency halves every 20 team games, with last season's games ×0.6. Constraints no game can satisfy (a new arrival who must have played) are released and reported.
- **Strict mode** (`--strict`): exact matches only; if fewer than 6 remain, the least impactful constraints are released one at a time. This is the pure filter. The soft weighting predicts better (see backtest), so it is the default.
- **Uncertain key players** split their team into scenarios: with Giannis questionable, Miami has a world where he plays (teammates follow the with-Giannis history) and one where he sits (without-Giannis history), drawn 75/25. Up to three branch per team; other questionable players are zeroed in their share of draws.

### 2. Projections (`nba_hist/project.py`)

Per player, from the weighted history (his own constraint removed from his own weights):

- **Minutes when playing**, **per-minute rates** for points, rebounds, assists, threes, steals, blocks, turnovers, and **double/triple-double rates**, each shrunk toward his own baseline as `(n × context + κ × baseline) / (n + κ)`, where `n` is the weighted number of his matching games (36-minute units for rates). Minutes κ = 0.25 (minutes follow context fast), rates κ = 8, bonuses κ = 15.
- **Baseline:** his recency-weighted line on any team (half-life 25 of his games), shrunk toward league bench rates when he has almost no games.
- **Healthy-DNP risk** (coach's decision, from `mp = 0, injury = 0` rows), shrunk toward a league curve by projected minutes (about 50% at 6 minutes, 3% at 22, 0.3% at 34) and capped at 4× that curve, so one rest day in a five-game context does not give a starter a 13% zero.
- **Opponent:** per-stat ratio of what tonight's opponent allowed to what its opponents' players usually produce, shrunk toward 1 (n / (n + 15) games). With a game total, the opponent only reshapes the stat mix and the lines set the level.
- **Implied total:** each stat scales by `(implied team points / team points in the weighted history) ** elasticity` (points, threes 0.85; assists 0.8; others 0.5). The box files carry realized margins and totals, not historical lines, so the elasticities come from basketball structure, not a fit.
- **Level correction** from the calibration: `actual = 1.37 + 0.967 × projection`.

`projections.csv` lists every slate player with the pieces: context and baseline minutes, context games (weighted and exact), opponent and environment levels, DNP risk, eligibility and the reason if excluded.

### 3. Simulation: replaying matched games (`nba_hist/engine.py`)

Each draw:

1. Every game's home margin ~ Normal(−spread, 12.5).
2. Every team picks a scenario (who of its uncertain keys sits).
3. The team **replays one historical team-game**, chosen with probability `weight × exp(−½((margin_then − margin_tonight)/9)²)`. Draws where tonight's game is a blowout replay the team's blowouts, rotations included; opponents are linked through the shared margin.
4. Each teammate takes his **percentile in that game** (his rank among his own weighted games, randomized within the rank) and reads it off his own calibrated distribution: Pearson III with his projection as mean, `sd = 4.34 × m^0.27 × own volatility`, skew `0.59 − 0.73 ln(m/20)`. A healthy DNP in the replayed game is a 0 (kept only at the projected DNP rate); a player who was unavailable in that game draws independently.
5. Each player's average is **pinned** to his projection times a game-script factor (tonight's spread vs. the margins in his history, from starter/bench multipliers measured over every season supplied).

The replay decides who does well together; the projection decides how much. Simulated correlations on the 12/10 slate: teammates −0.02 (zero-sum shots and minutes), opponents −0.01, different games 0. Branching works as intended: when Anunoby sits, Hart gains about 2.8 points and Bridges 1.6; when Giannis sits, Bam gains about 3. When a scenario's weight sits on too few games, the replay weights are flattened (`w^α`) to 12 effective games; projections keep the full weights.

### 4. Lineups (same as `nba-market-sim`)

Field of `--field` lineups on noisy projections (70% at noise 0.25, 30% at 0.5; questionable players projected as playing with half their risk taken off, as public projections do), candidates optimal in single draws and in blends of a draw with the mean, swap-search refinements, a pool screened by EV and top-0.1% rate, then the portfolio chosen greedily to maximize `(1 − diversity) × total payout + diversity × best payout` per draw (default diversity 0.25, exposure cap 0.5, pair cap 0.3), and an audit on fresh draws with the diversity sweep. `--max-player`, `--min-player` and `--compare` work as before. ROI in the audit is against the simulated field with the model's own projections: use it to compare portfolios, not to forecast winnings.

## Backtest (`hist-backtest --calibrate`)

Walk-forward: every past team-game is projected from games strictly before its date, with "tonight's" statuses taken from who actually played. 21,000 player-games (Dec 2025 to Apr 2026, and late Nov 2026), compared with each player's own recency-weighted average:

| | RMSE | Minutes MAE |
|---|---|---|
| Player baseline (no context) | 10.19 | 5.36 |
| This model | 9.72 (9.0% lower MSE) | 4.82 |

By how much context there was to use (25,000 player-games in the tuning run):

| Games where... | baseline | team history, no matching | with/without matching |
|---|---|---|---|
| no key teammate out | 9.41 | 9.37 | 9.13 |
| one or more out | 10.46 | 10.16 | 9.94 |
| two or more out | 11.07 | 10.71 | 10.39 |

How strict the matching should be (`tau`, MSE reduction vs baseline): 2-4 → 5.7%, 8 → 6.3%, 16 → 8.1%, **25 → 9.3%**, 40 → 8.7%, 100 → 7.0%, no matching → 4.4%. Hard filtering throws away too much history; ignoring roster context throws away the signal. Even in the thinnest contexts (under one weighted matching game) the context minutes beat the baseline (minutes MAE 6.1 vs 6.6).

Upside calibration after the fit (share of games above the model's percentile; targets 25% / 10% / 3%):

| Projection | games | > p75 | > p90 | > p97 |
|---|---|---|---|---|
| under 15 | 6,035 | 26.0% | 11.4% | 3.5% |
| 15-22 | 5,421 | 25.2% | 9.2% | 2.7% |
| 22-30 | 4,746 | 25.5% | 9.1% | 3.1% |
| 30-40 | 3,314 | 23.9% | 9.7% | 2.9% |
| 40+ | 1,480 | 24.5% | 9.7% | 2.8% |

Cheap players' ceilings are not overstated, so there is no built-in lean toward stars-and-scrubs builds.

Rerun the calibration when the box files grow (weekly is plenty): `uv run hist-backtest --calibrate` rewrites `calibration.json`, which every run reads. `--no-write` reports only; `--tau 15` tests another tau; `--save-projections wf.csv` keeps every walk-forward projection.

Score lineup files on a finished slate: `uv run hist-backtest --lineups out/lineups.csv old/lineups.csv --actual 2026-12-10-box.csv`.

## Splits explorer (`hist-splits`)

    uv run hist-splits --team NYK
    uv run hist-splits --team NYK --out-player "Karl-Anthony Towns"            # what if Towns sits
    uv run hist-splits --team NYK --out-player "Karl-Anthony Towns" --strict --csv nyk.csv

Prints the key players, every scenario's exact-match games (date, opponent, score, each key in/out), and per player the plain averages in those exact games next to his season averages, his baseline and the projection the slate run uses. For the Knicks with Towns out and the other four in, there are 3 exact games across both seasons; Anunoby averaged 47.6 DK points in them (31.3 for the season), which the projection, weighing near-matches and shrinking, turns into 34.3.

## Outputs (`out/`)

- `lineups.csv`: the selected lineups in pick order with names and DK IDs per slot, salary, summed projection, `ev`, `top1`/`top01`/`win`, mean, sd, p90/p99 (audit draws), `select_ev`/`new_upside`, number of questionable players, `sum_ownership`
- `dk_upload.csv`: DK player IDs in PG, SG, SF, PF, C, G, F, UTIL order
- `players.csv`: pool players' simulated mean, sd, p10-p99, zero rate, projection pieces, game-script factor, target sd and skew, `optimal_rate`, `field_own`
- `projections.csv`: every slate player, eligible or not, with the projection breakdown and the reason for any exclusion
- `exposure.csv`: your exposure per player next to his optimal rate, field ownership and leverage
- `context.csv`: per team, the key players (impact, minutes, tonight's status) and every scenario's exact, weighted and effective games
- `matched_games.csv`: the 25 heaviest historical games per team scenario with each key's status (`*` marks a mismatch)
- `diagnostics.json`: settings, lines used, game script, pin summary, pool exclusions, selection audit
- `sims.pkl`: every draw (players, DK points, margins, scenario per team)

## Box-score files

One CSV per season with at least `date, name, starter, team, opp, home, score, opp_score, mp, pts, trb, ast, fg3, stl, blk, tov, injury, game_id`, one row per rostered player per game (DNPs and inactives included; that is what tells "out" from "not on the roster"). Seasons are read from the dates. DK points are recomputed from the stats (bonuses included). Team codes map to DK's (NY → NYK, SA → SAS, ...). Name variants are merged automatically: two keys on the same team that never appear in the same game and are near-identical or one cuts the other short ("Tristan Da" / "Tristan da Silva", "Ron Holland" / "Ronald Holland"), with DK's spelling winning; the merges are logged.

## Known limits

- **No historical lines.** The box files' `spread` and `total` are the final margin and combined score, so line effects (implied-total elasticity) are set from structure, not fitted. The game-script layer uses realized margins, which is what it needs.
- **New arrivals.** A player traded in after the box files end, or with no games for his new team, is projected from his old team (`new_to_team` in the outputs), and his new teammates' history does not include him.
- **Thin contexts** (three keys out at once, a recent trade) lean on near-matches and the baseline; `context.csv` and `hist-splits` show how much exact evidence there is.
- **Overtime** is not drawn jointly for both teams (each team's replayed games carry their own overtime).
- The audit's ROI is against the simulated field and is optimistic; use it to compare settings.

## Notebook

```python
import run_slate

args = run_slate.build_args(["--lines", "lines_live.json", "--contest-size", "150000", "--top", "50", "--workers", "15"])
lineups = run_slate.run(args)
lineups[["pick", "PG", "SG", "SF", "PF", "C", "G", "F", "UTIL", "ev", "top1", "top01", "mean", "p99"]].head(10)
```

For the model pieces directly:

```python
from pathlib import Path
from nba_hist.box import BoxHistory
from nba_hist.config import SimConfig
from nba_hist.slate import read_salaries, build_slate
from nba_hist.model import build_model

cfg = SimConfig(salaries_path=Path("DKSalaries.csv"), boxscores=[Path("2025-boxscores.csv"), Path("2026-boxscores.csv")])
sal, date = read_salaries(cfg.salaries_path, cfg.scenario, out=["Karl-Anthony Towns"])
model = build_model(build_slate(sal, date, []), BoxHistory(cfg.boxscores, set(sal["key"])), cfg)
model.summary.query("team == 'NYK'")[["Name", "proj", "minutes", "base_minutes", "n_exact_games"]]
```

## Files

- `run_slate.py`: the slate pipeline and its options
- `splits.py`: with/without explorer
- `backtest.py`: walk-forward validation and calibration; lineup scoring on actual results
- `fetch_lines.py`: game lines from The Odds API
- `nba_hist/box.py`: box scores as per-team game-by-player arrays, name-variant merging
- `nba_hist/slate.py`: DK salaries, statuses, overrides, lines
- `nba_hist/context.py`: key players, scenarios, similarity weights
- `nba_hist/project.py`: baselines, opponent factors, shrunk context projections
- `nba_hist/model.py`: the slate's team plans, eligibility, long-absence rule
- `nba_hist/engine.py`: replay simulation
- `nba_hist/volatility.py`: calibration fits, player volatility, game script
- `nba_hist/walkforward.py`: walk-forward projections
- `nba_hist/optimizer.py`, `contest.py`, `portfolio.py`: from `nba-market-sim` (lineup MILP, field and payouts, portfolio selection and audit)
- `nba_hist/odds.py`: Odds API game lines (from `nba-market-sim`)
- `nba_hist/config.py`: every setting, with where its default came from
