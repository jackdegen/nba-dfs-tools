<div align="center">

# nba-market-sim

**DraftKings NBA lineups priced by the betting market, simulated by Monte Carlo, and chosen as a portfolio.**

From sportsbook props to a GPP portfolio, for Classic, Showdown and late swap.

![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/managed%20with-uv-DE5FE9)
![DraftKings](https://img.shields.io/badge/DraftKings-Classic%20%C2%B7%20Showdown%20%C2%B7%20Late%20swap-53D337)
![Solver](https://img.shields.io/badge/MILP-HiGHS%20via%20SciPy-4B8BBE)

</div>

---

Most DFS tools start from a projection site's single number per player. This one starts from the sportsbooks: every player prop is de-vigged into a fair mean for each stat. A calibrated simulation then adds what a single number can't carry: how wide each player's outcomes are, how teammates and opponents move together, blowouts and overtime.

Lineups are not ranked by projection. Each candidate is scored against a simulated contest field in tens of thousands of draws, and lineups are chosen together so the portfolio wins in as many different scenarios as possible. Every reported number comes from draws the selection never saw.

> The project folder is `nba-market-sim`; the Python package inside it is `nba_sim` (module names can't contain hyphens).

## Contents

- [At a glance](#at-a-glance)
- [How it works](#how-it-works)
- [Setup](#setup)
- [Game-day playbook](#game-day-playbook)
- [Commands](#commands)
  - [`nba-fetch-props`](#nba-fetch-props): live props and game lines
  - [`nba-fetch-history`](#nba-fetch-history): historical closing props
  - [`nba-run-slate`](#nba-run-slate): simulate and build the portfolio
  - [`nba-late-swap`](#nba-late-swap): re-fill entries after the first tip
  - [`nba-backtest`](#nba-backtest): score lineups on a past night
- [Outputs](#outputs)
- [Reading the log](#reading-the-log)
- [The model in depth](#the-model-in-depth)
- [Tuning guide](#tuning-guide)
- [Input file formats](#input-file-formats)
- [Project layout](#project-layout)
- [Notebook use](#notebook-use)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)

## At a glance

| | |
|---|---|
| **Player means** | De-vigged sportsbook props (points, rebounds, assists, threes, steals, blocks, turnovers), recency-weighted and adjusted for tonight's opponent and implied team total |
| **Distributions** | Calibrated spread (`sd = c·m^p`) and skew (Pearson III) per player, fitted to realized results |
| **Dependence** | Gaussian copula across stats and teammates, game-level pace and shooting factors, signed-margin game script, overtime |
| **Field** | Simulated opponents with sharp and casual segments, scaled to the real contest size; in late swap, the real opponents |
| **Candidates** | Exact MILP optimal lineups per draw and per blended draw, refined by swap search on expected payout |
| **Selection** | Submodular coverage objective, `(1−λ)·Σ payouts + λ·max payout`, with lazy greedy selection |
| **Guards** | Player and pair exposure caps, per-player limits, questionable players ruled out in a share of draws |
| **Honesty** | Audit on fresh draws with paired standard errors; `--compare` any earlier lineup file on the same draws |
| **Formats** | Classic and Showdown (detected from the salary file), plus late swap for Classic |

## How it works

```mermaid
flowchart LR
    DK[DKSalaries.csv] --> POOL
    ODDS[(The Odds API)] -->|nba-fetch-props| PROPS[props_live.csv<br/>lines_live.json]
    PROPS --> POOL
    BOX[Box scores] -. optional .-> POOL
    POOL[Pool pricing<br/>market means per stat] --> SIM[Simulation engine<br/>copula · skew · game script · OT]
    SIM --> FIELD[Simulated field<br/>sharp + casual]
    SIM --> CANDS[Candidates<br/>per-draw optimal · blended · swap search]
    FIELD --> PAY[Payout matrix<br/>every candidate × every draw]
    CANDS --> PAY
    PAY --> SEL[Coverage selection<br/>diversity · caps · limits]
    SEL --> AUDIT[Audit on fresh draws]
    AUDIT --> OUT[lineups.csv · exposure.csv<br/>dk_upload.csv]
    OUT -. after the first tip .-> LATE[nba-late-swap<br/>live scores · real field]
```

Three independent sets of draws keep the numbers honest:

1. **Candidate draws** generate lineups.
2. **Selection draws** choose among them.
3. **Audit draws** report the results.

A lineup never gets credit for the draw that created it or the draws that picked it.

## Setup

The project is managed with [uv](https://docs.astral.sh/uv/), not pip:
- `pyproject.toml` lists the dependencies (numpy, pandas, scipy, pydantic).
- `uv.lock` pins every version.
- `.python-version` pins Python 3.13. uv downloads it if your machine doesn't have it.

```bash
cd nba-market-sim
uv sync                          # creates .venv with the locked versions plus this project
```

Every command runs through `uv run`, which keeps `.venv` in step with the lock first:

| Command | Same as |
|---|---|
| `uv run nba-fetch-props ...` | `python fetch_props.py ...` |
| `uv run nba-fetch-history ...` | `python fetch_history.py ...` |
| `uv run nba-run-slate ...` | `python run_slate.py ...` |
| `uv run nba-late-swap ...` | `python late_swap.py ...` |
| `uv run nba-backtest ...` | `python backtest.py ...` |

**Odds API key.** The key is read from the `ODDS_API_KEY` environment variable or from `~/.config/tnf_sim/odds_api_key`, the same key as the NFL project. It never lives in the repo.

**Working directory.** Inputs and outputs (`DKSalaries.csv`, `props_live.csv`, `out/`, `data/`) are relative to where you run from, so run from this folder. From elsewhere in a larger repo, `uv run --project nba-market-sim nba-run-slate ...` uses this project's environment, but files still resolve against your current directory.

<details>
<summary><b>More setup notes</b>: dependencies, Jupyter, monorepos, git</summary>

- **Adding a dependency:** `uv add <package>` updates `pyproject.toml` and `uv.lock`. Commit both.
- **Jupyter kernel:** run `uv sync --group notebook`, then `uv run --group notebook python -m ipykernel install --user --name nba-market-sim`. Pick "nba-market-sim" in Jupyter Lab.
- **In a repo with other codebases:** this folder is a self-contained uv project with its own `.venv` and lock, so it doesn't touch the others. If the repo root becomes a uv workspace later, list this folder under `[tool.uv.workspace] members`.
- **Git:** `.gitignore` keeps out `.venv/`, `out/` and `out_*/`, the Odds API response caches under `data/odds/` and `data/odds_history/`, and simulation pickles.

</details>

## Game-day playbook

| When | Do this | You get |
|---|---|---|
| Morning, once per missed day | `nba-fetch-history` for the dates you missed (or keep appending live pulls) | A props history that includes recent nights |
| Afternoon | Download `DKSalaries.csv` from the contest | The slate, salaries, injury tags |
| 30–60 min before lock | `nba-fetch-props` | Tonight's lines in `props_live.csv` and `lines_live.json` |
| Before lock | `nba-run-slate` | `dk_upload.csv` to upload, plus the audit in the log |
| News breaks | Re-download salaries, rerun `nba-fetch-props`, rerun the slate (`--compare` the old file) | An updated portfolio scored against the old one |
| After the first tip | Export entries and standings, run `nba-late-swap` | `DKEntries_lateswap.csv` to upload |
| Next day | `nba-backtest` on last night's box scores | Actual scores against the hindsight optimum |

### Recipes

**Large-field flagship (e.g., 150,000 entries, 150 lineups).**
```bash
uv run nba-fetch-props --history props_api_history.csv
uv run nba-run-slate --props props_live.csv --lines lines_live.json --props-only \
    --boxscores 2025-boxscores.csv 2026-boxscores.csv \
    --contest-size 150000 --top 150 --workers 15 \
    --sims 30000 --opt-sims 8000 --search-sims 12000 --eval-sims 20000 --audit-sims 40000 \
    --field 8000 --improve 200 --pool-size 6000
```

**Small-field 20-max (e.g., 12,000 entries).** A smaller contest is less top-heavy, so more diversity pays for itself less. Keep `--diversity` near the default and let the audit sweep tell you.
```bash
uv run nba-run-slate --props props_live.csv --lines lines_live.json --props-only --require-line \
    --boxscores 2025-boxscores.csv 2026-boxscores.csv \
    --contest-size 12000 --top 20 --workers 15 \
    --sims 30000 --opt-sims 10000 --search-sims 15000 --eval-sims 30000 --audit-sims 60000 \
    --field 12000 --field-solves 8000 --improve 200 --pool-size 6000
```

**Showdown (single game).** Point `--salaries` at a Showdown export; no flag needed.
```bash
uv run nba-run-slate --salaries DKSalaries.csv --props props_live.csv --lines lines_live.json --props-only --require-line \
    --boxscores 2025-boxscores.csv 2026-boxscores.csv \
    --contest-size 50000 --top 20 --workers 15 \
    --sims 40000 --opt-sims 10000 --search-sims 20000 --eval-sims 40000 --audit-sims 80000 \
    --field 12000 --improve 200 --pool-size 6000
```

**Late swap (after the first tip).**
```bash
uv run nba-late-swap --entries DKEntries.csv --standings contest-standings-XXXXXXXXX.zip \
    --salaries DKSalaries.csv --props props_live.csv --lines lines_live.json --props-only \
    --boxscores 2025-boxscores.csv 2026-boxscores.csv --workers 15 \
    --sims 30000 --search-sims 12000 --eval-sims 30000 --audit-sims 40000 --field 12000
```

**Check a rerun against what you already have.**
```bash
cp out/lineups.csv lineups_before.csv
uv run nba-run-slate ... --compare lineups_before.csv
```

## Commands

### `nba-fetch-props`

Pulls tonight's player props and game lines from The Odds API for exactly the games in `DKSalaries.csv`.

```bash
uv run nba-fetch-props --dry-run                                  # list events and the credit cost; pull nothing paid
uv run nba-fetch-props --history props_api_history.csv            # props + game lines for the slate
uv run nba-fetch-props --history props_api_history.csv --from-archive   # re-parse the last pull for 0 credits
uv run nba-fetch-props --history props_api_history.csv --book-weights fanduel=3,betonlineag=2,circasports=2
```

| Flag | Default | Meaning |
|---|---|---|
| `--salaries` | `DKSalaries.csv` | Slate date and games come from here |
| `--history` | `props.csv` | Season props history; today's pull is appended to a copy of it |
| `--out` | `props_live.csv` | History plus today (a rerun replaces today's earlier pull) |
| `--lines-out` | `lines_live.json` | Game spreads and totals for `--lines` |
| `--archive` | `data/odds` | Raw responses, for `--from-archive` |
| `--regions` / `--bookmakers` | `us` / none | Which books (named books override regions) |
| `--book-weights` | none | Count some books more in the consensus, e.g. `fanduel=3,betonlineag=2` |
| `--markets` | all seven | Prop markets to pull |
| `--dry-run` | off | Events and credit cost only |
| `--from-archive` | off | Rebuild from the newest saved responses (0 credits) |

<details>
<summary><b>How the consensus is built</b></summary>

- **Cost.** About 3 credits for game lines plus 7 per game for props, so roughly 80 for an 11-game slate.
- **Markets.** Points, rebounds, assists, threes, steals, blocks and turnovers, all two-way.
- **Consensus line.** For each player and stat, the line quoted by the most books wins; ties go to the line nearest the median.
- **Consensus price.** The books' de-vigged probabilities at that line are medianed and written as fair American odds.
- **`--book-weights`.** A weighted book counts as several books. The line with the most weight wins, ties go to the line nearest the weighted median, and the price is a weighted median. It settles split lines and pulls prices toward the weighted books, but a lone weighted book cannot overturn a line most books agree on. The log reports how many props moved line and how far prices moved. Pinnacle has no NBA props in the Odds API, which covers US and AU books only.
- **Names.** Matched to DK across accents, suffixes and short forms (Herb Jones, Alex Sarr), taking DK's spelling. A player quoted in a game his DK team isn't in is dropped.
- **Game lines.** The median spread and total across books. With no spread quoted, the spread comes from the de-vigged moneyline. A game missing from the feed falls back to `nba_sim/slate.py`.
- **Safety.** The history file is checked before anything is pulled, so a bad path costs no credits.
- **Timing.** Rerun close to lock. Books pull lines for ruled-out players, so scratches and line moves flow straight in.

</details>

### `nba-fetch-history`

Backfills each game's closing props from the Odds API's historical endpoints (props exist from May 3, 2023; paid plans only). Results are attached from your box scores.

```bash
uv run nba-fetch-history --start 2026-10-20 --dry-run
uv run nba-fetch-history --start 2026-10-20 --max-credits 15000 --boxscores 2026-boxscores.csv
uv run nba-fetch-history --start 2026-10-20 --build-only --boxscores 2026-boxscores.csv --merge-with props_live.csv
```

| Flag | Default | Meaning |
|---|---|---|
| `--start` / `--end` | required / yesterday | Date range (Eastern) |
| `--markets` | all seven | The core four (points, rebounds, assists, threes) cost 40 credits a game instead of 70 |
| `--lead-minutes` | 10 | Snapshot this long before each tip (the closing board) |
| `--max-credits` | required for paid runs | The run stops before exceeding it |
| `--keep-credits` | 3,000 | Never let the account drop below this, so live pulls still work |
| `--oldest-first` | off | Default fills newest dates first |
| `--cache` | `data/odds_history` | Every response is saved and never requested again |
| `--dry-run` | off | Counts games and cost; fetches only the 1-credit event lists, which the real run reuses |
| `--build-only` | off | Rebuild the CSV from the cache for free, e.g. when newer box scores arrive |
| `--boxscores` | none | Box scores covering the dates; props for players with no box row are dropped |
| `--out` | `props_api_history.csv` | Output, in the same columns as your props files plus `books` and `snapshot` |
| `--merge-with` / `--merged-out` | none / `props_history_merged.csv` | Combine with another props file; API rows win, scraped rows fill gaps |

### `nba-run-slate`

The main run: price the pool, simulate, build the field, generate candidates, select the portfolio, audit it, and write the outputs.

<details open>
<summary><b>Inputs and contest</b></summary>

| Flag | Default | Meaning |
|---|---|---|
| `--salaries` | `DKSalaries.csv` | DK export. Classic or Showdown, detected automatically |
| `--props` | `props.csv` | Props history (usually `props_live.csv`) |
| `--lines` | none | `lines_live.json`; games missing from it fall back to `slate.py` |
| `--boxscores` | none | One CSV per season, all you have |
| `--out` | `out` | Output folder |
| `--contest-size` | `--field` + 1 | Real entry count; payouts and ranks scale to it |
| `--first-share` / `--paid-fraction` / `--rake` | 0.10 / 0.20 / 0.15 | Payout curve: share of the pool to 1st, share of entries paid, site rake |
| `--props-only` | off | Leave players with no props history out of the pool |
| `--require-line` | off | Keep only players with a line for tonight; others still count as teammates |

</details>

<details open>
<summary><b>Simulation and field</b></summary>

| Flag | Default | Meaning |
|---|---|---|
| `--sims` | 20,000 | Draws for candidate generation and player summaries |
| `--field` | 1,000 | Simulated opponents (each stands for contest size ÷ field real entries) |
| `--field-solves` | all | Solve this many and resample to `--field` (faster; more duplicates, as real fields have) |
| `--field-noise` | 0.25 | Projection disagreement of the sharp segment |
| `--casual-share` / `--casual-noise` | 0.3 / 0.5 | Size and looseness of the casual segment |
| `--field-prune-k` | 14 | Players per slot when solving field lineups |
| `--q-scratch` | 0.25 | Chance an early-window questionable player is ruled out in each draw |
| `--q-window` | 60 | Minutes after the first tip that count as the early window |
| `--seed` | 20261104 | Reproducibility |
| `--workers` | 2 | Processes for optimizer solves |

</details>

<details open>
<summary><b>Candidates and portfolio</b></summary>

| Flag | Default | Meaning |
|---|---|---|
| `--top` | 30 | Lineups to select |
| `--opt-sims` | 4,000 | Draws per candidate type (single-draw optimal and blended) |
| `--blend-low` / `--blend-high` | 0.35 / 0.75 | Range of λ in `mean + λ·(draw − mean)` for blended candidates |
| `--improve` | 150 | Top candidates refined by swap search (0 to skip) |
| `--search-sims` | 5,000 | Draws for screening and swap search |
| `--pool-size` | 5,000 | Candidates kept after screening (half by EV, half by top-0.1% rate) |
| `--eval-sims` | 30,000 | Selection draws |
| `--diversity` | 0.25 | 0 = highest-EV lineups however clustered; 1 = only the best lineup per draw counts |
| `--audit-sims` | 20,000 | Fresh draws for every reported number |
| `--no-sweep` | off | Skip auditing the other diversity settings |
| `--compare FILE ...` | none | Earlier `lineups.csv` files scored on the same audit draws |
| `--sd-enum` | 10,000 | Showdown: also add the best N of every legal roster by mean and by upside |

</details>

<details open>
<summary><b>Exposure limits</b></summary>

| Flag | Default | Meaning |
|---|---|---|
| `--cap-exposure` | 0.5 Classic, 0.9 Showdown | Most lineups any one player may appear in |
| `--cap-pair` | 0.3 Classic, 1.0 Showdown | Most lineups any two players may share |
| `--max-player "Name=share"` | none | Per-player cap that replaces `--cap-exposure` for him (repeatable; `=25` also works) |
| `--min-player "Name=share"` | none | Guarantee a player a share of lineups (repeatable) |

Names follow DK spelling, ignoring accents, case and suffixes. An unknown name stops the run and lists the closest matches.

</details>

<details>
<summary><b>Legacy methods</b> (<code>--method contest</code> / <code>--method legacy</code>)</summary>

| Flag | Default | Meaning |
|---|---|---|
| `--method` | `portfolio` | `contest`: earlier EV ranking with salary, overlap and pair rules. `legacy`: optimal-rate method |
| `--max-exposure` / `--max-cheap-exposure` | 0.5 / 0.3 | Player caps; cheap players are those at or below `--cheap-salary` (4,500) |
| `--max-overlap` | 5 | Most players two lineups may share |
| `--max-cheap-per-lineup` | none | Built into the optimizer |
| `--max-unpriced-exposure` / `--unpriced-weight` | none / 0.5 | Cap players without a current line |
| `--max-q-exposure` | none | Cap early-window questionable players |
| `--max-game-players` | none | Most players from one game |
| `--max-pair-exposure` | none | Pair cap |
| `--greedy-select`, `--select-pool`, `--select-seconds` | off, 3,000, 60 | Joint-selection settings |
| `--full-diagnostics` | off | Also fit per-stat dispersion (about a minute; diagnostics only) |

</details>

### `nba-late-swap`

After the first games tip, DraftKings lets you change players in games that haven't started. Late swap re-fills every entry's open slots so the portfolio as a whole does best, given what has already happened. Classic only, because a Showdown slate locks all at once.

**Download after the first tip:**

1. **`DKEntries.csv`** (Upcoming → the contest → Edit Entries → Export): your entry IDs and current lineups.
2. **A fresh `DKSalaries.csv`** for the same contest, so OUT tags are current. Rerun `nba-fetch-props` if late-game lines moved.
3. **The contest standings export** (optional but strongly recommended), as the CSV or the zip DraftKings gives.

It takes every `nba-run-slate` flag, plus:

| Flag | Default | Meaning |
|---|---|---|
| `--entries` | required | The entries export |
| `--standings` | none | Real opponents' locked players and live points |
| `--contest-id` | the standings' contest, else the largest | Which contest to swap when the entries file has several |
| `--now` | none | Current Eastern time (`19:45`, `7:45PM`, `2026-12-12 19:45`) |
| `--game-left TEAM=MIN` | none | Override minutes left in a started game (`DEN=0` when final) |
| `--swap-solves` | 400 | Fills solved per locked core (half single-draw, half blended) |
| `--swap-pool` | 150 | Candidates kept per locked core after screening |

<details>
<summary><b>What late swap does, step by step</b></summary>

1. **Started games.** These come from `(LOCKED)` marks in the entries file, players the standings reveal, and `--now`. With none of these it uses the machine clock and logs the time it used. Pass `--now` if your clock is off.
2. **Live scores.** The standings list each drafted player's points so far. Minutes left in each game are solved from the standings' `TimeRemaining` column: each entry's value is the sum of its eight players' minutes left, so thousands of entries pin down every game by least squares. On the real 11/13 export (every game in progress) the solution reproduced all 8,000 sampled entries' `TimeRemaining` to within 0.07 minutes. Without standings, minutes come from the clock (a game takes about 140 real minutes).
3. **Conditioned draws.** A started player finishes at `live + max(r·mean + √r·(draw − mean), 0)`, where `r` is the share of his game left. The rest of his game is worth `r` of his projection, and its spread shrinks with the square root of the time left. Correlations with teammates and opponents are kept.
4. **The real field.** DraftKings reveals each opponent's players in started games and shows the rest as `LOCKED`. The revealed players are used exactly. The hidden ones are filled like the simulated field: the best fit for that opponent's open slots and salary left, on noisy pre-game projections. Your own entries are excluded, and the contest size defaults to the standings' entry count.
5. **Candidates.** Entries with the same locked players and open slots form a group. Each group gets exact-MILP fills using only players in unstarted games who aren't OUT. Its current lineups are always candidates too.
6. **Selection.** The same coverage objective as the main run, but each entry may only take a candidate built on its own locked players. Picks are made greedily, then refined by exchange passes that re-choose each entry given all the others. Caps count open players and any pair that includes one; locked players are never limited. `--min-player` is not applied.
7. **Audit.** The new and current lineups are scored on fresh draws. The log shows both ROIs and the gain with its paired standard error.

**Tests** (11/20 slate at 7:50 PM: four games started, two open, a 4,000-opponent standings export):
- Every uploaded lineup was legal.
- A player ruled OUT in 4 entries was swapped out of all 4, for a gain of +40.7% ± 1.8% ROI.
- With no news, the gain was +1.3% ± 1.5%: noise, so nothing worth swapping.

</details>

### `nba-backtest`

```bash
uv run nba-backtest --salaries DKSalaries.csv --actual box_for_that_date.csv out_a/lineups.csv out_b/lineups.csv
```

Scores lineup sets on a past slate's actual DK points. Each set is shown next to the hindsight-optimal score and its build profile (cheap players, stars, salary spread). To test the model fairly, truncate the props and box files to dates before the slate first.

## Outputs

### `nba-run-slate` → `out/`

| File | What's in it |
|---|---|
| `lineups.csv` | Selected lineups in pick order: players per slot and their IDs, `ev`, `top1`, `top01`, `win`, `mean`, `sd`, `p90`, `p99` (all from the audit draws), `select_ev` and `new_upside` (what each pick added during selection), min/max salary, `games`, `sum_ownership` |
| `exposure.csv` | Your exposure to each player, his `optimal_rate`, simulated `field_own` and `leverage` (exposure minus field ownership) |
| `players.csv` | Market stat means, simulated DK points (mean, sd, `target_sd`, p10–p99), double/triple-double rates, skew, starter flag, `optimal_rate`, `field_own`, `ruled_out_share` |
| `dk_upload.csv` | DK player IDs in `PG, SG, SF, PF, C, G, F, UTIL` order (Showdown: `CPT, UTIL×5`). Upload this |
| `diagnostics.json` | Props calibration, dispersion, correlations, salary curve, game lines used, and under `selection` the full audit (every diversity setting, uncapped, `--compare` files) |
| `sims.pkl` | Every draw: players, DK points, margins |

Showdown adds `CPT`/`UTIL1`–`UTIL5`, `cpt_team` and `team_split` to `lineups.csv`; `cpt_salary`, `cpt_optimal_rate` and `field_cpt_own` to `players.csv`; and `cpt_exposure`, `field_cpt_own` and `cpt_leverage` to `exposure.csv`.

### `nba-late-swap` → `--out`

| File | What's in it |
|---|---|
| `DKEntries_lateswap.csv` | Upload this (Edit Entries → Upload): one player ID per slot, locked players where they were. Only the swapped contest is written |
| `lateswap.csv` | Per entry: each slot as `before -> after`, locked and changed counts, and keep-vs-swap audit numbers (`keep_ev`, `swap_ev`, `keep_top1`, ...) |
| `lateswap_exposure.csv` | Open players' entry counts before and after, and their field ownership |
| `lateswap.json` | Started games, minutes left, contest size, both audits, the gain and its standard error |

## Reading the log

The lines that matter come at the end of a run:

```text
audit on 40,000 fresh draws; 'vs chosen' is the ROI gap on the same draws with its standard error (gaps under ~2 se are noise)
audit diversity 0.25 (chosen): ROI +95.1% (se 4.2%), P(profit) 33.0%, P(any top 1%) 57.1%, P(any top 0.1%) 12.9%, P(any 1st) 1.95%
audit diversity 0.50: ROI +89.0% (se 4.0%) [vs chosen -6.1% ± 1.3%], ...
audit diversity 0.25 without caps: ROI +110.4% (se 4.6%) [vs chosen +15.3% ± 2.0%], ...
audit out/lineups_before.csv (50 lineups): ROI +91.2% [vs chosen -3.9% ± 1.8%], ...
```

(The numbers are illustrative.)

| Term | Meaning |
|---|---|
| **ROI** | Expected return per dollar entered, against the *simulated* field. Use it to compare portfolios, not to forecast winnings |
| **se** | Standard error of that ROI. It is large because one night's outcome is mostly luck |
| **vs chosen ± se** | The gap to the chosen portfolio, measured on the same draws. Most of the luck cancels, so this is far more precise than either ROI. **A gap under about 2 se is noise** |
| **P(profit)** | Chance the portfolio's total payout beats its total entry fees |
| **P(any top 1% / 0.1%)** | Chance at least one lineup finishes that high |
| **P(any 1st)** | Estimated chance of at least one first place |
| **without caps** | The same diversity with no exposure caps. The gap is what the caps cost *in the model*; they insure against the model being wrong |

Other useful lines: `top pairs` (the most common player pairs in your lineups) and `selected N lineups; top exposures`. In late swap the key line is `audit ... keep ROI ..., late swap ROI ... [gain ... ± ...]`.

## The model in depth

<details>
<summary><b>1 · Market layer</b> (<code>nba_sim/market.py</code>)</summary>

1. **De-vig.** Each prop's over/under prices are de-vigged with the power method.
2. **Line to mean.** The over on line L wins when the stat reaches floor(L)+1. The mean is solved so a negative binomial puts the no-vig over probability exactly there. Negative-binomial sizes per stat are fitted by maximum likelihood on realized results (points about 8, rebounds/assists/threes about 20, steals 12, blocks 8).
3. **Calibration.** Across 3,700 season props, no-vig probability matches hit rate in every bucket (0.41 priced vs 0.40 realized, 0.59 vs 0.58).
4. **Opponent effect.** Log means are demeaned within each player. The average by opponent, shrunk by n/(n+20), is how the market adjusts against that defense.
5. **Player estimate.** Opponent-neutral log means weighted by recency (half-life 3 games), then re-adjusted for tonight's opponent and implied team total (exponent 0.5, where a total exists).
6. **Partial boards.** When a player's newest lines cover only some stats, his older lines for the rest are moved by the role change the newest lines show.

</details>

<details>
<summary><b>2 · Players without props</b> (<code>nba_sim/pool.py</code>)</summary>

- **Salary curve.** DK salary is mapped to market fantasy points with a line fitted on props-priced players (R² about 0.9). The stat mix is the average split for that primary position.
- **Pool floor.** Fill players under $3,600, or with a DK average of 0, are left out. The DK average is only an availability flag, never a projection.
- **With box scores.** Each fill player gets his own stat mix. A non-negative fit decides how much of the salary curve, box-score line and recent-minutes role to blend, judged by how well it reproduces the market for props players. Rotation (10+ minutes over the team's last three games, or 16+ in games played) replaces the salary floor.
- **Line freshness.** A player with a line dated tonight gets at least 0.9 weight on his own market. A player with history but no line tonight leans further toward his salary price. A stat missing from an otherwise priced player is filled from the salary mix (threes and blocks at half, since books skip those lines when the stat is negligible).
- **Fresh absences.** A player ruled out who played his team's latest game has 80% of his stat lines handed to active teammates, by their own shares, capped at +50% per stat. Teammates priced from tonight's line are skipped, since that line already knows.

</details>

<details>
<summary><b>3 · Box scores</b> (optional, <code>nba_sim/boxscores.py</code>)</summary>

Box scores never set a player's price level; the market does. They supply:

- **Roles and stat mix:** each player's own recency-weighted split (half-life 4 games played). This matters for bonuses: Jokic goes from about 3% to about 44% triple-doubles.
- **Starters:** the five who started their team's latest game, topped up by market points.
- **Turnovers:** half the player's own box rate (scaled to tonight's points and assists), half the formula `0.3 + 0.22·ast + 0.045·pts`.
- **Calibration data** for the next section.

</details>

<details>
<summary><b>4 · Calibration</b> (<code>nba_sim/calibration.py</code>, fitted every run)</summary>

- **Mean bias.** Actual vs market is fitted as a line, `actual = a + b·market`, rather than a single ratio, because low projections run further below their lines. On the 11/24 data the multiplier was 0.91 at 15 points, 0.95 at 30 and 0.96 at 50 (clipped to 0.8–1.1).
- **Spread.** `sd = c·m^p` from fully priced player-games (for example `2.44·m^0.42`), times each player's own volatility from every box-score season, shrunk hard because it is only modestly persistent.
- **Skew.** Pearson III, `skew = a − b·ln(m/20)`, clipped at 0. Cheap players are strongly right-skewed and stars near-symmetric.
- **Game script.** Multipliers by role and the team's own signed final margin, measured on about 54,000 player-games. For example, starters on a team losing by 25+ produce about 0.83x while the winning bench jumps to about 1.23x.
- **Overtime.** Drawn per game (about 6% at a pick'em, less for big spreads). Starters and bench get their own multipliers, fitted from box scores.
- **Without box scores:** defaults (`sd = 2.6·m^0.38` and a default game script).

**Upside check after correction** (share of player-games above the model's percentile; targets 25% / 10% / 3%):

| Market points | Games | Above p75 | Above p90 | Above p97 |
|---|---|---|---|---|
| under 18 | 102 | 36% | 11% | 2.0% |
| 18–25 | 488 | 26% | 10% | 3.1% |
| 25–32 | 532 | 27% | 10% | 2.8% |
| 32–40 | 490 | 25% | 9% | 2.7% |
| 40+ | 356 | 24% | 10% | 3.4% |

Cheap players' ceilings are not overstated, so the model has no built-in lean toward stars-and-scrubs.

</details>

<details>
<summary><b>5 · Simulation engine</b> (<code>nba_sim/engine.py</code>)</summary>

- **Margin.** Home margin ~ Normal(−spread, 12.5) per game, which drives game script and overtime.
- **Within a player.** The seven stat scores share the correlation measured from realized props (points–threes 0.59, points–rebounds 0.26, rebounds–assists 0.20, ...).
- **Within a team.** Teammates' scores are partly centered, because shots and rebounds are zero-sum. A per-team minutes factor moves starters and bench in opposite directions. Small game-pace and team-shooting factors are mixed in. Measured targets: teammate points about −0.08, opponents about 0.
- **To counts.** Scores map to counts through each player's negative-binomial market distribution.
- **Each player's own distribution.** His DK points are then replaced rank-for-rank by the calibrated Pearson III. Who does well together comes from the engine; how far each player can go comes from calibration.
- **DK scoring.** Points 1, threes 0.5, rebounds 1.25, assists 1.5, steals 2, blocks 2, turnovers −0.5, plus double- and triple-double bonuses.

</details>

<details>
<summary><b>6 · Questionable players</b></summary>

A Q player whose game tips within `--q-window` minutes of the first tip is ruled out (0 points) in `--q-scratch` of draws (default 25%), at every stage. A lineup that leans on him pays for that risk in its EV, so no Q exposure cap is needed. Q players in later games are left alone, because you can late-swap them. The field projects Q players as playing, discounted by half the risk, as most public projections do.

</details>

<details>
<summary><b>7 · Field model</b> (<code>nba_sim/contest.py</code>)</summary>

- **Construction.** Each simulated opponent plays the optimal lineup for their own noisy copy of the mean projections, `mean·exp(σz)`. 70% use σ = `--field-noise` (0.25) and 30% (`--casual-share`) use σ = `--casual-noise` (0.5). Against actual DraftKings ownership (11/13 and 11/20), one noise level put too much of the field on the projected-optimal stars; the casual segment fixes that.
- **Chalk.** Value plays every source agrees on end up in most field lineups, exactly as they are highly owned in real contests.
- **Scaling.** The sample stands in for a contest of `--contest-size` entries. With 150,000 entries and an 8,000-lineup field, each simulated entrant represents about 19 real ones. A lineup's payout is averaged over the real ranks its sample rank covers, with prizes split among ties, as DraftKings does.
- **Payout curve.** `A·rank^(−β)` over the paid ranks, solved so first place takes `--first-share` of the pool and payouts sum to the pool after rake. A 1,000-entry contest gives 1st about 85x, 10th about 13x and 100th about 2x.

</details>

<details>
<summary><b>8 · Candidates</b> (<code>nba_sim/optimizer.py</code>, <code>nba_sim/contest.py</code>)</summary>

- **Optimizer.** An exact MILP per draw (HiGHS via `scipy.optimize.milp`). One binary per player: exactly 8 chosen, salary ≤ $50,000, at most 7 from one game. Slot feasibility is enforced with Hall's-theorem coverage rows (e.g. "at least 3 chosen players are PG/SG-eligible"), which gives the same optimum as assigning slots directly with about a fifth of the variables. Each slot keeps its 14 best players by points and by value before solving; on test draws this matched the unpruned optimum.
- **Scenario winners.** Lineups optimal in single draws.
- **Balanced builds.** Lineups optimal on `mean + λ·(draw − mean)` with λ ~ U(0.35, 0.75). These are strong in a scenario and still sensible on average.
- **Swap search.** The best `--improve` candidates are hill-climbed directly on expected payout. Every legal one-player swap is scored against the field, and the best is taken if it gains 2% or more, for up to three rounds.
- **Screening.** Candidates are scored on separate draws, and `--pool-size` are kept: half the best by EV, half the best by top-0.1% rate. With `--min-player`, a guaranteed player's best lineups are always kept. The best lineups *without* each player (and each pair of the 8 most common players) are also kept, so caps never run the selector out of options.

</details>

<details>
<summary><b>9 · Portfolio selection</b> (<code>nba_sim/portfolio.py</code>)</summary>

Every pool lineup's payout in every selection draw is stored as a sparse matrix (about 1 in 4 entries cash). Lineups are then chosen one at a time to maximize, averaged over draws:

```text
(1 − diversity) × (sum of the portfolio's payouts) + diversity × (its best payout)
```

- **`diversity = 0`:** the highest-EV lineups, however much they overlap.
- **`diversity = 1`:** a lineup only counts where it beats every lineup already chosen, so each pick must win somewhere new.
- **In between:** every lineup is worth its EV, but upside the portfolio already has is worth less.

Clustering is discouraged by measuring it (clustered lineups win in the same draws), not by rules.

The objective is monotone submodular: a lineup's gain only shrinks as others are added. So greedy selection is within 63% of the best set in theory, and it matched brute force on every small test. It also runs lazily: each candidate's last gain is an upper bound, and only the top of the queue is recomputed. That gives the same picks at a fraction of the work.

**Example.** Lineups A and B each pay 40x in the same 100 of 20,000 draws; C pays 30x in 100 different draws. All three have EV 0.2. At diversity 0.5, once A is chosen, B adds 0.10 while C adds 0.175, so C comes next.

**11/24 slate, 150,000-entry contest, 20,000 audit draws** (ROI gap vs the first row):

| Portfolio | ROI gap | P(profit) | P(any top 1%) | P(any top 0.1%) |
|---|---|---|---|---|
| Diversity 0.5, caps 0.5 / 0.3 | 0 | 32.5% | 58.2% | 13.1% |
| Diversity 0.25 (now the default) | +6.7 ± 1.4 | 32.6% | 56.8% | 12.8% |
| Diversity 1.0 | −9.3 ± 2.3 | 31.6% | 59.2% | 12.7% |
| No caps | +16.6 ± 2.0 | 34.5% | 59.0% | 13.6% |
| Tighter caps (0.4 / 0.2) | −22.3 ± 2.7 | 27.6% | 56.6% | 11.9% |
| Previous method (`contest`, cheap rules) | −21.2 ± 3.7 | 27.8% | 55.3% | 11.8% |

</details>

<details>
<summary><b>10 · Caps and limits</b>: when to use which</summary>

Caps are insurance against the model being wrong about a player or about the field (simulated ownership correlates only about 0.7 with DraftKings'), which no simulation can measure. Their in-model cost is reported in every audit (`without caps`).

- **`--cap-exposure`** limits any single player. It is the main defence against one bad projection sinking half your lineups.
- **`--cap-pair`** limits how often two players appear together. With a pair cap but no player cap, a star can still be in most lineups, but his partners must rotate. That hedges correlation risk without fading the star.
- **`--max-player`** caps one player, e.g. a popular player you think is overowned, or a player whose optimal rate is far below your exposure.
- **`--min-player`** forces a share of a player the model under-uses but you believe in. The audit tells you what it costs.
- **Showdown defaults (0.9 / no pair cap).** The field pairs its stars in 75%+ of lineups, so a pair cap mostly forces fades. On the 11/24 DAL@DEN test, a 0.6 pair cap cost 22.6 ± 3.3 points of simulated ROI.

</details>

<details>
<summary><b>11 · Showdown</b> (<code>nba_sim/showdown.py</code>)</summary>

- **Detection.** A salary file with `CPT` roster rows is Showdown. The UTIL rows form the pool, and each player carries his Captain row's ID and salary.
- **Rules.** 1 Captain (1.5x points, Captain-row salary) plus 5 UTIL, $50,000 cap, both teams used, at most 5 from one team.
- **Scoring.** Each draw is widened to UTIL columns plus Captain columns worth 1.5x. A lineup is five UTIL columns and one Captain column, so the field, payout, selection and audit code is shared with Classic.
- **Optimizer.** An exact MILP. It matched brute force over all 436,115 legal rosters in 200 of 200 random draws.
- **Candidates.** Per-draw optima in Showdown are only a few hundred distinct rosters, so every legal roster is enumerated (typically 200,000 to 450,000). The run adds the best `--sd-enum` by mean and by upside (mean + 2 sd, with correlations from the draws), plus the best rosters without each player and each core pair.
- **Limits** count a player in any slot, Captain or UTIL. Only `--method portfolio` supports Showdown, and there are no Captain-only caps yet.

</details>

## Tuning guide

| If you want... | Change |
|---|---|
| Steadier numbers (smaller se) | Raise `--audit-sims` and `--eval-sims` |
| A better candidate pool | Raise `--opt-sims`, `--improve`, `--pool-size` |
| A more realistic large field | Raise `--field` (with `--field-solves` to keep solve time down) and set `--contest-size` |
| A faster run | Lower `--field-solves`, `--opt-sims` and `--improve` (optimizer solves are most of the time); raise `--workers` |
| More spread-out lineups | Raise `--diversity`, or lower `--cap-pair` (check the audit gap) |
| Less exposure to a player | `--max-player "Name=0.25"` |
| A player the model ignores | `--min-player "Name=0.1"`, then compare the audit |
| Only players with fresh lines | `--props-only --require-line` |
| A safer stance on early Q players | Raise `--q-scratch` (e.g. 0.4) |
| To know whether a change helped | Keep the old `lineups.csv` and pass it to `--compare` |

**Runtime.** The audit, selection and payout matrices are fast. Optimizer solves dominate: `--opt-sims` (×2 for blended), `--field-solves` (or `--field`) and `--improve`, all spread across `--workers`.

## Input file formats

| File | Source | Columns that matter |
|---|---|---|
| `DKSalaries.csv` | DraftKings contest → Export to CSV | `Name`, `ID`, `Roster Position`, `Salary`, `Game Info`, `TeamAbbrev`, `AvgPointsPerGame`, `Status` |
| Props history | `nba-fetch-props` / `nba-fetch-history` | `name, team, opp, date, stat, value, moneyline_over, moneyline_under, result` (+ `books`, `snapshot`) |
| `lines_live.json` | `nba-fetch-props` | `[{"away", "home", "home_spread", "total", "source"}, ...]` |
| Box scores | One CSV per season | `date, name, starter, team, opp, home, mp, pts, trb, ast, fg3, stl, blk, tov, fpts, ...` |
| `DKEntries.csv` | Edit Entries → Export | `Entry ID, Contest Name, Contest ID, Entry Fee, PG … UTIL`, cells as `Name (ID)` |
| Standings | Contest page → Export (CSV or zip) | `EntryId, TimeRemaining, Lineup, Player, %Drafted, FPTS` |

A slate with no `--lines` file uses the hand-entered `GameLine`s in `nba_sim/slate.py` (away, home, home spread, total or `None`, source). Any game missing from both runs as a pick'em at the league total, with a warning.

## Project layout

```text
nba-market-sim/
├── pyproject.toml          # project, dependencies, console scripts (uv)
├── uv.lock                 # pinned versions
├── .python-version         # 3.13
├── run_slate.py            # nba-run-slate: the main run
├── late_swap.py            # nba-late-swap: re-fill entries after the first tip
├── fetch_props.py          # nba-fetch-props: live props and game lines
├── fetch_history.py        # nba-fetch-history: historical closing props
├── backtest.py             # nba-backtest: score lineups on actual results
└── nba_sim/
    ├── config.py           # settings dataclasses, DK scoring weights, GameLine
    ├── odds.py             # Odds API client, consensus, book weights, lines I/O
    ├── history.py          # historical props backfill
    ├── market.py           # de-vig, line → mean, opponent effects, name matching
    ├── boxscores.py        # box-score history: roles, stat mix, rotation
    ├── pool.py             # slate pool pricing (props, fills, absences, Showdown split)
    ├── calibration.py      # mean bias, volatility, skew, game script, overtime
    ├── engine.py           # Monte Carlo slate engine
    ├── optimizer.py        # Classic MILP, slot rows, legacy selection
    ├── contest.py          # field, payout curve, ties, swap search
    ├── portfolio.py        # payout matrix, coverage selection, audit
    ├── showdown.py         # Captain/UTIL expansion, Showdown MILP, enumeration
    ├── lateswap.py         # entries/standings I/O, live conditioning, fills, late-swap selection
    └── slate.py            # hand-entered fallback game lines
```

## Notebook use

```python
import run_slate

args = run_slate.build_args([
    "--props", "props_live.csv", "--lines", "lines_live.json", "--props-only",
    "--boxscores", "2025-boxscores.csv", "2026-boxscores.csv",
    "--contest-size", "150000", "--top", "50", "--workers", "15",
    "--sims", "10000", "--opt-sims", "3000", "--field", "4000", "--audit-sims", "20000",
])
lineups = run_slate.run(args)
lineups[["pick", "PG", "SG", "SF", "PF", "C", "G", "F", "UTIL", "ev", "top1", "top01", "mean", "p99", "new_upside"]].head(10)
```

```python
import late_swap

changes = late_swap.run(late_swap.build_args([
    "--entries", "DKEntries.csv", "--standings", "contest-standings-XXXXXXXXX.zip",
    "--props", "props_live.csv", "--lines", "lines_live.json", "--props-only", "--field", "12000",
]))
changes[changes["changed"] > 0]
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `unrecognized arguments` | Check the flag name against `--help`; flags use hyphens (`--cap-pair`, not `--cap_pair`) |
| Files not found, or empty or odd output | Run from the project folder; paths are relative to where you are |
| `--require-line: only N players have a line` | Tonight's props weren't fetched; run `nba-fetch-props` first |
| `is not in tonight's pool (closest: ...)` | A `--max-player`/`--min-player` name is misspelled or the player is out |
| `only N of M lineups fit the limits` | Loosen `--cap-exposure` / `--cap-pair` or raise `--pool-size` / `--opt-sims` |
| `no game line for [...]` | Pass `--lines lines_live.json`; those games otherwise run as pick'ems |
| Showdown with `--method contest` | Only `--method portfolio` supports Showdown |
| Late swap says a game hasn't started (or has) | Pass `--now`, especially if your clock is off, or use a fresh standings export |
| `player IDs ... are not on the salary file` | Download `DKSalaries.csv` from the same contest as the entries |
| No `unzip` on your machine | `python -m zipfile -e nba-market-sim.zip .` |

## Limitations

- **ROI is model ROI.** It is measured against a simulated field using the model's own projections, so it overstates real edge. Use it to compare portfolios.
- **The field is a model.** Simulated ownership tracks DraftKings' at about 0.7 correlation. Caps exist because of this.
- **Payout curves are approximations** of real prize tables (`--first-share`, `--paid-fraction`, `--rake`).
- **Your own entries don't compete with each other** in the scoring. Duplicates among your lineups would split prizes that the model counts in full.
- **Late swap's hidden opponents** are filled from pre-game projections. Real opponents may also late-swap.
- **Not yet built:** Captain-only caps in Showdown, `--min-player` in late swap, and calibrating field duplication from contest exports.
