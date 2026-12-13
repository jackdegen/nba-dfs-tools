# nba-market-sim: market-based NBA DK Classic slate simulator

The project is named `nba-market-sim`; the Python package inside it is imported as `nba_sim` (Python module names cannot contain hyphens).

## Setup (uv)

The project is managed with [uv](https://docs.astral.sh/uv/); pip is not used. `pyproject.toml` lists the dependencies, `uv.lock` pins every version, and `.python-version` pins Python 3.13 (uv downloads it if your machine doesn't have it).

    cd nba-market-sim
    uv sync                      # creates .venv and installs the locked versions plus this project

Commands run through `uv run`, which keeps `.venv` in step with `uv.lock` first:

    uv run nba-fetch-props ...      # same as python fetch_props.py
    uv run nba-run-slate ...        # same as python run_slate.py
    uv run nba-fetch-history ...    # same as python fetch_history.py
    uv run nba-backtest ...         # same as python backtest.py
    uv run nba-late-swap ...        # same as python late_swap.py

`uv run python run_slate.py ...` also works. Run from this folder: inputs and outputs (`DKSalaries.csv`, `props_live.csv`, `out/`, `data/`) are relative to the working directory. From elsewhere in the repo, `uv run --project nba-market-sim nba-run-slate ...` uses this project's environment, but files still resolve against where you are.

- **Adding a dependency:** `uv add <package>` (updates `pyproject.toml` and `uv.lock`); commit both.
- **Notebook:** `uv sync --group notebook`, then `uv run --group notebook python -m ipykernel install --user --name nba-market-sim` registers a Jupyter kernel; pick "nba-market-sim" in Jupyter Lab.
- **In a repo with other codebases:** this folder is a self-contained uv project with its own `.venv` and lock, so it doesn't touch the others. If the repo root later becomes a uv workspace, list this folder under `[tool.uv.workspace] members`.
- **Git:** `.gitignore` keeps out `.venv/`, `out/`, the Odds API response caches under `data/` and simulation pickles. The Odds API key is read from `ODDS_API_KEY` or `~/.config/tnf_sim/odds_api_key` and never lives in the repo.

Same idea as `tnf_sim`: player means come from the betting market, and the simulation supplies spread, game script and correlations. Lineups are chosen by expected payout against a simulated contest field. Box scores never set a player's mean; they set roles, stat mix and how wide each player's outcomes are.

## Run

    uv run nba-fetch-props --history props_api_history.csv
    uv run nba-run-slate --props props_live.csv --lines lines_live.json --props-only \
        --boxscores 2025-boxscores.csv 2026-boxscores.csv \
        --contest-size 150000 --top 50 --workers 15 \
        --sims 30000 --opt-sims 8000 --search-sims 12000 --eval-sims 20000 --audit-sims 40000 \
        --field 8000 --improve 200 --pool-size 6000

Set `--contest-size` to the contest's real entry count. `--require-line` keeps only players with a line for tonight (pulled by `fetch_props.py` that day); players priced from older lines, salary or box scores are logged and left out of the pool but still count as teammates. It stops with an error if fewer than 8 players have a line, which usually means tonight's props weren't fetched. `--method contest` (the previous EV ranking with salary, overlap and pair rules) and `--method legacy` remain available.

Outputs in `out/`:
- `players.csv`: market stat means, simulated DK points (mean, sd, target_sd, p10-p99), double/triple-double rates, optimal rate, `field_own` (simulated ownership)
- `lineups.csv`: the selected lineups in pick order with `ev` (expected payout multiple), `top1`/`top01`/`win` rates, mean, sd, p90/p99 (all from the audit draws), `select_ev`/`new_upside` (what each pick added during selection), min/max salary, `sum_ownership`
- `exposure.csv`: your exposure to each player next to his optimal rate, field ownership and `leverage` (exposure minus field ownership)
- `dk_upload.csv`: the same lineups as DK player IDs in PG, SG, SF, PF, C, G, F, UTIL order
- `diagnostics.json`: props calibration, fitted dispersion, measured correlations, salary curve, game lines used, and under `selection` the full audit (every diversity setting, uncapped, and any `--compare` files)
- `sims.pkl`: every draw (players, DK points, margins, per-draw optimal lineup)

## Live props (`fetch_props.py`, `nba_sim/odds.py`)

Uses the same Odds API key as the NFL project: `ODDS_API_KEY`, or the key file at `~/.config/tnf_sim/odds_api_key`.

    uv run nba-fetch-props --dry-run                     # list slate events and the credit cost, pull nothing
    uv run nba-fetch-props --history 2026-11-03_props.csv   # props + game lines for the slate in DKSalaries.csv
    uv run nba-fetch-props --history 2026-11-03_props.csv --from-archive   # re-parse the last pull, 0 credits
    uv run nba-run-slate --props props_live.csv --lines lines_live.json --workers 14 --opt-sims 15000 --eval-sims 100000

- The slate date and games come from `DKSalaries.csv`, and only those events are pulled. Cost is about 3 credits for game lines plus 7 per game for props (about 80 for 11 games).
- Markets pulled: points, rebounds, assists, threes, steals, blocks and turnovers, all two-way.
- Consensus per player and stat: the line quoted by the most books (ties go to the line nearest the median). The books' de-vigged probabilities at that line are medianed and written as fair American odds.
- Player names are matched to DK across accent and suffix variants and take DK's spelling, so they line up with the history. Team and opponent come from DK. A player quoted in a game his DK team isn't in is dropped.
- Writes `props_<date>.csv` (today only), `props_live.csv` (the history with today appended; a rerun replaces that date's earlier pull, so line moves are picked up without counting the game twice) and `lines_live.json`. Raw responses are archived in `data/odds/`.
- Game lines are the median spread and total across books. Where no book has a spread, it comes from the de-vigged moneyline. A game missing from the feed falls back to `slate.py`.
- A player with a line for the slate date gets at least 0.9 weight on his own market. A player who has props history but no line today counts that as a missed game and leans further toward his salary price. A stat missing from an otherwise priced player is taken from the salary mix (threes and blocks at half, since books usually skip those lines when the stat is negligible).
- Book short names (Herb Jones, Alex Sarr) are matched to DK's full names when the last name matches, one first name is a prefix of the other, and exactly one player in that game qualifies.
- The history file is checked before anything is pulled, so a bad path costs no credits.
- `--book-weights fanduel=3,betonlineag=2,circasports=2` counts those books as 3 / 2 / 2 books in the consensus (others count 1): the line with the most weight wins, ties go to the line nearest the weighted median, and the no-vig price at that line is a weighted median. It settles split lines and pulls prices toward the weighted books, but a lone weighted book cannot overturn a line most books agree on. Without the option the consensus is exactly as before. The log reports how many props moved to another line and how far prices moved; `--from-archive` reruns the consensus on the last pull with different weights for 0 credits. Pinnacle has no NBA props in the Odds API (player props are US and AU books only).
- Rerun `fetch_props.py` close to lock. Books pull lines for players who are ruled out, so late scratches and line moves flow straight in.

## Props history from the API (`fetch_history.py`, `nba_sim/history.py`)

Backfills each game's closing player props from the Odds API's historical endpoints (player props exist from May 3, 2023; paid plans only), with results attached from your box scores.

    uv run nba-fetch-history --start 2026-10-20 --dry-run
    uv run nba-fetch-history --start 2026-10-20 --max-credits 15000 --boxscores 2026-boxscores.csv
    uv run nba-fetch-history --start 2026-10-20 --build-only --boxscores 2026-boxscores.csv --merge-with props_live.csv

- **Cost.** 1 credit per date for the game list, then 10 credits per market per region per game. All seven markets in one region cost 70 credits a game; `--markets player_points,player_rebounds,player_assists,player_threes` costs 40.
- **Snapshot.** `--lead-minutes` before each tip-off (default 10), the closing board.
- **Dry run.** Counts games and estimates the cost. It fetches only the 1-credit game lists, which are cached and reused by the real run.
- **Budget.** `--max-credits` is required for a paid run. The run stops before going over it, or before the account drops below `--keep-credits` (default 3,000, so live pulls still work). It goes newest date first unless `--oldest-first`.
- **Cache.** Every response is saved under `data/odds_history/<date>/` and never requested again, so a crash, a rerun or a backfill spread over several months pays once per game. Rerun with the same dates to continue.
- **Output.** `props_api_history.csv`, in the same columns as your props files (plus `books` and `snapshot`). Each player and stat gets the consensus line, de-vigged as in the live pull. Team and opponent come from the box scores, and `result` is left empty when he didn't play. `--merge-with` writes `props_history_merged.csv`, where API rows replace scraped rows for the same player, date and stat and scraped rows only fill gaps.
- **Box scores must cover the dates.** Props for players with no box-score row are dropped. Rebuild with `--build-only` once newer box scores arrive; that costs nothing.

## Market layer (`nba_sim/market.py`)

1. **De-vig.** Each prop's over/under prices are de-vigged with the power method.
2. **Line to mean.** The over on line L wins when the stat reaches floor(L)+1. The mean is solved so a negative binomial puts the no-vig over probability there. The negative-binomial size for each stat is fit by maximum likelihood on the season's realized results: points 8, rebounds/assists/threes 20, steals 12, blocks 8.
3. **Calibration check.** Across 3,700 season props the no-vig probability matches the hit rate in every bucket (for example 0.41 priced vs 0.40 realized, 0.59 vs 0.58).
4. **Opponent effect.** Log means are demeaned within player. The average by opponent, shrunk by n/(n+20), is how the market adjusts lines against that defense.
5. **Player estimate.** Opponent-neutral log means, weighted by recency (half-life 3 games), then re-adjusted for the opponent on this slate and that team's implied total (exponent 0.5, only where a total was found).

## Players without props

The history covers 133 players. For the rest, DK salary is mapped to market fantasy points with a line fitted on the props-priced players (R² about 0.94). The stat mix comes from the average split for that primary position. Fill players under $3,600, or with a DK average of 0, are left out of the pool. The DK average is used only as an availability flag, never as a projection. A player whose salary is above the fitted range (Jokic) is extrapolated.

## Box scores (optional, `--boxscores`, `nba_sim/boxscores.py`)

    uv run nba-run-slate --props props_live.csv --lines lines_live.json --boxscores 2026-boxscores.csv --top 30 ...

Box scores never set the price level; the market does. They fill in what the props file can't:

- **Price for players without props.** A non-negative fit across props players finds the mix of salary curve, box-score line, and box line times recent-minutes role that best reproduces the market's fantasy points. On the 11/03 history the fit put all the weight on salary (R² 0.96 vs 0.95 for salary alone), so the level stays salary-based. With fuller props coverage the fit decides again each run (see `no_props_blend` in diagnostics.json).
- **Stat mix.** Each player uses his own recency-weighted box-score split (half-life 4 games played) instead of his position's average. This matters for bonuses: Jokic goes from about 3% to about 44% triple-doubles. A stat missing from a props player comes from his own box line, at full weight.
- **Rotation.** A player without props joins the pool if he averaged 10+ minutes over his team's last three games (DNPs count as 0) or 16+ in the games he played. This replaces the $3,600 salary floor and the DK-average check.
- **Fresh absences.** A player out tonight who played 15+ minutes in his team's latest game has his stat lines handed to teammates. Teammates priced from tonight's live line are skipped, since that line already knows. On 11/04 none qualified; every OUT player had already missed his team's latest game.
- **Turnovers.** Half the player's own box rate (scaled to tonight's points and assists), half the formula.
- Book and box nicknames (GG Jackson, Herb Jones, Alex Sarr) map to DK names.

## Simulation (`nba_sim/engine.py`)

- Home margin ~ Normal(-spread, 12.5). Starters (top 5 per team by market FP) lose up to ~16% of their counting stats per 10 points of margin beyond 12; the bench gains. This is centered on a 5-point reference game, so a typical game keeps the market mean and a lopsided spread moves it.
- Per player, the seven stat scores share the within-player correlation measured from realized prop results (pts-3PM 0.59, pts-reb 0.26, reb-ast 0.20, ...).
- Teammates' scores are partly centered (shots and rebounds are zero-sum). A small game-pace factor and a team shooting factor are mixed in. The targets are measured teammate points -0.08 and opponent points ~0.
- Scores map to counts at each player's negative-binomial market distribution. DK scoring includes double- and triple-double bonuses. Turnovers (no props) are 0.3 + 0.22·ast + 0.045·pts.

## Optimizer (`nba_sim/optimizer.py`)

An exact MILP (HiGHS via `scipy.optimize.milp`) per draw: PG, SG, SF, PF, C, G, F, UTIL, $50,000 cap, at most 7 players from one game. Before solving, the pool is pruned to the top 14 per slot by points and by value. On test draws this gave the same optimum as the unpruned problem.

The candidate lineups are every lineup that was optimal in an optimized draw. They are ranked on 60,000 fresh draws (a different seed), so no lineup gets credit for the draw it came from. `est_optimal_rate` is the share of those draws in which a lineup beats every other candidate. In Classic nearly every per-draw optimum is unique, so even the best lineup is optimal only about 0.1% of the time. Player `optimal_rate` is the steadier signal.

## Diversified lineups

`lineups.csv` is no longer simply the top N. Candidates are walked best-first, and a lineup is kept only if:

- every player in it is under his exposure cap (default 50% of lineups; 30% for players at or below $4,500), and
- it shares at most 5 players with each lineup already kept.

Exposure is counted against the fixed number of lineups requested. If the caps can't be met, all limits loosen one step at a time (10 points, one more shared player) and the log says so. `exposure.csv` lists each player's share of your lineups next to his optimal rate.

    --top 30 --max-exposure 0.5 --max-cheap-exposure 0.3 --cheap-salary 4500 --max-overlap 5

## Lineup construction (`--method portfolio`, the default)

Built Dec 2 to replace the salary-rule approach. Nothing depends on salary thresholds; the same command works for any contest once `--contest-size` is set.

**1. Projections.** Market means, corrected by projection level. Actual/market is fitted as a line, `actual = a + b * market`, rather than one ratio, because low projections run further below their lines: on the 11/24 data the multiplier is 0.91 at 15 points, 0.95 at 30 and 0.96 at 50 (clipped to 0.8-1.1). Spread, skew, game script and overtime as described below. Upside check after the correction (share of player-games above the model's percentile, targets 25% / 10% / 3%):

| Market points | games | above p75 | above p90 | above p97 |
|---|---|---|---|---|
| under 18 | 102 | 36% | 11% | 2.0% |
| 18-25 | 488 | 26% | 10% | 3.1% |
| 25-32 | 532 | 27% | 10% | 2.8% |
| 32-40 | 490 | 25% | 9% | 2.7% |
| 40+ | 356 | 24% | 10% | 3.4% |

Cheap players' ceilings are not overstated, so the model has no built-in lean toward them; a cheap player makes a lineup only when the points he frees up elsewhere win more contests than the points he gives up.

**2. Questionable players** whose game tips within `--q-window` minutes of the first game are ruled out (0 points) in `--q-scratch` of draws (default 25%), in every stage. The field still projects them as playing, discounted by half that risk, as most public projections do. No Q exposure cap is needed: a lineup holding him pays for the risk in its EV.

**3. Field.** `--field` lineups, each optimal on its own noisy copy of the means: 70% at `--field-noise` 0.25, 30% (`--casual-share`) at `--casual-noise` 0.5. This matched DraftKings ownership better than a single noise level. The sample stands in for a contest of `--contest-size` entries: with 150,000 entries and an 8,000-lineup field, each simulated entrant represents about 19 real ones, and a lineup's payout is averaged over the real ranks its sample rank covers (ties included). Before this, payouts were computed for a contest the size of the sample, which understated how top-heavy a flagship is.

**4. Candidates.** `--opt-sims` lineups optimal in single draws (scenario winners) plus as many optimal on blends of a draw and the mean (balanced builds), plus `--improve` swap-search refinements, all scored on `--search-sims` separate draws. The `--pool-size` kept are half the best by EV and half the best by top-0.1% rate.

**5. Portfolio.** Every pool lineup's payout in every one of `--eval-sims` selection draws is stored (sparse; about 1 in 4 entries cash). Lineups are then chosen one at a time to maximize, averaged over draws,

    (1 - diversity) * (sum of the portfolio's payouts) + diversity * (its best payout)

At `--diversity 0` this is the 50 highest-EV lineups however much they overlap. At 1, a lineup only counts where it beats every lineup already chosen, so the next pick has to win somewhere new. The objective is submodular, so the greedy choice is within 63% of optimal in theory and near-optimal in practice (equal to brute force on every small test). Clustering is discouraged by measuring it directly (clustered lineups win in the same draws), not by rules.

Two guards remain, both fractions of your lineups and so portable across contests: `--cap-exposure` (default 0.5) and `--cap-pair` (default 0.3). They are insurance against the model being wrong about a player or about the field (simulated ownership correlates only about 0.7 with DraftKings'), which no simulation can measure. Their in-model cost is reported every run.

**6. Audit.** The chosen portfolio, the alternatives at diversity 0 / 0.25 / 0.5 / 0.75 / 1, the same portfolio without caps, and any `--compare` lineups files are scored on `--audit-sims` fresh draws. Selection never saw these draws, so the numbers are not flattered by it. Each line shows ROI with its standard error and the gap to the chosen portfolio on the same draws (paired, so far more precise than either ROI alone). ROI here is against the simulated field with the model's own projections, so it overstates real edge; use it to compare portfolios, not to forecast winnings.

11/24 slate, 150,000-entry contest, 20,000 audit draws (ROI gap vs the first row, ± standard error). Diversity 0.25 gained ROI at almost no cost in top-finish chances, so it is the default (`--diversity`):

| Portfolio | ROI gap | P(profit) | P(any top 1%) | P(any top 0.1%) |
|---|---|---|---|---|
| Diversity 0.5, caps 0.5 / 0.3 | 0 | 32.5% | 58.2% | 13.1% |
| Diversity 0.25 | +6.7 ± 1.4 | 32.6% | 56.8% | 12.8% |
| Diversity 1.0 | -9.3 ± 2.3 | 31.6% | 59.2% | 12.7% |
| No caps | +16.6 ± 2.0 | 34.5% | 59.0% | 13.6% |
| New method at the old caps (0.4 / 0.2) | -22.3 ± 2.7 | 27.6% | 56.6% | 11.9% |
| Previous method (`contest`, caps 0.4 / 0.2, cheap rules) | -21.2 ± 3.7 | 27.8% | 55.3% | 11.8% |

Most of the gain over the previous method comes from replacing the tight salary, overlap and pair rules; at identical caps the two selectors are about even. Lineups average 1.2 players at $3,500 or less (previous method with its cheap rules: 1.1) and about 247 projected points.

`--compare old/lineups.csv` scores any earlier lineups file on the same draws, for a direct check.

**Per-player limits.** `--max-player "Luka Doncic=0.25"` caps one player (it replaces `--cap-exposure` for him, so it can also be higher). `--min-player "Victor Wembanyama=0.1"` guarantees one a share: the candidate pool keeps his best lineups, and once the lineups still owed to him would fill every remaining slot only lineups holding him are eligible. Both repeat for more players and accept percents (`=25`). Names follow DK spelling; an unknown name stops the run and lists the closest matches. The audit's `--compare` against the run without the limit shows what a limit costs.

**Speed.** Selection is greedy with lazy evaluation (each candidate's last gain is an upper bound, so only the top of the queue is recomputed; same picks, a fraction of the work), and every portfolio in the audit (diversity sweep, uncapped, `--compare` files) is scored from one shared payout matrix of their distinct lineups. The rest of the run time is optimizer solves: `--opt-sims`, `--field-solves` and `--improve` are the levers.

## Showdown (detected from the salary file)

Point `--salaries` at a DraftKings Showdown export and the run switches to Showdown by itself; there is no flag. A file is Showdown when it lists `CPT` roster rows. Classic files run exactly as before.

**Rules.** 1 Captain (1.5x points; salary from the file's Captain row, normally 1.5x) plus 5 UTIL, $50,000 cap, players from both teams.

**How it works.**
- **Pool.** DraftKings lists every player twice (Captain and UTIL, each with its own ID). The UTIL rows form the pool; each player carries his Captain row's ID and salary (`cpt_id`, `cpt_salary`). Pricing, calibration, game script and questionable-player handling are unchanged. A Showdown slate is one game, so every questionable player is in the first window.
- **Scoring.** Each draw is widened to UTIL columns plus Captain columns worth 1.5x (`nba_sim/showdown.py: expand`). A lineup is five UTIL columns and one Captain column, so the field, payouts, selection and audit reuse the Classic code unchanged.
- **Optimizer.** An exact MILP per draw: one Captain, five UTIL, no player twice, salary cap, at most five from one team. It matched brute force over all 436,115 legal rosters in 200 of 200 random test draws.
- **Candidates.** Per-draw optimal lineups in Showdown are only a few hundred distinct rosters, too few for 20+ entries under caps. So every legal roster is listed (typically 200,000 to 450,000). The run then adds the best `--sd-enum` (default 10,000) by mean, the best 10,000 by upside (mean + 2 sd, with player correlations from the draws), and the best rosters that leave out each player and each pair of the most common players. These all go through the same contest screen as Classic candidates.
- **Caps.** The defaults are 90% per player and no pair cap. The simulated field pairs the stars in 75%+ of lineups, so a pair cap mostly forces fades: on the 11/24 DAL@DEN test, a 60% pair cap cost 22.6 ± 3.3 points of simulated ROI. `--cap-exposure`, `--cap-pair`, `--max-player` and `--min-player` work as in Classic and count a player in any slot, Captain or UTIL.

**Outputs.**
- `lineups.csv`: `CPT`, `UTIL1`–`UTIL5` (UTIL by salary), their IDs, plus `cpt_team` and `team_split` (for example `DAL 4-2 DEN`).
- `players.csv`: adds `cpt_salary`, `cpt_optimal_rate` and `field_cpt_own`.
- `exposure.csv`: adds `cpt_exposure`, `field_cpt_own` and `cpt_leverage`.
- `dk_upload.csv`: uses DraftKings' Showdown header (`CPT,UTIL,UTIL,UTIL,UTIL,UTIL`) with each Captain's Captain-row ID.
- `sum_ownership` counts the Captain at his Captain ownership.

**Limits.** Only `--method portfolio` supports Showdown; `contest` and `legacy` stop with a message. There are no Captain-only caps yet.

    uv run nba-run-slate --salaries DKSalaries.csv --props props_live.csv --lines lines_live.json --props-only --require-line \
        --boxscores 2025-boxscores.csv 2026-boxscores.csv \
        --contest-size 50000 --top 20 --workers 15 \
        --sims 40000 --opt-sims 10000 --search-sims 20000 --eval-sims 40000 --audit-sims 80000 \
        --field 12000 --improve 200 --pool-size 6000

## Late swap (`late_swap.py`, `nba_sim/lateswap.py`)

After the first games tip, DraftKings lets you change players in games that haven't started. `nba-late-swap` re-fills every entry's open slots so that the portfolio as a whole does best, given what has already happened. Classic only: a Showdown slate is a single game, so everything locks at once.

**What you need, all downloaded after the first tip:**
- `DKEntries.csv`: Upcoming > the contest > Edit Entries > Export. It holds your entry IDs and current lineups.
- A fresh `DKSalaries.csv` for the same contest, so injury news (OUT tags) is current. Re-run `fetch_props.py` too if lines for the late games have moved.
- Optional, but it makes late swap much sharper: the contest standings export (the contest page's export link; the CSV or the zip DraftKings gives).

    uv run nba-late-swap --entries DKEntries.csv --standings contest-standings-198005552.zip \
        --salaries DKSalaries.csv --props props_live.csv --lines lines_live.json --props-only \
        --boxscores 2025-boxscores.csv 2026-boxscores.csv --workers 15 \
        --sims 30000 --search-sims 12000 --eval-sims 30000 --audit-sims 40000 --field 12000

**What it does.**
- **Which games have started.** Games come from the `(LOCKED)` marks in the entries file, the players the standings reveal and `--now` (Eastern, e.g. `--now 7:45PM`). With none of these it uses this machine's clock and logs the time it used; pass `--now` if the clock is off.
- **Live scores.** The standings list each drafted player's fantasy points so far. Minutes left in each started game are solved exactly from the standings' `TimeRemaining` column: each entry's value is the sum of its players' minutes left, and thousands of entries pin down every game. On the real 11/13 export (mid-slate, every game in progress) the solved minutes reproduced all 8,000 sampled entries' `TimeRemaining` to within 0.07 minutes. Without standings, minutes left come from the clock (a game takes about 140 real minutes), and `--game-left DEN=12` overrides any game.
- **Conditioned simulations.** A started player finishes at `live + max(r·mean + sqrt(r)·(draw − mean), 0)`, where `r` is the share of his game left. The rest of his game is worth `r` of his projection, and its spread shrinks with the square root of the time left. Correlations with teammates and the opponent are kept. Players in late games are simulated as before. Questionable players whose game tips within `--q-window` minutes of the next tip are ruled out in `--q-scratch` of draws.
- **The field.** With standings, the field is the real opponents (up to `--field`, chosen at random, your own entries left out). Their players in started games are known exactly. DraftKings hides the rest as `LOCKED` until tip, so those are filled the way the simulated field is built: the best fit for each opponent's open slots and salary left, on noisy pre-game projections (`--field-noise`, `--casual-share`, `--casual-noise`). The contest size defaults to the standings' entry count. Without standings, the usual simulated field is used.
- **Candidates.** Entries sharing the same locked players and open slots form a group. For each group, `--swap-solves` (default 400) fills are solved, half optimal in single draws and half in blends of a draw with the mean. Each fill is an exact MILP over the open slots, the salary left, and only players in unstarted games who aren't OUT. The group's current lineups are always candidates too. Each group keeps its best `--swap-pool` (default 150), split between expected payout and top-0.1% rate.
- **Selection.**
  - The objective is the same coverage objective as the main run (`--diversity`), but each entry may only take a candidate built on its own locked players.
  - Picks are made greedily, then refined with exchange passes that re-choose each entry given all the others.
  - `--cap-exposure`, `--cap-pair` and `--max-player` count every entry's open players and any pair that includes one. Locked players are settled and never limited.
  - `--min-player` is not applied.
- **Audit.** The new lineups and your current ones are scored on fresh draws. The log reports both ROIs and the gain with its paired standard error. A gain within about 2 se means nothing important changed.

**Outputs** in `--out`:
- `DKEntries_lateswap.csv`: upload this (Edit Entries > Upload). It has one player ID per slot, with locked players where they were. Only the swapped contest is written; other contests in the entries file are left alone.
- `lateswap.csv`: one row per entry. Each slot shows `before -> after`, followed by the number of locked and changed slots and the audit numbers for keeping vs swapping (`keep_ev`, `swap_ev`, `keep_top1`, ...).
- `lateswap_exposure.csv`: open players' entry counts before and after, plus their ownership in the field.
- `lateswap.json`: started games, minutes left, contest size, and both audits.

**Tests** (11/20 slate, 7:50 PM: four games started, two open, 4,000-opponent standings export):
- Every uploaded lineup was legal: locked players unmoved, only unstarted players added, no OUT players, slots eligible, salary under the cap.
- A player ruled OUT in 4 entries was swapped out of all 4, for a gain of +40.7% ± 1.8% ROI.
- With no news, 4 entries changed, for a gain of +1.3% ± 1.5%: within noise.

## Lineup construction (`--method contest`)

Everything here is fitted from your files on each run (`nba_sim/calibration.py`); the numbers quoted are from the 11/13 data.

**Each player's distribution (his upside).** The raw simulation decides who does well together. Each player's own DK-points distribution is then replaced, rank for rank, by a Pearson III (shifted gamma) with:

- **mean**: the market mean, scaled by the measured actual/market ratio (0.97),
- **spread**: `sd = 2.44 * m**0.42` from 2,223 fully priced player-games, times the player's own volatility from every box-score season (shrunk hard; it is only modestly persistent),
- **skew**: `0.57 - 0.74 * ln(m / 20)`, clipped at 0. Cheap players are strongly right-skewed (0.78 at 15 points); stars are symmetric (0 above ~43).

Check against actual results (share of games above the model's percentile; targets 10% and 1%):

| Market points | above p90 | above p99 | original sim p90 / p99 |
|---|---|---|---|
| under 20 | 11.0% | 0.7% | 12.2% / 1.6% |
| 20-30 | 10.8% | 0.9% | 9.2% / 0.9% |
| 30-40 | 7.1% | 1.1% | 4.4% / 0.2% |
| 40+ | 9.3% | 1.0% | 4.5% / 0.3% |

The original sim's star ceilings were reached less than half as often as it claimed, and its cheap ceilings more often. That mismatch is what produced stars-and-scrubs.

**Who does well together** (`GameScript`, three seasons, 54,000 games played):

- **One-sided blowouts.** Starters on a team losing by 25+ produce 0.83x; winning starters are unaffected (1.02x); the winning bench jumps to 1.23x. Multipliers are read off the team's own signed margin.
- **Overtime.** Drawn per game (about 6% for a pick'em, less for big spreads): starters 1.15x and bench 1.06x on both teams.
- **Minutes split.** A per-team factor moves starters and bench in opposite directions; zero-sum centering applies within starters and within the bench. Together these reproduce the measured correlations around market means: starter-starter teammates +0.01, starter-bench -0.07, opponents about +0.01.
- Starters are the five who started their latest game (box scores), topped up by market points.

**Choosing lineups:**

1. **Field.** `--field` lineups, each optimal on its own noisy copy of the means (`--field-noise`, now default 0.25; `--casual-share`/`--casual-noise` add a looser segment); their player shares are `field_own`.
2. **Candidates.** Half per-draw optimal, half optimal for `mean + lambda * (draw - mean)` with `lambda ~ U(0.35, 0.75)`.
3. **Swap search** (`--improve`, default 150 seeds). The optimizer only proposes lineups that maximize points in some scenario. The best candidates are hill-climbed directly on expected payout: every legal one-player swap is scored against the field, the best is taken if it gains 2% or more, up to three rounds.
4. **Ranking on fresh draws** by expected payout (`ev`) under a top-heavy curve (1st about 85x, 10th 13x, 100th 2x, top 20% paid, 15% rake), so nothing is credited for the draws it was found or tuned on.
5. **Exposure and overlap caps.** Optional `--max-cheap-per-lineup N` is built into candidate generation and the swap search, not applied afterwards.

`ev` is relative to this simulated field, not a promise of ROI. Use it to compare lineups.

Pricing fix: when a player's newest lines cover only some stats (common with scraped boards), his older lines for the other stats are moved by the same role change his newest lines show.

## Backtest (`backtest.py`)

    uv run nba-backtest --actual box_for_that_date.csv out_legacy/lineups.csv out_new/lineups.csv

Scores lineup sets on a past slate's actual DK points, alongside the hindsight-optimal score and build profile. Truncate the props and box files to dates before the slate first.

## Adding a slate

Edit `nba_sim/slate.py` (one `GameLine` per game: away, home, home spread, total or None, source) and point `--salaries` and `--props` at the new files. A props file for the slate's own date, in the same CSV format (the `result` column can be empty), feeds straight in: the most recent lines dominate through the recency weighting.

## Notebook

```python
import run_slate

args = run_slate.build_args(["--props", "props_live.csv", "--lines", "lines_live.json", "--props-only",
                             "--boxscores", "2025-boxscores.csv", "2026-boxscores.csv",
                             "--contest-size", "150000", "--top", "50", "--workers", "15",
                             "--sims", "10000", "--opt-sims", "3000", "--field", "4000", "--audit-sims", "20000"])
lineups = run_slate.run(args)
lineups[["pick", "PG", "SG", "SF", "PF", "C", "G", "F", "UTIL", "ev", "top1", "top01", "mean", "p99", "new_upside"]].head(10)
```
