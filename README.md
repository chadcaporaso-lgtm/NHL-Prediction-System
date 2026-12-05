# NHL Prediction System

[![CI](https://github.com/chadcaporaso-lgtm/NHL-Prediction-System/actions/workflows/ci.yml/badge.svg)](https://github.com/chadcaporaso-lgtm/NHL-Prediction-System/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Machine learning models for NHL betting markets: moneyline, puck line, total
goals, and player props for shots on goal and points. Every model is trained
and evaluated with walk-forward validation and backtested against sportsbook
closing lines.

This README is a living document. Each phase of the project adds a section
recording what was done, what was found, and the numbers behind it. Decisions
and their reasons are logged in [docs/decision-log.md](docs/decision-log.md).

**Status:** data audit, models and backtests done (phases 1-3, 6); live test
of two pre-registered betting rules running since 2026-11-07 (phase 4),
graded to 2026-12-04. The shots-on-goal rule passed its 500-bet mark at
+1.6% ROI (SE 3.4%), which does not confirm an edge; the puck-line rule has
108 bets. See [Results at a glance](#results-at-a-glance) and phase 4c.

## How to run

```bash
pip install -r requirements.txt
python3 run.py check     # pipeline + leakage tests on synthetic data (no real data needed)
```

`check` builds a small random league with the same files and columns as the
real inputs (`tests/synthetic/make_data.py`) and runs every feature builder,
leakage test, the probable-starter model and the game models on it, in a
temporary folder. GitHub Actions runs the same command on every push. With
the real data restored (see `CLAUDE.md`): `python3 run.py update` rebuilds
everything and grades the live test, and `python3 run.py test` runs the
leakage tests alone, and `python3 run.py extras` fetches the optional
player data (NHL shift charts and Edge, MoneyPuck game logs) and reruns the
variant models and earlier-season market tests. The real data is licensed
(odds, MoneyPuck) and is not in this repository.

---

## Data sources and credits

Official NHL data (schedules, box scores, shift charts, NHL Edge) from the
NHL's public APIs. Expected goals and game-by-game player and team data from
[MoneyPuck.com](https://moneypuck.com). Closing odds from SportsGameOdds and
PuckAPI. None of the data is in this repository; the code shows how to
obtain it.

## License and citation

The code and documentation are released under the [MIT License](LICENSE)
(copyright Chad Caporaso): you may reuse them, but you must keep the
copyright and license notice. The license does not cover the data sources
above, which have their own terms. To cite this project, use GitHub's
"Cite this repository" button ([CITATION.cff](CITATION.cff)).

## Project goals

1. Clean, audited data with documented provenance for every source.
2. Models whose methods match what their documentation claims.
3. Backtests that are walk-forward only and compared against closing lines.
4. Full documentation, so every reported number can be traced to code and data.

## Models in scope

| Model | Market | Target |
|-------|--------|--------|
| Game margin | Moneyline and puck line | Home goals minus away goals |
| Totals | Total goals over/under | Total goals in the game |
| Shots on goal | Player prop | Player shots on goal |
| Points | Player prop | Player points |

Out of scope: goalie saves props, and Monte Carlo simulation of any kind.
Over/under probabilities come from fitted count distributions (Poisson or
negative binomial).

## Results at a glance

![Live test profit against the range luck alone produces](docs/figures/live_test_profit.svg)

The live test so far: both frozen rules are slightly ahead, but well inside the 95% range a rule
with no edge would produce. The chart is redrawn by each weekly update.

![Distance from the closing line by market](docs/figures/market_gap.svg)

| | |
|---|---|
| ![Shots-on-goal calibration](docs/figures/sog_calibration.svg) | ![NHL Elo power ranking](docs/figures/elo_power_ranking.svg) |

More charts: [shots-on-goal walk-forward gain](docs/figures/sog_walk_forward.svg),
[regulation ties](docs/figures/tie_rate.svg), [Elo history](docs/figures/elo_history.svg),
[Elo against the game model](docs/figures/elo_vs_models.svg). All are drawn by
`src/reporting/make_figures.py` from the results files in `docs/models/` and,
for the live test, `docs/live/tracking.json` with the local bet ledgers.

## Project history

This project consolidates two earlier versions built in Google Colab:

- `NHL_Prediction_System` (started 2026-10-14): holds the production model
  bundles and manifest.
- `NHL_Prediction_System_ChatGPT` (started 2026-10-18): a staged research
  pipeline (about 60 stages) covering data acquisition, source audits, feature
  construction, moneyline research, calibration, and a forward odds pilot.

Both are kept unchanged as read-only sources. This repository rebuilds the
system from audited inputs, keeping the earlier models as benchmarks.

### Earlier results being audited

As reported in the earlier production manifest (not yet verified):

| Model | Holdout | Reported result |
|-------|---------|-----------------|
| Moneyline and totals (bivariate negative binomial, 200 features) | 727 games | Moneyline log loss 0.6705 vs Pinnacle closing 0.6706; ROI +4.4% (SE 4.5%) |
| Shots on goal (hurdle negative binomial) | 50,182 skater-games, 2025-26 | Predicted zero-shot rate 27.0% vs actual 27.2% |
| Points (joint negative binomial) | 50,182 skater-games, 2025-26 | Predicted zero-point rate 65.1% vs actual 65.3% |
| Blocked shots (negative binomial) | 16,342 skater-games | Predicted zero-block rate 90.6% vs actual 94.6% |

The latest research reports (2026-10-31) found the moneyline model behind
every sportsbook closing line in 2025-26 (log loss about 0.690 vs 0.674-0.682).

---

## Architecture

| Layer | Tool | Purpose |
|-------|------|---------|
| Working database | DuckDB on Parquet | Cleaning, auditing, features, backtests; reproducible on a laptop |
| Storage | Google Drive, later Google Cloud Storage | Audited raw and clean Parquet files |
| Warehouse (optional) | BigQuery | Daily pipeline and dashboards |

### Data layout (Google Drive: `NHL_Prediction_System_Claude/`)

| Folder | Contents |
|--------|----------|
| `00_inventory/` | Every file in both earlier projects, deduplicated by checksum |
| `01_raw/` | Source data carried forward, with provenance notes |
| `02_clean/` | Audited, cleaned tables |
| `03_features/` | As-of feature tables (only information known before each game) |
| `04_models/` | Trained models and their predictions |
| `05_backtests/` | Walk-forward results against closing lines |
| `06_audit/` | Data and model audit reports |

### Repository layout

| Path | Contents |
|------|----------|
| `docs/` | Plan, decision log, data dictionary, model cards, audit reports |
| `src/` | Cleaning, features, models, backtest |
| `tests/` | Leakage tests; `tests/synthetic/` synthetic data for CI |
| `run.py` | Entry point: `check`, `restore`, `update`, `test` |
| `.github/workflows/ci.yml` | Runs `python run.py check` on every push |

Data files are not committed. See `.gitignore`.

---

## Phase log

### Phase 0: Setup (2026-11-07)

- Created this repository and the `NHL_Prediction_System_Claude` Drive folder.
- Recorded the plan in [docs/plan.md](docs/plan.md).

### Phase 1: Inventory and audit

**1a. Inventory (done 2026-11-07).** Listed every file in both earlier
projects: 143 files (400 MB) in v1 and 10,819 files (1.4 GB) in v2, with
almost no overlap between them. Details and findings in
[docs/inventory.md](docs/inventory.md). Early findings:

- v1 contains no training code, only a loader, so its models are audited from
  the saved bundles, out-of-fold predictions and reports.
- v1 has seven pairs of raw files that are probably duplicates.
- v1 skater tables for 2021-22 to 2023-24 are a quarter the size of later
  seasons, which may mean truncated downloads.

**1b. Data audit (in progress).** The 10 files over the 10 MB download
limit were transferred in 3 MB parts and all verified by SHA-256 against the
originals. Findings so far in [docs/audit/data-audit.md](docs/audit/data-audit.md):

- **D-1 (High):** v1 skater data for 2021-22 to 2023-24 holds about 5
  skaters per game instead of 36. The gap carries into the player feature
  table used to train the shots-on-goal and points models. The 2025-26
  holdout is complete. **Raw data fixed:** the three seasons were re-fetched
  (about 50,400 rows each, every regular-season game present, values
  identical to the rows that already existed). Player features still need
  rebuilding.
- **D-2 (Low):** the `_full` raw files are byte-identical duplicates.
- **Game results and labels: clean.** Both projects' labels match the NHL
  schedule and an independent copy from PuckAPI on every game (9,242 in v1,
  9,392 in v2), with correct regulation, overtime and shootout handling.
  Modeling note: the official final score credits the shootout winner with a
  goal, so the rebuild models real goals and uses the official score only to
  grade bets.
- **Odds, O-1 (Critical):** v1 graded about 74% of its bets at prices captured
  during or after the game (log loss 0.29 to 0.46, where a real closing line
  scores about 0.67). Results that rely on those prices are invalid. v2 caught
  the problem and excluded those quotes. Clean pregame closing prices exist
  for about 1,560 games (2025-26 and early 2026-27); there are no bookmaker
  odds before February 2024 in either project.

**1c. Backtest review.** [docs/audit/backtest-review.md](docs/audit/backtest-review.md).
On clean closing prices the earlier moneyline models score close to, but
not better than, the market (v1: 0.6735 vs 0.6706 log loss on 727 games,
reproduced exactly; v2 2025-26: 0.687 vs 0.682 on 1,292 games). Betting the
model's positive-EV picks at the best of nine books returns -1.5% (SE 2.9%).
The +4.4% ROI in the v1 manifest cannot be reproduced from the saved ledger.
No prop betting backtest exists, because there is no historical prop-price data.

**1d. Prop price history.** Bought 745 player-games of closing prop prices
from PuckAPI (shots on goal and points, 16 star players, mostly 2025-26):
[docs/audit/prop-history.md](docs/audit/prop-history.md). Results agree with
NHL box scores on 624 of 626 games. Closing shots-on-goal prices are close to
coin flips (log loss 0.690 vs 0.692 for a constant), with a 6.5% margin.

**1e. Prop closing prices at scale (SportsGameOdds).** Downloaded every NHL
game from 2026-01-16 to 2026-11-06 and extracted about 120,000 player-prop
closing lines: [docs/audit/sgo-props.md](docs/audit/sgo-props.md). Graded on
NHL box scores, 2025-26 gives about 53,000 lines across shots on goal, points,
assists and goals. Found that the provider's `points` stat is goals and
`goals+assists` is points. This is the prop backtest set.

See [docs/data-coverage.md](docs/data-coverage.md) for what each model needs and the open gaps.

**1f. Game-market closing prices (SportsGameOdds).** Extracted full-game
moneyline, puck line and total opening and closing prices from the same
downloads: 881 completed games from 2026-01-16 to 2026-11-02, every one with
closing prices in all three markets (data audit finding O-6). Closing log
loss: moneyline 0.667, puck line 0.641, totals 0.688, against 0.692, 0.686
and 0.693 for a constant. Clean game-market prices still cover only 2025-26
and the start of 2026-27; earlier seasons need PuckAPI's archive odds (O-5).

**1g. Data gaps filled.** Downloaded skater game data for 2019-20 and
2020-21 (two more training seasons), re-fetched the incomplete 2026-27
skater data (now 36 skaters per game), and refreshed MoneyPuck through
2026-11-06. Skater game data now covers 2019-20 to the present with every
game complete. MoneyPuck revised a few dozen past values out of 106,040 rows,
so feature builds record which snapshot they use. Details in the data audit.

**1h. Goalie game logs: clean.** 37,568 goalie-games covering every completed
game from 2019-20, exactly one starter per team-game, and goals and shots
against that reconcile with official team totals (differences are empty-net
goals). 81 rows (0.2%) are off by one between saves, goals and shots, a quirk
in the NHL source. With this, every training table is in place.

### Phase 2: Features

**2a. Skater game table and as-of features (2026-11-07).**
`src/features/build_skater_games.py` joins the audited skater summary and
ice-time tables into one row per player-game: 339,062 rows covering all
9,421 completed games from 2019-20 to 2026-11-06, with no duplicates and ice
time on every row. `src/features/build_skater_features.py` adds features
built only from earlier games: weighted recent form, last 10 games, season
to date and career means for shots, ice time, power-play time, goals,
assists and points; shot and point rates per 60 minutes; previous-season
rates; rest days; and team context (own team's shots for, opponent's shots
and goals allowed over their last 20 games).
`tests/test_skater_feature_leakage.py` recomputes the features for 500
random player-games and 300 team-games using only games dated before each
one, and checks that no feature reproduces the same-game target. All tests
pass.

### Phase 3: Models

**3a. Shots on goal (2026-11-07).** Code: `src/models/prop_model.py`. Model card:
[docs/models/sog-model.md](docs/models/sog-model.md). A negative binomial
shot model (gradient boosting with Poisson loss), validated walk-forward by
season from 2021-22, beats a recent-form baseline in every season. Against
15,777 closing prop lines, it alone is slightly worse than the market (log
loss 0.6821 vs 0.6815). Combined with the market price, it adds information:
fitted on 2025-26 lines and tested on 2026-27, the model's weight is 0.35
(SE 0.09) and the blend scores 0.6766 vs the market's 0.6797. Betting the
blend at a 4-point edge returned +8.3% (SE 2.7%) on 907 bets, but this is
one short test period with thresholds chosen afterward, so it is a
hypothesis to confirm on later 2026-27 games, not a result.

**3b. Points (2026-11-07).** Model card:
[docs/models/points-model.md](docs/models/points-model.md). Same walk-forward
method, with goal, assist, power-play, team-scoring and opposing-goalie
features. It beats the baseline every season, but against 18,851 closing
lines it is worse than the market (2026-27 log loss 0.6405 vs 0.6340), and a
market + model blend gains nothing on held-out 2026-27 lines. No betting edge;
used as a projection only. The likely missing piece is lineup information
(linemates, power-play unit) that the closing price already reflects.

**3c. Game models: moneyline, puck line, totals (2026-11-07).** Model card:
[docs/models/game-model.md](docs/models/game-model.md). Poisson model of each
team's regulation goals from MoneyPuck team form, the opposing starter, rest
and league scoring level, with a tie adjustment (independent scores predict
16% regulation ties; 21-25% happen) and walk-forward calibration. On the full
2025-26 season the moneyline log loss is 0.6830 against the closing line's
0.6808, better than both earlier projects (best 0.6867) but still behind the
market, and it adds nothing to the closing price in a blend. On the puck line
it matches or slightly beats the close in three of four comparisons (blend
weight 1.9 standard errors), which is suggestive but not significant. Totals
show no skill. No game market shows a betting edge.

### Phase 4: Live tracking

**4a. Frozen rules and weekly pipeline (2026-11-07).**
[docs/live/README.md](docs/live/README.md). The shots-on-goal and puck-line
rules are fixed in advance and graded only on games after 2026-11-06, with
model fingerprints checked each week so the models cannot drift. A weekly
Colab cell pulls this season's scores, goalie lines, skater games and
MoneyPuck from public sources; on all 470 team-games and 940 goalie lines it
shares with the audited tables, it matched exactly. One command then
rebuilds features, reruns the leakage tests and models, and grades the rules.

**4b. Rules version 2 (2026-11-07).** The puck-line rule now uses the
probable-starter game model (6d), so no bet depends on knowing the starter
in advance. It is graded on games after 2026-11-07; the shots-on-goal rule is
unchanged. Version 1 is kept (decision 29). The weekly run was also checked
end to end on a fresh machine: every committed results file came out
identical, and the charts are now written with fixed ids so reruns do not
change them.

**4c. First graded weeks, games to 2026-12-04 (graded 2026-12-05).**
Odds history was re-downloaded (SportsGameOdds, 2026-01-16 to 2026-12-04)
and the season data refreshed to 2026-12-04 in the cloud session itself.

| Rule | Bets | Won | Units | ROI | SE (game-clustered) | Log loss, model vs market |
|---|---|---|---|---|---|---|
| Shots on goal (games after 2026-11-06) | 575 | 347 | +8.97 | +1.6% | 3.4% | blend 0.6746 vs 0.6760 on 4,208 lines |
| Puck line (games after 2026-11-07) | 108 | 63 | +1.19 | +1.1% | 9.0% | 0.6499 vs 0.6551 on 187 games |

Neither result is distinguishable from zero. The shots rule has passed the
500-bet mark set in advance; its ROI is within half a standard error of
break-even, so the live test does not confirm the +8.3% held-out result and
agrees with the older-season lines (decision 33). The puck-line model beats
the closing price on log loss so far, but 108 bets are far too few to judge.
Week by week: `docs/live/tracking.json`; bet by bet:
[live test profit chart](docs/figures/live_test_profit.svg) (band: plus or
minus 1.96 game-clustered standard errors, scaled to the bets placed so far).

Two safety-check findings, both approved by the owner (decisions 41, 42):
the three games of the cutoff day had no team context at the freeze, so the
shots fingerprint is now checked on games before that day; and MoneyPuck
revised 14,308 values in games already played, so MoneyPuck history before
the freeze is pinned to the freeze-day download
(`src/live/pin_moneypuck_snapshot.py`, `docs/live/moneypuck_revisions.json`).
On the freeze-day data both frozen models reproduce their fingerprints
exactly.

### Phase 5: Portfolio write-up

**5a. Case study page (2026-11-07).** [docs/portfolio/index.html](docs/portfolio/index.html):
the audit findings, methods and results against the closing line in one page,
with every figure taken from the results files in `docs/models/`.

### Phase 6: Improvements

**6a. Player-name matching (2026-11-07).** An alias list for 12 players the
odds provider lists under another first name cut unmatched shots and points
lines from 3.4% to 3.1%; the rest are scratched players whose bets are void.
Results moved only slightly (shots blend on 2026-27: 0.6764 vs the market's
0.6796; 907 bets at a 4-point edge, +8.3%, SE 2.7%).

**6b. Lineup features for points (2026-11-07).** Five features for each
player's role in the night's lineup (ice-time and power-play rank among
dressed teammates, a linemate-quality proxy, and missing-scorer gaps), built
from pregame form only and leakage-tested. The points model improves in
every season (prop-line log loss 0.6551 to 0.6542), but still trails the
closing price (0.6515), and a market blend still gains nothing. Details in the
points model card.

**6c. Team Elo ratings (2026-11-07).** Model card:
[docs/models/elo-model.md](docs/models/elo-model.md). Margin-of-victory Elo
built from scratch, with its settings chosen walk-forward from earlier seasons
only and two leakage tests. It beats a constant every season and a flat-K
Elo in five of six, but on its own trails the game model from 2023-24 on and
trails the closing moneyline by about 0.01 log loss. As a game-model feature
it changes log loss by 0.0002 to 0.0024 either way, within noise, so the
default model stays without it. Current ratings serve as a power ranking.

**6d. Probable starting goalie (2026-11-07).** Model card:
[docs/models/probable-starter-model.md](docs/models/probable-starter-model.md).
A conditional logit over each team's recent goalies, from earlier games only,
picks the actual starter 71.0% of the time out of sample (most starts in the
last 10 games: 58.9%; previous game's starter: 46.3%), and 76-91% on the
second night of a back-to-back. The leakage test found and fixed one case: a
traded goalie whose game for his new team began earlier the same evening.
Weighting the game model's goalie features by these probabilities changes
every log loss by at most 0.002, so the actual-starter look-ahead was small.

**6e. Closing-line value of the shots model (2026-11-07).** Details in the
[shots-on-goal model card](docs/models/sog-model.md#closing-line-value-at-the-opening-price-2026-11-07).
On 15,806 lines with opening and closing prices, the market moves from open
to close toward the model's opening edge (slope 0.21, SE 0.007; R² 0.18,
against 0.15 for a model-free recent average). The model holds information
the opening market lacks. But bets at the open still lose to the fair close
on price (mean CLV -2.1 points at a 4-point edge): the opening margin (7%)
is larger than the move. ROI at the open is +5.5% (SE 1.0), mostly from the
7% of lines that later moved, which cannot be confirmed as bettable. Betting
at the open is not adopted (decision 30).

**6f. Reproducibility (2026-11-07).** `python3 run.py` is now the single
entry point (`check`, `restore`, `update`, `test`). Because the real inputs
are licensed and cannot be in a public repository, a generator builds a
synthetic league with the same files and columns: 8 teams, 2018-19 to
2026-27, Arizona continuing into Utah, back-to-backs, overtime and shootouts,
goalie rotations and call-ups, pulled goalies, playoffs. The full feature
pipeline, all 13 leakage tests and both game models run on it in about 40
seconds, in a temporary copy, on every push (GitHub Actions). A planted leak
was caught in both checks tried: team form including the current game (1,218
mismatches) and starter features seeing the current game.

**6g. Older seasons for the shots model (2026-11-08).** Details in the
[shots-on-goal model card](docs/models/sog-model.md#older-seasons-against-puckapi-closing-prices-2026-11-08).
500 PuckAPI credits bought 1,116 graded lines from 2023-24 to 2026-01-15,
from 30 randomly drawn regular players, a period the model had never been
tested on. The edge does not repeat. The model alone breaks even (556 bets,
0.0%, SE 3-4) and the frozen live rule loses 12.8% (179 bets, SE 4-7),
against +8.3% on 2026-27. The model still leans the right way beside the
market (weight 0.28, SE 0.20-0.30), but not significantly. The shots edge is
now reported as not established (decision 32); the pre-registered live test
decides it.

**6h. Second older-season batch (2026-11-08).** Another 499 credits bought
1,144 lines for 49 new players. The batch agrees with 6g: over 2,260 lines
and 78 players, the frozen live rule loses 7.7% (349 bets, SE 5.0), the
model alone loses 2.3% (1,145 bets, SE 2.8), and the blend adds nothing to
the market's log loss (0.6812 against 0.6809). The shots model is now
described as having no demonstrated edge over the market (decision 33); the
2026-27 result (+8.3%) is about 2.8 standard errors away. The live test is
unchanged and decides it.

**6i. New player data: shift-chart linemates, NHL Edge, MoneyPuck
(2026-11-09).** Three free sources, each added as a model variant with its
own leakage test; the frozen live-test models are unchanged.
- *Shift charts* (NHL, 9,314 of 9,421 games; the NHL never published 107):
  who played with whom at 5-on-5 and on the power play. Ice time from the
  shifts matches the box score within 30 seconds for 99.9% of skater-games.
  Features from the player's previous 5 games: linemates' scoring weighted
  by shared ice time, power-play unit share, how much of his usual line is
  dressed.
- *NHL Edge* (tracking, from 2021-22): season totals only, so each game uses
  the player's previous-season profile (high-danger shots, zone time, shot
  and skating speed, bursts, distance).
- *MoneyPuck game-by-game* (every skater, 2019-20 on): rolling individual
  and on-ice expected goals, shot attempts, high-danger shots, power-play
  expected goals, 5-on-5 expected-goals share, zone-start share.

| Variant | Log loss, 2026-27 lines (market) | Blend, 2026-27 | Blend at 4-point edge | Older PuckAPI lines: model (market 0.6809) |
|---|---:|---:|---|---:|
| shots (frozen) | 0.6781 (0.6796) | 0.6764 | +8.3%, 907 bets (SE 2.7) | 0.6854 |
| shots + Edge | 0.6782 | 0.6764 | +10.6%, 928 (2.5) | 0.6857 |
| shots + MoneyPuck | **0.6771** | **0.6759** | +5.8%, 1,391 (2.3) | **0.6840** |
| points v2 | 0.6382 (0.6333) | 0.6332 | -4.1%, 1,042 (2.4) | |
| points + linemates + Edge | 0.6366 | 0.6327 | -2.0%, 1,028 (2.5) | |
| points + all three | **0.6359** | 0.6329 | -2.4%, 1,640 (1.9) | |

The new data makes both models better forecasters: MoneyPuck improves the
shots model in every comparison, including the 2,260 older lines it was
never fitted to, and linemates are the most useful single addition for
points. None of it produces a demonstrated betting edge: the shots variants
still trail the market on the older lines, and no points variant is
profitable. Details in the model cards and decisions 34-36.

**6j. Market prices for earlier seasons (2026-11-09).** The owner supplied
several odds files; each was checked before use (`docs/audit/external-odds.md`).
Two were rejected (no odds; or placeholder odds in most games). Three were used:
- A newer 2026-27 external closing file (282 games to 2026-11-08; 261
  matched so far). Copies of this file disagree on past closes depending on
  which bookmakers an export includes (finding E-1), which is now recorded
  (decision 40). The puck-line model now matches or beats the external close in
  all four comparisons; SportsGameOdds results and the live test are
  unchanged (decision 37).
- Average closing three-way prices for 2021-22 to 2026-27: the first market
  prices for the game models before 2025-26. The model trails the market in
  every season (1.0364 vs 1.0313 over 6,992 games, SE 0.0013). A suspected
  tie problem was tested and ruled out: the gap is in rating the teams
  (decisions 38-39).
- Favorite-only moneylines for 2021-22 and 2022-23: same result.
