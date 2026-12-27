# Ghost Runner

Quantifying baserunning value with Markov chains and Monte Carlo simulation, then using it to sharpen a live run-probability predictor.

## What it does

1. **RE24 from real data.** Builds an empirical Run Expectancy table (24 base-out states) from 2025 Statcast pitch data.
2. **BVAA (Baserunning Value Added Above Average).** Measures how many runs each runner adds or costs versus a league-average runner, in four components:
   - **ADV** - extra-base advancement on balls in play
   - **SB** - stolen bases vs. the break-even rate (about 72.7%)
   - **TAG** - tagging up on fly balls
   - **DP** - double-play avoidance
3. **Uncertainty.** Monte Carlo simulation gives season-level confidence intervals. Bayesian shrinkage corrects small samples.
4. **Validation.** Correlation, sprint-speed regression, ridge regression, and stabilization analysis.
5. **Live integration.** A logistic-regression run-probability model polls the MLB Stats API pitch by pitch. Runner BVAA adjusts its probability.

## Repo layout

| File | Purpose |
|---|---|
| `ghost_runner_bvaa.py` | Core engine: RE24, Markov transitions, BVAA components, Monte Carlo |
| `ghost_runner_data.py` | Statcast pipeline via pybaseball, empirical RE24, per-player BVAA |
| `ghost_runner_model.py` | Regression and validation |
| `ghost_runner_charts.py` | Figures |
| `bvaa_integration.py` | BVAA probability-adjustment logic |
| `train.py` | Trains the run-probability model (regressed split xwOBA + logistic regression) |
| `live.py` | Live game loop with BVAA adjustment |
| `review_viz.py`, `review.py` | Post-game charts |

## Quick start

```bash
pip install -r requirements.txt
python ghost_runner_data.py     # pulls 2025 Statcast, writes RE24 + BVAA CSVs
python ghost_runner_model.py    # regression and validation charts
python train.py                 # trains the live model into models/
python live.py                  # pick a game and watch live predictions
```

`statcast_2025.csv` is about 700k rows and is not committed. `ghost_runner_data.py` regenerates it.

## Method notes

- BVAA is measured against a league-average baseline for the same event, base state, and out count, not raw run-value change.
- The live adjustment is `bvaa_total * 0.003 * base_weight * out_multiplier` (base weights 0.4 / 0.7 / 1.0 for 1st / 2nd / 3rd; out multipliers 1.0 / 0.75 / 0.5).
- Component reliabilities used for shrinkage: SB 0.62, ADV 0.38, TAG 0.31, DP 0.25.

## Credits

Live predictor (`train.py`, `live.py`, `review_viz.py`) by [PARTNER NAME]. BVAA metric, simulation, and integration by [YOUR NAME].

## License

MIT
