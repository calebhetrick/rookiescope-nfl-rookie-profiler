# RookieScope: Predicting NFL Rookie Fantasy Production

A context-aware machine learning profiler that predicts how many PPR fantasy points per game an NFL quarterback, running back, wide receiver or tight end will score in his first two seasons, using his draft position, NFL Combine testing and college production.

Built for DATA 675 at the University of Maryland Global Campus, then extended with a tested pipeline and a model-vs-market backtest.

![SHAP summary for the champion XGBoost model](results/fig_shap_pooled_xgb.png)

## Key findings

- **The draft is hard to beat.** The champion model (pooled XGBoost) matched, but did not beat, a simple linear regression on the logarithm of draft pick. The draft already prices in most of what combine testing and college box scores show.
- **Combine testing added no value** beyond draft position, both before and after the 2022 change in testing participation.
- **College signals that did matter:** Breakout Age for skill players, and rushing and accuracy for quarterbacks. A quarterback who ran for 60 yards per game in college projects about **+2.6 PPG** (95% bootstrap interval +0.6 to +4.5) above a 10-yards-per-game passer drafted at the same slot.

| Model (2022–2024 holdout, RB/WR/TE) | RMSE | Spearman (within position) | Hit AUC |
|---|---|---|---|
| Position mean | 4.125 | – | – |
| Draft pick (linear) | 3.614 | 0.519 | 0.855 |
| **Log draft pick (linear)** | **3.415** | **0.519** | **0.855** |

The final models were chosen by a rule fixed before seeing results (lowest pooled cross-validated RMSE): XGBoost 3.576 vs. LightGBM 3.598. The holdout confirmed the choice. Reporting that a well-shaped baseline wins is the honest result, and the ablations show why.

## Approach

1. **Medallion pipeline.** Bronze (raw downloads, cached API responses) → Silver (cleaned player-seasons, team totals, market shares) → Gold (one model-ready row per player).
2. **Data.** Every NFL Combine invitee since 2000 (nflverse), linked to college statistics from the CollegeFootballData API and NFL results through the DynastyProcess ID crosswalk.
3. **Features.** Draft capital and age, combine measurements, college Dominator Rating, Breakout Age, final-season production and quarterback efficiency.
4. **Validation.** Forward-chaining folds that always predict later draft classes from earlier ones, plus a 2022–2024 holdout never used in training or tuning.
5. **Experiments.** Feature-group ablations, residual boosting, a quarterback-specific design test, hybrid vs. pooled models, and bootstrap confidence intervals.
6. **Explainability.** TreeSHAP with an additivity check, feature-group shares and individual player breakdowns.

## Repository layout

```
rookiescope.ipynb        Full analysis, written for technical and non-technical readers
pipeline/
  cohort.py              Builds the study cohort from draft picks (so players who skipped the combine aren't dropped)
  market.py              Pulls dated dynasty market values from GitHub history
  backtest.py            Walk-forward backtest: what the model would have said each August vs. the market's price that week
tests/                   pytest checks for each pipeline module
results/                 Report figures and holdout predictions
data/manual/             Hand-collected fixes for players with missing college data
```

## Running it

```bash
pip install -r requirements.txt
export CFBD_API_KEY=your_key      # free key from collegefootballdata.com
jupyter notebook rookiescope.ipynb
pytest                            # some tests download live data from GitHub
```

The first run makes about 90 CollegeFootballData API calls and caches them under `data/bronze/`. Raw data is not included in this repository; the notebook downloads it.

## Limitations and next steps

- 38 players (3.5%) lack college data, 23 of them from FCS schools.
- A two-year window undersells slow developers such as tight ends.
- Next: add information the draft does not already hold (landing spot, opportunity), compare against market prices such as dynasty ADP, and predict probabilities instead of point estimates.

## Data sources

[nflverse](https://github.com/nflverse/nflverse-data) · [DynastyProcess](https://github.com/dynastyprocess/data) · [CollegeFootballData](https://collegefootballdata.com)

## Author

Caleb Hetrick · M.S. Data Analytics (AI & Machine Learning), University of Maryland Global Campus
