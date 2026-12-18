# ==============================================================================================
# tests/test_backtest.py  -  Automatic checks for pipeline/backtest.py
# ----------------------------------------------------------------------------------------------
# All tiny made-up tables, so these run in well under a second.
# ==============================================================================================
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from pipeline.backtest import join_market, walk_forward_predict


class RecordingModel(BaseEstimator, RegressorMixin):
    """A fake model that writes down the newest draft class it was trained on, then predicts 0."""
    newest_class_seen = []                      # class-level list, so it survives sklearn's clone()

    def fit(self, X, y):
        RecordingModel.newest_class_seen.append(int(X['draft_year_x'].max()))
        return self

    def predict(self, X):
        return np.zeros(len(X))


def toy_players():
    """Ten players per class, 2010-2024."""
    years = np.repeat(np.arange(2010, 2025), 10)
    return pd.DataFrame({'draft_year_x': years, 'fantasy_ppg_y1_2': 5.0,
                         'gsis_id': [f'id{i}' for i in range(len(years))]})


def test_no_class_is_trained_on_its_own_future():
    # The leak test: predicting class Y may only use classes up to Y-2
    RecordingModel.newest_class_seen = []
    walk_forward_predict(toy_players(), ['draft_year_x'], RecordingModel(), range(2019, 2025))
    assert RecordingModel.newest_class_seen == [y - 2 for y in range(2019, 2025)]


def test_only_backtest_classes_get_predictions():
    preds = walk_forward_predict(toy_players(), ['draft_year_x'], RecordingModel(), [2020, 2021])
    predicted_years = set(toy_players().loc[preds.notna(), 'draft_year_x'])
    assert predicted_years == {2020, 2021}


def test_join_keeps_unranked_rookies_and_uses_rookie_year_price():
    players = pd.DataFrame({'gsis_id': ['A', 'B'], 'draft_year_x': [2023.0, 2023.0]})
    preds = pd.Series([10.0, 8.0], index=players.index)
    market = pd.DataFrame({'market_year': [2023, 2024],        # A in his rookie year and again a year later
                           'gsis_id': ['A', 'A'], 'ecr_1qb': [50.0, 20.0], 'ecr_2qb': np.nan,
                           'ecr_pos': np.nan, 'value_1qb': np.nan, 'value_2qb': np.nan})
    out = join_market(players, market, preds)
    assert len(out) == 2                                          # B is kept even though unranked
    assert out.set_index('gsis_id').loc['A', 'ecr_1qb'] == 50.0  # rookie-year price, not the 2024 one
    assert out['market_ranked'].tolist() == [True, False]


# ---- Scoring ------------------------------------------------------------------------------------
from pipeline.backtest import add_percentiles, flag_test


def simulated_classes(model_skill, seed=1):
    """Six fake classes where the market is informative. model_skill=0 makes the model pure noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for year in range(2019, 2025):
        for pos, n in [('QB', 8), ('RB', 20), ('WR', 28), ('TE', 10)]:
            talent = rng.normal(size=n)
            market = talent + rng.normal(scale=0.8, size=n)
            rows.append(pd.DataFrame({
                'draft_year_x': year, 'pos': pos, 'market_ranked': True,
                'fantasy_ppg_y1_2': talent + rng.normal(size=n),
                'ecr_1qb': -market, 'draft_pick': -market,
                'model_pred': model_skill * talent + rng.normal(scale=0.6, size=n)}))
    return pd.concat(rows, ignore_index=True)


def test_percentiles_point_the_right_way():
    d = add_percentiles(pd.DataFrame({'draft_year_x': 2023, 'pos': 'WR', 'market_ranked': True,
                                      'fantasy_ppg_y1_2': [20, 5], 'model_pred': [15, 3],
                                      'ecr_1qb': [10, 200], 'draft_pick': [5, 150]}))
    # The better player (row 0) must score higher on every scale, including the two where low = good
    assert (d.loc[0, ['actual_pct', 'model_pct', 'market_pct', 'draft_pct']] >
            d.loc[1, ['actual_pct', 'model_pct', 'market_pct', 'draft_pct']]).all()


def test_noise_model_looks_good_raw_but_has_no_real_edge():
    # This is the trap the permutation null exists for
    result = flag_test(add_percentiles(simulated_classes(model_skill=0)), n_perm=300)
    under = result.loc['Undervalued (model > market)']
    assert under['beat market by (observed)'] > 0.05          # the raw number is fooled...
    assert abs(under['real edge']) < 0.05                     # ...the corrected one is not


def test_skilled_model_shows_real_edge():
    result = flag_test(add_percentiles(simulated_classes(model_skill=1)), n_perm=300)
    assert (result['real edge'] > 0).all()
    assert (result['p-value'] < 0.05).all()
