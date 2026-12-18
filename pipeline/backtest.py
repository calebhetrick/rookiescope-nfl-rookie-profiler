# ==============================================================================================
# pipeline/backtest.py  -  Model vs. market backtest
# ----------------------------------------------------------------------------------------------
# What it does: re-creates what the model would have said about each rookie class in August of
#               its draft year, using only data that existed then, and lines it up with the
#               market's price from the same week.
# Inputs : the modeling table (one row per player), a feature list, an untrained model,
#          and the Silver market table from pipeline/market.py
# Outputs: walk_forward_predict() -> one prediction per player in the backtest classes
#          join_market()          -> those players with their market ranks and values attached
# ==============================================================================================
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone

TARGET = 'fantasy_ppg_y1_2'
YEAR_COL = 'draft_year_x'

# A class needs two finished NFL seasons before its Years 1-2 label exists. In August of year Y,
# the newest fully labeled class is Y-2 (it played seasons Y-2 and Y-1). Class Y-1 has played
# only one season, so training on it would use a label nobody could have known yet.
LABEL_LAG = 2


def walk_forward_predict(df, feats, model, test_years, first_train_year=2010, label_lag=LABEL_LAG):
    """For each class Y: train a fresh copy of the model on classes first_train_year..Y-label_lag,
    then predict class Y. Every prediction is out-of-sample AND uses only information from before
    that class's first NFL game.
    """
    assert df.index.is_unique, 'Row labels must be unique so predictions land on the right player'
    preds = pd.Series(np.nan, index=df.index, name='model_pred')
    log = []
    for year in test_years:
        train = df[df[YEAR_COL].between(first_train_year, year - label_lag)]
        test = df[df[YEAR_COL] == year]
        fitted = clone(model).fit(train[feats], train[TARGET])
        preds.loc[test.index] = fitted.predict(test[feats])
        log.append({'class': year, 'trained on': f'{first_train_year}-{year - label_lag}',
                    'train players': len(train), 'predicted': len(test)})
    print(pd.DataFrame(log).to_string(index=False))
    return preds


def join_market(df, market, preds):
    """Attach each predicted player's market price from his own rookie-year snapshot.

    A LEFT join from the model side keeps rookies the market didn't rank at all
    (market_ranked = False), because a model favorite the market ignored is exactly the kind
    of disagreement the product is looking for.
    """
    rookies = df.loc[preds.dropna().index].assign(model_pred=preds.dropna())
    rookies[YEAR_COL] = rookies[YEAR_COL].astype(int)
    prices = market.dropna(subset=['gsis_id'])[['market_year', 'gsis_id', 'ecr_1qb', 'ecr_2qb',
                                                  'ecr_pos', 'value_1qb', 'value_2qb']]
    out = rookies.merge(prices, left_on=['gsis_id', YEAR_COL], right_on=['gsis_id', 'market_year'],
                        how='left', validate='one_to_one')
    out['market_ranked'] = out['ecr_1qb'].notna()
    return out.drop(columns='market_year')


# ==============================================================================================
# Scoring: who ranks rookies best, and does disagreeing with the market pay?
# ----------------------------------------------------------------------------------------------
# Everything is compared WITHIN a draft class and position (e.g. the 2023 WRs), because that is
# how a dynasty manager actually chooses: which of this year's rookie WRs do I take?
# ==============================================================================================
GROUP = ['draft_year_x', 'pos']

# Chosen before looking at any results: a flag means the model and the market disagree by at
# least a quarter of the position group (e.g. model says 80th percentile, market says 50th).
FLAG_GAP = 0.25


def add_percentiles(bt):
    """Percentile ranks within each class-position group, where 1.0 = best and 0.0 = worst.
    Only players the market ranked are kept, so all three sources rank the same players.
    """
    d = bt[bt['market_ranked']].copy()
    by = d.groupby(GROUP)
    d['actual_pct'] = by['fantasy_ppg_y1_2'].rank(pct=True)
    d['model_pct'] = by['model_pred'].rank(pct=True)
    d['market_pct'] = (-d['ecr_1qb']).groupby([d[c] for c in GROUP]).rank(pct=True)   # lower ECR = better
    d['draft_pct'] = (-d['draft_pick']).groupby([d[c] for c in GROUP]).rank(pct=True)  # earlier pick = better
    d['gap'] = d['model_pct'] - d['market_pct']       # + = model more bullish than the market
    return d


def ranking_accuracy(d, min_group=4):
    """Spearman correlation with actual PPG inside each class-position group, averaged with
    weights = group size. Groups smaller than min_group are skipped (a rank of 3 players is noise)."""
    rows = []
    for (year, pos), g in d.groupby(GROUP):
        if len(g) < min_group:
            continue
        row = {'draft_year_x': year, 'pos': pos, 'n': len(g)}
        for source in ['model', 'market', 'draft']:
            row[source] = spearmanr(g['actual_pct'], g[f'{source}_pct']).correlation
        rows.append(row)
    per_group = pd.DataFrame(rows)

    def wavg(frame):
        out = {s: np.average(frame[s], weights=frame['n']) for s in ['model', 'market', 'draft']}
        out['players'] = frame['n'].sum()
        return out
    table = {pos: wavg(g) for pos, g in per_group.groupby('pos')}
    table['ALL'] = wavg(per_group)
    return pd.DataFrame(table).T


def _flag_stat(d, gap):
    """Average (actual_pct - market_pct) for undervalued and overhyped flags, plus counts."""
    under = gap >= FLAG_GAP
    over = gap <= -FLAG_GAP
    beat = d['actual_pct'] - d['market_pct']
    return beat[under].mean(), beat[over].mean(), under.sum(), over.sum()


def flag_test(d, n_perm=2000, seed=42):
    """Did flagged players beat (undervalued) or miss (overhyped) their market price?

    THE TRAP: even a model that is pure noise would appear to 'find value'. A player flagged as
    undervalued is, on average, one the market ranked low, and low-ranked players tend to finish
    closer to the middle than the market expected (regression to the mean). So the raw average
    is biased upward.

    THE FIX: a permutation null. Shuffle the model's percentiles within each class-position group
    2,000 times, which destroys any real skill but keeps the regression-to-the-mean effect, and
    recompute the same numbers. The model's real edge is observed minus the shuffled average.
    """
    rng = np.random.default_rng(seed)
    obs_under, obs_over, n_under, n_over = _flag_stat(d, d['gap'])

    null_under, null_over = [], []
    groups = list(d.groupby(GROUP).indices.values())   # row positions of each class-position group
    model = d['model_pct'].to_numpy()
    for _ in range(n_perm):
        shuffled = model.copy()
        for rows in groups:
            shuffled[rows] = rng.permutation(model[rows])
        u, o, _, _ = _flag_stat(d, pd.Series(shuffled, index=d.index) - d['market_pct'])
        null_under.append(u)
        null_over.append(o)
    null_under, null_over = np.array(null_under), np.array(null_over)

    return pd.DataFrame({
        'flagged players': [n_under, n_over],
        'beat market by (observed)': [obs_under, obs_over],
        'beat market by (noise model)': [np.nanmean(null_under), np.nanmean(null_over)],
        # positive = the model was right, for both rows (undervalued beat more, overhyped missed more)
        'real edge': [obs_under - np.nanmean(null_under), np.nanmean(null_over) - obs_over],
        # one-sided p-value: how often a noise model does at least as well as the real one
        'p-value': [np.mean(null_under >= obs_under), np.mean(null_over <= obs_over)],
    }, index=['Undervalued (model > market)', 'Overhyped (model < market)'])
