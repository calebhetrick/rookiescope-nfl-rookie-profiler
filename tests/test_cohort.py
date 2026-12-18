# ==============================================================================================
# tests/test_cohort.py  -  Automatic checks for pipeline/cohort.py
# ==============================================================================================
import pandas as pd
import pytest

from pipeline.cohort import DRAFT_COLUMNS, build_draft_cohort

DRAFT_URL = 'https://github.com/nflverse/nflverse-data/releases/download/draft_picks/draft_picks.parquet'
CROSSWALK_URL = 'https://raw.githubusercontent.com/dynastyprocess/data/master/files/db_playerids.csv'


@pytest.fixture(scope='session')
def draft_cohort():
    return build_draft_cohort(pd.read_parquet(DRAFT_URL), pd.read_csv(CROSSWALK_URL, low_memory=False))


def toy_draft():
    """Four picks: a normal WR, a fullback, a QB with no NFL ID, and a pre-2010 RB."""
    return pd.DataFrame({
        'season': [2021, 2021, 2020, 2008], 'round': [1, 5, 7, 1], 'pick': [6, 150, 224, 4],
        'team': ['MIA', 'NE', 'DEN', 'OAK'], 'gsis_id': ['A', 'B', None, 'D'],
        'pfr_player_id': ['p1', 'p2', 'p3', 'p4'], 'cfb_player_id': ['c1', 'c2', 'c3', 'c4'],
        'pfr_player_name': ['Wide Out', 'Full Back', 'Never Played', 'Old Timer'],
        'position': ['WR', 'FB', 'QB', 'RB'], 'college': ['X', 'Y', 'Z', 'W'], 'age': [22, 23, 22, 21],
        'games': [80, 10, 0, 100], 'allpro': [0, 0, 0, 1]})   # career outcomes that must NOT come through


def toy_crosswalk():
    return pd.DataFrame({'gsis_id': ['A', 'B', 'D'], 'birthdate': ['1998-11-02', '1997-01-01', '1987-01-01']})


# ---- The code ----
def test_career_outcome_columns_never_come_through():
    out = build_draft_cohort(toy_draft(), toy_crosswalk())
    assert set(out.columns) == set(DRAFT_COLUMNS.values()) | {'has_gsis_id', 'birthdate'}


def test_only_skill_positions_from_2010_on():
    out = build_draft_cohort(toy_draft(), toy_crosswalk())
    assert out['player_name'].tolist() == ['Never Played', 'Wide Out']   # FB and the 2008 pick are gone


def test_player_without_nfl_id_is_kept_with_a_labeled_stand_in():
    out = build_draft_cohort(toy_draft(), toy_crosswalk()).set_index('player_name')
    assert out.loc['Never Played', 'gsis_id'] == 'NO-GSIS-2020-224'
    assert not out.loc['Never Played', 'has_gsis_id']


# ---- The data ----
def test_one_row_per_player(draft_cohort):
    assert not draft_cohort['gsis_id'].duplicated().any()


def test_every_class_is_full(draft_cohort):
    counts = draft_cohort.groupby('draft_year_x').size()
    assert (counts >= 70).all(), f'Thin classes:\n{counts[counts < 70]}'


def test_players_the_old_cohort_dropped_are_back(draft_cohort):
    # Regression test: these four were missing from the combine-based cohort
    names = set(draft_cohort['player_name'])
    for player in ['Najee Harris', 'DeVonta Smith', 'Jaylen Waddle', 'Terrace Marshall']:
        assert any(n.startswith(player) for n in names), f'{player} is missing'
