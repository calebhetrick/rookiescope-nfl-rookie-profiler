# ==============================================================================================
# tests/test_market.py  -  Automatic checks for pipeline/market.py
# ----------------------------------------------------------------------------------------------
# Run from the project folder with:  python -m pytest tests -v
# pytest finds every function whose name starts with test_ and runs it. A test passes if every
# assert inside it is True; one False assert fails that test and prints the message after the comma.
#
# Part A tests the CODE on tiny made-up tables (fast, no downloads).
# Part B tests the DATA: the real snapshots joined to the real crosswalk.
# ==============================================================================================
import pandas as pd
import pytest

from pipeline.market import (attach_gsis_by_name, build_market_silver, load_market_snapshot,
                             normalize_name)

CROSSWALK_URL = 'https://raw.githubusercontent.com/dynastyprocess/data/master/files/db_playerids.csv'
YEARS = range(2019, 2026)

# Tripwire thresholds: set a little below what we observed (lowest match rate 0.985, fewest
# rookies 72), so normal year-to-year variation passes but a broken join fails loudly.
MIN_MATCH_RATE = 0.98
MIN_ROOKIES = 60


# ---- Fixtures: shared inputs, built once and handed to any test that names them as an argument ----
@pytest.fixture(scope='session')          # 'session' = build once for the whole run, not once per test
def crosswalk():
    return pd.read_csv(CROSSWALK_URL, low_memory=False)


@pytest.fixture(scope='session')
def market(crosswalk):
    raw = {y: load_market_snapshot(y) for y in YEARS}   # reads the Bronze cache, no GitHub calls
    return build_market_silver(raw, crosswalk)


# ---- Part A: the code ----------------------------------------------------------------------------
def test_normalize_name_strips_punctuation_and_suffixes():
    assert normalize_name("N'Keal Harry") == normalize_name('NKeal Harry') == 'nkealharry'
    assert normalize_name('A.J. Brown') == 'ajbrown'
    assert normalize_name('Marvin Harrison Jr.') == 'marvinharrison'


def test_name_join_ignores_position_but_uses_draft_year():
    # Two Mike Williamses (told apart by draft year) and a player listed at a different position
    cw = pd.DataFrame({'merge_name': ['mike williams', 'mike williams', 'nkeal harry'],
                       'draft_year': [2017, 2010, 2019],
                       'gsis_id': ['A', 'B', 'C']})
    mkt = pd.DataFrame({'player': ['Mike Williams', 'NKeal Harry'],
                        'pos': ['WR', 'WR'],
                        'draft_year': [2017, 2019]})
    assert attach_gsis_by_name(mkt, cw)['gsis_id'].tolist() == ['A', 'C']


def test_name_join_refuses_ambiguous_names():
    # 'David Long' and 'David Long Jr.' clean to the same key in the same class: link neither
    cw = pd.DataFrame({'merge_name': ['david long', 'david long jr'],
                       'draft_year': [2019, 2019],
                       'gsis_id': ['X', 'Y']})
    mkt = pd.DataFrame({'player': ['David Long'], 'pos': ['CB'], 'draft_year': [2019]})
    assert attach_gsis_by_name(mkt, cw)['gsis_id'].isna().all()


# ---- Part B: the data ----------------------------------------------------------------------------
def test_every_year_present(market):
    missing = set(YEARS) - set(market['market_year'])
    assert not missing, f'No snapshot for: {sorted(missing)}'


def test_snapshots_are_from_august_of_their_year(market):
    # Guards the "as of one moment" rule: if DynastyProcess ever skipped a summer,
    # find_snapshot() would quietly return an older file. This catches that.
    dates = pd.to_datetime(market['snapshot_date'])
    ok = (dates.dt.year == market['market_year']) & (dates.dt.month == 8)
    assert ok.all(), f"Off-date snapshots:\n{market.loc[~ok, ['market_year', 'snapshot_date']].drop_duplicates()}"


def test_id_match_rate(market):
    rates = market.groupby('market_year')['gsis_id'].apply(lambda s: s.notna().mean())
    assert (rates >= MIN_MATCH_RATE).all(), f'Match rate below {MIN_MATCH_RATE}:\n{rates[rates < MIN_MATCH_RATE]}'


def test_no_player_twice_in_one_snapshot(market):
    dupes = market.dropna(subset=['gsis_id']).duplicated(['market_year', 'gsis_id'], keep=False)
    assert not dupes.any(), f"Duplicated players:\n{market.dropna(subset=['gsis_id'])[dupes]}"


def test_enough_rookies_each_year(market, crosswalk):
    # This is the test that would have caught the 2023 blank-draft_year problem (0 rookies)
    draft_year = crosswalk.dropna(subset=['gsis_id']).drop_duplicates('gsis_id').set_index('gsis_id')['draft_year']
    rookies = market[market['gsis_id'].map(draft_year) == market['market_year']]
    counts = rookies.groupby('market_year').size().reindex(YEARS, fill_value=0)
    assert (counts >= MIN_ROOKIES).all(), f'Too few rookies:\n{counts[counts < MIN_ROOKIES]}'
