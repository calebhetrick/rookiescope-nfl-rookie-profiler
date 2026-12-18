# ==============================================================================================
# pipeline/market.py  -  Market prices, Bronze and Silver layers
# ----------------------------------------------------------------------------------------------
# What it does: downloads DynastyProcess's dynasty player values as they stood in late August
#               of a given year, i.e. the market's price on each rookie right before Week 1.
# Inputs : a year (e.g. 2023)
# Outputs: load_market_snapshot(year) -> the raw values file from that date, plus 3 tag columns
#
# Where the history comes from: DynastyProcess updates files/values-players.csv about once a
# week and commits each update to GitHub. Every commit is a dated snapshot, back to April 2019.
# ==============================================================================================
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REPO = 'dynastyprocess/data'
FILE_PATH = 'files/values-players.csv'
CUTOFF = '08-31'                          # use the last snapshot on or before Aug 31 = pre-Week 1 price
BRONZE_DIR = Path('data/bronze/market')


def find_snapshot(year, cutoff=CUTOFF):
    """Return (commit sha, commit date) for the last update to the values file on or before the cutoff.

    One call to GitHub's commits API. 'until' keeps only commits up to that moment, 'path' keeps
    only commits that changed the values file, and per_page=1 returns just the newest of those.
    """
    response = requests.get(f'https://api.github.com/repos/{REPO}/commits',
                            params={'path': FILE_PATH,
                                    'until': f'{year}-{cutoff}T23:59:59Z',
                                    'per_page': 1},
                            timeout=30)
    response.raise_for_status()           # a 403 here usually means GitHub's 60-calls-per-hour limit
    commits = response.json()
    if not commits:
        raise ValueError(f'No snapshot of {FILE_PATH} exists on or before {year}-{cutoff}')
    newest = commits[0]
    return newest['sha'], newest['commit']['committer']['date'][:10]


def load_market_snapshot(year, cutoff=CUTOFF):
    """Return the values file exactly as it stood at the cutoff, calling GitHub only if not cached.

    Bronze rule: the file is saved as-is. Renaming columns, fixing the 2019 schema, and joining to
    gsis_id all happen in the Silver step, so a bad cleaning rule never forces a re-download.
    """
    cache_file = BRONZE_DIR / f'values_players_{year}_{cutoff}.parquet'
    if cache_file.exists():
        print(f'Loaded from cache: {cache_file}')
        return pd.read_parquet(cache_file)

    sha, snapshot_date = find_snapshot(year, cutoff)

    # raw.githubusercontent.com serves any past version of a file by commit sha (no rate limit)
    raw = requests.get(f'https://raw.githubusercontent.com/{REPO}/{sha}/{FILE_PATH}', timeout=60)
    raw.raise_for_status()
    df = pd.read_csv(io.StringIO(raw.content.decode('utf-8-sig')))   # utf-8-sig strips the 2019 file's hidden BOM

    # Tag every row with where it came from, so any number can be traced back to its source
    df['market_year'] = year
    df['snapshot_date'] = snapshot_date
    df['snapshot_sha'] = sha

    BRONZE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_file, index=False)
    print(f'Downloaded snapshot from {snapshot_date} ({sha[:7]}), saved {len(df)} rows to {cache_file}')
    return df


# ==============================================================================================
# Silver layer: same columns every year, plus gsis_id
# ----------------------------------------------------------------------------------------------
# Inputs : market_raw (dict of Bronze snapshots by year), crosswalk (DynastyProcess db_playerids)
# Outputs: build_market_silver() -> one table, one row per player per snapshot, with gsis_id
# ==============================================================================================
# The 2019 file uses older column names. This maps them onto the 2020+ names.
# (dynoSD, the spread between experts' ranks, has no 2020+ equivalent, so it is dropped.)
RENAME_2019 = {'mergename': 'player', 'dynoECR': 'ecr_1qb', 'dyno2QBECR': 'ecr_2qb', 'dynpECR': 'ecr_pos'}

SILVER_COLS = ['market_year', 'snapshot_date', 'gsis_id', 'id_method', 'player', 'pos', 'team',
               'ecr_1qb', 'ecr_2qb', 'ecr_pos', 'value_1qb', 'value_2qb']


def normalize_name(n):
    """Same rule as the notebook's normalize_name() in 5.5, so names are cleaned identically everywhere."""
    n = str(n).lower()
    n = re.sub(r"[.'\u2019]", '', n)              # remove periods and apostrophes (De'Von -> devon)
    n = re.sub(r'\b(jr|sr|ii|iii|iv|v)\b', '', n)  # remove generational suffixes as whole words
    return re.sub(r'[^a-z]', '', n)                # drop spaces, hyphens, anything else


def attach_gsis_by_fp_id(df, crosswalk):
    """2020+: exact join on FantasyPros ID. One market row must match at most one crosswalk row."""
    fp = (crosswalk[['fantasypros_id', 'gsis_id']]
          .dropna()
          .assign(fantasypros_id=lambda d: d['fantasypros_id'].astype(int))
          .drop_duplicates())                   # the crosswalk lists 2 players twice (same person both times)
    out = df.merge(fp, left_on='fp_id', right_on='fantasypros_id', how='left', validate='many_to_one')
    out['id_method'] = np.where(out['gsis_id'].notna(), 'fp_id', None)
    return out


def attach_gsis_by_name(df, crosswalk):
    """2019 (no fp_id): join on cleaned name + draft year.

    Position is deliberately NOT part of the key: several players changed position after the
    snapshot (N'Keal Harry WR -> TE), so a position match would wrongly reject them.
    Draft year does the tie-breaking that position would have done (e.g. the three Mike Williamses).
    """
    cw = crosswalk[['merge_name', 'draft_year', 'gsis_id']].dropna().copy()
    cw['name_key'] = cw['merge_name'].map(normalize_name)
    # A name + draft year that points to two different people can't be trusted; drop both
    cw = cw.drop_duplicates(['name_key', 'draft_year', 'gsis_id'])
    cw = cw[~cw.duplicated(['name_key', 'draft_year'], keep=False)]

    out = df.assign(name_key=df['player'].map(normalize_name))
    out = out.merge(cw[['name_key', 'draft_year', 'gsis_id']], on=['name_key', 'draft_year'],
                    how='left', validate='many_to_one')
    out['id_method'] = np.where(out['gsis_id'].notna(), 'name+draft_year', None)
    return out


def build_market_silver(market_raw, crosswalk):
    """Standardize every snapshot's columns, attach gsis_id, and stack the years into one table."""
    frames = []
    for year, raw in market_raw.items():
        df = raw.rename(columns=RENAME_2019)
        if 'fp_id' in df.columns:
            df = attach_gsis_by_fp_id(df, crosswalk)
        else:
            df = attach_gsis_by_name(df, crosswalk)
        frames.append(df.reindex(columns=SILVER_COLS))   # 2019 gets blank value_1qb / value_2qb columns
    return pd.concat(frames, ignore_index=True)
