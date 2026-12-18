# ==============================================================================================
# pipeline/cohort.py  -  Who is in the study
# ----------------------------------------------------------------------------------------------
# What it does: builds the modeling cohort from NFL draft picks, so a player is included because
#               he was drafted, not because he attended the combine. (The course version started
#               from crosswalk x combine, which silently dropped Najee Harris, DeVonta Smith,
#               Jaylen Waddle, and anyone else who skipped the combine or had a blank pfr_id.)
# Inputs : draft_df (nflverse draft_picks), crosswalk (DynastyProcess db_playerids)
# Outputs: build_draft_cohort() -> one row per drafted QB/RB/WR/TE, using the same column names
#          the notebook already expects downstream (gsis_id, player_name, pos, draft_year_x, ...)
#
# Step 1 of 3. Step 2 attaches combine results; step 3 attaches the Years 1-2 target.
# ==============================================================================================
import pandas as pd

COHORT_POSITIONS = ['QB', 'RB', 'WR', 'TE']
FIRST_CLASS = 2010

# draft_picks ALSO contains each player's whole NFL career (games, receptions, Pro Bowls,
# approximate value...). Those are outcomes, so letting any of them into the features would be
# leakage. Keeping an explicit whitelist means they can never sneak in, even if nflverse adds more.
DRAFT_COLUMNS = {
    'season': 'draft_year_x',        # same name the notebook uses everywhere downstream
    'round': 'round',
    'pick': 'pick',
    'team': 'draft_team',            # the team that drafted him: the start of landing-spot data
    'gsis_id': 'gsis_id',
    'pfr_player_id': 'pfr_id',       # for the combine join in step 2
    'cfb_player_id': 'cfb_id',       # same ID format as the combine file's cfb_id, a step 2 fallback
    'pfr_player_name': 'player_name',
    'position': 'pos',
    'college': 'school',
    'age': 'draft_age',              # whole-year age; the notebook's 8.2 recomputes exact age from birthdate
}


def build_draft_cohort(draft_df, crosswalk, first_class=FIRST_CLASS):
    """One row per drafted QB/RB/WR/TE from first_class onward, including the newest class.

    The newest classes have no Years 1-2 label yet. They stay in the cohort anyway: the model
    can't TRAIN on them, but the product has to PREDICT them. Step 3 marks which rows are labeled.
    """
    d = draft_df[draft_df['position'].isin(COHORT_POSITIONS) & (draft_df['season'] >= first_class)]
    d = d[list(DRAFT_COLUMNS)].rename(columns=DRAFT_COLUMNS).copy()

    # A few drafted players never received an NFL player ID, usually because they never played a
    # regular-season snap (e.g. Cole McDonald, 2020). Dropping them would hide the purest busts.
    # They get a clearly labeled stand-in ID instead, so they stay in the table and score 0 PPG.
    no_id = d['gsis_id'].isna()
    d.loc[no_id, 'gsis_id'] = 'NO-GSIS-' + d.loc[no_id, 'draft_year_x'].astype(str) + '-' + d.loc[no_id, 'pick'].astype(str)
    d['has_gsis_id'] = ~no_id

    # Birthdate from the crosswalk (needed for Breakout Age and exact draft-day age)
    birthdates = (crosswalk[['gsis_id', 'birthdate']]
                  .dropna(subset=['gsis_id'])
                  .drop_duplicates(subset='gsis_id'))
    birthdates['birthdate'] = pd.to_datetime(birthdates['birthdate'], errors='coerce')
    d = d.merge(birthdates, on='gsis_id', how='left', validate='one_to_one')

    return d.sort_values(['draft_year_x', 'pick']).reset_index(drop=True)
