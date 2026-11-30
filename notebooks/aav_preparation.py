"""Build preseason MLB contract AAV labels and decision-time AAV features.
Run in the milestone3 notebook after war_predictions_all and the three FA tables exist.
No future WAR or 2025-end contract outcomes are used in development.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd

KEY = ['PlayerId', 'DecisionYear']
OPENING_DAY = {2023: '2024-03-28', 2024: '2025-03-27', 2025: '2026-03-26'}
MIN_SALARY = {2023: 740_000, 2024: 760_000, 2025: 780_000}
AAV_FEATURES = ['Age_t', 'Service_Time_t', 'WAR_t', 'Predicted_WAR_next', 'Position_t', 'QO_t']
YEAR_WORDS = 'one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|[0-9]+'


def normalize_id(s):
    return s.astype('string').str.strip().str.replace(r'\.0$', '', regex=True).replace('', pd.NA)


def normalize_team(s):
    # The Athletics use OAK/ATH in different source exports.
    return s.astype('string').str.strip().str.upper().replace({'OAK': 'ATH', 'AZ': 'ARI', 'WSH': 'WSN', 'CWS': 'CHW', 'KC': 'KCR', 'SF': 'SFG', 'SD': 'SDP', 'TB': 'TBR'})


def money(s):
    return pd.to_numeric(s.astype('string').str.replace(r'[$,\s]', '', regex=True), errors='coerce')


def service_years(x):
    # MLB service time is years.days; 172 days = one service year.
    if pd.isna(x):
        return np.nan
    m = re.fullmatch(r'(\d+)(?:\.(\d{1,3}))?', str(x).strip())
    if not m:
        return np.nan
    days = int((m.group(2) or '0').ljust(3, '0'))
    return int(m.group(1)) + days / 172 if days <= 172 else np.nan


def transaction_file(data_dir, season):
    data_dir = Path(data_dir)
    for filename in (f'{season}freeagent_transaction.xlsx.xlsx', f'{season}freeagent_transaction.xlsx'):
        path = data_dir / filename
        if path.exists():
            return path
    raise FileNotFoundError(f'No transaction workbook for {season} in {data_dir.resolve()}')


def classify_transactions(tx, year):
    """Conservative classification based on actual export descriptions."""
    tx = tx[['Date', 'Team', 'PlayerId', 'Transaction Details']].copy()
    tx['PlayerId'] = normalize_id(tx['PlayerId'])
    tx['Team'] = normalize_team(tx['Team'])
    tx['Date'] = pd.to_datetime(tx['Date'], errors='coerce')
    if tx['Date'].isna().any():
        raise ValueError(f'Unparseable transaction dates for {year}')
    tx['DecisionYear'] = year
    d = tx['Transaction Details'].astype('string').fillna('')
    pattern = rf'^Agreed to (?:{YEAR_WORDS})-year(?:,[^\n]*?)? contract \({year+1}(?:-\d{{2,4}})?\)'
    tx['MLB_Agreement'] = d.str.contains(pattern, case=False, regex=True) & ~d.str.contains('arbitration|extension|minor league', case=False, regex=True)
    tx['Minor_Agreement'] = d.str.contains(r'^Agreed to Minor League contract', case=False, regex=True)
    tx['Selected_From_Minors'] = d.str.contains(r'contract selected from minors', case=False, regex=True)
    tx['Before_Opening'] = tx['Date'] <= pd.Timestamp(OPENING_DAY[year])
    return tx.drop_duplicates().sort_values('Date').reset_index(drop=True)


def load_transactions(data_dir, year):
    # Explicitly read only transaction fields, never the future WAR column.
    cols = ['Date', 'Team', 'PlayerId', 'Transaction Details']
    tx = pd.read_excel(transaction_file(data_dir, year+1), sheet_name='All Transactions', usecols=cols, dtype={'PlayerId': 'string'})
    return classify_transactions(tx, year)


def standardize_fa(df, year, outcomes=False):
    df = df.copy()
    df.columns = df.columns.str.strip()
    df = df.rename(columns={c: 'PlayerId' for c in df.columns if c.lower() == 'playerid'})
    cols = ['PlayerId', 'Name', 'Service Time', 'QO']
    if outcomes:
        cols += ['Signing Team', 'AAV']
    df = df[cols].copy()
    df['PlayerId'] = normalize_id(df['PlayerId'])
    df['DecisionYear'] = year
    df['Service_Time_t'] = df['Service Time'].map(service_years)
    # Assumption: blank QO = no qualifying offer; unexpected strings remain missing.
    q = money(df['QO'])
    df['QO_t'] = np.where(df['QO'].isna() | df['QO'].astype('string').str.strip().eq('').fillna(False), 0, np.where(q.notna(), (q > 0).astype(float), np.nan))
    if outcomes:
        df['Signing Team'] = normalize_team(df['Signing Team'])
        df['Original_AAV'] = money(df['AAV'])
    return df


def build_candidates(fa_by_year, war_predictions_all, years):
    """All eligible player-years; collapse only decision-time feature records."""
    war = war_predictions_all[KEY + ['Name', 'Age_t', 'Position_t', 'WAR_t', 'Predicted_WAR_next']].copy()
    war['PlayerId'] = normalize_id(war['PlayerId'])
    assert war['PlayerId'].notna().all() and not war.duplicated(KEY).any(), 'Invalid WAR prediction keys'
    assert war['Predicted_WAR_next'].notna().all(), 'Missing WAR predictions'
    raw = pd.concat([standardize_fa(fa_by_year[y], y) for y in years], ignore_index=True)
    missing_ids = int(raw['PlayerId'].isna().sum())
    raw = raw.dropna(subset=['PlayerId'])
    raw = raw[KEY + ['Service_Time_t', 'QO_t']].drop_duplicates()
    # Same player-year with different available features must be reviewed, not silently averaged.
    conflict = raw.duplicated(KEY, keep=False)
    bad_keys = raw.loc[conflict, KEY].drop_duplicates().assign(Feature_Conflict=True)
    base = raw.drop_duplicates(KEY).merge(bad_keys, on=KEY, how='left')
    base['Feature_Conflict'] = base['Feature_Conflict'].eq(True)
    base.loc[base['Feature_Conflict'], ['Service_Time_t', 'QO_t']] = np.nan
    candidates = base.merge(war, on=KEY, how='inner', validate='one_to_one')
    candidates['TargetYear'] = candidates['DecisionYear'] + 1
    print(f'Years {list(years)}: missing FA ID rows={missing_ids}; eligible player-years={len(candidates)}; feature conflicts={candidates.Feature_Conflict.sum()}')
    return candidates.sort_values(KEY).reset_index(drop=True)


def build_aav_labels(candidates, fa_by_year, transactions, overrides=None):
    """Match the first recorded pre-opening MLB agreement to the FA contract amount.
    overrides: {(PlayerId, DecisionYear): (verified_aav_or_None, explanation_with_source)}.
    None is an explicitly reviewed exclusion, not zero salary.
    """
    overrides = overrides or {}
    years = sorted(candidates['DecisionYear'].unique())
    raw = pd.concat([standardize_fa(fa_by_year[y], y, outcomes=True) for y in years], ignore_index=True).dropna(subset=['PlayerId'])
    raw_groups = {k: g for k, g in raw.groupby(KEY)}
    tx_groups = {k: g for k, g in transactions.groupby(KEY)}
    empty_tx = transactions.iloc[:0]
    records = []
    for row in candidates.itertuples(index=False):
        key = (row.PlayerId, row.DecisionYear)
        year = row.DecisionYear
        tx = tx_groups.get(key, empty_tx)
        pre = tx[tx['Before_Opening']]
        mlb = pre[pre['MLB_Agreement']].sort_values('Date')
        selection = pre[pre['Selected_From_Minors']]
        fa = raw_groups[key]
        rec = dict(PlayerId=key[0], DecisionYear=year, SigningDate=pd.NaT, SigningTeam=pd.NA, TransactionDetails=pd.NA,
                   Original_AAV=np.nan, Cleaned_AAV=np.nan, Review_Status='', Review_Note='',
                   FA_Records=len(fa), Preseason_MLB_Records=len(mlb), Preseason_Minor_Records=int(pre['Minor_Agreement'].sum()),
                   Candidate_Amounts='; '.join(f'{t}: {a}' for t,a in zip(fa['Signing Team'],fa['Original_AAV'])))
        if mlb.empty:
            if not selection.empty:
                rec['Review_Status'] = 'Review_roster_selection'
                rec['Review_Note'] = 'Preseason contract selected from minors; agreement/type/annual value not established'
            else:
                rec['Review_Status'] = 'No_preseason_MLB_record'
                rec['Review_Note'] = 'No qualifying agreement found in export; not proof of no signing'
        else:
            first = mlb.iloc[0]
            same_day = mlb[mlb['Date'].eq(first['Date'])]
            rec.update(SigningDate=first['Date'], SigningTeam=first['Team'], TransactionDetails=first['Transaction Details'])
            matched = fa[fa['Signing Team'].eq(first['Team']).fillna(False)]
            amounts = sorted(matched.loc[matched['Original_AAV'].gt(0), 'Original_AAV'].dropna().unique())
            if len(amounts)==1:
                rec['Original_AAV'] = amounts[0]
            if len(same_day) > 1:
                rec['Review_Status'] = 'Review_multiple_first_agreements'
            elif not selection.empty and selection['Date'].min() <= first['Date']:
                rec['Review_Status'] = 'Review_prior_roster_selection'
            elif len(amounts) != 1:
                rec['Review_Status'] = 'Review_missing_or_multiple_AAV'
            elif amounts[0] < MIN_SALARY[year]:
                rec['Review_Status'] = 'Review_below_minimum'
            elif (mlb['Team'].eq(first['Team']).sum() > 1 or (len(matched) > 1 and pre.loc[pre['Minor_Agreement'], 'Team'].eq(first['Team']).any())):
                rec['Review_Status'] = 'Review_same_team_contracts'
            else:
                rec['Cleaned_AAV'] = amounts[0]
                rec['Review_Status'] = 'Matched_preseason_MLB'
                rec['Review_Note'] = 'Unique positive FA AAV matched to first recorded agreement by player-year-team; assumed source AAV is original annual value'
        if key in overrides:
            value, note = overrides[key]
            if not str(note).strip():
                raise ValueError(f'Manual override needs an explanation/source: {key}')
            if value is not None and (not np.isfinite(float(value)) or float(value) <= 0):
                raise ValueError(f'Invalid verified AAV: {key}')
            rec.update(Cleaned_AAV=np.nan if value is None else float(value), Review_Status='Manual_excluded' if value is None else 'Manual_verified', Review_Note=note)
        records.append(rec)
    labels = pd.DataFrame(records)
    result = candidates.merge(labels, on=KEY, how='left', validate='one_to_one')
    result['Eligible_AAV_Training'] = result['Cleaned_AAV'].gt(0) & ~result['Feature_Conflict']
    return result
