"""Build by-Opening-Day MLB contract AAV labels and decision-time AAV features.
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
        cols += ['Signing Team', 'AAV', 'Years']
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
        df['ContractYears'] = pd.to_numeric(df['Years'], errors='coerce')
    return df


def load_non_tender_candidates(data_dir, year):
    """Read release-time information, not future performance or contract outcomes."""
    cols = ['Date', 'PlayerId', 'Service Time', 'Transaction Details']
    tx = pd.read_excel(transaction_file(data_dir, year+1), sheet_name='All Transactions', usecols=cols,
                       dtype={'PlayerId':'string', 'Service Time':str})
    tx['PlayerId'] = normalize_id(tx['PlayerId'])
    tx['Date'] = pd.to_datetime(tx['Date'], errors='coerce')
    nt = tx.loc[tx['Transaction Details'].astype('string').str.strip().str.casefold().eq('non-tendered').fillna(False)
                & tx['Date'].ge(pd.Timestamp(f'{year}-10-01')) & tx['Date'].le(pd.Timestamp(OPENING_DAY[year]))].copy()
    nt = nt.dropna(subset=['PlayerId']).sort_values('Date')
    nt['DecisionYear'] = year
    nt['Service_Time_t'] = nt['Service Time'].map(service_years)
    nt['QO_t'] = 0.0  # non-tender, not a qualifying-offer free agency event
    return nt[KEY + ['Date','Service_Time_t','QO_t']].drop_duplicates().rename(columns={'Date':'NonTenderDate'})


def build_candidates(fa_by_year, war_predictions_all, years, non_tender_events=None):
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
    base['Candidate_Source'] = 'FA_Tracker'
    base['NonTenderDate'] = pd.NaT
    if non_tender_events is not None:
        nt = non_tender_events.loc[non_tender_events.DecisionYear.isin(years)].copy()
        nt['PlayerId'] = normalize_id(nt['PlayerId'])
        nt = nt.dropna(subset=['PlayerId'])
        nt_features = nt[KEY + ['Service_Time_t','QO_t']].drop_duplicates()
        nt_conflicts = nt_features.loc[nt_features.duplicated(KEY,keep=False),KEY].drop_duplicates().assign(Feature_Conflict=True)
        nt_base = nt_features.drop_duplicates(KEY).merge(nt_conflicts,on=KEY,how='left')
        nt_base['Feature_Conflict'] = nt_base.Feature_Conflict.eq(True)
        nt_base.loc[nt_base.Feature_Conflict,['Service_Time_t','QO_t']] = np.nan
        nt_base = nt_base.merge(nt.groupby(KEY,as_index=False).NonTenderDate.min(),on=KEY,validate='one_to_one')
        nt_base['Candidate_Source'] = 'NonTender_supplement'
        base = base.drop(columns='NonTenderDate').merge(nt_base[KEY+['NonTenderDate']],on=KEY,how='left',validate='one_to_one')
        base.loc[base.NonTenderDate.notna(),'Candidate_Source'] = 'FA_Tracker_and_NonTender'
        extra = nt_base.merge(base[KEY],on=KEY,how='left',indicator=True)
        extra = extra.loc[extra._merge.eq('left_only')].drop(columns='_merge')
        base = pd.concat([base,extra],ignore_index=True)
    candidates = base.merge(war, on=KEY, how='inner', validate='one_to_one')
    candidates['TargetYear'] = candidates['DecisionYear'] + 1
    print(f'Years {list(years)}: missing FA ID rows={missing_ids}; eligible player-years={len(candidates)}; feature conflicts={candidates.Feature_Conflict.sum()}')
    return candidates.sort_values(KEY).reset_index(drop=True)


def build_aav_labels(candidates, fa_by_year, transactions, overrides=None):
    """First recorded MLB agreement or documented minor-to-MLB conversion by Opening Day (inclusive).
    Direct agreement amounts are tracker proxies unless independently verified. For a roster
    conversion, require a prior minor agreement with the same team plus a unique, plausible
    annual amount. Irregular one-year dollar amounts are flagged, not annualized by guessing.
    Missing records are unresolved, not proof of no signing. Overrides need a source note.
    """
    overrides = overrides or {}
    years = sorted(candidates['DecisionYear'].unique())
    raw = pd.concat([standardize_fa(fa_by_year[y], y, outcomes=True) for y in years], ignore_index=True).dropna(subset=['PlayerId'])
    raw_groups = {k: g for k, g in raw.groupby(KEY)}
    tx_groups = {k: g for k, g in transactions.groupby(KEY)}
    empty_tx = transactions.iloc[:0]
    records = []
    for row in candidates.itertuples(index=False):
        key = (str(row.PlayerId), int(row.DecisionYear)); year = key[1]
        tx = tx_groups.get(key, empty_tx)
        pre = tx[tx['Before_Opening']].sort_values('Date')
        mlb = pre[pre['MLB_Agreement']]
        minor = pre[pre['Minor_Agreement']]
        selections = pre[pre['Selected_From_Minors']]
        # A roster selection alone may concern a player already under team control.
        valid_selections = selections[selections.apply(lambda x: bool(((minor['Team']==x['Team']) & (minor['Date']<=x['Date'])).fillna(False).any()), axis=1).astype(bool)] if len(selections) else selections
        events = pd.concat([mlb, valid_selections]).sort_values('Date').drop_duplicates(['Date','Team','Transaction Details'])
        fa = raw_groups.get(key, raw.iloc[:0])
        rec = dict(PlayerId=key[0], DecisionYear=year, SigningDate=pd.NaT, SigningTeam=pd.NA, TransactionDetails=pd.NA,
                   Original_AAV=np.nan, Cleaned_AAV=np.nan, Review_Status='', Review_Note='',
                   FA_Records=len(fa), Preseason_MLB_Records=len(mlb), Preseason_Minor_Records=len(minor),
                   Candidate_Amounts='; '.join(f'{t}: {a}' for t,a in zip(fa['Signing Team'],fa['Original_AAV'])))
        if events.empty:
            rec['Review_Status'] = 'Review_roster_selection' if len(selections) else 'No_preseason_MLB_record'
            rec['Review_Note'] = 'No qualifying dated event in available export; not proof of no signing'
        else:
            first = events.iloc[0]; is_selection = bool(first['Selected_From_Minors'])
            same_day = events[events['Date'].eq(first['Date'])]
            rec.update(SigningDate=first['Date'], SigningTeam=first['Team'], TransactionDetails=first['Transaction Details'])
            matched = fa[fa['Signing Team'].eq(first['Team']).fillna(False)]
            positive = matched[matched['Original_AAV'].gt(0)]
            amounts = sorted(positive['Original_AAV'].dropna().unique())
            if len(amounts)==1: rec['Original_AAV'] = amounts[0]
            earlier_unknown = selections[~selections.index.isin(valid_selections.index)]
            if same_day['Team'].nunique() > 1:
                rec['Review_Status'] = 'Review_multiple_first_agreements'
            elif not earlier_unknown.empty and earlier_unknown['Date'].min() <= first['Date']:
                rec['Review_Status'] = 'Review_prior_roster_selection'
            elif len(amounts)!=1:
                rec['Review_Status'] = 'Review_missing_or_multiple_AAV'
            elif amounts[0] < MIN_SALARY[year]:
                rec['Review_Status'] = 'Review_below_minimum'
            elif (len(events[events['Team'].eq(first['Team'])]) > 1
                  or len(positive[['Original_AAV','ContractYears']].drop_duplicates()) > 1
                  or (not is_selection and len(matched[['Original_AAV','ContractYears']].drop_duplicates()) > 1
                      and minor['Team'].eq(first['Team']).any())):
                rec['Review_Status'] = 'Review_same_team_contracts'
            elif is_selection and (positive['ContractYears'].isna().any() or not positive['ContractYears'].eq(1).all() or not np.isclose(amounts[0] % 1000, 0)):
                rec['Review_Status'] = 'Review_selection_annual_rate'
                rec['Review_Note'] = 'Selection verified; irregular/ambiguous amount may be prorated; annual rate not established'
            else:
                rec['Cleaned_AAV'] = amounts[0]
                rec['Review_Status'] = 'Matched_roster_selection_proxy' if is_selection else 'Matched_preseason_MLB'
                rec['Review_Note'] = 'Unique tracker amount matched by player-year-team; annual-value proxy, not independently verified original terms'
        if key in overrides:
            value, note = overrides[key]
            if not str(note).strip(): raise ValueError(f'Manual override needs source: {key}')
            if value is not None:
                if not np.isfinite(float(value)) or float(value) < MIN_SALARY[year]: raise ValueError(f'Invalid annual AAV: {key}')
                if pd.isna(rec['SigningDate']): raise ValueError(f'Positive override needs a qualifying dated event: {key}')
            rec.update(Cleaned_AAV=np.nan if value is None else float(value), Review_Status='Manual_excluded' if value is None else 'Manual_verified', Review_Note=note)
        records.append(rec)
    result = candidates.merge(pd.DataFrame(records), on=KEY, how='left', validate='one_to_one')
    result['Eligible_AAV_Training'] = result['Cleaned_AAV'].gt(0) & ~result['Feature_Conflict']
    return result


def supplement_transactions(transactions, events):
    """events: (decision year, player ID, date, team, transaction description).
    Only add independently documented missing events, never infer dates from AAV."""
    additions=[]
    for year,pid,date,team,detail in events:
        additions.append(classify_transactions(pd.DataFrame({'Date':[date], 'Team':[team], 'PlayerId':[pid], 'Transaction Details':[detail]}),year))
    return pd.concat([transactions,*additions],ignore_index=True).drop_duplicates().sort_values('Date').reset_index(drop=True)
