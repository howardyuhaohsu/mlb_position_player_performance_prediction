"""Retrospective Cardinals acquisition with observed annual contract values.

Run after decision_final.py. No model is retrained. Observed contract prices
proxy for simultaneous available quotes; this is not a prospective backtest.
All comparisons use the same complete-price candidate pool. Actual WAR is
attached after forecast-based choices are locked; the oracle uses it explicitly.
"""
from pathlib import Path
from itertools import product
import argparse
import pandas as pd
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parent.parent / 'results')
    parser.add_argument('--budgets', nargs='+', type=float, default=[2.78, 5, 10, 20], help='Budgets in USD millions')
    args = parser.parse_args()
    if not all(np.isfinite(b) and b > 0 for b in args.budgets):
        parser.error('Budgets must be positive finite amounts.')
    R = args.results
    out = R / 'known_cost'
    out.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(R / 'position_eligibility.csv', dtype={'PlayerId': str})
    a = pd.read_csv(R / 'aav_test_predictions.csv', dtype={'PlayerId': str})
    assert p.PlayerId.is_unique and a.PlayerId.is_unique
    # Use the same usable-contract label rule as decision_final.py.
    a = a.loc[a.Eligible_AAV_Training.eq(True) & a.Actual_AAV.notna(), ['PlayerId', 'Actual_AAV', 'Review_Status']]
    p = p.merge(a, on='PlayerId', how='inner', validate='one_to_one')
    assert len(p) > 0 and (p.Actual_AAV > 0).all() and np.isfinite(p.Actual_AAV).all()
    p['Actual_AAV_M'] = p.Actual_AAV / 1e6
    p['WAR_per_M'] = p.Predicted_WAR_next / p.Actual_AAV_M
    p = p.sort_values(['WAR_per_M', 'Predicted_WAR_next', 'Actual_AAV_M', 'PlayerId'], ascending=[False, False, True, True])
    p[['PlayerId','Name','Positions','3B','Other','Predicted_WAR_next','Actual_AAV_M','WAR_per_M','Review_Status']].to_csv(out/'player_value_ranking.csv', index=False)
    lookup = p.set_index('PlayerId')
    keys = ['ID_3B','ID_other']
    pairs = pd.DataFrame([
        {'ID_3B':i,'ID_other':j,'Player_3B':lookup.at[i,'Name'],'Player_other':lookup.at[j,'Name'],
         'Pred_WAR':lookup.at[i,'Predicted_WAR_next']+lookup.at[j,'Predicted_WAR_next'],
         'Actual_AAV_M':lookup.at[i,'Actual_AAV_M']+lookup.at[j,'Actual_AAV_M']}
        for i,j in product(p.loc[p['3B'].eq(True),'PlayerId'],p.loc[p.Other.eq(True),'PlayerId']) if i!=j])
    if pairs.empty:
        raise ValueError('No distinct roster-eligible pair with known prices.')
    pairs['Efficiency'] = pairs.Pred_WAR / pairs.Actual_AAV_M
    rows = []
    # Forecast-based choices do not access actual WAR.
    models = {'Known AAV':'Actual_AAV_M','RF Premium':'RF_Premium_AAV','Ridge Premium':'Ridge_Premium_AAV','Linear baseline':'Baseline_AAV'}
    for label,col in models.items():
        q=pairs.copy()
        q['Decision_AAV_M'] = q.Actual_AAV_M if label=='Known AAV' else (q.ID_3B.map(lookup[col])+q.ID_other.map(lookup[col]))/1e6
        for B in args.budgets:
            pool=q[q.Decision_AAV_M <= B]
            row={'Scenario':label,'Objective':'Max predicted WAR','Budget_M':B,'Feasible_N':len(pool),'Status':'Infeasible' if pool.empty else 'Optimal'}
            if not pool.empty:
                row.update(pool.sort_values(['Pred_WAR','Decision_AAV_M',*keys],ascending=[False,True,True,True]).iloc[0].to_dict())
            rows.append(row)
            if label=='Known AAV':
                row={'Scenario':label,'Objective':'Max predicted WAR per $M','Budget_M':B,'Feasible_N':len(pool),'Status':'Infeasible' if pool.empty else 'Optimal'}
                if not pool.empty:
                    row.update(pool.sort_values(['Efficiency','Pred_WAR','Decision_AAV_M',*keys],ascending=[False,False,True,True,True]).iloc[0].to_dict())
                rows.append(row)
    # Outcomes are used only now for evaluation and hindsight oracle.
    w=pd.read_csv(R/'war_actual.csv',dtype={'PlayerId':str}).set_index('PlayerId').WAR_2026_actual
    assert w.index.is_unique and p.PlayerId.isin(w.index).all() and w.loc[p.PlayerId].notna().all()
    pairs['Actual_WAR']=pairs.ID_3B.map(w)+pairs.ID_other.map(w)
    for B in args.budgets:
        pool=pairs[pairs.Actual_AAV_M<=B]
        row={'Scenario':'Perfect information oracle','Objective':'Max actual WAR','Budget_M':B,'Feasible_N':len(pool),'Status':'Infeasible' if pool.empty else 'Optimal'}
        if not pool.empty:
            row.update(pool.sort_values(['Actual_WAR','Actual_AAV_M',*keys],ascending=[False,True,True,True]).iloc[0].to_dict())
            row['Decision_AAV_M']=row['Actual_AAV_M']
        rows.append(row)
    s=pd.DataFrame(rows)
    s['Actual_WAR']=s.ID_3B.map(w)+s.ID_other.map(w)
    s['Observed_price_feasible']=np.where(s.Status.eq('Infeasible'),'Not applicable',np.where(s.Actual_AAV_M<=s.Budget_M,'Yes','No'))
    oracle=s[s.Scenario.eq('Perfect information oracle')].set_index('Budget_M').Actual_WAR
    # Regret is meaningful only for observed-price-feasible selections.
    s['WAR_regret']= (s.Budget_M.map(oracle)-s.Actual_WAR).where(s.Observed_price_feasible.eq('Yes'))
    s.to_csv(out/'scenario_comparison.csv',index=False)
    s[s.Scenario.eq('Known AAV')].to_csv(out/'known_cost_selections.csv',index=False)
    pairs.to_csv(out/'known_cost_pairs.csv',index=False)
    print(f'Known AAV players: {len(p)}; eligible 3B: {p["3B"].sum()}; eligible C/1B/DH: {p.Other.sum()}; distinct assignments: {len(pairs)}')
    print(s[['Scenario','Objective','Budget_M','Feasible_N','Player_3B','Player_other','Pred_WAR','Decision_AAV_M','Actual_AAV_M','Actual_WAR','Observed_price_feasible','WAR_regret']].round(4).to_string(index=False))
    print('\nTop eligible players by predicted WAR per $M:')
    print(p[p['3B']|p.Other][['Name','Positions','Predicted_WAR_next','Actual_AAV_M','WAR_per_M']].head(10).round(4).to_string(index=False))
    print(f'\nResults written to {out}')

if __name__=='__main__':
    main()
