"""Exact two-slot optimizer. Predictions locked before joining observed outcomes."""
from pathlib import Path
from itertools import product
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('../results'); D=Path('../data');
models={'RF Premium':'RF_Premium_AAV','Ridge Premium':'Ridge_Premium_AAV','Linear baseline':'Baseline_AAV'}
budgets=[2.78,5,10,20]; keys=['ID_3B','ID_other']
p=pd.read_csv(R/'decision_candidates.csv',dtype={'PlayerId':str}); assert len(p)==116 and p.PlayerId.is_unique
fa=pd.read_excel(D/'25end_free_agent_data.xlsx',usecols=['playerid','Pos'],dtype={'playerid':str}).rename(columns={'playerid':'PlayerId'})
tx=pd.read_excel(D/'2026freeagent_transaction.xlsx.xlsx',usecols=['PlayerId','Pos','Transaction Details'],dtype={'PlayerId':str}); tx=tx[tx['Transaction Details'].str.contains('non-tender',case=False,na=False)]
pos=pd.concat([fa,tx[['PlayerId','Pos']]]); pos.PlayerId=pos.PlayerId.str.strip().str.replace(r'\.0$','',regex=True); pos=pos.dropna().groupby('PlayerId').Pos.agg('/'.join)
valid={'C','1B','2B','3B','SS','LF','CF','RF','OF','DH'}
p['Positions']=[set(s.strip().upper() for s in f'{q}/{pos.get(i, "")}'.split('/'))&valid for i,q in zip(p.PlayerId,p.Position_t)]
p['3B']=p.Positions.map(lambda s:'3B' in s);p['Other']=p.Positions.map(lambda s:bool(s&{'C','1B','DH'}))
rows=[]
for a,b in product(p[p['3B']].itertuples(index=False),p[p.Other].itertuples(index=False)):
    if a.PlayerId==b.PlayerId:continue
    rows.append(dict(ID_3B=a.PlayerId,ID_other=b.PlayerId,Player_3B=a.Name,Player_other=b.Name,Pred_WAR=a.Predicted_WAR_next+b.Predicted_WAR_next))
pairs=pd.DataFrame(rows); assert len(pairs)==1675
lookup=p.set_index('PlayerId'); ref=pairs[(pairs.ID_3B=='18795')&(pairs.ID_other=='18848')].iloc[0]; selections=[]; fronts=[]; refs=[]; stress=[]; rankrows=[]; objectives=[]; paircosts=[]
for model,col in models.items():
    q=pairs.copy(); q['Pred_AAV_M']=(q.ID_3B.map(lookup[col])+q.ID_other.map(lookup[col]))/1e6; q['Efficiency']=q.Pred_WAR/q.Pred_AAV_M; q['Model']=model; paircosts.append(q)
    r=q[(q.ID_3B==ref.ID_3B)&(q.ID_other==ref.ID_other)].iloc[0]
    minref=q[q.Pred_WAR>=r.Pred_WAR].sort_values(['Pred_AAV_M','Pred_WAR',*keys],ascending=[True,False,True,True]).iloc[0]
    ordered=q.sort_values(['Pred_AAV_M','Pred_WAR',*keys],ascending=[True,False,True,True]).drop_duplicates('Pred_AAV_M'); front=ordered[ordered.Pred_WAR>ordered.Pred_WAR.cummax().shift(fill_value=-np.inf)]; fronts.append(front)
    refs.append(dict(Model=model,Reference_Pred_WAR=r.Pred_WAR,Reference_Pred_AAV_M=r.Pred_AAV_M,Min_Pair_AAV_M=q.Pred_AAV_M.min(),Min_Cost_3B=minref.Player_3B,Min_Cost_Other=minref.Player_other,Min_Cost_WAR=minref.Pred_WAR,Min_Cost_AAV_M=minref.Pred_AAV_M,Frontier_N=len(front)))
    for B in budgets:
        pool=q[q.Pred_AAV_M<=B]; row=dict(Model=model,Budget_M=B,Feasible_N=len(pool),Status='Infeasible' if pool.empty else 'Optimal');
        if not pool.empty: row.update(pool.sort_values(['Pred_WAR','Pred_AAV_M',*keys],ascending=[False,True,True,True]).iloc[0].to_dict())
        selections.append(row)
        for label,sub,sort,asc in [('Max WAR',pool,['Pred_WAR','Pred_AAV_M'],[False,True]),('Min cost at reference WAR',pool[pool.Pred_WAR>=r.Pred_WAR],['Pred_AAV_M','Pred_WAR'],[True,False]),('Max efficiency',pool,['Efficiency','Pred_WAR','Pred_AAV_M'],[False,False,True])]:
            ob=dict(Model=model,Budget_M=B,Objective=label,Feasible_N=len(sub),Status='Infeasible' if sub.empty else 'Optimal')
            if not sub.empty: ob.update(sub.sort_values(sort+keys,ascending=asc+[True,True]).iloc[0].to_dict())
            objectives.append(ob)
        for label,metric,asc in [('Highest WAR','Predicted_WAR_next',False),('Lowest AAV',col,True),('WAR per dollar','Eff',False)]:
            pr=p.assign(Eff=p.Predicted_WAR_next/(p[col]/1e6)).sort_values([metric,'PlayerId'],ascending=[asc,True]); rank=dict(zip(pr.PlayerId,range(len(pr)))); rr=dict(Model=model,Budget_M=B,Strategy=label,Status='Infeasible' if pool.empty else 'Feasible')
            if not pool.empty:
                a=pool.ID_3B.map(rank); b=pool.ID_other.map(rank); best=pool.assign(Rank1=np.minimum(a,b),Rank2=np.maximum(a,b)).sort_values(['Rank1','Rank2',*keys]).iloc[0];rr.update(best.to_dict());assert best.Pred_WAR<=row['Pred_WAR']+1e-10
            rankrows.append(rr)
        for f in [.8,1,1.2]:
            # Price shocks are sensitivity scenarios; maintain annual minimum floor per player.
            shocked=lookup[col].mul(f).clip(lower=780000); cost=(q.ID_3B.map(shocked)+q.ID_other.map(shocked))/1e6; feasible=q[cost<=B]
            stress.append(dict(Model=model,Budget_M=B,Multiplier=f,Feasible_N=len(feasible),Max_Pred_WAR=feasible.Pred_WAR.max()))
# All choices locked. Now attach actual outcomes and audit observable labels only.
a=pd.read_csv(R/'aav_test_predictions.csv',dtype={'PlayerId':str}); a.loc[~a.Eligible_AAV_Training,'Actual_AAV']=np.nan
w=pd.read_csv(R/'war_actual.csv',dtype={'PlayerId':str}); actual=a[['PlayerId','Actual_AAV']].merge(w,on='PlayerId',validate='one_to_one').set_index('PlayerId');assert actual.Actual_AAV.notna().sum()==50
allpairs=pd.concat(paircosts,ignore_index=True); audit=[]
for model,q in allpairs.groupby('Model',sort=False):
    c=(q.ID_3B.map(actual.Actual_AAV)+q.ID_other.map(actual.Actual_AAV))/1e6; known=c.notna(); assert known.sum()==298
    for B in budgets:
        pred=q.Pred_AAV_M<=B; obs=c<=B
        audit.append(dict(Model=model,Budget_M=B,All_N=len(q),Known_N=known.sum(),Pred_Feasible_N=pred.sum(),Known_Actual_Feasible_N=(known&obs).sum(),True_Feasible=(known&obs&pred).sum(),False_Infeasible=(known&obs&~pred).sum(),False_Feasible=(known&~obs&pred).sum(),True_Infeasible=(known&~obs&~pred).sum(),Unknown_Pred_Feasible=(~known&pred).sum()))
def attach(rows):
    df=pd.DataFrame(rows); a=df.ID_3B.map(actual.Actual_AAV)/1e6; b=df.ID_other.map(actual.Actual_AAV)/1e6;df['Actual_AAV_M']=a+b;df['Known_AAV_Subtotal_M']=pd.concat([a,b],axis=1).sum(axis=1,min_count=1);df['Known_AAV_N']=a.notna().astype(int)+b.notna().astype(int);df['Actual_WAR']=df.ID_3B.map(actual.WAR_2026_actual)+df.ID_other.map(actual.WAR_2026_actual);df['Observed_Status']=np.select([df.Status=='Infeasible',df.Known_AAV_Subtotal_M>df.Budget_M,df.Actual_AAV_M<=df.Budget_M],['Not applicable','Over budget','Within budget'],default='Unknown');return df
sel=attach(selections); au=pd.DataFrame(audit);refdf=pd.DataFrame(refs);refdf['Reference_Actual_WAR']=actual.loc[[ref.ID_3B,ref.ID_other],'WAR_2026_actual'].sum();refdf['Reference_Actual_AAV_M']=actual.loc[[ref.ID_3B,ref.ID_other],'Actual_AAV'].sum(min_count=2)/1e6
for name,df in [('max_war_selections',sel),('feasibility_by_budget',au),('cost_stress_scenarios',pd.DataFrame(stress)),('rank_comparison',attach(rankrows)),('objective_results',attach(objectives)),('pareto_frontiers',pd.concat(fronts)),('reference_comparison',refdf),('all_pair_predictions',allpairs)]:df.to_csv(R/f'{name}.csv',index=False)
p.assign(Positions=p.Positions.map(lambda x:'/'.join(sorted(x)))).to_csv(R/'position_eligibility.csv',index=False)
fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained'); colors=['#1c5272','#b8763d','#76838c']
for (model,g),color in zip(au.groupby('Model',sort=False),colors):
    axs[0].plot(g.Budget_M,g.False_Infeasible,'o-',label=model,color=color);axs[1].plot(g.Budget_M,g.False_Feasible,'o-',label=model,color=color)
for ax,title in zip(axs,['Affordable pairs excluded','Over-budget pairs admitted']):ax.set(title=title,xlabel='Budget ($M)',ylabel='Assignments',xticks=budgets);ax.grid(alpha=.2)
axs[0].legend(fontsize=8);fig.savefig(R/'feasibility.png',dpi=180);plt.close(fig)
print(sel.to_string(index=False));print(au.to_string(index=False));print(refdf.to_string(index=False))
