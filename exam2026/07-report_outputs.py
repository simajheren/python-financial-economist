"""Reproduce report-specific figures and supplementary audit after 01–06."""
from run_baseline import run_notebook
from utils import *
from pathlib import Path
import matplotlib.pyplot as plt
import json, sys, platform, hashlib, scipy, matplotlib, sklearn, statsmodels
P=Path('tables'); F=Path('figures')
ns=run_notebook('01-data.ipynb',{}); R=ns['returns_vw_12']; W=ns['returns_weekly_12']; rf=ns['rf']; first=ns['first_decision']; at=ns['w_bench_at']; months=ns['mcap_weights_12'].loc[first:].index[:-1]; q=months[months.month.isin([3,6,9,12])]; C=monthly_covs(W,months); k=6; cost=.001
fns={'Market-cap':at,'Equal weight':lambda t:pd.Series(1/12,index=R.columns),'Inverse vol':lambda t:inverse_vol_weights(C[t]),'ERC':lambda t:erc_weights(C[t]),'Min-var':lambda t:min_var_weights(C[t]),'Min-TE (k = 6)':lambda t:min_te_weights(C[t],at(t),k)}
res={name:backtest(f,R,q,cost,at(first)) for name,f in fns.items()}; bench=res['Market-cap']['net']; rows=[]; neg=[]
for name,r in res.items():
    z=r['net']-bench; s=np.sqrt(hac_cov(z)[0,0]/len(z))*12; m=z.mean()*12
    rows.append([name,m,m-1.96*s,m+1.96*s]);
    for t,w in r['held'].iterrows():
        rc=risk_contributions(w,C[t-1]); neg.append([name,str(t),int((rc<0).sum()),float(rc.min())])
pd.DataFrame(rows,columns=['strategy','mean active','lower95','upper95']).to_csv(P/'07_active_ci.csv',index=False)
neg=pd.DataFrame(neg,columns=['strategy','month','negative contributions','minimum RC']);neg.to_csv(P/'07_risk_contribution_audit.csv',index=False)
# Consistency checks across independent implementations, at reporting precision and beyond.
base=pd.read_csv(P/'03_comparison.csv',index_col=0); ext=pd.read_csv(P/'06_threshold.csv',index_col=0); dec=pd.read_csv(P/'06_decomposition.csv',index_col=0); over=pd.read_csv(P/'04_overview.csv',index_col=0); sims=pd.read_csv(P/'06_simulation_summary.csv'); checks=[]
def check(name,a,b,tol=1e-8):
    diff=float(np.max(np.abs(np.asarray(a)-np.asarray(b)))); assert diff<tol,(name,diff,tol); checks.append({'test':name,'max_abs_difference':diff,'tolerance':tol,'status':'PASS'})
check('Historical Min-TE mean',base.loc['Arithmetic mean (ann.)','Min-TE (k = 6)'],ext.loc['Quarterly','annual net mean']);check('Historical Min-TE TE',base.loc['Tracking error (ann.)','Min-TE (k = 6)'],ext.loc['Quarterly','TE']);
for truth in dec.index[:6]:
    check(f'{truth}: total utility loss',dec.loc[truth,'loss bps mean']/1e4,over.loc['Utility loss vs w* | '+truth,'Min-TE (k = 6)'])
    check(f'{truth}: five-year relative return',sims.loc[(sims.scenario==truth)&(sims.strategy=='Min-TE'),'rel_mean'].iloc[0],over.loc['5-year relative return | '+truth,'Min-TE (k = 6)'])
# Verify reproduced summary table across all original strategies.
check('Historical six-strategy return means',base.loc['Arithmetic mean (ann.)',list(res)],np.array([r['net'].mean()*12 for r in res.values()]))
# Report figures generated from exact unrounded original exports.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
def out(name): plt.tight_layout();plt.savefig(F/f'07_{name}.png',dpi=180,bbox_inches='tight');plt.close()
a=pd.read_csv(P/'03_today_allocations.csv',index_col=0); risk=a.iloc[:,2]; cost=a.iloc[:,-1]; x=np.arange(4); width=.36
plt.bar(x-width/2,(risk.iloc[0]-risk.iloc[1:])/(risk.iloc[0]-risk.iloc[-1])*100,width,label='BusEq risk-share reduction');plt.bar(x+width/2,cost.iloc[1:]/cost.iloc[-1]*100,width,label='Equilibrium utility cost');plt.xticks(x,['k = 6','k = 8','k = 10','Equal weight']);plt.ylabel('% of equal-weight effect');plt.legend(loc='upper left');out('economic_efficiency')
labels=['Min-TE (k = 6)','Shrunk MV (Bayes-Stein)','Long-only MV','Equal weight']; ss=['S1 equilibrium','S2 historical','S3 d = 8%']; fig,ax=plt.subplots(1,2,figsize=(10,4));
for i,t in enumerate(ss):
    y=np.arange(len(labels))+(i-1)*.18
    ax[0].scatter(over.loc['U(w) - U(w_b) | '+t,labels]*1e4,y,label=t);ax[1].scatter(over.loc['True IR | '+t,labels],y,label=t)
for i,a in enumerate(ax):a.axvline(0,color='gray',lw=.8);a.set_yticks(np.arange(len(labels)),['Min-TE','Shrunk MV','Sample MV','Equal weight'] if i==0 else ['']*4);a.invert_yaxis();a.set_xlabel('Annual CE vs benchmark (bp)' if i==0 else 'True information ratio')
ax[1].legend(fontsize=8,loc='best');out('simulation_utility_ir')
truth=['S1 equilibrium']+[f'S3 d = {d}%' for d in [2,4,6,8]];pen=[0,2,4,6,8];key='Min-TE (k = 6)';fig,ax=plt.subplots(1,2,figsize=(10,3.8));be=pd.read_csv(P/'04_breakeven.csv',index_col=0)
ax[0].plot(pen,[over.loc['U(w) - U(w_b) | '+t,key]*1e4 for t in truth],'o-');ax[0].axhline(0,color='gray',ls='--');ax[0].axvline(be.iloc[0,2],color='gray',ls=':');ax[0].set_ylabel('Annual utility vs benchmark (bp)');ax[1].plot(pen,[over.loc['True IR | '+t,key] for t in truth],'o-');ax[1].axhline(.3,color='gray',ls='--');ax[1].axvline(be.iloc[1,2],color='gray',ls=':');ax[1].set_ylabel('True information ratio');
for a in ax:a.set_xlabel('Annual BusEq penalty (pp)')
out('break_even')
# Optional supplementary performance scatter plots, using unrounded exports.
for rowx,rowy,name,xlab,ylab,mx,my in [('Vol (ann.)','Arithmetic mean (ann.)','return_vol','Annual volatility (%)','Annual arithmetic return (%)',100,100),('Tracking error (ann.)','Average capital ENC2','enc_te','Annual tracking error (%)','Mean capital ENC2',100,1)]:
    for name_s in base.columns:
        x=base.loc[rowx,name_s]*mx;y=base.loc[rowy,name_s]*my;plt.scatter(x,y);plt.annotate(name_s,(x,y),xytext=(4,4),textcoords='offset points',fontsize=8)
    plt.xlabel(xlab);plt.ylabel(ylab);out(name)
# Figure 5 timing diagram, generated instead of a manually drawn image.
fig,ax=plt.subplots(figsize=(9,2.4));ax.set_xlim(0,8);ax.set_ylim(0,3);ax.axis('off');ax.barh(1.7,5,left=.4,height=.55,label='Estimation: 260 complete weeks',color='#315a74');ax.barh(1.7,2.0,left=5.4,height=.55,color='#b5c8d8');ax.text(2.9,1.7,'Rolling estimation: 260 weeks',ha='center',va='center',color='white');ax.text(6.4,1.7,'Holding: 3 months',ha='center',va='center');ax.annotate('Decision at quarter-end\nEstimate covariance; set targets;\ncharge trading costs',xy=(5.4,1.4),xytext=(5.4,.15),ha='center',arrowprops=dict(arrowstyle='->'));ax.text(.4,2.2,'Information available at decision date',ha='left');ax.text(7.4,2.2,'Future returns',ha='right');out('timing')
# Data checksum manifest and audit.
with open('reproduction_checks.json','w') as f:json.dump({'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__,'statsmodels':statsmodels.__version__,'scikit-learn':sklearn.__version__,'data_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('data').glob('*')) if p.is_file()},'checks':checks,'negative_euler_rc_count':int(neg['negative contributions'].sum())},f,indent=2)
print('REPORT CHECKS PASSED',len(checks),'negative risk contributions',neg['negative contributions'].sum())
# Full distribution audit, not only mean performance or one tail percentile.
draws=pd.read_csv(P/'06_simulation_draws.csv')
metrics=['CE vs benchmark bps','relative 5y','relative drawdown','realized TE']
dist=draws.groupby(['scenario','strategy'],sort=False)[metrics].agg(['mean',lambda x:x.quantile(.05),'median',lambda x:x.quantile(.95)])
dist.columns=[' | '.join((m,{'<lambda_0>':'p05','<lambda_1>':'p95'}.get(stat,stat))) for m,stat in dist.columns];dist.to_csv(P/'07_full_path_distributions.csv')
for truth in ['S1 equilibrium','S2 historical','S3 d = 8%','S4','S5 surprise covariance']:
    for metric,scale,lab,stem in [('CE vs benchmark bps',1,'Annual certainty-equivalent utility vs benchmark (bp)','ce'),('relative drawdown',100,'Maximum five-year relative drawdown (%)','dd'),('realized TE',100,'Annualized realized tracking error (%)','te')]:
        g=draws[(draws.scenario==truth)&draws.strategy.isin(['Min-TE','Shrunk MV','Sample MV','EW'])]
        for name,h in g.groupby('strategy',sort=False):
            x=np.sort(h[metric].to_numpy()*scale);plt.plot(x,np.arange(1,len(x)+1)/len(x),label=name)
        plt.xlabel(lab);plt.ylabel('Empirical cumulative probability');plt.title(truth);plt.legend(fontsize=8);out(f'cdf_{truth.split()[0]}_{stem}')
print('FULL DISTRIBUTION EXPORTS PASSED')
