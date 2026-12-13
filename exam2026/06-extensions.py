"""Extensions to the exam: run from exam2026 after installing numpy, pandas, scipy,
matplotlib and scikit-learn. Uses the pinned local data and original utility functions.
All return/volatility quantities are decimals unless columns explicitly specify bps.
"""
from run_baseline import run_notebook
from utils import *
from pathlib import Path
from sklearn.covariance import LedoitWolf
import matplotlib.pyplot as plt
import json
from scipy.optimize import minimize
ns=run_notebook('01-data.ipynb',{})
R=ns['returns_vw_12']; W=ns['returns_weekly_12']; rf=ns['rf']; weights=ns['mcap_weights_12']; wb_at=ns['w_bench_at']; delta=ns['DELTA']; first=ns['first_decision']; k=6; cost=.001
months=weights.loc[first:].index[:-1]; q=months[months.month.isin([3,6,9,12])]; now=months[-1]; wb=wb_at(now).to_numpy(); cols=R.columns; n=len(cols); j=cols.get_loc('BusEq'); ew=np.ones(n)/n
T=Path('tables'); F=Path('figures'); T.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
def save(x,name): x.to_csv(T/f'06_{name}.csv'); print(name, x.to_string(),flush=True)
def fig(name): plt.tight_layout(); plt.savefig(F/f'06_{name}.png',dpi=180,bbox_inches='tight'); plt.close()
def ce(w,mu,S): return w@mu-delta/2*w@S@w
def te(w,b,S): return np.sqrt(max((w-b)@S@(w-b),0))
def enc2(w): return 1/(w@w)
def window(t): return W.iloc[W.index.end_time.searchsorted(t.end_time,side='right')-260:W.index.end_time.searchsorted(t.end_time,side='right')].to_numpy()
def fit(x,method):
    if method=='EWMA104': return ewma_cov(x,104)
    if method=='EWMA52': return ewma_cov(x,52)
    if method=='Equal probability': return ewma_cov(x,np.inf)
    if method=='Ledoit-Wolf': return LedoitWolf().fit(x).covariance_*52
    if method=='One-PC + diagonal':
        s=ewma_cov(x,np.inf); l,v=np.linalg.eigh(s); f=l[-1]*np.outer(v[:,-1],v[:,-1]); return f+np.diag(np.maximum(np.diag(s-f),1e-10))
methods=['EWMA104','EWMA52','Equal probability','Ledoit-Wolf','One-PC + diagonal']
C={t:fit(window(t),'EWMA104') for t in months}; S=C[now]; S0=W.cov().to_numpy()*52; mu0=delta*S0@wb
# HAC confidence intervals, marginal not simultaneous
x=R.to_numpy(); means=x.mean(0)*12; se=np.sqrt(np.diag(hac_cov(x,6))/len(x))*12
ci=pd.DataFrame({'mean':means,'HAC SE':se,'lower95':means-1.96*se,'upper95':means+1.96*se},index=cols); save(ci,'mean_ci')
diff=R['BusEq']-R['Telcm']; ds=np.sqrt(hac_cov(diff,6)[0,0]/len(diff))*12
save(pd.DataFrame({'mean':[diff.mean()*12],'lower95':[diff.mean()*12-1.96*ds],'upper95':[diff.mean()*12+1.96*ds]},index=['BusEq minus Telcm']),'mean_diff')
# PCA on covariance (not correlation); portfolio factor variance shares are nonnegative.
def pc(w,S):
    l,v=np.linalg.eigh(S); z=l*(v.T@w)**2; p=z/z.sum(); return [l[-1]/l.sum(),p[-1],1/(p@p)]
rows=[]
for t,s in C.items():
    b=wb_at(t).to_numpy(); a=min_te_weights(s,b,k)
    for name,w in [('Market-cap',b),('Min-TE',a),('Equal weight',ew)]: rows.append([str(t),name,enc2(w),*pc(w,s)])
pca=pd.DataFrame(rows,columns=['date','strategy','capital ENC2','PC1 covariance trace share','PC1 portfolio variance share','PC ENC2']); save(pca[pca.date==str(now)].set_index('strategy').drop(columns='date'),'pca_today'); pca.to_csv(T/'06_pca_history.csv',index=False)
for name,g in pca.groupby('strategy'):
    plt.plot(pd.to_datetime(g.date),g['PC1 portfolio variance share']*100,label=name)
plt.ylabel('First PC share of portfolio variance (%)'); plt.legend(); fig('pca_history')
# Absolute-risk frontier, minimum variance under same diversification constraints
cons=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(n)},{'type':'ineq','fun':lambda w:1/k-w@w,'jac':lambda w:-2*w}]
def solve(obj,jac,start,extra=()):
    res=minimize(obj,start,jac=jac,bounds=[(0,1)]*n,constraints=cons+list(extra),method='SLSQP',options={'ftol':1e-12,'maxiter':1000})
    if not res.success: raise RuntimeError(res.message)
    w=res.x; assert abs(w.sum()-1)<1e-7 and w.min()>-1e-7 and enc2(w)>=k-1e-6
    return w
base=min_te_weights(S,wb,k); mv=solve(lambda w:w@S@w,lambda w:2*S@w,ew); minvol=np.sqrt(mv@S@mv); maxvol=np.sqrt(base@S@base)
front=[]
for cap in np.linspace(minvol+1e-6,maxvol,7):
    a=solve(lambda w:(w-wb)@S@(w-wb),lambda w:2*S@(w-wb),mv,[{'type':'ineq','fun':lambda w:cap**2-w@S@w,'jac':lambda w:-2*S@w}]); assert np.sqrt(a@S@a)<=cap+1e-6
    front.append([cap,np.sqrt(a@S@a),te(a,wb,S),enc2(a),a[j],(a-wb)@(delta*S@wb),delta/2*te(a,wb,S)**2*1e4])
front=pd.DataFrame(front,columns=['cap','vol','TE','ENC2','BusEq','expected active','CE cost bps']); save(front,'vol_frontier')
plt.plot(front.vol*100,front.TE*100,'o-'); plt.xlabel('Estimated annual volatility (%)'); plt.ylabel('Minimum annual tracking error (%)'); fig('vol_frontier')
# Calendar / threshold backtests: quarterly scheduled decisions plus monthly breach checks.
def fn(t): return pd.Series(min_te_weights(C[t],wb_at(t).to_numpy(),k),index=cols)
start=wb_at(first); bm=backtest(wb_at,R,q,cost,start); qt=backtest(fn,R,q,cost,start); mt=backtest(fn,R,months,cost,start)
def threshold():
    w=start.copy(); dates=[]; gross={}; net={}; held={}; trades={}; target={}
    for t in R.loc[first+1:].index:
        d=t-1; trade=0.
        if d in q or enc2(w.to_numpy())<k-1e-9:
            a=fn(d); trade=(a-w).abs().sum(); w=a; dates.append(d); target[d]=a.copy()
        held[t]=w.copy(); gross[t]=float(w@R.loc[t]); net[t]=gross[t]-cost*trade; trades[t]=trade
        w=w*(1+R.loc[t])/(1+gross[t])
    return dict(gross=pd.Series(gross),net=pd.Series(net),held=pd.DataFrame(held).T,turnover=pd.Series(trades),target=pd.DataFrame(target).T)
th=threshold(); res={'Quarterly':qt,'Monthly':mt,'Quarterly + breach':th}
def metrics(r,b):
    a=r['net']; z=a-b['net']; h=enc(r['held'],2); rel=(1+a).cumprod()/(1+b['net']).cumprod(); return [a.mean()*12,a.std()*np.sqrt(12),z.std()*np.sqrt(12),r['turnover'].mean()*12,h.min(),(h<k-1e-7).sum(),len(r['target']), (rel/rel.cummax().clip(lower=1)-1).min()]
fr=pd.DataFrame({name:metrics(r,bm) for name,r in res.items()},index=['annual net mean','vol','TE','turnover','minimum ENC2','months below floor','decisions','relative drawdown']).T; save(fr,'threshold')
assert fr.loc['Quarterly + breach','months below floor']==0
for name,r in res.items(): plt.plot(r['held'].index.to_timestamp(),enc(r['held'],2),label=name,alpha=.8)
plt.axhline(6,color='black',linestyle='--');plt.xlim(pd.Timestamp('1998-01-01'),pd.Timestamp('2026-09-30'));plt.ylabel('Beginning-month ENC2');plt.legend();fig('threshold')
# Binding regime known before holding month
bind=pd.Series({t:enc2(wb_at(t).to_numpy())<k for t in q}); mask=pd.Series([bind.loc[q[q<=t-1][-1]] for t in qt['net'].index],index=qt['net'].index)
rows=[]
for name,m in [('Binding',mask),('Non-binding',~mask)]:
    a=qt['net'][m]; b=bm['net'][m]; z=a-b
    rows.append([name,len(a),z.mean()*12,z.std()*np.sqrt(12),a.std()*np.sqrt(12),b.std()*np.sqrt(12),cvar_hist(a),cvar_hist(b)])
save(pd.DataFrame(rows,columns=['regime','months','annual active','annual TE','MinTE vol','benchmark vol','MinTE CVaR loss','benchmark CVaR loss']).set_index('regime'),'conditional')
# Paired stationary bootstrap of realized net returns and RF (not a reoptimized backtest).
def stat(a,b,f):
    e=a-f; g=b-f; tail=lambda v:-np.mean(v[v<=np.quantile(v,.05)])
    return np.array([(a-b).mean()*12,(e.mean()/e.std(ddof=1)-g.mean()/g.std(ddof=1))*np.sqrt(12),(a.std(ddof=1)-b.std(ddof=1))*np.sqrt(12),tail(a)-tail(b),12*((e.mean()-g.mean())-delta/2*(e.var(ddof=1)-g.var(ddof=1)))])
a=qt['net'].to_numpy(); b=bm['net'].to_numpy(); f=rf.loc[qt['net'].index].to_numpy(); rr=np.random.default_rng(20261212); rows=[]
for L in [3,6,12,24]:
    draws=np.array([stat(a[ix],b[ix],f[ix]) for ix in (stationary_bootstrap_indices(len(a),len(a),L,rr) for _ in range(3000))]);
    for i,name in enumerate(['active return','Sharpe difference','vol difference','CVaR loss difference','CE difference']): rows.append([L,name,stat(a,b,f)[i],*np.quantile(draws[:,i],[.025,.975])])
save(pd.DataFrame(rows,columns=['block months','metric','estimate','lower95','upper95']).set_index(['block months','metric']),'historical_bootstrap')
# Alternative covariance estimators: compare under common reference covariance and historical benchmark.
rows=[]
for method in methods:
    cs={t:fit(window(t),method) for t in q}; ss=fit(window(now),method); w=min_te_weights(ss,wb,k); r=backtest(lambda t:pd.Series(min_te_weights(cs[t],wb_at(t).to_numpy(),k),index=cols),R,q,cost,start)
    rows.append([method,np.linalg.cond(ss),np.sqrt(w@ss@w),te(w,wb,ss),te(w,wb,S),np.max(np.abs(w-base)),*metrics(r,bm)[:4]])
save(pd.DataFrame(rows,columns=['estimator','condition number','own vol','own TE','common EWMA TE','max weight difference','backtest return','backtest vol','backtest TE','turnover']).set_index('estimator'),'covariance_history')
# Exact original simulation seed and shocks; add utility decomposition and path metrics.
truths={'S1 equilibrium':(mu0,S0),'S2 historical':(R.sub(rf,axis=0).mean().to_numpy()*12,S0)}
for d in [2,4,6,8]:
    m=mu0.copy();m[j]-=d/100;truths[f'S3 d = {d}%']=(m,S0)
truths['S4']=(delta*S@wb,S)
# Unexpected risk regime: estimation long-run, evaluation current covariance, equilibrium return prior held fixed.
truths['S5 surprise covariance']=(mu0,S)
star={label:shrunk_mv_weights(s,wb,m,0,delta,k) for label,(m,s) in truths.items()}; pop={label:min_te_weights(s,wb,k) for label,(m,s) in truths.items()}
rows=[]; covrows=[]; rng=np.random.default_rng(2026); L0=np.linalg.cholesky(S0/52); L4=np.linalg.cholesky(S/52)
for i in range(1000):
    ze=rng.standard_normal((260,n)); zh=rng.standard_normal((260,n)); e0=ze@L0.T; h0=zh@L0.T; e4=ze@L4.T; h4=zh@L4.T
    sh0=fit(e0,'EWMA104'); sh4=fit(e4,'EWMA104'); w0=min_te_weights(sh0,wb,k); w4=min_te_weights(sh4,wb,k)
    for label,(mu,s) in truths.items():
        est,hold,sh,wte=(e4,h4,sh4,w4) if label=='S4' else (e0,h4 if label.startswith('S5') else h0,sh0,w0)
        mh=mu+est.mean(0)*52; alpha=bayes_stein_alpha(mh/52,sh/52,delta*sh@wb/52,260)
        # S5 estimation mean is unchanged; only future covariance changes.
        model=ce(star[label],mu,s)-ce(pop[label],mu,s); estimation=ce(pop[label],mu,s)-ce(wte,mu,s)
        ws=np.array([wb,wte,shrunk_mv_weights(sh,wb,mh,alpha,delta,k),shrunk_mv_weights(sh,wb,mh,0,delta,k),ew,erc_weights(sh)])
        assert np.all(ws[1:4].sum(1)>1-1e-8) and np.all(np.sum(ws[1:4]**2,axis=1)<=1/k+1e-7)
        rpath=mu/52+hold; wlive=ws.copy(); wealth=np.ones(len(ws)); relseries=[]; retseries=[]
        for t,r in enumerate(rpath):
            if t%13==0: wlive=ws.copy()
            rp=wlive@r; wealth*=1+rp; wlive*= (1+r)[None,:]/(1+rp)[:,None]; relseries.append(wealth/wealth[0]); retseries.append(rp)
        rel=np.vstack([np.ones(len(ws)),relseries]); rps=np.array(retseries); dd=(rel/np.maximum.accumulate(rel,axis=0)-1).min(0); realized_te=(rps-rps[:,[0]]).std(0,ddof=1)*np.sqrt(52)
        for z,(name,w) in enumerate(zip(['Benchmark','Min-TE','Shrunk MV','Sample MV','EW','ERC'],ws)):
            loss=ce(star[label],mu,s)-ce(w,mu,s)
            if name=='Min-TE': assert abs(loss-model-estimation)<1e-12
            rows.append([i,label,name,loss*1e4,(ce(w,mu,s)-ce(wb,mu,s))*1e4,te(w,wb,s),rel[-1,z]-1,dd[z],realized_te[z],model*1e4 if name=='Min-TE' else np.nan,estimation*1e4 if name=='Min-TE' else np.nan])
    for method in methods:
        sh=fit(e0,method); w=min_te_weights(sh,wb,k); covrows.append([i,method,te(w,wb,S0),(ce(pop['S1 equilibrium'],mu0,S0)-ce(w,mu0,S0))*1e4,np.max(np.abs(w-pop['S1 equilibrium']))])
    if i%250==0: print('simulation',i,flush=True)
sim=pd.DataFrame(rows,columns=['draw','scenario','strategy','loss bps','CE vs benchmark bps','true TE','relative 5y','relative drawdown','realized TE','model loss bps','covariance effect bps']);sim.to_csv(T/'06_simulation_draws.csv',index=False)
minsim=sim[sim.strategy=='Min-TE']; decomp=minsim.groupby('scenario',sort=False)[['model loss bps','covariance effect bps','loss bps']].agg(['mean',lambda x:x.quantile(.05),lambda x:x.quantile(.95)]);decomp.columns=[' '.join([a,{'<lambda_0>':'p05','<lambda_1>':'p95'}.get(b,b)]) for a,b in decomp.columns];save(decomp,'decomposition')
summary=sim.groupby(['scenario','strategy'],sort=False).agg(ce=('CE vs benchmark bps','mean'),rel_mean=('relative 5y','mean'),rel_p05=('relative 5y',lambda x:x.quantile(.05)),rel_p50=('relative 5y','median'),rel_p95=('relative 5y',lambda x:x.quantile(.95)),p_under=('relative 5y',lambda x:(x<0).mean()),p_under5=('relative 5y',lambda x:(x<-.05).mean()),dd_p05=('relative drawdown',lambda x:x.quantile(.05)),realized_te=('realized TE','mean'));save(summary,'simulation_summary')
cv=pd.DataFrame(covrows,columns=['draw','estimator','true TE','loss bps','max weight deviation']);save(cv.groupby('estimator')[['true TE','loss bps','max weight deviation']].agg(['mean','std']),'covariance_simulation')
for scenario in ['S1 equilibrium','S2 historical','S3 d = 8%','S5 surprise covariance']:
    g=sim[(sim.scenario==scenario)&sim.strategy.isin(['Min-TE','Shrunk MV','Sample MV','EW'])]
    for name,h in g.groupby('strategy',sort=False):
        x=np.sort(h['relative 5y']*100);plt.plot(x,np.arange(1,len(x)+1)/len(x),label=name)
    plt.axvline(0,color='black',lw=.8);plt.xlabel('Five-year relative return (%)');plt.ylabel('Empirical cumulative probability');plt.title(scenario);plt.legend();fig('cdf_'+scenario.split()[0])
# Break-even sensitivity under current covariance: distinguish absolute active IR hurdle from incremental alpha/TE.
u=wb[j]-base[j]; tau=te(base,wb,S); rows=[]
for dlt in [1,2.45,delta,5,8]:
    pi=dlt*S@wb; a=(base-wb)@pi
    for ir in [0,.15,.30,.50]: rows.append([dlt,ir,(dlt/2*tau*tau)/u,(ir*tau-a)/u])
save(pd.DataFrame(rows,columns=['delta','IR hurdle','utility break-even penalty','IR break-even penalty']).set_index(['delta','IR hurdle']),'break_even_grid')
# Bootstrap block length sensitivity: MinTE only, S1, same historical vectors with centered shocks.
hist=W.to_numpy()-W.to_numpy().mean(0); rows=[]
for block in [4,12,26]:
    rng=np.random.default_rng(2027)
    for i in range(1000):
        est=hist[stationary_bootstrap_indices(len(hist),260,block,rng)]; hold=hist[stationary_bootstrap_indices(len(hist),260,block,rng)]; wh=min_te_weights(fit(est,'EWMA104'),wb,k); g=rebalanced_growth(np.array([wb,wh]),mu0/52+hold,13);rows.append([block,te(wh,wb,S0),g[1]/g[0]-1])
boot=pd.DataFrame(rows,columns=['block weeks','true TE','relative 5y']);save(boot.groupby('block weeks').agg(te=('true TE','mean'),p05=('relative 5y',lambda x:x.quantile(.05)),p_under5=('relative 5y',lambda x:(x<-.05).mean())),'bootstrap_length')
print('EXTENSIONS PASSED',flush=True)
