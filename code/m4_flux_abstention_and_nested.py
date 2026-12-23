"""M4. Run with -B. All local outputs are relative to this file."""
from pathlib import Path
import os,sys
from common_config import ROOT as W, input_path
os.chdir(W)
T=W/'tables'; A=W/'audit'; TMP=W/'.tmp_build'
for d in (T,A,TMP): d.mkdir(exist_ok=True)
for key in ['TMP','TEMP','JOBLIB_TEMP_FOLDER']: os.environ[key]=str(TMP)
os.environ.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='-1')
import json,random,hashlib,sklearn
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression,RidgeCV,Ridge
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import haversine_distances
from scipy.optimize import least_squares
from types import SimpleNamespace as NS
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
from functools import lru_cache
F=input_path("FLUX_SCENARIO", "flux/scenario")
G=input_path("FUNNEL_INPUTS", "funnel")
P=input_path("FLUX_PROJECT", "flux")
H=input_path("FLUX_RESULTS", "flux/results")
ZDIR=input_path("FLUX_OOF", "flux/oof")
POOL=input_path("POOLING_INPUT", "neon/multiscale_smallholder_pooling.csv")
seed=20261221
B=10000
fac=.47*44/12
names=['P4','Nested_HGBR','Nested_Ridge']
tiers=['F'+str(j) for j in range(6)]+['M_abstain']
reg=['R_F1','R_F2','R_F3']
acc=['signed','issued']
audit=dict(CU=0.0,device='CPU',draws=B,seed=seed,sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__)
def read():
    global D,fa,fold,block,bi,bids,bf,cell,n,truth,yp,mort,y,fees,pool,held,ref,signals,win
    D=pd.read_parquet(F/'tables/OOF_dry_Mg_and_tCO2e.parquet')
    fa=pd.read_parquet(H/'fold_assignments.parquet')
    held=pd.read_parquet(F/'tables/heldout_decisions.parquet')
    ref=pd.read_csv(F/'tables/T_F1_forest_regime_voi_summary.csv').query("scenario=='base'")
    signals=pd.read_csv(H/'signals.csv')
    np.testing.assert_allclose(D[signals.columns],signals,atol=1e-12)
    win=signals.dy.between(5,10).values
    n=len(D)
    fold,block,cell=[D[k].values for k in ['spatial_fold','block_2deg','cell_id']]
    for k,v in zip(['fold','block','cell'],[fold,block,cell]):assert np.array_equal(held[k],v)
    for k in ['spatial_fold','block_2deg','cell_id','t2_yr']:assert np.array_equal(fa[k],D[k])
    bids,first,bi=np.unique(block,return_index=True,return_inverse=True)
    bf=fold[first]
    assert n==17264 and len(bids)==395 and (bf[bi]==fold).all() and set(fold)==set(range(5))
    truth=D[['truth__'+v+'_yr' for v in ['P','M','Net']]].values
    mort=truth[:,1];y=truth[:,2]*fac;yp=y.clip(0)
    assert np.array_equal(y,D.truth__Net_yr__tCO2e)
    pool=pd.read_csv(POOL).query('area_per_project_ha==50 and plot_cost_usd==1500').iloc[0]
    v=pd.read_csv(H/'mrv_pareto_v1_4_0.csv').set_index('id').loc['T0 T1 T3 T5 T7 T10'.split()].cost.values
    fees=lambda area:v+np.array([0,0,0,4*pool.plot_cost_usd/5,2500,5000])/area
def raw():
    global X,Y,rawvar,counts
    c=pd.read_parquet(P/'data/gfb3_05deg_annual_cube_2001_2024.parquet').sort_values(['cell_id','year'])
    r=pd.read_parquet(P/'data/gfb3_clean_intervals_2001_2024.parquet').query('in_cube == True',engine='python')
    raw_n=len(r)
    keys=['cell_id','t2_yr']
    count=r.groupby(keys).PlotID_public.nunique()
    idx=count[count>=10].index
    assert idx.equals(pd.MultiIndex.from_frame(D[keys])) and idx.is_unique
    g=idx.get_indexer(pd.MultiIndex.from_frame(r[keys]))
    r=r[g>=0];g=g[g>=0];cnt=counts=np.bincount(g)
    mean=lambda a:np.bincount(g,a)/cnt
    dy=r.dY.to_numpy(float)
    pi=(r.AGB_U.values.astype(float)/dy+r.AGB_R.values.astype(float)/dy).clip(0)
    mi=(r.AGB_M.values.astype(float)/dy).clip(0)
    p=mean(pi);m=mean(mi);Y=np.c_[p,m,p-m]
    np.testing.assert_array_equal(Y,truth)
    rawvar=mean((pi-mi-Y[g,2])**2)
    assert np.allclose(mean(dy),D.dy)
    ae=['A%02d'%i for i in range(64)]
    sat='gpp npp vcf evi_mean evi_min ndvi_mean'.split()
    era='tmean_C tmax_C precip_mm sw_mean sw_min vpd_mean_kpa vpd_max_kpa rad_mj'.split()
    phys=sat+era+['loss','fire']
    ids=pd.Index(c.cell_id.unique())
    assert np.all(c.year.values.reshape(-1,24)==np.arange(2001,2025)) and not c.duplicated(['cell_id','year']).any()
    loc=ids.get_indexer(cell);assert loc.min()>=0
    i=np.floor(r.t1_yr.values).astype(int)-2001
    j=r.t2_yr.values.astype(int)-2001
    assert (i<j).all() and j.max()<24
    # Accumulate the fraction of intervals covering each calendar year per key.
    yrs=np.arange(24)
    weights=np.array([[mean((i<t)&(t<=j)),mean((i-5<t)&(t<=i))] for t in yrs]).transpose(1,2,0)
    assert not (weights*(yrs>D.t2_yr.values[:,None]-2001)).any()
    x={}
    for col in phys+ae:
        z=c[col].to_numpy(float).reshape(-1,24)[loc]
        for w,prefix in zip(weights,['interval_','pre5_']):
            if col in ae and prefix=='pre5_':continue
            den=(w*np.isfinite(z)).sum(1)
            x[prefix+col]=np.divide((w*np.nan_to_num(z)).sum(1),den,out=np.full(n,np.nan),where=den>0)
    for col in ['elev_m','slope_deg','treecover2000']:
        x[col]=c[col].values.reshape(-1,24)[loc,D.t2_yr.values-2001]
    x['dY']=mean(dy)
    X=pd.DataFrame(x).to_numpy()
    years=sorted(c.loc[c[ae].notna().any(axis=1),'year'].unique().tolist())
    audit['panel']=dict(rows=n,blocks=395,raw_in_cube=raw_n,retained_intervals=len(r),exact_keys=True,max_target_diff=np.abs(Y-truth).max(),features=list(x),AE_years=years,AE_rows=int(np.isfinite(x['interval_A00']).sum()),AE_time_varying_cells=int((c.groupby('cell_id').A00.nunique()>1).sum()))
    print('Raw panel verified',n,len(r),X.shape,years,flush=True)
def train(excluded,labels):
    te=np.isin(fold,excluded);tr=~te
    imp=SimpleImputer(strategy='median',keep_empty_features=True).fit(X[tr])
    sc=StandardScaler().fit(imp.transform(X[tr]))
    a=sc.transform(imp.transform(X[tr]));b=sc.transform(imp.transform(X[te]))
    v=labels[tr]
    # Low-dimensional EO and direct-net proxies for F1 issuance and F2 risk.
    eo=Ridge(100).fit(a[:,:6],v[:,2]).predict(b[:,:6])
    direct=RidgeCV(alphas=[10.,100.,1000.,10000.]).fit(a,v[:,2]).predict(b)
    pred=[];bags=[];linear=[]
    for t in (0,1):
        fit=RidgeCV(alphas=[10.,100.,1000.,10000.]).fit(a,v[:,t])
        pred.append(fit.predict(b).clip(0))
        hh=[];ll=[]
        for sd in [41,97,151]:
            ix=np.random.default_rng(sd).integers(len(a),size=len(a))
            ll.append(Ridge(alpha=fit.alpha_).fit(a[ix],v[ix,t]).predict(b).clip(0))
            model=HistGradientBoostingRegressor(max_iter=65,max_leaf_nodes=15,min_samples_leaf=35,max_bins=96,l2_regularization=5,learning_rate=.075,early_stopping=False,random_state=sd)
            hh.append(model.fit(a[ix],v[ix,t]).predict(b).clip(0))
        bags.append(hh);linear.append(ll)
    def pack(p,m,l):
        u,v=np.asarray(l)
        return np.c_[p,m,p-m,v.std(0),(u-v).std(0),eo,direct]
    return np.stack([pack(*np.mean(bags,axis=1),bags),pack(*pred,linear)])
def flipped(k,labels):
    rng=np.random.default_rng(421+k);u=labels.copy()
    for t in range(3):
        u[fold==k,t]=rng.permutation(u[fold==k,t])
        assert (u[fold==k,t]!=labels[fold==k,t]).any()
    return u
def fit_models():
    # For k's router training row in j, exclude BOTH k and j from every fit.
    jobs=[(k,) for k in range(5)]+[(k,j) for k in range(5) for j in range(k+1,5)]
    def job(ex):
        pred_base=train(ex,Y)
        permuted=Y
        for k in ex:permuted=flipped(k,permuted)
        pred_perm=train(ex,permuted)
        drift=float(np.max(np.abs(pred_base-pred_perm)))
        assert drift==0.0, (ex,drift)
        print('Refit verified',ex,drift,flush=True)
        return pred_base,dict(excluded_folds=ex,max_abs_prediction_drift=drift)
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=5) as poolx:
        predictions,checks=zip(*poolx.map(job,jobs))
    data=dict(zip(jobs,predictions))
    maximum=max(z['max_abs_prediction_drift'] for z in checks)
    assert len(checks)==15 and maximum==0.0
    audit['nested']=dict(exclusion_sets_refit_twice=len(checks),exclusion_sets=checks,
                         max_abs_permuted_prediction_drift=maximum)
    out=np.zeros((2,5,n,7))
    for k in range(5):
        for j in range(5):
            ex=tuple(sorted({k,j}))
            out[:,k,fold==j]=data[ex][:,fold[np.isin(fold,ex)]==j]
    assert np.isfinite(out).all()
    return out
def archived():
    return np.stack([held[[f'{r}_full_{s}_F{j}_tCO2e' for j in range(6)]].values for r,s in zip(reg,['Unbuffered','Unbuffered','S3'])],1)
fee=lambda:np.stack([fees(a) for a in [400000,10000,10000]])
def agg(v,b= None):
    if b is None:b=bi
    return np.column_stack([np.bincount(b,x,minlength=395) for x in v.T])
def losses(actions,obs,mode,mask):
    vals=[]
    for j in range(3):
        ok=mask & ((obs>0) if j<2 else True)
        b=bi[ok];cnt=np.bincount(b,minlength=395).clip(1)[:,None]
        diff=np.c_[actions[ok,j],np.zeros(len(b))]-(obs[ok,None] if mode=='signed' else obs[ok,None].clip(0))
        if j==0:diff=(agg(diff,b)/cnt)[b]
        risk=25*((-diff).clip(0)+(2.5 if j==2 else 1)*diff.clip(0))
        vals.append(agg(risk,b)/cnt+np.r_[fee()[j],0])
    return np.stack(vals,1)
def norm(v):return 100*v/v[:,:,:6].mean(-1,keepdims=True)
def pick(v,c):return np.take_along_axis(v,c[:,:,None],axis=2)[:,:,0]
@lru_cache(None)
def legacy_draws():
    rng=random.Random(seed)
    return np.fromiter((rng.randrange(395) for _ in range(B*395)),dtype=np.int32).reshape(B,395)

def legacy_ci(x):
    lo,hi=np.sort(x[legacy_draws()].mean(1))[[250,9749]]
    return [x.mean(),lo,hi]

def baseline():
    global groups,old,base_loss
    groups={'all':np.ones(395,bool),'positive':np.bincount(bi,y>0)>0}
    groups['zero']=~groups['positive']
    assert groups['zero'].sum()==20
    base_loss=losses(archived(),y,'signed',np.ones(n,bool))[:,:,:6]
    scale=np.maximum(1,abs(D.groupby('block_2deg').P4_FluxFusion_Equal__Net_yr__tCO2e.mean().values))
    old=np.zeros((395,3),int);fix=np.zeros(395,int)
    for k in range(5):
        tr=bf!=k
        fix[~tr]=norm(base_loss[tr]).mean((0,1)).argmin()
        old[~tr]=(fee()+(base_loss[tr].mean(0)-fee())*scale[~tr,None,None]/scale[tr].mean()).argmin(-1)
    assert (fix==4).all()
    q=norm(base_loss)
    paired=np.c_[pick(q,old).mean(1),q[:,:,4].mean(1),q.mean((1,2))]
    target=pd.read_csv(G/'f2_outer_paired_flux395.csv')
    assert list(target.unit)==['flux395_'+str(i) for i in bids]
    delta=paired[:,1]-paired[:,0]
    dif=np.abs(paired-target.iloc[:,1:].values).max()
    report=json.loads((G/'f2_flux395.json').read_text('utf-8'))['advantage_vs_best_fixed']
    checks=pd.read_csv(G/'tables/outer_checks.csv').query("comparison=='best_fixed'").set_index('sample')
    stats={}
    for label,ix in groups.items():
        x=delta[ix];l=len(x)
        if l==395:
            _,lo,hi=legacy_ci(x)
            refv=[report[s] for s in ['mean','ci_low','ci_high']]
        else:
            lo,hi=np.quantile(np.random.default_rng(seed).choice(x,(B,l)).mean(1),[.025,.975])
            refv=checks.loc['flux'+str(l),['mean','lo','hi']].values
        stats[label]=[x.mean(),lo,hi,int((x>1e-12).sum()),int((abs(x)<=1e-12).sum()),int((x< -1e-12).sum())]
        dif=max(dif,max(abs(np.array(stats[label][:3])-refv)))
    print('Continuity',stats,dif,flush=True)
    assert dif<1e-6 and stats['all'][3:]==[359,0,36]
    audit['continuity']=dict(mean_lo_hi_W_T_L=stats,paired_max_diff=np.abs(paired-target.iloc[:,1:].values).max(),max_abs_diff=dif)

def load_physics():
    z=np.load(ZDIR/'v1_4_0_oof_spatial_2deg_exact395.npz')
    for key,v in zip(['cell_id','block_2deg','t2_yr','fold_id','truth'],[cell,block,D.t2_yr,fold,truth]):
        np.testing.assert_array_equal(z[key][:,:3] if key=='truth' else z[key],v)
    rng=np.random.default_rng(42)
    Z=1.645006
    lat,lon=z['lat'],z['lon']
    dist=np.linalg.norm(rng.random((4000,2))-rng.random((4000,2)),axis=1)
    # The numerical definitions are shared with the scenario replay.
    def retention(h,art):
        return np.maximum(0,1-.524417*h/Z) if art else np.where(h<=1,1-np.clip(h-.1,0,1),0)

    def sw(e,b):
        i=np.unique(b,return_inverse=True)[1].ravel()
        a=(np.bincount(i,e)/np.bincount(i))[i]
        return np.mean(a*a),np.mean((e-a)**2)

    def sphere(h,r):
        t=np.minimum(h/r,1)
        return 1.5*t-.5*t**3

    def fit(x,g,n,v):
        def fun(t):return (t[0]+t[1]*sphere(x,t[2])-g)*np.sqrt(n/n.max())
        a,l,r=least_squares(fun,[.05*v,.8*v,350],bounds=([0,.0001,30],[2.5*v,4*v,2500])).x
        return a/(a+l),r,a+l

    def geo(mask,e):
        d=pd.DataFrame(dict(cell=cell[mask],lat=lat[mask],lon=lon[mask],e=e[mask])).groupby('cell').mean()
        h=haversine_distances(np.radians(d[['lat','lon']].values))*6371
        i,j=np.where(np.triu(h<=1500,1)); h=h[i,j]
        k=np.searchsorted([65,110,160,220,300,400,520,650,800,1000,1250],h,'right')
        n=np.bincount(k); v=d.e.values
        return fit(np.bincount(k,h)/n,np.bincount(k,.5*(v[i]-v[j])**2)/n,n,v.var())

    def kernel(A,fr,r):
        return (1-fr)*(1-sphere(np.sqrt(np.asarray(A)[...,None]/100)*dist,r)).mean(-1)

    def quant(a,q):
        return np.sort(a,axis=0)[int(np.ceil((len(a)+1)*q))-1]
    global physics,lad,frz
    physics=NS(retention=retention, sw=sw, sphere=sphere, fit=fit, geo=geo, kernel=kernel, quant=quant)
    sd=np.stack([z[key] for key in z.files if key[:2] in ['P1','P2','P3']]).std(0)[:,1:3]
    frz=np.column_stack([z['P4_FluxFusion_Equal'][:,:3],sd,D.B1_StockDiff__Net_yr,D.B2_DirectNet_CoordFree__Net_yr])
    lad=pd.read_parquet(ZDIR/'v1_4_0_474k_ladder_oof.parquet',columns=['block_2deg','fold_id','truth__Net_yr','P1_Coupled_XGB_True__Net_yr'])
    lad['e2']=(lad.iloc[:,2]-lad.iloc[:,3])**2
def ermlam(pred,net,width,rate,hot,tr):
    result=np.zeros((2,6))
    for i in range(2):
        ok=tr&(hot==i)
        # A signed deficit adds a constant independent of nonnegative issuance.
        for j in range(6):
            if rate[j]==0:continue
            gap=(pred[ok,j,None]-np.linspace(0,1,21)*width[ok,None]).clip(0)*rate[j]-net[ok,None]
            result[i,j]=((-gap).clip(0)+2.5*gap.clip(0)).mean(0).argmin()/20
    return result
def calibrate(name,k,x,labels):
    tr=fold!=k;te=~tr
    net=labels[:,2];mm=labels[:,1];sd=x[:,3:5]
    pri=np.full(n,net[tr].mean())
    for c in D.CONTINENT.unique():
        g=D.CONTINENT.values==c
        if (g&tr).any():pri[g]=net[g&tr].mean()
    pred=np.maximum(0,np.column_stack([pri,x[:,5]]+[x[:,2]]*4))
    sig=np.column_stack([signals.hdi,signals.loss,x[:,1],sd])
    sig[signals.met_valid==0,0]=-np.inf;sig[signals.loss_valid==0,1]=-np.inf
    cut=np.array([np.quantile(v[np.isfinite(v)],q) for v,q in zip(sig[tr].T,[.85,.9,.8,.8,.8])])
    hot=(signals.fire.values==1)|(sig>=cut).any(1)
    q=np.stack([physics.quant(abs(x[g,1:3]-labels[g,1:3])/(sd[g]+.15),v) for g,v in [(tr&~hot,.90),(tr&hot,.95)]])
    width=((sd+.15)*q[hot.astype(int)])[:,1]
    m90=np.quantile(mm[tr],.9)
    if name=='P4':
        anchor=lad.loc[(lad.fold_id!=k)&~lad.block_2deg.isin(block[te]),'e2'].mean()
    else:
        # E[(interval - prediction)^2] = within-key variance + squared key error.
        anchor=np.average(rawvar[tr]+(net[tr]-x[tr,2])**2,weights=counts[tr])
    pars={};rows=[];lams={}
    for window,mask in [('full',tr),('inclusive',win&tr)]:
        S0,V=np.array([physics.sw((p-net)[mask],block[mask]) for p in (np.full(n,net[tr].mean()),x[:,5],x[:,6],x[:,2])]).T
        V[2]=V[3]
        fr,r,_=physics.geo(mask,x[:,2]-net)
        mu=net[mask&(net>0)].mean()
        bs=np.r_[np.sqrt(S0),np.sqrt(S0[3]),.62]
        art=physics.retention(1.645006*bs/mu,True)
        for area in [50,500,10000,400000]:
            N=area/.1
            var=S0+(1-1/N)*physics.kernel(area,fr,r)*V+(anchor-S0)/N
            var[0]=S0[0]
            sigA=np.r_[np.sqrt(var),np.sqrt(S0[3]+(anchor-S0[3])/N),.62]
            vm=physics.retention(1.645006*sigA/mu,False)
            pars[window,area]=art,vm
            if window=='full' and area!=400000:
                lams[area]=ermlam(pred,net,width,vm,hot,tr)
            if area==10000:
                for j in range(6):
                    rows.append(dict(model=name,fold=k,window=window,portfolio=tiers[j],mu_sink=mu,net_range_km=r,nugget_fraction=fr,
                       sigma_block=bs[j],sigma_10000=sigA[j],h_block=1.645006*bs[j]/mu,h_10000=1.645006*sigA[j]/mu,ART=art[j],VM=vm[j],
                       S=S0[3],W=V[3],anchor=anchor,M90=m90,cut_hdi=cut[0],cut_loss=cut[1],cut_M=cut[2],cut_sdM=cut[3],cut_sdNet=cut[4],
                       q_cool_M=q[0,0],q_hot_M=q[1,0],q_cool_net=q[0,1],q_hot_net=q[1,1],full_cool_lambda=lams[10000][0,j],full_hot_lambda=lams[10000][1,j]))
    return NS(**locals())
def issue(d,scheme='ERM',lam=0.,area=10000):
    vm=d.pars['full',area][1]
    if scheme=='ERM':lam=d.lams[area][d.hot.astype(int)]
    return (d.pred-lam*(d.pred if scheme=='Static' else d.width[:,None])).clip(0)*vm*fac
def actions(d):
    art,vm=d.pars['full',10000]
    return np.stack([d.pred*art*fac,d.pred*vm*fac,issue(d)],1)
def join(fits,func):
    for d in fits:
        v=func(d)
        if d.k==0:out=np.empty_like(v)
        out[d.te]=v[d.te]
    return out
def check_p4(fits):
    diff=np.abs(join(fits,actions)-archived()).max()
    tab=pd.DataFrame([row for d in fits for row in d.rows])
    key=['fold','window','portfolio']
    t=pd.read_csv(F/'tables/training_deductions.csv').set_index(key).sort_index()
    err=np.abs(tab.set_index(key).sort_index()[t.columns]-t).values.max()
    print('P4 action and deduction errors',diff,err,flush=True)
    audit.update(max_action_diff=diff,max_deduction_diff=err)
    assert diff<1e-6 and err<1e-6


def features(x):
    z=pd.DataFrame(dict(net=x[:,2]*fac,M=x[:,1]*fac,sd_M=x[:,3]*fac,sd_Net=x[:,4]*fac,share=x[:,2]>0,
          fire=signals.fire,hdi=signals.hdi.where(signals.met_valid==1),hdi_valid=signals.met_valid,
          loss=signals.loss.where(signals.loss_valid==1),loss_valid=signals.loss_valid))
    g=z.groupby(bi)
    a=g.mean()
    for i in [10,50,90]:a['q'+str(i)]=g.net.quantile(i/100)
    a['n_obs']=g.size()
    return a
def screen(d):
    # This function only reads training outcomes. All labels used as responses
    # for the router come from the same outer training set.
    tr=d.tr;b=bf!=d.k;t=~b
    obs=np.zeros(n);obs[tr]=d.net[tr]*fac
    feat=features(d.x)
    imp=SimpleImputer(strategy='median').fit(feat[b])
    u=imp.transform(feat);u[:,-1]=np.log1p(u[:,-1])
    sc=StandardScaler().fit(u[b]);u=sc.transform(u).clip(-4,4)
    pos=np.bincount(bi[tr],obs[tr]>0,minlength=395)>0
    prob=LogisticRegression(C=1,max_iter=2000).fit(u[b],pos[b]).predict_proba(u[t])[:,1]
    cost=np.c_[fee(),np.zeros(3)]
    L=losses(actions(d),obs,'issued',tr)
    # Hurdle model: shrink the two class-conditional risk surfaces towards
    # their respective means, keeping deterministic costs outside the fit.
    def estimate(ix,alpha):
        risk=(L[ix]-cost).reshape(ix.sum(),-1)
        return Ridge(alpha=alpha).fit(u[ix],risk).predict(u[t]).reshape(-1,3,7).clip(0)
    e=prob[:,None,None]
    risks=cost+e*estimate(b&pos,60)+(1-e)*estimate(b&~pos,30)
    mag=risks[:,2,-1]/25
    # The signed deficit adds an identical term to each R_F3 alternative.
    source=(losses(actions(d),obs,'signed',tr)[:,2,-1]-L[:,2,-1])
    extra=Ridge(alpha=60).fit(u[b],source[b]).predict(u[t]).clip(0)
    result={}
    for mode in acc:
        score=risks.copy()
        if mode=='signed':score[:,2,:]+=extra[:,None]
        train=norm(losses(actions(d),obs,mode,tr)[b])
        fixed=train.mean((0,1)).argmin()
        best6=train.mean((0,1))[:6].argmin()
        result[mode]=np.c_[prob,mag,score.argmin(2),score[:,:,:6].argmin(2),np.full(t.sum(),fixed),np.full(t.sum(),best6),score.reshape(t.sum(),-1)]
    return result,feat
@lru_cache(None)
def resample(l):
    ix=np.random.default_rng(seed).integers(0,l,(B,l),dtype=np.int64)
    return np.bincount((ix+l*np.arange(B)[:,None]).ravel(),minlength=B*l).reshape(B,l).astype(float)/l
def ci(x):
    return [x.mean(),*np.quantile(resample(len(x))@x,[.025,.975])]
def evaluate_router(name,fits,replayed):
    actions_oof=join(fits,actions)
    for mode in acc:
        L=losses(actions_oof,y,mode,np.ones(n,bool))
        if name=='P4' and mode=='signed':np.testing.assert_array_equal(L[:,:,:6],base_loss)
        pred=np.empty((395,31));feat=[]
        for d,(res,f) in zip(fits,replayed):
            pred[bf==d.k]=res[mode]
            feat.append(f.loc[bf==d.k])
        feat=pd.concat(feat).sort_index().fillna(0)
        prob,mag=pred[:,:2].T
        witha=pred[:,2:5].astype(int);forced=pred[:,5:8].astype(int)
        fixed=pred[:,8].astype(int);best=pred[:,9].astype(int)
        score=pred[:,10:].reshape(395,3,7)
        assert (forced[witha!=6]==witha[witha!=6]).all()
        zero=groups['zero'];screened=prob<.5
        tp=int((zero&screened).sum())
        auc=roc_auc_score(zero,1-prob)
        audit.setdefault('screener',{})[name]=dict(predicted_zero=int(screened.sum()),TP=tp,FP=int(screened.sum())-tp,FN=20-tp,precision=tp/max(1,int(screened.sum())),recall=tp/20,AUROC=auc)
        q=norm(L)
        for i in range(395):
            for j in range(3):
                a=witha[i,j];b=forced[i,j]
                dec.append(dict(model=name,accounting=mode,block=bids[i],fold=bf[i],regime=reg[j],positive_sink=not zero[i],
                     pi_positive=prob[i],screen_zero=screened[i],expected_yplus=mag[i],choice=tiers[a],forced=tiers[b],
                     fixed7=tiers[fixed[i]],fixed6=tiers[best[i]],monitoring_fee=np.r_[fee()[j],0][a],
                     mean_issuance_tCO2e=actions_oof[bi==i,j,a].mean() if a<6 else 0.,
                     signed_source_charge=L[i,j,6]-yp[bi==i].mean()*25 if mode=='signed' and j==2 else 0.,
                     points=q[i,j,a],usd=L[i,j,a],V_points=q[i,j,b]-q[i,j,a],V_usd=L[i,j,b]-L[i,j,a],
                     **feat.iloc[i].to_dict(),**{'pred_'+h:score[i,j,m] for m,h in enumerate(tiers)},
                     **{'loss_'+h:L[i,j,m] for m,h in enumerate(tiers)}))
        for label,mask in groups.items():
            for j,r in enumerate(reg+['joint']):
                count=(witha[mask]==6)
                row=dict(model=name,accounting=mode,stratum=label,regime=r,blocks=int(mask.sum()),abstain_count=int(count.sum() if j==3 else count[:,j].sum()),**audit['screener'][name])
                decomp=dict(row)
                for unit,v in [('points',q),('usd',L)]:
                    def subset(z):return (z.mean(1) if j==3 else z[:,j])[mask]
                    base=pick(v,witha)
                    comps={'F4':v[:,:,4],'BestFixed7':v[np.arange(395),:,fixed],'Router_No_Abstain':pick(v,forced),
                           'EqualWeight6':v[:,:,:6].mean(2),'EqualWeight7':v.mean(2),'BestFixed6':v[np.arange(395),:,best]}
                    for comp,z in comps.items():
                        delta=subset(z-base)
                        rec=dict(row,unit=unit,router='Router_With_Abstain',comparator=comp,router_loss=subset(base).mean(),comparator_loss=subset(z).mean(),
                             wins=int((delta>1e-12).sum()),ties=int((abs(delta)<=1e-12).sum()),losses=int((delta< -1e-12).sum()))
                        rec.update(zip(['gain','lo','hi'],ci(delta)))
                        summary.append(rec)
                        if comp=='Router_No_Abstain':
                            decomp.update({f'V_{unit}_{k}':rec[k] for k in ('gain','lo','hi')})
                            decomp['weighted_'+unit]=delta.sum()/395
                    policies={'Router_No_Abstain':forced}
                    if name=='P4':
                        policies['Legacy_Forced_Entry']=old
                    for policy,choices in policies.items():
                        chosen=pick(v,choices)
                        delta=subset(v[:,:,4]-chosen)
                        rec=dict(row,unit=unit,router=policy,comparator='F4',abstain_count=0,router_loss=subset(chosen).mean(),comparator_loss=subset(v[:,:,4]).mean(),
                           wins=int((delta>1e-12).sum()),ties=int((abs(delta)<=1e-12).sum()),losses=int((delta< -1e-12).sum()))
                        legacy=policy=='Legacy_Forced_Entry'
                        stats=legacy_ci(delta) if legacy and label=='all' and j==3 and unit=='points' else ci(delta)
                        rec.update(zip(['gain','lo','hi'],stats))
                        rescored.append(rec)
                        if legacy and mode=='signed':
                            replay=dict(rec,router='Funnel_replay')
                            if j==3 and unit=='points':
                                replay.update(zip(['gain','lo','hi'],audit['continuity']['mean_lo_hi_W_T_L'][label][:3]))
                            summary.append(replay)
                decomposition.append(decomp)

summary=[];rescored=[];matched=[];dec=[];decomposition=[];calibration=[];frontier=[];comparison=[];ranking=[];pooling=[]
def downstream(name,xx):
    fits=[];replayed=[]
    for k in range(5):
        x=xx[k]
        d=calibrate(name,k,x,truth if name=='P4' else Y)
        alt=calibrate(name,k,x,flipped(k,truth if name=='P4' else Y))
        q,f=screen(d);z,_=screen(alt)
        assert d.rows==alt.rows
        np.testing.assert_array_equal(actions(d),actions(alt))
        for mode in acc:
            np.testing.assert_array_equal(q[mode],z[mode])
            audit.setdefault('flips',[]).append(dict(model=name,accounting=mode,fold=k,decisions=3*int((bf==k).sum()),drifted=int((q[mode][:,2:5]!=z[mode][:,2:5]).sum()),max_score_drift=float(abs(q[mode]-z[mode]).max())))
        fits.append(d);replayed.append((q,f));calibration.extend(d.rows)
    if name=='P4':check_p4(fits)
    evaluate_router(name,fits,replayed)
    print('Screener',name,audit['screener'][name],flush=True)
    return fits

@lru_cache(None)
def weights(l):
    return np.random.default_rng(seed).multinomial(l,np.full(l,1/l),size=B).astype(float)
def sample(mask,all_blocks=False):
    b=bi[mask] if all_blocks else np.unique(bi[mask],return_inverse=True)[1]
    w=weights(int(395 if all_blocks else b.max()+1))
    den=w@np.bincount(b,minlength=w.shape[1])
    assert den.min()>0
    return b,w,den
def cv(x,s):
    # Exact weighted upper 5%. Sum whole sorted chunks, then split just
    # the boundary chunk per draw, including fractional mass at the cutoff.
    b,w,den=s
    order=np.argsort(-x);v=x[order];g=b[order]
    t=len(x)*.05;i=int(t)
    point=(v[:i].sum()+(t-i)*v[i])/t
    if v[0]==0:return 0.,np.zeros(B)
    m=32;limit=min(len(v),int(2*t+128))
    while True:
        chunks=np.arange(limit)//m
        size=chunks[-1]+1
        def sums(vals):
            return np.bincount(g[:limit]*size+chunks,weights=vals,minlength=w.shape[1]*size).reshape(-1,size)
        total=(w@sums(None)).cumsum(1)
        if (total[:,-1]>=den*.05).all():break
        limit=min(len(v),limit*2)
    cost=(w@sums(v[:limit])).cumsum(1)
    j=(total<den[:,None]*.05).sum(1)
    ix=np.arange(B)
    rem=den*.05-np.where(j,total[ix,j-1],0)
    off=j[:,None]*m+np.arange(m)
    off=off.clip(max=limit-1)
    mass=w[ix[:,None],g[off]]
    tail=np.clip(rem[:,None]-mass.cumsum(1)+mass,0,mass)
    draws=(np.where(j,cost[ix,j-1],0)+(tail*v[off]).sum(1))/(den*.05)
    for h in (0,3571):
        ww=w[h,g];z=np.clip(den[h]*.05-ww.cumsum()+ww,0,ww)
        assert abs(z@v/(den[h]*.05)-draws[h])<1e-8
    return point,draws
def average(x,s):
    b,w,den=s
    return w@np.bincount(b,x,minlength=w.shape[1])/den
def tailmetrics(a,j,mask,s):
    u=a[mask,j];o=y[mask];p=o.clip(0);c=fees(10000)
    under=25*(o-u).clip(0)
    issued=62.5*(u-p).clip(0);signed=62.5*(u-o).clip(0)
    v0=a[mask,0]
    base=25*(o-v0).clip(0)+62.5*(v0-p).clip(0)+c[0]
    benefit=base-under-issued-c[j]
    cols=dict(issued_trig_pct=100.*(issued>0),issued_mean_clawback=issued,issued_net_revenue=25*u-issued-c[j],
          issued_ENGS=benefit,default_pct=100.*(signed>0),mean_clawback=signed,net_revenue=25*u-signed-c[j],ENGS=benefit,
          issued_mean_loss=under+issued+c[j],total_mean_loss=under+signed+c[j],issued_tCO2e=u,under_usd=under)
    out={k:(v.mean(),average(v,s)) for k,v in cols.items()}
    for key,v in [('issued_CVaR95',issued),('total_CVaR95',signed+under),('signed_clawback_CVaR95',signed)]:
        out[key]=cv(v,s)
    return out
def triple(row,key,x):
    row[key]=x[0]
    row[key+'_lo'],row[key+'_hi']=np.quantile(x[1],[.025,.975])
def tail_sweep(name,fits,tail):
    configs=[(method,i/10) for method in ['Conformal_S3','Static'] for i in range(11)]+[('ERM',-1.)]
    if name=='Nested_Ridge':configs=[configs[0],configs[10],configs[-1]]
    for cohort,mask in [('training_M90',tail),('all',np.ones(n,bool))]:
        s=sample(mask);bases={}
        for method,l in configs:
            a=join(fits,lambda d:issue(d,method,l))
            for j in range(3,6):
                row=dict(model=name,tail=cohort,n=int(mask.sum()),blocks=s[1].shape[1],portfolio=tiers[j],scheme=method,
                      multiplier=l if l>=0 else 'fold_hot_cool',kappa=2.5,area=10000,price=25)
                vals=tailmetrics(a,j,mask,s)
                if j not in bases:bases[j]=vals
                for key,pair in vals.items():
                    triple(row,key,pair)
                    if key in ['issued_CVaR95','total_CVaR95','issued_mean_clawback','issued_net_revenue']:
                        triple(row,key+'_reduction',tuple(v-u for v,u in zip(bases[j][key],pair)))
                frontier.append(row)
        print('Tail sweep complete',name,cohort,flush=True)
def pareto(df):
    for prefix in ['issued_','']:
        risk=prefix+'CVaR95' if prefix else 'total_CVaR95'
        for field in ['net_revenue','ENGS']:
            out=prefix+field+'_pareto'
            df[out]=False
            for _,g in df.groupby(['model','tail']):
                r=g[risk].values;v=g[prefix+field].values
                df.loc[g.index,out]=[not ((r<=x)&(v>=y0)&((r<x)|(v>y0))).any() for x,y0 in zip(r,v)]
    return df
def verify_tail(fits,tail):
    t=pd.read_csv(F/'tables/T_F3_mortality_tail_cvar_and_s3.csv').query("tail=='training_M90'")
    err=0.
    s=sample(tail,True)
    for label,method,l in [('Unbuffered','Static',0),('S3','ERM',0),('S3_full','Conformal_S3',1)]:
        a=join(fits,lambda d:issue(d,method,l))
        for j in range(3,6):
            row=t[(t.buffer==label)&(t.portfolio==tiers[j])].iloc[0]
            vals=tailmetrics(a,j,tail,s)
            for key in ['issued_CVaR95','total_CVaR95','issued_trig_pct','default_pct','issued_mean_clawback','mean_clawback']:
                col=key.replace('total_','')
                err=max(err,abs(row[col]-vals[key][0]))
                if 'mean' not in key:
                    ci_col=col.replace('95','').replace('_pct','')
                    err=max(err,max(abs(np.quantile(vals[key][1],[.025,.975])-row[[ci_col+'_lo',ci_col+'_hi']].values)))
    print('Upstream tail max error',err,flush=True)
    assert err<1e-6
    audit['P4_reference_tail_max_abs_diff']=err


matched_blocks=[]

def matched_contracts(name,fits):
    # Keep fitted policies fixed. Apply the population filter before ART pooling.
    scenarios=[(rule,area,1.,'Unbuffered') for rule in ('ART_TREES_pooled','VM0047')
               for area in (400000,10000)]
    scenarios.extend(('VM0047_clawback',10000,2.5,buf)
                     for buf in ('Unbuffered','ERM_S3','Conformal_S3_lam1'))
    for population,mask in [('positive_sinks_375',y>0),('all_blocks_395',np.ones(n,bool))]:
        s=sample(mask)
        b,w,den=s
        assert (mask.sum(),w.shape[1])==((14435,375) if population=='positive_sinks_375' else (17264,395))
        for rule,area,kap,buf in scenarios:
            pooled=rule=='ART_TREES_pooled'
            if buf=='Unbuffered':
                a=join(fits,lambda d:d.pred*d.pars['full',area][int(not pooled)]*fac)
            else:
                a=join(fits,lambda d:issue(d,'ERM' if buf=='ERM_S3' else 'Conformal_S3',1,area))
            gap=a[mask]-yp[mask,None]
            if pooled:
                gap=(agg(gap,b)[:w.shape[1]]/np.bincount(b)[:,None])[b]
            loss=25*((-gap).clip(0)+kap*gap.clip(0))+fees(area)
            gains=loss[:,[0]]-loss
            mean_gains=gains.mean(0)
            order=np.argsort(-mean_gains)
            winner=tiers[int(order[0])]
            runner_up=tiers[int(order[1])]
            row=dict(model=name,population=population,n=int(mask.sum()),blocks=w.shape[1],
                     accounting='issued',window='full',area_ha=area,rule=rule,kappa=kap,buffer=buf,
                     price=25,winner=winner,runner_up=runner_up,F0_ENGS=0.)
            for j in range(1,6):
                v=gains[:,j]
                triple(row,tiers[j]+'_ENGS',(v.mean(),average(v,s)))
            for key,i,j in [('F2_minus_F3',2,3),('F4_minus_F3',4,3),('F5_minus_F4',5,4),
                            ('winner_minus_runner_up',order[0],order[1])]:
                margin=gains[:,i]-gains[:,j]
                triple(row,key,(margin.mean(),average(margin,s)))
            matched.append(row)
            # Preserve the bootstrap block order and the exposure denominator.
            totals=agg(loss,b)[:w.shape[1]]
            blocks=pd.DataFrame(totals,columns=['loss_'+tier for tier in tiers[:6]])
            matched_blocks.append(blocks.assign(block_index=np.arange(len(blocks)),n=np.bincount(b),
                model=name,population=population,rule=rule,area_ha=area,kappa=kap,buffer=buf))

def contracts(name,fits):
    local=[]
    scenarios=[(r,w,method,area) for r in reg[:2] for w in ['inclusive','full'] for method in ['Unbuffered'] for area in ([400000] if r=='R_F1' else [10000])]
    scenarios.extend([('R_F3','full',s,10000) for s in ['Unbuffered','S3','S3_full']])
    scenarios.extend([(r,w,s,area) for area in [50,500] for r,w,s in [('R_F2','inclusive','Unbuffered'),('R_F3','full','S3')]])
    for r,window,method,area in scenarios:
        kap=2.5 if r=='R_F3' else 1.
        rate=join(fits,lambda d:np.broadcast_to(d.pars[window,min(area,10000)][int(r!='R_F1')],(n,6)))
        if method=='Unbuffered':a=join(fits,lambda d:d.pred)*rate*fac
        else:a=join(fits,lambda d:issue(d,'ERM' if method=='S3' else 'Conformal_S3',1,area))
        ok=np.ones(n,bool) if kap>1 else ((y>0)&(win if window=='inclusive' else True))
        s=sample(ok,True);c=fees(area)
        for mode in acc:
            diff=a-(y if mode=='signed' else yp)[:,None]
            if r=='R_F1':
                diff=(agg(diff[ok],bi[ok])/np.bincount(bi[ok],minlength=395).clip(1)[:,None])[bi]
            over=diff[ok].clip(0);under=(-diff[ok]).clip(0)
            loss=25*(under+kap*over)
            benefit=loss[:,[0]]-loss-c+c[0]
            cash=25*(a[ok]-kap*over)-c
            ranks=(-benefit.mean(0)).argsort().argsort()+1
            for j in range(6):
                row=dict(model=name,accounting=mode,regime=r,window=window,buffer=method,kappa=kap,portfolio=tiers[j],area_ha=area,
                   n=int(ok.sum()),blocks=len(set(bi[ok])),price=25,cost=c[j],rank=int(ranks[j]),retention_pct=100*rate[ok,j].mean(),
                   issued_tCO2e=a[ok,j].mean(),loss=loss[:,j].mean(),EVSI=(loss[:,0]-loss[:,j]).mean(),mean_clawback=25*kap*over[:,j].mean())
                for key,v in [('ENGS',benefit[:,j]),('net_revenue',cash[:,j]),('marginal_ENGS',benefit[:,j]-benefit[:,max(0,j-1)])]:
                    triple(row,key,(v.mean(),average(v,s)))
                if area>500:
                    local.append(row);ranking.append(row)
                else:
                    cost0=pool.standalone_usd_ha if area==50 else pool.cooperative_usd_ha
                    assert abs(cost0-(.25+6000/area))<1e-10 and pool.projects==10
                    for metric,gain,dc in [('cash',row['net_revenue']+c[j],c[j]),('ENGS',row['EVSI'],c[j]-c[0])]:
                        row[metric+'_break_even_price']=25*dc/gain if gain>0 else ('zero_by_definition' if dc==0 else 'no_positive_yield')
                    row.update(projects=area//50,plot_cycle_USD=6000,source_F3_cycle_per_ha=cost0,source_F3_annual=cost0/5,source_saving_pct=pool.saving_pct,
                         eligibility='standalone' if area==50 else 'requires contiguous homogeneous R_nt <= 1',eligible_if_gate_fails=area==50,
                         cash_nonnegative=row['net_revenue']>=0,ENGS_nonnegative=row['ENGS']>=0)
                    pooling.append(row)
    if name=='P4':
        cols=['regime','window','buffer','kappa','portfolio']
        compare=pd.DataFrame(local).query("accounting=='signed'").merge(ref,on=cols,validate='one_to_one')
        assert len(compare)==42
        err=max(abs(compare[key+'_x']-compare[key+'_y']).max() for key in ['loss','cost','ENGS','ENGS_lo','ENGS_hi','rank','net_revenue','retention_pct'])
        print('P4 contracts max error',err,flush=True)
        audit['P4_regime_max_abs_diff']=err
        assert err<1e-6
def compare(name,fits,tail):
    x=join(fits,lambda d:d.x)
    err=x[:,:3]-truth
    shared=dict(model=name,n=n,blocks=len(bids),tail_rows=tail.sum(),tail_blocks=len(set(bi[tail])),trigger_pct=100*join(fits,lambda d:d.hot).mean(),
             Net_coverage_pct=100*(abs(err[:,2])<=join(fits,lambda d:d.width)).mean(),sd_M=x[:,3].mean(),sd_Net=x[:,4].mean(),
             max_abs_label_flip_drift=max(z['max_score_drift'] for z in audit['flips'] if z['model']==name),
             base_test='frozen' if name=='P4' else 'outer_refit',CU=0.)
    if name!='P4':
        shared['max_abs_label_flip_drift']=max(shared['max_abs_label_flip_drift'],audit['nested']['max_abs_permuted_prediction_drift'])
    for i,key in enumerate(['P','M','Net']):
        shared[key+'_RMSE']=np.sqrt(np.mean(err[:,i]**2))
        shared[key+'_MAE']=np.abs(err[:,i]).mean()
        shared[key+'_R2']=1-np.mean(err[:,i]**2)/truth[:,i].var()
    for mode in acc:
        row=dict(shared,accounting=mode,**audit['screener'][name])
        for r in reg:
            winner=next(z for z in ranking if z['model']==name and z['accounting']==mode and z['regime']==r and z['rank']==1 and z['window']=='full' and z['buffer']==('S3' if r=='R_F3' else 'Unbuffered'))
            row[r+'_winner']=winner['portfolio'];row[r+'_ENGS']=winner['ENGS']
        for rec in summary:
            if rec['model']==name and rec['accounting']==mode and rec['regime']=='joint' and rec['stratum']=='all' and rec['router']=='Router_With_Abstain':
                row['abstentions']=rec['abstain_count']
                for key in ['gain','lo','hi']:row[rec['comparator']+'_'+rec['unit']+'_'+key]=rec[key]
        for rec in frontier:
            if rec['model']==name and rec['tail']=='training_M90' and rec['portfolio']=='F4' and rec['scheme']!='Static' and rec['multiplier'] in [0.,1.,'fold_hot_cool']:
                prefix={0.:'raw',1.:'full','fold_hot_cool':'erm'}[rec['multiplier']]
                for key in ['issued_CVaR95','issued_CVaR95_reduction','total_CVaR95','issued_trig_pct','issued_net_revenue']:
                    row[prefix+'_'+key]=rec[key]
        comparison.append(row)

def revenue_vs_tail(front):
    keys=['model','portfolio','scheme','multiplier']
    pair=front[(front['tail']=='all')&(front.model!='Nested_Ridge')].merge(
        front[front['tail']=='training_M90'],on=keys,suffixes=('_all','_tail'),validate='one_to_one')
    cols=keys.copy()
    for name in ['issued_net_revenue_all','issued_ENGS_all','net_revenue_all','ENGS_all',
                 'issued_CVaR95_tail','total_CVaR95_tail','signed_clawback_CVaR95_tail']:
        base,group=name.rsplit('_',1)
        cols.extend([name,base+'_lo_'+group,base+'_hi_'+group])
    pair=pair[cols].copy()
    for metric in ['issued_net_revenue_all','issued_ENGS_all','net_revenue_all','ENGS_all']:
        risk='issued_CVaR95_tail' if metric.startswith('issued_') else 'total_CVaR95_tail'
        pair[metric+'_efficient']=False
        for _,g in pair.groupby('model'):
            a=g[metric].values;b=g[risk].values
            pair.loc[g.index,metric+'_efficient']=[not ((a>=x)&(b<=y)&((a>x)|(b<y))).any() for x,y in zip(a,b)]
    assert len(pair)==138
    return pair

def record_findings(pair,df):
    audit['within_accounting']=[z for z in summary+rescored if z['regime']=='joint' and z['unit']=='points'
        and z['router']!='Funnel_replay' and ((z['stratum']=='all' and z['comparator']=='F4')
        or (z['stratum']=='zero' and z['comparator']=='Router_No_Abstain'))]
    p4=pair[(pair.model=='P4')&(pair.portfolio=='F4')]
    dominance=[]
    for z in p4[p4.scheme=='Conformal_S3'].itertuples():
        for h in p4[p4.scheme=='Static'].itertuples():
            if h.issued_net_revenue_all>z.issued_net_revenue_all and h.issued_CVaR95_tail<z.issued_CVaR95_tail:
                dominance.append(dict(conformal_lambda=z.multiplier,static_haircut=h.multiplier,
                    conformal_revenue=z.issued_net_revenue_all,conformal_risk=z.issued_CVaR95_tail,
                    static_revenue=h.issued_net_revenue_all,static_risk=h.issued_CVaR95_tail))
    audit['P4_F4_static_dominance']=dominance
    audit['pooled_F3']=df.query("portfolio=='F3' and area_ha==500 and accounting=='issued'")[
        ['model','regime','window','n','blocks','retention_pct','ENGS']].to_dict('records')

def write_results():
    df=pd.DataFrame(pooling)
    for _,g in df.groupby(['model','accounting','regime','portfolio']):
        a,b=g.sort_values('area_ha').to_dict('records')
        for key in ['ENGS','net_revenue']:
            df.loc[g.index,key+'_crosses_zero']=(a[key]<0<=b[key])
            df.loc[g.index,key+'_pool_gain']=b[key]-a[key]
    front=pareto(pd.DataFrame(frontier))
    pair=revenue_vs_tail(front)
    record_findings(pair,df)
    assert len(matched)==42
    witness=pd.concat(matched_blocks,ignore_index=True)
    assert len(witness)==16170
    path=A/'m4_matched_block_losses.csv.gz'
    witness.to_csv(path,index=False,compression={'method':'gzip','mtime':0})
    audit['matched_witness']=dict(rows=len(witness),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    outputs={'flux395_abstention_router_summary':summary+rescored,'flux395_block_decisions':dec,
             'abstention_value_decomposition':decomposition,'nested_cpu_refit_comparison':comparison,
             'nested_cpu_regime_voi':ranking,'conformal_s3_pareto_frontier':front,
             'all_revenue_vs_tail_risk':pair,'matched_population_contract_decomposition':matched,
             'smallholder_pooling_verified':df,'fold_calibration':calibration}
    audit['outputs']={}
    for key,data in outputs.items():
        table=pd.DataFrame(data)
        file=T/('M4_'+key+'.csv')
        assert not table.isna().any().any(),(key,table.columns[table.isna().any()])
        assert np.isfinite(table.select_dtypes('number').values).all()
        table.to_csv(file,index=False)
        check=pd.read_csv(file)
        assert len(check)==len(table) and not check.isna().any().any() and np.isfinite(check.select_dtypes('number').values).all()
        audit['outputs'][file.name]=dict(rows=len(check),sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    for name in names:
        for mode in acc:
            rows=[r for r in audit['flips'] if r['model']==name and r['accounting']==mode]
            assert sum(r['decisions'] for r in rows)==1185 and not sum(r['drifted'] for r in rows)
    audit.update(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),finite_outputs=True,
        nested=dict(**audit['nested'],outer=5,inner_leave_one_other_fold_out=4,
         base='Raw interval targets and annual covariates only. Outer test forecasts exclude k. Inner training forecasts exclude k and j. No transfer of fitted parameters.',
         controls='Nested F1 uses an interval satellite ridge proxy. F2 deduction uses a direct net RidgeCV proxy. The anchor is interval MSE from inner forecasts. F0 uses training continent means. F5 sigma is 0.62. P4 uses frozen controls and ladder.',
         dispersion='Population SD over three matched bootstrap draws for HGBR and Ridge. Ridge point forecasts use the full training subset at each split.',
         timing='Averages weighted by fraction of intervals covering each year, (floor(t1),t2] and five years through floor(t1). Bands inside interval only. No coordinate inputs. Geography only for splits, jurisdictional priors and variograms. Spatial retrospective design assumes signals available before procurement.'),
        interpretation=dict(P4='Conditional frozen forecast replay. Permutation tests cannot establish independence of historical upstream training.',
          normalization='100 times block loss divided by the original six-tier mean within regime. Positive gain favors router. Equal weights across blocks and regimes. USD per hectare per year. F1 pools positive rows and F2 averages positive rows. Empty positive sets incur fees only.',
          design='Logistic threshold 0.5 for diagnostics. Expected USD minimization uses class-conditional ridge risk plus fees and the common signed source term. Fixed7 and Fixed6 minimize training mean normalized loss jointly across regimes. F4 is the literal benchmark. Equal weights are lotteries.',
          source='Signed R_F3 adds 62.5 times negative net magnitude to every nonnegative action, even abstention. Issued-only abstention pays only 25 times positive net. Signed and issued ENGS vs same-policy F0 therefore coincide.',
          intervals='Paired percentile bootstrap on fixed cross-fitted outcomes. Router draws blocks within stratum. Legacy joint all-block points use original random.Random draws and sorted indices 250 and 9749 in both conventions. Tail draws 194 whole blocks, all draws 395. Upstream tail check separately draws 395. CVaR uses fractional worst 5% mass.',
          matched='Full window, issued accounting, ENGS vs same-policy F0. Filter before pooling. ART pools within block after clipping the target at zero. VM uses area-specific deductions. Landscape-year means and paired margins resample the 375 or 395 represented blocks. Original regime rows retain their 395-block bootstrap.',
          tail='issued_CVaR95 uses issued clawback. total_CVaR95 includes under-crediting and signed deficit. signed_clawback_CVaR95 isolates signed clawback. Fees enter revenue and mean loss. Reductions are unbuffered minus buffered. Pareto flags maximize revenue or ENGS and minimize corresponding CVaR within model and cohort. Ridge has endpoint diagnostics only.',
          pooling='Conditional on contiguous homogeneous projects with R_nt <= 1. No parcel-level gate observations. Cycle cost divided by five differs from portfolio fees. Cash and ENGS are separate tests.'))
    (A/'m4_receipt.json').write_text(json.dumps(audit,indent=2,allow_nan=False,default=lambda v:v.item()),encoding='utf-8')
    print('Verified',[(k,v['rows']) for k,v in audit['outputs'].items()],flush=True)
def main():
    for directory in (T,A,TMP):directory.mkdir(exist_ok=True)
    read()
    baseline()
    raw()
    load_physics()
    out=fit_models()
    for name,xx in zip(names,[[frz]*5,*out]):
        fits=downstream(name,xx)
        tail=join(fits,lambda d:mort>=d.m90)
        assert np.array_equal(tail,held['tail']) and tail.sum()==1727 and len(set(block[tail]))==194
        contracts(name,fits)
        matched_contracts(name,fits)
        if name=='P4':verify_tail(fits,tail)
        tail_sweep(name,fits,tail)
        compare(name,fits,tail)
    write_results()
if __name__=='__main__':
    main()
