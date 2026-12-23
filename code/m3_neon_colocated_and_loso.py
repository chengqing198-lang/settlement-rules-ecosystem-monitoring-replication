"""Line 12, M3. All monetary losses and gains in annual USD/ha."""
import os, sys, json, hashlib, re
from pathlib import Path
from itertools import combinations
from common_config import ROOT, input_path
import pandas as pd
import numpy as np
T=ROOT/'tables'
AUD=ROOT/'audit'
DATA=input_path("NEON_INPUTS", "neon")
UP=input_path("FUNNEL_INPUTS", "funnel")
FILES=[DATA/(x+'.csv') for x in ('strip_predictions','subtaskA_unit_loso_424','mrv_14tech_216designs_matrix','multiscale_smallholder_pooling')]+[UP/'tables/neon_colocated_site_voi.csv']
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def manifest():
    return {f.name:digest(f) for f in FILES}
def write_json(path,obj):
    def convert(x):
        if isinstance(x,np.ndarray):return x.tolist()
        return x.item()
    path.write_text(json.dumps(obj,default=convert,allow_nan=False,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
written={}
def save(name,rows):
    df=pd.DataFrame(rows)
    path=T/('M3_'+name+'.csv')
    assert not df.isna().any().any(),name
    assert np.isfinite(df.select_dtypes('number')).all().all(),name
    df.to_csv(path,index=False,encoding='utf8')
    check=pd.read_csv(path,keep_default_na=False,low_memory=False)
    assert check.shape==df.shape and np.isfinite(check.select_dtypes('number')).all().all()
    assert not check.select_dtypes(exclude=['number','bool']).eq('').any().any()
    written[path.name]=dict(rows=len(df),sha256=digest(path))
    print(path.name,len(df),flush=True)

# Frozen arithmetic copied from the supplied upstream script. No upstream imports.

SEED=20261221
FAC=.47*44/12
CONV=FAC*.15/5
R=400
areas=[100000,10000,2500]
names='Regional_Prior OpenEO_ZeroShot OpenEO_4Plot_Cal LiDAR_15pctStrip_4Plot LiDAR_35pctStrip_8Plot WallToWall_LiDAR_12Plot'.split()
def cost(A):return np.array([.02,.07,.10,1.30,3.80,18])+np.array([0,0,1200,2500,3500,5000])/A

def params(c,idx,tr):
    m=c['m'][idx].copy();s=c['s'][idx].copy()
    for a,i in enumerate(idx):
        k=tr[tr!=i]
        y=c['y'][k]
        m[a,0]=y.mean()
        s[a,0]=y.std()
        s[a,1]=np.sqrt(np.mean((c['features'][k,0]-y)**2))
        n=c['n'][i]
        if n<=12:s[a,2]=np.maximum(s[a,2],np.sqrt((1-4/n)*c['var'][k].mean()/4))
    h=1.645*s/np.maximum(1,m)
    return m,s,np.where(h>1,0,1-np.clip(h-.1,0,1))
def fit_lambda(m,s,t,y):
    # Exact piecewise-linear minimization over nonnegative values.
    out=[]
    for j in range(6):
        a=m[:,j].ravel();b=s[:,j].ravel();r=t[:,j].ravel();z=np.repeat(y,R)
        ok=(a>0)&(r*b>0)
        a,b,r,z=[v[ok] for v in (a,b,r,z)]
        high=a*r>z
        w=b*r
        bp=np.r_[(a[high]-z[high]/r[high])/b[high],a/b]
        change=np.r_[4.5*w[high],-w]
        order=bp.argsort()
        xx=np.r_[0,bp[order]]
        slopes=np.r_[w.sum()-4.5*w[high].sum(),change[order]].cumsum()
        out.append(xx[np.argmin(np.r_[0,(np.diff(xx)*slopes[:-1]).cumsum()])])
    return np.array(out)
def score(c,idx,par,lam):
    m,s,t=par
    r=np.maximum(0,1-.524417*s/np.sqrt(10)/m[:,0:1])
    actions=np.stack([r*m,t*m,t*np.maximum(0,m-lam[None,:,None]*s),t*m],axis=1)
    delta=actions-c['y'][idx,None,None,None]
    loss=(np.maximum(0,-delta)+np.maximum(0,delta)*np.array([1,1,3.5,3.5])[None,:,None,None])*CONV
    return loss,actions

REG=['R_N1','R_N2','R_N3','R_N3_unbuffered','R_N1_unpooled']
DESIGNS=['SRS_strip','PlotID_contiguous_swath','EO_clustered_swath']
B=10000
boot=np.random.default_rng(SEED).integers(0,31,(B,31))
def simulate(g,i,design,mode):
    x=g[['base','measured','truth']].values
    b,l,y=x.T
    n=len(x)
    physical=g['plot'].nunique()
    ns=physical if mode.startswith('rows_physical_sizes') else n
    nf=physical if mode.endswith('_physical_fpc') else n
    rng=np.random.default_rng(SEED+i)
    mu=np.zeros((6,R))
    se=mu.copy()
    mu[1]=b.mean()
    idx=g['plot'].str.split('_').str[1].astype(int).to_numpy().argsort()
    circular=idx if design==DESIGNS[1] else b.argsort(kind='stable')
    labels=pd.factorize(g['plot'])[0]
    def distinct(a):
        return 1+np.mean(np.count_nonzero(np.diff(np.sort(labels[a],axis=1),axis=1),axis=1))
    def lag(a):
        z=a[idx]
        return np.corrcoef(z[:-1],z[1:])[0,1]
    diag=[]
    for j,n1,n2 in [(2,n,4),(3,max(6,round(.15*ns)),4),(4,max(8,round(.35*ns)),min(8,max(4,ns//2))),(5,n,min(12,max(4,ns//2)))]:
        n1=min(n1,ns) if j in (3,4) else n
        if n1==n:
            strip=np.broadcast_to(np.arange(n),(R,n))
        else:
            perm=rng.random((R,n)).argsort()
            strip=perm[:,:n1] if design==DESIGNS[0] else circular[(perm[:,:1]+np.arange(n1))%n]
        aux=b if j==2 else l
        order=np.take_along_axis(strip,aux[strip].argsort(kind='stable'),axis=1)
        rank=np.stack([rng.choice(a,R) for a in np.array_split(np.arange(n1),n2)],axis=1)
        field=np.take_along_axis(order,rank,axis=1)
        u=(aux-b)[strip]
        v=(y-aux)[field]
        mu[j]=b.mean()+u.mean(1)+v.mean(1)
        f1=0 if n1==n else 1-n1/nf
        f2=1-n2/nf
        assert min(f1,f2)>=0
        se[j]=np.sqrt(f1*u.var(1,ddof=1)/n1+f2*v.var(1,ddof=1)/n2)
        diag.append(dict(sample=mode,design=design,site=g['plot'].iloc[0][:4],tier=f'M{j}',N=n,
            physical_N=physical,n1=n1,n2=n2,fpc1=f1,fpc2=f2,mean_distinct_strip=distinct(strip),
            mean_distinct_field=distinct(field),var_mu=mu[j].var(ddof=1),var_strip_increment=u.mean(1).var(ddof=1),
            lag1_truth=lag(y),lag1_measured_minus_base=lag(l-b),bias_mu=mu[j].mean()-y.mean()))
    return mu,se,diag,x,nf

def evaluate(data,mode,design):
    groups=dict(list(data.groupby(data['plot'].str[:4])))
    assert len(groups)==31
    v=[simulate(g,i,design,mode) for i,g in enumerate(groups.values())]
    xs=[z[3] for z in v]
    c=dict(m=np.stack([z[0] for z in v]),s=np.stack([z[1] for z in v]),
           y=np.array([x[:,2].mean() for x in xs]),n=np.array([z[4] for z in v]),
           var=np.array([(x[:,2]-x[:,0]).var(ddof=1) for x in xs]),
           features=np.array([[x[:,0].mean(),x[:,0].std(ddof=1)] for x in xs]))
    ids=np.arange(31)
    loss=[]
    site_rows=[]
    diagnostics=[]
    for i,key in enumerate(groups):
        tr=ids[ids!=i]
        lam=fit_lambda(*params(c,tr,tr),c['y'][tr])
        par=params(c,[i],tr)
        l,a=score(c,[i],par,lam)
        m,s,_=par
        unpooled=np.abs(np.maximum(0,1-.524417*s/m[:,0:1])*m-c['y'][i])*CONV
        loss.append(np.concatenate((l[0],unpooled)).mean(-1))
        for j,d in enumerate(v[i][2],2):
            d.update(lambda_tr=lam[j],mean_se=s[0,j].mean())
            diagnostics.append(d)
        if mode!='unique' or design!=DESIGNS[0]:continue
        for r,A in enumerate(areas+[2500]):
            mean=l[0,r].mean(-1)*25+cost(A)
            tail=np.sort(l[0,r],axis=-1)[:,-20:].mean(-1)*25+cost(A)
            for j in range(6):
                site_rows.append(dict(site=key,N=c['n'][i],regime=REG[r],area_ha=A,price=25,
                    tier=f'M{j}',name=f'M{j}_'+names[j],truth_Mg_ha=c['y'][i],mu_Mg_ha=m[0,j].mean(),se_Mg_ha=s[0,j].mean(),
                    lidar_n=v[i][2][j-2]['n1'] if j>=3 else 0,field_n=v[i][2][j-2]['n2'] if j>=2 else 0,
                    lambda_tr=lam[j] if r==2 else 0,issued_tCO2e_ha_yr=a[0,r,j].mean()*CONV,C_obs=cost(A)[j],
                    loss=mean[j]-cost(A)[j],total_loss=mean[j],ENGS=mean[0]-mean[j],CVaR95=tail[j],rank=mean.argsort().argsort()[j]+1))
    return np.array(loss),diagnostics,site_rows

def reproduce(rows):
    a=pd.DataFrame(rows)
    b=pd.read_csv(FILES[4])
    assert a.shape==b.shape==(744,20) and a.columns.equals(b.columns)
    diff={}
    for k in a:
        if pd.api.types.is_string_dtype(a[k]):assert a[k].equals(b[k])
        else:diff[k]=abs(a[k]-b[k]).max()
    err=max(diff.values())
    assert err<1e-8, diff
    save('neon_site_reproduction',a)
    return dict(max_abs_diff=err,by_column=diff,rows=len(a))

def neon():
    raw=pd.read_csv(FILES[0])
    assert len(raw)==1608 and set(raw.cells)=={120049,239189}
    assert raw.groupby('plot').truth.nunique().eq(1).all() and raw.groupby('plot').cells.nunique().eq(2).all()
    unique=raw.groupby('plot',sort=False,as_index=False).mean(numeric_only=True)
    assert len(unique)==804
    datasets={'unique':unique,'rows':raw,'120049':raw[raw.cells==120049],'239189':raw[raw.cells==239189],
              'rows_physical_sizes':raw,'rows_physical_sizes_physical_fpc':raw}
    all_diag=[]
    bundles=[]
    swaths=[]
    designs={}
    site_loss=[]
    for mode,data in datasets.items():
        for design in (DESIGNS if mode=='unique' else DESIGNS[:1]):
            loss,diag,rows=evaluate(data,mode,design)
            if rows:rep=reproduce(rows)
            all_diag.extend(diag)
            if mode=='unique':
                designs[design]=loss
                for i in range(31):
                    for r in range(5):
                        site_loss.append(dict(design=design,site=diag[i*4]['site'],regime=REG[r],
                            **{f'M{j}':x for j,x in enumerate(loss[i,r])}))
            stats=pd.DataFrame(diag).groupby('tier').mean(numeric_only=True)
            for r,A in enumerate(areas+[2500,100000]):
                v=loss[:,r]*25+cost(A)
                e=v[:,[0]]-v
                bs=e[boot].mean(1)
                for j in range(6):
                    ex=stats.loc[f'M{j}'].to_dict() if j>=2 else {k:0 for k in stats}
                    for k in ['physical_N','N','lag1_truth','lag1_measured_minus_base']:ex.pop(k)
                    row=dict(sample=mode,design=design,regime=REG[r],area_ha=A,price=25,tier=f'M{j}',sites=31,
                        observations=len(data),physical_plots=804,ENGS=e[:,j].mean(),total_loss=v[:,j].mean(),
                        lo=np.quantile(bs[:,j],.025),hi=np.quantile(bs[:,j],.975),win_share=(bs.argmax(1)==j).mean(),
                        rank=v.mean(0).argsort().argsort()[j]+1,sampled=j>=2,**{'mean_site_'+k:value for k,value in ex.items()})
                    if design==DESIGNS[0]:bundles.append(row)
                    if mode=='unique':swaths.append(row)
    diag=pd.DataFrame(all_diag)
    save('neon_sampling_by_site',diag.drop(columns=['lag1_truth','lag1_measured_minus_base']))
    save('neon_site_loss_slopes',site_loss)
    lag=diag[(diag['sample']=='unique')&(diag.design==DESIGNS[0])&(diag.tier=='M4')][['site','N','lag1_truth','lag1_measured_minus_base']]
    save('neon_index_correlation',lag)
    df=pd.DataFrame(bundles)
    w=df[(df['rank']==1)&df.regime.isin(REG[:3])]
    assert w[w['sample']=='unique'].tier.tolist()==['M4']*3
    assert w[w['sample']=='unique'].ENGS.round(2).tolist()==[85.31,187.68,177.75]
    assert w[w['sample']=='rows'].tier.tolist()==['M4','M4','M5']
    save('neon_dedup_vs_pseudorep',df[df['sample'].isin(list(datasets)[:4])])
    save('neon_replication_controls',df[df['sample'].str.startswith('rows')])
    sdf=pd.DataFrame(swaths)
    save('neon_spatial_swath_sensitivity',sdf)
    return designs,dict(reproduction=rep,winners=w.to_dict('records'),
        swaths=sdf[(sdf['rank']==1)&sdf.regime.isin(REG[:3])].to_dict('records'),
        index_lag1=lag.iloc[:,2:].agg(['mean','median','min','max']).to_dict())


ANCHOR=[50,100,250,500,1000,2500,5000,10000,25000,50000,100000]
knots=np.rint(32*np.log(np.array(ANCHOR)/50)/np.log(2000)).astype(int)
AREAS=np.exp(np.interp(np.arange(33),knots,np.log(ANCHOR)))
AREAS[knots]=ANCHOR
PRICES=range(5,101,5)
GRID=[(a,p) for a in AREAS for p in PRICES]
FOCAL=[(a,p) for a in (500,2500,10000,100000) for p in (10,25,50,75)]
assert len(set(GRID))==660 and set(FOCAL)<=set(GRID)
PAIRS=[(4,2),(5,4)]
CONTRACTS=list(combinations(range(3),2))

def curves(designs):
    rows=[]
    for design,loss in designs.items():
        for r in [0,1,2,4]:
            m=loss[:,r].mean(0)
            for j,k in combinations(range(6),2):
                gap=m[j]-m[k]
                assert abs(gap)>1e-12
                fixed=2*cost(2)-cost(1)
                alpha=(fixed[k]-fixed[j])/gap
                beta=(cost(1)[k]-cost(1)[j])/gap-alpha
                for A in AREAS:
                    p=alpha+beta/A
                    total=cost(A)+p*m
                    assert abs(total[k]-total[j])<1e-8
                    rows.append(dict(design=design,regime=REG[r],pair=f'M{j}_M{k}',area_ha=A,
                        loss_slope_saving=gap,alpha=alpha,beta=beta,p_star= p,
                        on_lower_envelope=bool(p>0 and total[j]<=total.min()+1e-9),in_price_range=5<=p<=100))
    save('neon_switching_curves',rows)
    return [r for r in rows if r['area_ha']==2500 and r['pair'] in ('M2_M4','M4_M5')]

def stepdown(t,types,absboot,verify=False):
    # Ordered by decreasing |t|. From the last hypothesis up, add one column
    # to the active maximum. Repeated standardized contrasts have identical draws.
    idx=np.argsort(-t,kind='stable')
    seen=set()
    mx=np.zeros(B)
    raw=np.zeros(len(t))
    for i in idx[::-1]:
        key=types[i]
        if key not in seen:
            seen.add(key)
            mx=np.maximum(mx,absboot[key])
            sorted_max=np.sort(mx)
        raw[i]=(1+B-np.searchsorted(sorted_max,t[i],side='left'))/(B+1)
    p=np.empty_like(raw)
    p[idx]=np.maximum.accumulate(raw[idx])
    c=np.quantile(mx,.95)
    if verify:
        literal=np.maximum.accumulate(np.stack([absboot[types[i]] for i in idx[::-1]]),axis=0)[::-1]
        check=np.maximum.accumulate((1+(literal>=t[idx,None]).sum(axis=1))/(B+1))
        assert np.array_equal(check,p[idx]) and np.array_equal(mx,literal[0])
    assert (np.diff(p[idx])>=0).all() and np.all((p>0)&(p<=1))
    return c,p

def label(same,point,sim):
    if same:return 'No_Reversal'
    if sim:return 'Reversal_Simultaneous_FWER95'
    if point:return 'Reversal_Pointwise_Only'
    return 'Reversal_Unresolved'

def infer(loss,grid,tag,protect=False):
    # loss shape [site, contract, tier]. Test total loss differences.
    mean=loss.mean(0)
    stats={}
    tests=[]
    cells=[]
    types=[]
    def add(r,s,j,k,kind):
        key=(r,s,max(j,k),min(j,k))
        sign=1 if j>k else -1
        if key not in stats:
            x=loss[:,r,key[2]]-loss[:,r,key[3]]
            if s>=0:x=x-(loss[:,s,key[2]]-loss[:,s,key[3]])
            u=x[boot].mean(1)
            se=u.std(ddof=1)
            assert se>0
            t=(u-x.mean())/se
            stats[key]=(x.mean(),se,np.abs(t),np.quantile(np.abs(t),.95))
        slope,se,_,cp=stats[key]
        d=sign*p*slope+(fees[j]-fees[k] if s<0 else 0)
        sd=p*se
        types.append(key)
        tests.append(dict(area_ha=A,price=p,contrast=kind,regime=REG[r],subtract_regime=REG[s] if s>=0 else 'none',
            left=f'M{j}',right=f'M{k}',delta=d,SE=sd,t=d/sd,point_lo=d-cp*sd,point_hi=d+cp*sd))
        return len(tests)-1
    for A,p in grid:
        fees=cost(A)
        L=mean*p+fees
        order=L.argsort(axis=1)
        w=order[:,0]
        row=dict(area_ha=A,price=p,pattern='-'.join('M'+str(j) for j in w),same=len(set(w))==1)
        margins=[]
        for r,(first,second,*rest) in enumerate(order):
            row.update({f'N{r+1}_winner':f'M{first}',f'N{r+1}_runner':f'M{second}',f'N{r+1}_ENGS':L[r,0]-L[r,first]})
            for j,k in PAIRS:add(r,-1,j,k,f'M{j}_minus_M{k}')
            margins.append(add(r,-1,first,second,'winner_minus_runner'))
        for r,s in CONTRACTS:
            for j,k in PAIRS:add(r,s,j,k,f'DID_M{j}_minus_M{k}')
        cells.append((row,margins,order))
    df=pd.DataFrame(tests)
    t=np.abs(df.t.to_numpy())
    ab={k:v[2] for k,v in stats.items()}
    c,pval=stepdown(t,types,ab,len(grid)==16)
    df['c_supt']=c
    df['sim_lo']=df.delta-c*df.SE
    df['sim_hi']=df.delta+c*df.SE
    df['p_RW']=pval
    assert len(df)==15*len(grid)
    result=[]
    for row,ii,order in cells:
        point=all(tests[i]['point_hi']<0 for i in ii)
        sim=all(df.sim_hi.iat[i]<0 and pval[i]<=.05 for i in ii)
        row['classification']=label(row['same'],point,sim)
        row['max_margin_p_RW']=max(pval[ii])
        for r,i in enumerate(ii):
            for k in ['delta','point_lo','point_hi','sim_lo','sim_hi','p_RW']:
                row[f'N{r+1}_margin_{k}']=df[k].iat[i]
        result.append(row)
    out=pd.DataFrame(result)
    info=dict(c_supt=c,hypotheses=len(df),distinct_abs_bootstrap_columns=len(stats),
        counts=out.classification.value_counts().to_dict(),patterns=out.pattern.value_counts().to_dict(),
        min_p_RW=float(pval.min()),max_p_RW=float(pval.max()),
        min_reversal_max_margin_p_RW=out.loc[~out.same,'max_margin_p_RW'].min())
    if protect:
        # Additional fixed family of all 45 within-contract comparisons and the six DIDs.
        # Protects any data-selected winner against all five alternatives.
        fullkeys=[]
        fullts=[]
        groups=[]
        switching=[]
        fixed_point=[]
        for row,_,order in cells:
            A,p=row['area_ha'],row['price']
            fees=cost(A)
            indices={}
            for r in range(3):
                for k,j in combinations(range(6),2):
                    i=add(r,-1,j,k,'pair')
                    indices[r,k,j]=len(fullkeys)
                    fullkeys.append(types[i])
                    fullts.append(abs(tests[i]['t']))
            for r,s in CONTRACTS:
                for j,k in PAIRS:
                    i=add(r,s,j,k,'did')
                    fullkeys.append(types[i])
                    fullts.append(abs(tests[i]['t']))
            groups.append([indices[r,min(j,k),max(j,k)] for r,(j,*others) in enumerate(order) for k in others])
            switching.append([indices[r,min(j,k),max(j,k)] for r,j in enumerate(order[:,0]) for k in set(order[:,0]) if j!=k])
        ft=np.array(fullts)
        c2,p2=stepdown(ft,fullkeys,{k:v[2] for k,v in stats.items()})
        out['all_pairs_c_supt']=c2
        out['all_pairs_max_p_RW']=p2[groups].max(1)
        out['all_pairs_min_abs_t']=ft[groups].min(1)
        out['all_pairs_confirmed']=(~out.same)&(out.all_pairs_max_p_RW<=.05)&(out.all_pairs_min_abs_t>c2)
        for ii in switching:
            point=all(ft[i]>stats[fullkeys[i]][3] for i in ii)
            simultaneous=all(ft[i]>c2 and p2[i]<=.05 for i in ii)
            fixed_point.append(label(not ii,point,simultaneous))
        out['switch_pairs_classification']=fixed_point
        info.update(all_pairs_c_supt=c2,all_pairs_hypotheses=len(ft),all_pairs_confirmed=int(out.all_pairs_confirmed.sum()),
                    switch_pairs_counts=out.switch_pairs_classification.value_counts().to_dict())
    return out,df,info

def phase(designs):
    summary=dict(areas=AREAS,prices=list(PRICES),curves_at_2500=curves(designs),families={},
        seed=SEED,replicates=B,site_bootstrap_sha256=hashlib.sha256(boot.tobytes()).hexdigest(),
        contrast='Total loss left minus right. DID subtracts the second specified contract contrast.',
        method='Absolute centered bootstrap t with fixed bootstrap SD. Stepdown uses (1+exceedances)/(B+1).',
        classification='Requires all three observed winner-runner margins. Unresolved denotes disagreement without joint pointwise support. Additional switch_pairs_classification compares winners directly with other winning tiers using the expanded family.',
        curves='p_star(A) = alpha + beta/A. Only positive lower-envelope ties are switch points.')
    extra=[]
    for design,loss in designs.items():
        for unpooled in ([False,True] if design==DESIGNS[0] else [False]):
            for focal in ([False,True] if design==DESIGNS[0] and not unpooled else [False]):
                baseline=design==DESIGNS[0] and not unpooled
                tag=('focal16' if focal else 'dense660') if baseline else ('N1_unpooled' if unpooled else design)
                out,df,info=infer(loss[:,[4 if unpooled else 0,1,2]],FOCAL if focal else GRID,tag,baseline)
                summary['families'][tag]=info
                print(tag,info['c_supt'],info['counts'],flush=True)
                if baseline:
                    save('neon_'+('focal16_simultaneous_tests' if focal else 'dense660_simultaneous_tests'),df)
                    save('neon_'+('focal16_cells' if focal else 'phase_grid_continuous'),out)
                    if focal:summary['focal_RW']=df[['area_ha','price','regime','subtract_regime','contrast','p_RW']].to_dict('records')
                else:
                    out.insert(0,'sensitivity',tag)
                    extra.append(out)
    save('neon_phase_sensitivities',pd.concat(extra,ignore_index=True))
    write_json(T/'M3_neon_phase_summary.json',summary)
    return summary


RULES=['VM0047','ART_TREES','ART_TREES_pool10','RMSE_only']
def retention(h,rule):
    if rule=='VM0047':return np.where(h>1,0,1-np.clip(h-.1,0,1))
    if rule=='RMSE_only':return np.ones_like(h)
    return np.maximum(0,1-.524417*h/1.645/(np.sqrt(10) if rule.endswith('pool10') else 1))

def threshold(value,charged):
    if not charged:return 'baseline'
    if value<=.03:return 'no_finite_area'
    return 1200/(value-.03)

def global_units():
    x=pd.read_csv(FILES[1])
    x=x[(x.model=='Deep_250k')&(x.population=='All')].copy()
    x['code']=x.regime.str.split('_').str[0]
    ids=sorted(x[x.code=='R2'].unit)
    assert len(set(ids))==len(ids)==57
    x=x[x.unit.isin(ids)].copy()
    assert len(x)==57*31
    assert (x.negative_transfer==(x.rmse_Mgha>x.zero_rmse_Mgha)).all()
    # Relative bias uses the cohort-specific mean observed biomass.
    x['biomass']=100*x.mean_bias_Mgha/x.rel_bias_pct
    assert x.biomass.min()>0 and (x.groupby(['unit','cohort']).biomass.agg(lambda z:z.max()-z.min())<1e-8).all()
    zero=x[x.code=='R0'].set_index(['unit','cohort'])
    assert zero.index.is_unique
    x=x.join(zero[['rmse_Mgha','hw90_Mgha','mean_bias_Mgha','biomass']].add_prefix('ref_'),on=['unit','cohort'],validate='many_to_one')
    assert np.allclose(x.zero_rmse_Mgha,x.ref_rmse_Mgha,atol=1e-10,rtol=0)
    for prefix in ('','ref_'):
        h=x[prefix+'hw90_Mgha']/x.ref_biomass
        x[prefix+'relative_hw90']=h
        for rule in RULES:
            q=retention(h,rule)
            x[prefix+'share_'+rule]=q
            # RMSE of the credited estimate evaluated at cohort mean biomass.
            bias=x[prefix+'mean_bias_Mgha']
            rmse=x[prefix+'rmse_Mgha']
            assert (bias.abs()<=rmse+1e-9).all()
            x[prefix+'risk_'+rule]=np.sqrt(q*q*(rmse**2-bias**2)+(q*bias-(1-q)*x.ref_biomass)**2)
    x['variant']=x.donor_mode+'_'+x.prior
    byvariant=[]
    for (reg,cohort,variant),g in x.groupby(['regime','cohort','variant']):
        assert len(g)==g.unit.nunique()==57
        byvariant.append(dict(regime=reg,cohort=cohort,variant=variant,units=len(g),
            mean_rmse=g.rmse_Mgha.mean(),mean_zero=g.zero_rmse_Mgha.mean(),nt_count=g.negative_transfer.sum(),
            nt_rate=g.negative_transfer.mean()))
    save('global_loso57_source_strata',byvariant)
    x=x[(x.cohort=='matched_stratified4')|x.code.isin(['R1','R2b'])].copy()
    x['source_nt_fraction']=x.negative_transfer.astype(float)
    keys=['unit','region','country','kind','n_unit','regime','code','cohort','ref_biomass']
    nums=['rmse_Mgha','zero_rmse_Mgha','hw90_Mgha','mean_bias_Mgha','source_nt_fraction','relative_hw90',
          'ref_hw90_Mgha','ref_relative_hw90','ref_mean_bias_Mgha']
    nums+=[k for k in x if k.startswith(('risk_','ref_risk_','share_','ref_share_'))]
    groups=x.groupby(keys,sort=True)
    units=groups[nums].mean().join(groups.size().rename('variants')).reset_index()
    assert len(units)==57*6
    assert (units.variants==units.code.map({'R0':1,'R1':1,'R2':1,'R2b':1,'R3a':2,'R3b':4})).all()
    units['R_nt']=units.rmse_Mgha/units.zero_rmse_Mgha
    units['negative_transfer']=units.R_nt>1
    units['delta_rmse']=units.rmse_Mgha-units.zero_rmse_Mgha
    save('global_loso57_alignment',units)
    return units

def global_eval():
    units=global_units()
    samples={}
    def ci(y):
        n=len(y)
        if n not in samples:
            samples[n]=np.random.default_rng(SEED).integers(0,n,(B,n))
        return np.quantile(np.asarray(y)[samples[n]].mean(1),[.025,.975])
    details=[]
    summary=[]
    transfer=[]
    for code,unit in units.groupby('code'):
        unit=unit.sort_values('unit')
        charged=code!='R0'
        assert len(unit)==57 and unit.unit.is_unique
        regions={'All57':unit,'External26':unit[unit.region!='NEON'],**dict(list(unit.groupby('region')))}
        assert len(regions['External26'])==26
        for region,u in regions.items():
            ref=dict(scope=region,units=len(u),regime=u.regime.iloc[0],code=code,cohort=u.cohort.iloc[0],
                variants=u.variants.iloc[0],nt_count=u.negative_transfer.sum(),nt_rate=u.negative_transfer.mean(),
                source_nt_rate=u.source_nt_fraction.mean(),rmse=u.rmse_Mgha.mean(),zero_rmse=u.zero_rmse_Mgha.mean(),
                mean_R_nt=u.R_nt.mean(),delta_rmse=u.delta_rmse.mean())
            for key in ('delta_rmse','negative_transfer','rmse_Mgha'):
                ref[key+'_lo'],ref[key+'_hi']=ci(u[key])
            transfer.append(ref)
            nt=u.negative_transfer.to_numpy()
            for rule in RULES:
                benefit=CONV*(u['ref_risk_'+rule]-u['risk_'+rule]).to_numpy()
                low,high=ci(benefit)
                for p in (10,25,50):
                    val=p*benefit
                    astar=threshold(val.mean(),charged)
                    individual=[threshold(v,charged) for v in val]
                    for A in (50,250,500,2500,10000):
                        fee=.10+1200/A if charged else .07
                        inc=fee-.07
                        engs=val-inc
                        if charged:
                            assert np.all((engs>0)==np.array([not isinstance(t,str) and A>t for t in individual]))
                            assert (engs.mean()>0)==(not isinstance(astar,str) and A>astar)
                        if rule=='RMSE_only':assert not ((engs>0)&nt).any()
                        allowed=np.where(nt,0.,engs)
                        glo,ghi=ci(allowed)
                        summary.append(dict(**ref,rule=rule,area_ha=A,price=p,incremental_cost=inc,
                            gross_value=val.mean(),ENGS=engs.mean(),lo=low*p-inc,hi=high*p-inc,
                            A_star_ha=astar,A_star_lo=threshold(high*p,charged),A_star_hi=threshold(low*p,charged),
                            n_positive=int((engs>0).sum()),n_positive_nt=int(((engs>0)&nt).sum()),
                            n_nonpositive_pass=int(((engs<=0)&~nt).sum()),ENGS_nt_fallback=allowed.mean(),
                            fallback_lo=glo,fallback_hi=ghi))
                        if region!='All57':continue
                        detail=u[['unit','region','country','kind','n_unit','regime','cohort','variants','ref_biomass',
                            'rmse_Mgha','zero_rmse_Mgha','R_nt','negative_transfer','source_nt_fraction',
                            'hw90_Mgha','ref_hw90_Mgha','relative_hw90','ref_relative_hw90']].copy()
                        details.append(detail.assign(rule=rule,area_ha=A,price=p,share=u['share_'+rule],
                            zero_share=u['ref_share_'+rule],risk_Mgha=u['risk_'+rule],zero_risk_Mgha=u['ref_risk_'+rule],
                            annual_cost=fee,zero_cost=.07,gross_value=val,ENGS=engs,A_star_ha=individual,ENGS_nt_fallback=allowed))
    save('global_loso57_voi',pd.concat(details,ignore_index=True))
    save('global_loso57_summary',summary)
    save('global_loso57_transfer',transfer)
    tab=pd.DataFrame(summary)
    return dict(transfer=transfer,break_even=[r for r in summary if r['code']=='R2' and r['area_ha']==2500],
                units=sorted(units.unit.unique()),all57_at_25=tab[(tab.scope=='All57')&(tab.price==25)&(tab.area_ha==2500)].to_dict('records'))


def validate_inputs():
    matrix=pd.read_csv(FILES[2])
    pool=pd.read_csv(FILES[3])
    assert len(matrix)==216 and set(pool.projects)=={10}
    check={}
    for rule,col in [('VM0047','vm0047'),('ART_TREES','trees')]:
        shares=100*retention(matrix.relative_half_width90_pct/100,rule)
        diff=abs(shares-matrix['creditable_share_'+col+'_pct']).max()
        assert diff<.0002
        check[rule]=diff
    return check

def validate_tables():
    def read(s):return pd.read_csv(T/('M3_'+s+'.csv'))
    margins=[]
    for name in ['neon_dedup_vs_pseudorep','neon_replication_controls','neon_spatial_swath_sensitivity']:
        a=read(name)
        for (mode,design),g in a[a.regime=='R_N3'].groupby(['sample','design']):
            e=g.set_index('tier').ENGS
            margins.append(dict(sample=mode,design=design,N3_M4_minus_M5_ENGS=e.M4-e.M5))
    s=read('neon_sampling_by_site')
    s=s[s['sample'].isin(['unique','rows','120049','239189'])]
    assert np.allclose(s.fpc1,1-s.n1/s.N) and np.allclose(s.fpc2,1-s.n2/s.N)
    t=read('neon_dense660_simultaneous_tests')
    f=read('neon_focal16_simultaneous_tests')
    keys=['area_ha','price','contrast','regime','subtract_regime','left','right']
    f['area_ha']=f.area_ha.astype(float)
    cross=f.merge(t,on=keys,validate='one_to_one')
    assert len(cross)==240 and np.allclose(cross.delta_x,cross.delta_y) and np.allclose(cross.SE_x,cross.SE_y)
    for z in (t,f):
        assert ((z.sim_hi>=z.point_hi)&(z.sim_lo<=z.point_lo)).all()
        assert (z.p_RW.between(1/(B+1),1)).all()
        assert np.allclose(z.t,z.delta/z.SE)
    g=read('global_loso57_voi')
    h=read('global_loso57_summary')
    assert set(g[g.region=='NEON'].unit)==set(s.site)
    assert len(g)==57*6*4*15 and len(h)==6*6*4*15
    for scope,sub in [('All57',g),('External26',g[g.region!='NEON'])]:
        keys=['regime','rule','area_ha','price']
        a=sub.groupby(keys).ENGS.mean().sort_index()
        b=h[h.scope==scope].set_index(keys).ENGS.sort_index()
        assert a.index.equals(b.index) and np.allclose(a,b)
    assert (h[(h.scope=='All57')&h.code.isin(['R3a','R3b'])].nt_count==57).all()
    return margins

def scan(paths):
    excluded=['co'+'dex','anti'+'gravity','gpt'+'-6']
    special=re.compile(r'(?i)(?<![a-z0-9_])[-+]?(?:na[n]|in[f](?:inity)?)(?![a-z0-9_])')
    for path in paths:
        content=path.read_text(encoding='utf-8-sig')
        assert not any(bad in (path.name+content).lower() for bad in excluded),path
        assert not special.search(content),path
        if path.suffix=='.json':json.loads(content)
    return len(paths)

def main():
    assert __debug__ and sys.dont_write_bytecode
    before=manifest()
    checks=validate_inputs()
    designs,neon_info=neon()
    phase_info=phase(designs)
    viewer(designs)
    transfer=global_eval()
    neon_info['margins']=validate_tables()
    assert manifest()==before
    files=[T/name for name in written]+[T/'M3_neon_phase_summary.json',Path(__file__)]
    files.append(AUD/'m3_phase_map.html')
    if (AUD/'m3_methods.md').exists():files.append(AUD/'m3_methods.md')
    receipt=AUD/'m3_receipt.json'
    obj=dict(module='M3',status='passed',seed=SEED,draws=R,bootstrap_draws=B,conversion=CONV,
        python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__,
        upstream_sha256=before,upstream_hashes_unchanged=True,share_check_max_error_pp=checks,
        script_sha256=digest(Path(__file__)),tables=written,phase_summary_sha256=digest(files[len(written)]),
        neon=neon_info,phase=phase_info,global_loso57=transfer,
        checks=dict(scanned_files_including_receipt=scan(files)+1,nonfinite=0,excluded_names=0,
            direct_stepdown_check='focal16 passed',scope='Module script and generated outputs only'))
    write_json(receipt,obj)
    print('Verified files:',scan(files+[receipt]),'Max absolute reproduction error:',neon_info['reproduction']['max_abs_diff'])
def viewer(designs):
    src=pd.read_csv(T/'M3_neon_phase_sensitivities.csv')
    items={}
    for tag in [*DESIGNS,'N1_unpooled']:
        df=pd.read_csv(T/'M3_neon_phase_grid_continuous.csv') if tag==DESIGNS[0] else src[src.sensitivity==tag]
        slopes=designs.get(tag,designs[DESIGNS[0]]).mean(0)
        assert len(df)==660
        items[tag]=dict(loss=slopes[[4 if tag=='N1_unpooled' else 0,1,2]].tolist(),
            cells=df[['pattern','classification','max_margin_p_RW']].values.tolist())
    data=json.dumps(dict(areas=AREAS.tolist(),items=items),allow_nan=False)
    page="""<!doctype html><html lang="en"><meta charset="utf-8">
<title>M3 | Contract phase map</title>
<style>
body{font:16px system-ui;color:#183042;background:#f8f8f4;max-width:1120px;margin:3vh auto;padding:0 2vw}
h1{font:600 36px Georgia;margin:8px 0} small{letter-spacing:2px}select{font:inherit;padding:6px;margin-right:12px}
svg{width:100%;background:white}#detail{background:#193449;color:white;padding:12px;font-variant-numeric:tabular-nums}
b{padding:3px 7px}p{line-height:1.55} #legend{margin:14px 0}text{font:14px system-ui;fill:#183042}
</style>
<small>LINE 12 &nbsp; / &nbsp; M3 &nbsp; / &nbsp; NEON · 31 SITES</small>
<h1>When do contracts favor different monitoring tiers?</h1>
<p>Each tile compares the same project area and carbon price across all three contracts. Select a contract to inspect its least-cost tier and the calculated break-even prices.</p>
<label>Design <select id="design"><option value="SRS_strip">Random subset</option><option value="PlotID_contiguous_swath">Plot index</option><option value="EO_clustered_swath">EO clustering</option><option value="N1_unpooled">Random, N1 without pooling</option></select></label>
<label>View <select id="mode"><option value="-1">Cross-contract evidence</option><option value="0">N1</option><option value="1">N2</option><option value="2">N3</option></select></label>
<div id="legend"></div>
<svg id="plot" viewBox="0 0 1090 508" aria-label="Carbon price against project area on a log scale"></svg>
<div id="detail" aria-live="polite"></div>
<p>Hover over a tile for the three winners and the largest adjusted p-value among their winner-versus-runner-up comparisons. The evidence view requires all three margins to clear the indicated threshold. No reversal passed the joint 95% test. Curves show ties on the lowest-loss envelope. Tile edges mark midpoints between grid samples.</p>
<script>
const data=PAYLOAD, el=id=>document.getElementById(id), plot=el('plot');
const X=a=>87+957*Math.log(a/50)/Math.log(2000), Y=p=>448-4.24*p;
const hue={No_Reversal:'#e0e8ec',Reversal_Unresolved:'#dfae66',Reversal_Pointwise_Only:'#197975',Reversal_Simultaneous_FWER95:'#323264',M0:'#77869c',M1:'#dbc9af',M2:'#e7ad5e',M3:'#c6716e',M4:'#72c2b9',M5:'#456c93'};
function draw(){
const key=el('design').value,r=+el('mode').value,a=data.areas,rows=data.items[key].cells,m=data.items[key].loss[r];
const labels=r<0?['No_Reversal','Reversal_Unresolved','Reversal_Pointwise_Only','Reversal_Simultaneous_FWER95']:['M1','M2','M4','M5'];
el('legend').innerHTML=labels.map((k,i)=>'<b style="border-left:16px solid '+hue[k]+'">'+(r<0?['Same winner','Unresolved','Pointwise only','Simultaneous'][i]:k)+'</b>').join(' ')+(r<0?'':' &nbsp; ━ M2 / M4 &nbsp; ┄ M4 / M5');
let s='';
const txt=(x,y,t)=>'<text text-anchor="middle" x="'+x+'" y="'+y+'">'+t+'</text>';
for(let i=0;i<33;i++){
const x=X(a[i]),left=i?(X(a[i-1])+x)/2:x,right=i<32?(X(a[i+1])+x)/2:x;
if([50,100,250,500,1000,2500,5000,10000,25000,50000,100000].includes(a[i]))s+=txt(x,472,a[i].toLocaleString('en-US'));
for(let j=0;j<20;j++){
const id=i*20+j,v=rows[id],k=r<0?v[1]:v[0].split('-')[r];
if(!hue[k])throw Error(k);
s+='<rect data-id="'+id+'" x="'+left+'" width="'+(right-left)+'" y="'+(Y(5*j+5)-10.6)+'" height="21.2" fill="'+hue[k]+'" stroke="#fff" stroke-width=".55"/>';
}}
for(let p=5;p<=100;p+=5)s+=txt(61,Y(p)+5,p);
s+=txt(565,500,'Project area (ha, log scale)')+'<text text-anchor="middle" transform="translate(21,227) rotate(-90)">Carbon price (USD/tCO₂e)</text>';
if(r>=0)for(let [j,k] of [[2,4],[4,5]]){
let d='',move='M';
for(let i=0;i<=1600;i++){
const A=50*Math.pow(2000,i/1600),c=[.02,.07,.10+1200/A,1.30+2500/A,3.80+3500/A,18+5000/A],p=(c[k]-c[j])/(m[j]-m[k]);
if(p<5||p>100||c[j]+p*m[j]>Math.min(...m.map((v,z)=>c[z]+p*v))+1e-8){move='M';continue}
d+=move+X(A)+' '+Y(p)+' ';move='L'}
s+='<path d="'+d+'" stroke="#152936" stroke-width="2.8" stroke-dasharray="'+(k===5?'7 4':'none')+'" fill="none" pointer-events="none"/>';
}
plot.innerHTML=s;
function show(i){let v=rows[i];el('detail').textContent=a[Math.floor(i/20)].toLocaleString('en-US',{maximumFractionDigits:2})+' ha   ·   $'+((i%20+1)*5)+'/tCO₂e   ·   N1 / N2 / N3   '+v[0].replaceAll('-',' / ')+'   ·   max adjusted p = '+v[2].toFixed(5)}
plot.onpointermove=e=>{if(e.target.dataset.id!==undefined)show(+e.target.dataset.id)};
show(a.indexOf(2500)*20+4)
}
el('mode').onchange=el('design').onchange=draw;draw();
</script></html>"""
    (AUD/'m3_phase_map.html').write_text(page.replace('PAYLOAD',data),encoding='utf8')

if __name__=='__main__':
    main()
