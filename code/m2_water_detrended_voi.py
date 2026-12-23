"""Read-only water analysis. Run after m1_theory_numerics.py with -B."""
from pathlib import Path
import time, json, hashlib, os, sys
import numpy as np
import pandas as pd
from scipy import stats
import scipy

ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'tables'
AUD=ROOT/'audit'
from common_config import input_path

W=input_path("WATER_TABLES", "water/tables")
F=input_path("FUNNEL_INPUTS", "funnel")
RES=input_path("RESOPSUS_DAILY", "resopsus/time_series_all")
SEED=20261221
B=10000
fold=np.random.default_rng(SEED).permutation(180)%5
split=pd.read_csv(W/'splits.csv').sort_values('DAM_ID').reset_index(drop=True)
ids=split.DAM_ID.to_numpy()
assert len(set(ids))==180
sensors=['W'+str(i) for i in range(6)]
regs=['R_W1','R_W2','R_W3']
def save(df,name):
    assert df.notna().all().all() and np.isfinite(df.select_dtypes('number')).all().all()
    df.to_csv(T/('M2_'+name+'.csv'),index=False)


def read_daily(path):
    columns = ["date", "inflow", "outflow", "storage"]
    raw = pd.read_csv(path, usecols=columns)
    header = raw.date.eq("date")
    if header.any():
        assert all((raw.loc[header, k].eq(k) | raw.loc[header, k].isna()).all() for k in columns)
        raw = raw.loc[~header].copy()
    raw["date"] = pd.to_datetime(raw.date, format="%Y-%m-%d", errors="raise")
    assert raw.date.notna().all()
    n_raw = len(raw)
    raw = raw.drop_duplicates(subset=columns)
    conflicts = raw.date.duplicated(keep=False)
    qc = dict(raw_rows=n_raw, embedded_header_rows=int(header.sum()), repeat_identical_rows=n_raw-len(raw),
              conflicting_dates=int(raw.loc[conflicts, "date"].nunique()))
    raw = raw.loc[~conflicts].set_index("date").sort_index()
    raw = raw.apply(pd.to_numeric, errors="raise")
    raw = raw.where(np.isfinite(raw) & raw.ge(0))
    raw[["inflow", "outflow"]] = raw[["inflow", "outflow"]] * .0864
    return raw, qc


def diagnostics():
    ref=pd.read_csv(F/'tables/water_trends.csv',float_precision='round_trip')
    np.testing.assert_array_equal(ref.dam,ids)
    rows=[]
    outflow_discrepancy=[]
    for s in split.itertuples():
        train,test=[np.array(v.split('|'),int) for v in (s.train,s.test)]
        assert max(train)<min(test) and len(train)==s.n_train and len(test)==s.n_test
        daily,qc=read_daily(RES/f'ResOpsUS_{s.DAM_ID}.csv')
        assert all(getattr(s,k)==v for k,v in qc.items())
        t=daily.loc[daily.index.year.isin(train),['inflow','outflow']]
        assert t.notna().all().all()
        a=t.groupby(t.index.year).sum()
        np.testing.assert_array_equal(a.index,train)
        mid=(test.min()+test.max())/2
        r=dict(DAM_ID=s.DAM_ID,fold=int(fold[len(rows)]),n_train=len(train),train=s.train,
               test_mid_year=mid,Q_train=s.Q_train)
        for col in ['inflow','outflow']:
            y=a[col].values
            mean=y.mean()
            slope,inter=np.polyfit(train,y,1)
            ts=stats.theilslopes(y,train)
            r.update({f'mean_train_{col}':mean,f'CV_train_{col}':y.std(ddof=1)/mean,
                      f'{col}_OLS_MCM_yr2':slope,f'{col}_TS_MCM_yr2':ts.slope,
                      f'{col}_frac_OLS_pct_yr':100*slope/mean,f'{col}_frac_TS_pct_yr':100*ts.slope/mean})
            if col=='outflow':
                alt=stats.linregress(train,y).slope
                outflow_discrepancy.append(abs(slope-alt))
                np.testing.assert_allclose(slope,alt,atol=1e-9,rtol=1e-11)
                for key,val in [('OLS',slope*mid+inter),('TS',ts.slope*mid+ts.intercept)]:
                    r['Q_proj_'+key]=np.clip(val,.25*mean,4*mean)
                    r[key+'_clipped']=val!=r['Q_proj_'+key]
        rows.append(r)
    df=pd.DataFrame(rows)
    checks={'outflow_OLS_vs_linregress':float(max(outflow_discrepancy))}
    for col,other in [('mean_train_outflow',split.Q_train),('mean_train_inflow',ref['mean']),
                      ('inflow_OLS_MCM_yr2',ref.slope)]:
        checks[col]=float(abs(df[col]-other).max())
        print(col,checks[col],flush=True)
        np.testing.assert_allclose(df[col],other,atol=1e-10,rtol=0)
    save(df,'water_trend_diagnostics_180dams')
    return df,ref,checks


def balance(df,ref):
    mean=df.mean_train_inflow
    metrics={'raw_OLS':df.inflow_OLS_MCM_yr2,'fractional_OLS':df.inflow_frac_OLS_pct_yr,
             'fractional_TS':df.inflow_frac_TS_pct_yr}
    alphas={}
    for name in ['OLS','TS']:
        s=df[f'inflow_{name}_MCM_yr2']
        ok=s!=0
        alpha=stats.linregress(np.log(mean[ok]),np.log(abs(s[ok]))).slope
        metrics['size_residual_'+name]=s/mean**alpha
        alphas['size_residual_'+name]=alpha
    rows=[]
    for name,s in metrics.items():
        r=dict(metric=name,N=180,alpha=alphas.get(name,0 if name=='raw_OLS' else 1))
        for label,group in [('test_inflow_quartile',pd.qcut(ref.test,4,labels=False)),('fold',fold)]:
            h,p=stats.kruskal(*[s[group==i] for i in np.unique(group)])
            r.update({label+'_H':h,label+'_p':p,label+'_bonf2':min(1,2*p)})
        r['omnibus_bonf2']=min(r['test_inflow_quartile_bonf2'],r['fold_bonf2'])
        r['funnel_pass_p_ge_010']=r['omnibus_bonf2']>=.10
        for label,method in [('kendall',stats.kendalltau),('spearman',stats.spearmanr)]:
            rho,p=method(s,split.Q_test)
            r[label+'_Qtest']=rho
            r[label+'_p']=p
        r.update(kw_grouping_var='test_inflow_quartile',rank_corr_target_var='test_outflow_mean')
        rows.append(r)
    out=pd.DataFrame(rows)
    assert [round(rows[0][k],n) for k,n in [('test_inflow_quartile_H',2),('test_inflow_quartile_p',4),('omnibus_bonf2',4)]]==[12.42,.0061,.0121]
    print(out.to_string(index=False))
    save(out,'water_placebo_balance_comparison')
    return out

import random
from functools import lru_cache
@lru_cache(None)
def draws(n):
    g=random.Random(SEED)
    return [np.fromiter((g.randrange(n) for _ in range(B*n)),dtype=np.int32).reshape(B,n) for i in range(2)]

def ci(z,stream=0):
    bs=np.sort(np.asarray(z)[draws(len(z))[stream]].mean(1))
    return [float(bs[250]),float(bs[9749])]

def normalized(x):
    return 100*x/x.mean(-1,keepdims=True)

def water():
    dm=pd.read_csv(W/'dam_mean.csv').sort_values(['DAM_ID','regime','sensor'])
    dy=pd.read_csv(W/'dam_year.csv').sort_values(['DAM_ID','regime','year','sensor']).reset_index(drop=True)
    assert not dy.duplicated(['DAM_ID','regime','year','sensor']).any()
    assert len(dy)==2897*18 and np.array_equal(dy.sensor.to_numpy().reshape(-1,6),np.tile(sensors,(2897*3,1)))
    np.testing.assert_array_equal(dy.DAM_ID.unique(),ids)
    assert list(dm.set_index(['DAM_ID','regime','sensor']).index)==list(pd.MultiIndex.from_product([ids,regs,sensors]))
    assert all(sorted(v.year.unique())==list(map(int,s.test.split('|'))) and len(v)==18*s.n_test
               for (key,v),s in zip(dy.groupby('DAM_ID'),split.itertuples()) if key==s.DAM_ID)
    cols=['total_loss','EVSI','V_MCM','C_obs','ENGS']
    avg=dy.groupby(['DAM_ID','regime','sensor'])[cols].mean()
    np.testing.assert_allclose(avg.values,dm[cols].values,atol=1e-6,rtol=1e-12)
    cost=pd.read_csv(W/'annual_cost_schedule.csv').set_index('sensor').loc[sensors,'C_obs_USD_yr'].values
    np.testing.assert_allclose(dm.C_obs.values.reshape(-1,6),np.tile(cost,(540,1)))
    return dm,dy,cost

names=['Router_Orig_Scale','Router_Detrended_OLS','Router_Detrended_TS','Router_WithinDam_SizeCV']
def route(df,dy,flip):
    rng=np.random.default_rng(SEED)
    scores=np.zeros((4,180,3,6))
    fixed=np.zeros(180,int)
    changed=[]
    for j in range(5):
        test=fold==j
        tr=~test
        x=dy.copy()
        mask=x.DAM_ID.isin(ids[test])
        assert set(x.loc[~mask,'DAM_ID'])==set(ids[tr]) and sum(test)==36
        if flip:
            before=x.loc[mask,'target_MCM'].to_numpy(copy=True)
            cols=['target_MCM','V_MCM','loss','total_loss','EVSI']
            for reg in regs:
                ix=mask & (x.regime==reg)
                a=x.loc[ix,cols].values.reshape(-1,6,5)
                x.loc[ix,cols]=rng.permutation(a).reshape(-1,5)
            n=int(np.count_nonzero(before!=x.loc[mask,'target_MCM'].values))
            assert n>0
            changed.append(dict(fold=j,target_rows=len(before),changed=n))
        avg=x.loc[~mask].groupby(['DAM_ID','regime','sensor'])[['EVSI','V_MCM','total_loss','C_obs']].mean()
        ev=(avg.EVSI/avg.V_MCM).values.reshape(-1,3,6)
        fee=avg.C_obs.values.reshape(-1,3,6)[0]
        fixed[test]=normalized(avg.total_loss.values.reshape(-1,3,6)).mean((0,1)).argmin()
        scores[0,test]=fee-df.Q_train.values[test,None,None]*ev.mean(0)
        cv=df.CV_train_outflow.values
        for i,kind in enumerate(['OLS','TS'],1):
            # One common fixed ridge penalty on standardized features. Intercept unpenalized.
            X=np.column_stack([np.log(df.Q_train),df[f'inflow_frac_{kind}_pct_yr'],cv])
            X=(X-X[tr].mean(0))/X[tr].std(0)
            beta=np.linalg.solve(X[tr].T@X[tr]+np.eye(3),X[tr].T@(ev-ev.mean(0)).reshape(sum(tr),18))
            adjusted=ev.mean(0)+(X[test]@beta).reshape(-1,3,6)
            scores[i,test]=fee-df['Q_proj_'+kind].values[test,None,None]*adjusted
        bins=np.searchsorted(np.quantile(cv[tr],[.25,.5,.75]),cv)
        strat=np.stack([ev[bins[tr]==b].mean(0) for b in range(4)])
        scores[3,test]=fee-df.Q_proj_TS.values[test,None,None]*strat[bins[test]]
    assert np.isfinite(scores).all()
    return scores,fixed,changed

def routing(df,dm,dy):
    pred,fixed,_=route(df,dy,False)
    other,alt,changed=route(df,dy,True)
    choices=pred.argmin(-1)
    flipped=other.argmin(-1)
    np.testing.assert_array_equal(pred,other)
    assert (fixed==alt).all() and (fixed==5).all()
    V=dm.total_loss.values.reshape(180,3,6)
    assert (V>=0).all()
    scores=normalized(V)
    rows=[]
    results=[]
    for i,name in enumerate(names):
        c=choices[i]
        drift=int((c!=flipped[i]).sum())
        assert drift==0
        result=dict(router=name,N=180,B=B,decisions=540,drifted=drift,best_fixed='W5')
        measures={}
        for unit,L in [('points',scores),('USD_yr',V),('kUSD_yr',V/1000)]:
            pick=np.take_along_axis(L,c[...,None],axis=-1)[:,:,0]
            perf=dict(loss=pick,regret=pick-L.min(-1),vs_W5=L[:,:,5]-pick,vs_equal=L.mean(-1)-pick)
            for key,v in perf.items():
                z=v.mean(1)
                k=key+'_'+unit
                result[k]=z.mean()
                measures[k]=v
                result[k+'_lo'],result[k+'_hi']=ci(z,int(key=='vs_equal'))
                if unit=='points' and key.startswith('vs'):
                    result[key+'_W']=int(sum(z>1e-12))
                    result[key+'_T']=int(sum(abs(z)<=1e-12))
                    result[key+'_L']=int(sum(z< -1e-12))
        for idx,dam in enumerate(ids):
            for r,reg in enumerate(regs):
                rows.append(dict(router=name,DAM_ID=dam,fold=fold[idx],regime=reg,
                      choice=sensors[c[idx,r]],flipped_choice=sensors[flipped[i,idx,r]],best_fixed='W5',
                      **{'score_'+s:pred[i,idx,r,t] for t,s in enumerate(sensors)},
                      **{k:v[idx,r] for k,v in measures.items()}))
        results.append(result)
    a=results[0]
    for lab,target in [('vs_W5',[10.420,7.596,13.575]),('vs_equal',[76.382,74.910,77.548])]:
        v=[a[lab+'_points'+s] for s in ['','_lo','_hi']]
        print(lab,v)
        assert np.round(v,3).tolist()==target
    assert [a['vs_W5_'+s] for s in 'WTL']==[161,0,19]
    save(pd.DataFrame(rows),'water_detrended_router_cv')
    out=pd.DataFrame(results)
    save(out,'water_router_summary')
    print(out[['router','vs_W5_points','vs_equal_points','regret_points','vs_W5_kUSD_yr','regret_kUSD_yr']])
    return out,changed


def cohorts():
    q=split.Q_test.to_numpy()
    masks={'<50':q<50,'50-250':(q>=50)&(q<250),'250-1000':(q>=250)&(q<=1000),
           '>1000':q>1000,'all':q>0,'storage_complete':split.complete.to_numpy()}
    assert [int(v.sum()) for v in masks.values()]==[15,49,53,63,180,110]
    return masks

def exact_signed(z):
    # Conditional null of independent fair signs. Exclude zero differences.
    # Doubled midranks are integers even with ties. Counts are arbitrary precision.
    x=np.round(z,6)
    x=x[x!=0]
    ranks=(2*stats.rankdata(abs(x))).astype(int)
    w=int(min(ranks[x>0].sum(),ranks[x<0].sum()))
    count=[1]+[0]*w
    for r in ranks.tolist():
        for t in range(w,r-1,-1):
            count[t]+=count[t-r]
    p=min(1,2*sum(count)/2**len(x))
    if len(x)<=18:
        signs=(np.arange(2**len(x))[:,None]>>np.arange(len(x)))%2
        np.testing.assert_allclose(p,min(1,2*np.mean(signs@ranks<=w)),rtol=0,atol=0)
    return len(x),w/2,p

def contrasts(dm):
    rows=[]
    values=dm.ENGS.values.reshape(180,3,6)
    assert ((values==values.max(axis=2,keepdims=True)).sum(axis=2)==1).all()
    winners=values.argmax(axis=2)
    np.testing.assert_array_equal(winners,dm['rank'].values.reshape(values.shape).argmin(axis=2))
    for cohort,m in cohorts().items():
        if cohort not in ['all','<50','storage_complete']: continue
        vals=values[m]
        specs=[(2,4,0,1),(4,5,1,2),(2,5,0,2)] if cohort=='<50' else [(4,5,0,2),(4,5,1,2),(2,3,0,1)]
        for i,j,a,b in specs:
            gap=vals[:,:,i]-vals[:,:,j]
            x,y=gap[:,a],gap[:,b]
            z=y-x
            n,w,p=exact_signed(z)
            lo,hi=ci(z)
            pair=np.sign(np.round(x,6))*np.sign(np.round(y,6))<0
            origin,destination=winners[m,a],winners[m,b]
            menu=origin!=destination
            exact_ab=(origin==i)&(destination==j)
            rows.append(dict(cohort=cohort,N=len(z),first=sensors[i],second=sensors[j],
                    from_contract=regs[a],to_contract=regs[b],gap_from_USD_yr=x.mean(),gap_to_USD_yr=y.mean(),
                    DID_USD_yr=z.mean(),DID_lo=lo,DID_hi=hi,DID_kUSD_yr=z.mean()/1000,B=B,
                    Wilcoxon_nonzero=n,Wilcoxon_W=w,Wilcoxon_exact_p=p,pair_switch_N=pair.sum(),
                    pair_switch_fraction=pair.mean(),menu_switch_N=menu.sum(),menu_switch_fraction=menu.mean(),
                    pair_ties_either_N=((np.round(x,6)==0)|(np.round(y,6)==0)).sum(),
                    wilcoxon_nonzero_n=n,full_menu_exact_ab_transition_count=exact_ab.sum(),
                    full_menu_exact_ab_transition_pct=100*exact_ab.mean(),
                    full_menu_any_switch_count=menu.sum(),full_menu_any_switch_pct=100*menu.mean(),
                    p_value_note='nominal_unadjusted_across_9_contrasts'))
    out=pd.DataFrame(rows)
    matrix=np.zeros((len(sensors),len(sensors)),dtype=int)
    np.add.at(matrix,(winners[:,0],winners[:,2]),1)
    primary=out[(out.cohort=='all') & (out.from_contract=='R_W1') & (out.to_contract=='R_W3')].iloc[0]
    assert matrix.sum()==primary.N==180 and matrix[4,5]==primary.full_menu_exact_ab_transition_count==163
    assert matrix.sum()-matrix.trace()==primary.full_menu_any_switch_count==178
    assert primary.pair_switch_N==177 and primary.wilcoxon_nonzero_n==179
    transition=dict(cohort='all',N=len(winners),from_contract=regs[0],to_contract=regs[2],
                    rows=sensors,columns=sensors,counts=matrix.tolist())
    save(out,'within_dam_cross_contract_contrasts')
    print(out.to_string(index=False))
    return out,transition

def scale_case(dm,dy,cost):
    def read(name):
        x=pd.read_csv(W/(name+'.csv'))
        x['cohort']=x.cohort.str.replace('–','-')
        return x
    main=pd.concat([read('T_W2_resopsus_scale_and_cvar'),read('T_W1_resopsus_regime_voi_summary')],ignore_index=True)
    noisy=read('W2_noisy5_sensitivity')
    base=main.set_index(['cohort','regime','sensor'])
    assert len(base)==108 and base.index.is_unique
    noisy_ref=noisy[noisy.sensor=='W2'].set_index(['cohort','regime','sensor'])
    np.testing.assert_allclose(noisy_ref.ENGS,base.loc[noisy_ref.index].ENGS)
    # Full grid check for the monetary phase boundary reconstruction.
    grid=pd.read_csv(W/'T_W3_water_phase_grid.csv')
    for reg,g in grid.groupby('regime'):
        units=base.loc['all',reg,:].reindex(sensors).EVSI_per_MCM.to_numpy()
        pred=(g.Q_MCM*g.multiplier).to_numpy()[:,None]*units-cost
        np.testing.assert_allclose(pred,g[sensors].to_numpy(),atol=1e-6,rtol=1e-11)
        assert (g.optimal.to_numpy()==np.array(sensors)[pred.argmax(1)]).all()
    assert ((dm.EVSI>0)&(dm.ENGS<0)).equals(dm.trap)
    actual={}
    for name,mask in cohorts().items():
        by=dy[dy.DAM_ID.isin(ids[mask])]
        def tail(g):
            h=g.sort_values('total_loss',ascending=False)
            weight=1/h.groupby('DAM_ID').year.transform('size')/sum(mask)
            return (h.total_loss*np.clip(.05-weight.cumsum()+weight,0,weight)).sum()/.05
        tails={(reg,s):tail(g) for (reg,s),g in by.groupby(['regime','sensor'])}
        for (reg,s),g in dm[dm.DAM_ID.isin(ids[mask])].groupby(['regime','sensor']):
            key=(name,reg,s)
            r=base.loc[key]
            unit=g.unit_EVSI.mean()
            risk=tails[reg,s]
            assert r.N_dams==len(g)
            np.testing.assert_allclose([r.ENGS,r.trap_share,r.EVSI_per_MCM,r.CVaR_95,r.CVaR_reduction_pct],
                [g.ENGS.mean(),g.trap.mean(),unit,risk,100*(1-risk/tails[reg,'W0'])],atol=1e-6,rtol=1e-10)
            if s=='W0' or unit>0:
                np.testing.assert_allclose(r.Q_star_MCM,0 if s=='W0' else r.C_obs/unit)
            else:
                assert np.isposinf(r.Q_star_MCM)
            actual[key]=(g['rank']==1).mean()
    main['dam_win_share']=[actual[k] for k in base.index]
    main['case']='ResOpsUS'
    main['units']='USD/yr'
    main['excluded_from_external_cluster_N']=False
    main=main.rename(columns={'win_share':'bootstrap_win_share'})
    np.testing.assert_allclose(main.groupby(['cohort','regime']).bootstrap_win_share.sum(),1)
    for col in ['Q_star_MCM','Q_star_MCM_lo','Q_star_MCM_hi']:
        main[col]=main[col].astype(object).where(np.isfinite(main[col]),'no_finite_break_even')
    arb=pd.read_csv(W/'T_W4_hangzhou_twin_and_arbitration_risk.csv')
    arb=arb[arb.case=='arbitration'].dropna(axis=1,how='all').copy()
    assert len(arb)==160 and (arb.states==128).all() and arb.notna().all().all()
    assert not arb.duplicated(['sensor','noise_model','noise_pct','tolerance_pct','rate']).any()
    np.testing.assert_allclose(arb.gross_before_risk-arb.audit-arb.wrongful-arb.C_obs,arb.ENGS,atol=1e-6)
    np.testing.assert_allclose((arb.prior_MAE_m3-arb.MAE_m3)*arb.rate,arb.gross_before_risk,atol=1e-6)
    arb['excluded_from_external_cluster_N']=True
    arb['cohort']='Qiandao-Hangzhou'
    arb['ENGS_10k_CNY_yr']=arb.ENGS/10000
    arb['gain_vs_tau2_10k_CNY_yr']=arb.ENGS_10k_CNY_yr-arb.groupby(
        ['sensor','noise_model','noise_pct','rate']).ENGS_10k_CNY_yr.transform(
        lambda g:g[arb.loc[g.index,'tolerance_pct']==2].item())
    arb['highlight']=(arb.rate==.10)&(arb.sensor=='M_month')&(arb.noise_model=='uniform')
    focus=arb.loc[arb.highlight,['noise_pct','tolerance_pct','ENGS_10k_CNY_yr','gain_vs_tau2_10k_CNY_yr',
                               'empty_pct','truth_exclusion_pct','states','trials']].sort_values(['noise_pct','tolerance_pct'])
    assert focus.ENGS_10k_CNY_yr.round(2).tolist()==[277.22,285.85,-454.50,145.12]
    assert round(focus.iloc[3].gain_vs_tau2_10k_CNY_yr,2)==599.62
    assert focus.iloc[2].empty_pct==focus.iloc[2].truth_exclusion_pct==100
    merged=pd.concat([main,arb],ignore_index=True).astype(object).fillna('not_applicable')
    save(merged,'water_scale_trap_and_hangzhou_summary')
    winners=main.loc[main.groupby(['cohort','regime']).ENGS.idxmax(),
                 ['cohort','regime','N_dams','sensor','ENGS','bootstrap_win_share','dam_win_share',
                  'trap_share','Q_star_MCM','CVaR_reduction_pct']]
    return winners,focus,dict(grid_rows=len(grid),noisy_sensitivity_rows=len(noisy),
         arbitration_rows=len(arb),scale_rows=len(main),traps=int(dm.trap.sum()))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify_outputs(m1):
    import re
    sizes={'M1_analytical_phase_boundaries':1458,'M1_prop2_cliff_and_tolerance_curves':211,
           'M1_prop4_abstention_frontier':305,'M2_water_trend_diagnostics_180dams':180,
           'M2_water_placebo_balance_comparison':5,'M2_water_detrended_router_cv':2160,
           'M2_water_router_summary':4,'M2_within_dam_cross_contract_contrasts':9,
           'M2_water_scale_trap_and_hangzhou_summary':268}
    files={}
    for name,n in sizes.items():
        p=T/(name+'.csv')
        x=pd.read_csv(p)
        assert len(x)==n and not x.isna().any().any(),(name,len(x),x.isna().sum().sum())
        assert np.isfinite(x.select_dtypes('number')).all().all()
        assert not re.search(r'(?i)(?:^|,)[+-]?(?:nan|inf(?:inity)?)(?:,|$)',p.read_text(),re.M)
        files[p.name]=dict(rows=n,sha256=digest(p))
        if name.endswith('router_cv'):
            assert (x.choice==x.flipped_choice).all() and not x.duplicated(['router','DAM_ID','regime']).any()
            assert (x.groupby('router').size()==540).all()
        if name.endswith('hangzhou_summary'):
            assert (x.excluded_from_external_cluster_N==(x['case']=='arbitration')).all()
    p=T/'M1_proposition_checks.json'
    files[p.name]=dict(sha256=digest(p))
    assert max(m1['P'+str(i)]['max_error'] for i in range(1,5))==m1['max_error']<1e-10
    assert [c['kappa'] for c in m1['P3']['cases']]==[1.,2.,2.5,3.,3.5,4.]
    return files

def run():
    from datetime import datetime
    start=time.perf_counter()
    assert __debug__ and sys.flags.dont_write_bytecode
    m1=json.loads((T/'M1_proposition_checks.json').read_text(encoding='utf8'))
    df,ref,checks=diagnostics()
    placebo=balance(df,ref)
    dm,dy,cost=water()
    summary,changed=routing(df,dm,dy)
    paired,transition=contrasts(dm)
    wins,focus,counts=scale_case(dm,dy,cost)
    files=verify_outputs(m1)
    record=dict(status='PASS',scope='Numerical and replication checks. Placebo inference reported separately.',
        runtime=dict(python=sys.version.split()[0],bytecode=False,
            temp_in_workspace=True,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
            M1_seconds=m1['elapsed_seconds'],M2_seconds=time.perf_counter()-start,
            completed=datetime.now().astimezone().isoformat()),
        files=files,source_hashes={p.name:digest(p) for p in [F/'tables/water_trends.csv',
                          ROOT/'code/m1_theory_numerics.py',Path(__file__)]},
        M1=m1,external_dams=180,storage_complete=110,dam_years=2897,seed=SEED,bootstrap_draws=B,
        train_only=True,training_max_abs_errors=checks,clipped={k:int(df[k+'_clipped'].sum()) for k in ['OLS','TS']},
        split_sizes=np.bincount(fold).tolist(),placebo=placebo.to_dict('records'),
        routers=summary.to_dict('records'),scrambled_target_rows_by_fold=changed,
        all_scores_identical_after_flip=True,total_drifted=int(summary.drifted.sum()),decisions_per_router=540,
        contrasts=paired.to_dict('records'),full_menu_winner_transition_matrix=transition,
        scale_winners=wins.to_dict('records'),
        monthly_uniform_rate_010=focus.to_dict('records'),checks=counts,
        methods=dict(
            diagnostics='Training annual totals only. Outflow slope checked with an independent least-squares fit because the upstream slope column is inflow only. CV uses sample SD. Project fitted lines to midpoint of first and last test years with separate-median TS intercept. Clip to 0.25 through 4 times training mean.',
            placebo='Per metric two Kruskal-Wallis tests by test inflow quartile and fold, Bonferroni twice the smaller p capped at one. Scale residual divides signed slope by mean^alpha, estimated by log absolute slope on log training mean. Rank correlations use mean test outflow and unadjusted p-values. Non-rejection for fractional trends is diagnostic and cannot rule out confounding. Weak TS associations remain possible.',
            routing='Each fold holds out 36 dams. Training-fold mean unit EVSI or ridge with penalty 1 on standardized log training outflow, fractional inflow trend and outflow CV. SizeCV uses training-fold outflow CV quartiles with TS scale. Scores are costs minus predicted gross value. Only historical training features and calendar midpoint enter for held-out dams.',
            scoring='100 times loss divided by six-option mean loss per dam and contract. Equal contracts then equal dams. Positive advantage means lower loss. Regret is excess over the best realized menu choice. W5 selected on training normalized losses. Same fixed comparator in USD.',
            bootstrap='Paired dam resampling with fixed out-of-fold predictions. Random seed reset per comparison set. F2 order statistics 251 and 9750. Equal-weight baseline uses second successive stream. Intervals exclude re-fitting uncertainty.',
            contrasts='Within-dam scenario DID is change in first minus second ENGS, destination minus origin. Pair reversal requires a strict sign change. Exact AB requires first then second as six-option winners. Any switch counts all winner changes. Matrix rows are origin winners and columns are destination winners. Exact two-sided sign enumeration uses doubled midrank subset sums after rounding to 1e-6 USD and dropping zeros. Nominal p-values across nine contrasts. Contract-specific interactions may remain.',
            scale='Descriptive cohorts by test outflow, never used as features. Equal dam mass, uniform years within dam, fractional boundary weight for CVaR95. Bootstrap win shares and summary intervals from upstream, dam win shares from individual ranks. W0 threshold zero. no_finite_break_even encodes unbounded Q* for nonpositive unit EVSI. not_applicable marks fields outside the row type.',
            arbitration='Reconciled archived 128-state aggregate outcomes using MAE differences, audit, wrongful and monitoring costs. No state-level replay. Highlights use monthly meter, uniform errors, 0.10 CNY/m3, 12800 trials per cell. All case rows excluded from external dam count.'))
    path=AUD/'m1_m2_receipt.json'
    path.write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf8')
    assert json.loads(path.read_text(encoding='utf8'))==record
    print('PASS',record['runtime'],checks)
if __name__=='__main__':
    run()

