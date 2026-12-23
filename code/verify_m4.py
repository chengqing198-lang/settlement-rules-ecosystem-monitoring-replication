"""Validate ten M4 tables offline or refit outer splits with --raw-refit. Use --reports to also write Markdown companions."""
from pathlib import Path
import sys,hashlib,json,re,os,random
from itertools import combinations,product
from functools import lru_cache
W=Path(__file__).resolve().parents[1]
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import pandas as pd
import numpy as np
assert __debug__ and sys.dont_write_bytecode, 'Run with python -B'
audit=W/'audit'
receipt=json.loads((audit/'m4_receipt.json').read_text('utf8'))
assert hashlib.sha256((W/'code/m4_flux_abstention_and_nested.py').read_bytes()).hexdigest()==receipt.get('packaged_script_sha256', receipt['script_sha256'])
expected={'flux395_abstention_router_summary':1080,'flux395_block_decisions':7110,
          'abstention_value_decomposition':72,'nested_cpu_refit_comparison':6,
          'nested_cpu_regime_voi':252,'conformal_s3_pareto_frontier':294,
          'smallholder_pooling_verified':144,'fold_calibration':180,
          'all_revenue_vs_tail_risk':138,'matched_population_contract_decomposition':42}
assert set(receipt['outputs'])=={'M4_'+key+'.csv' for key in expected}
assert receipt['finite_outputs'] and receipt['device']=='CPU' and receipt['CU']==0
B,seed=receipt['draws'],receipt['seed']
assert (B,seed)==(10000,20261221)
models=['P4','Nested_HGBR','Nested_Ridge']
modes=['signed','issued']
nested=receipt['nested']
checks=nested['exclusion_sets']
assert len(checks)==nested['exclusion_sets_refit_twice']==15
assert {tuple(x['excluded_folds']) for x in checks}=={g for k in (1,2) for g in combinations(range(5),k)}
assert all(x['max_abs_prediction_drift']==0.0 for x in checks)
assert max(x['max_abs_prediction_drift'] for x in checks)==nested['max_abs_permuted_prediction_drift']
assert receipt['panel']['max_target_diff']==0 and receipt['panel']['exact_keys']
assert (receipt['panel']['rows'],receipt['panel']['blocks'])==(17264,395)
assert receipt['continuity']['paired_max_diff']<1e-10 and receipt['continuity']['max_abs_diff']<1e-6
for key in ['max_action_diff','max_deduction_diff','P4_regime_max_abs_diff','P4_reference_tail_max_abs_diff']:
    assert 0<=receipt[key]<1e-6
flips=pd.DataFrame(receipt['flips'])
assert len(flips)==30 and not flips.duplicated(['model','accounting','fold']).any()
assert (flips[['drifted','max_score_drift']]==0).all().all()
assert (flips.groupby(['model','accounting']).decisions.sum()==1185).all()
frames={}
for f,meta in receipt['outputs'].items():
    path=W/'tables'/f
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['sha256']
    d=pd.read_csv(path,float_precision='round_trip')
    assert len(d)==meta['rows']==expected[f[3:-4]] and not d.isna().any().any()
    assert np.isfinite(d.select_dtypes('number')).all().all()
    assert not re.search(r'(?i)(?:^|,)[+-]?(?:nan|inf|infinity)(?:,|$)',path.read_text(),re.M)
    frames[f[3:-4]]=d
s,d,v,c,r,f,p,h,pair,matched=(frames[key] for key in expected)
assert len(d)==6*1185 and not d.duplicated(['model','accounting','block','regime']).any()
assert len(h)==180 and len(f)==294 and len(r)==252 and len(p)==144
for (_,mode),q in d.groupby(['model','accounting']):
    assert q.block.nunique()==395 and q.groupby('block').fold.nunique().max()==1
    a=q[q.choice=='M_abstain']
    assert (a.monitoring_fee==0).all() and (a.mean_issuance_tCO2e==0).all()
    if mode=='issued':assert (a[~a.positive_sink].usd==0).all()
    assert (q.loc[q.choice!='M_abstain','V_usd']==0).all()
for z in v.itertuples():
    q=d[(d.model==z.model)&(d.accounting==z.accounting)]
    if z.stratum!='all':q=q[q.positive_sink==(z.stratum=='positive')]
    if z.regime!='joint':q=q[q.regime==z.regime]
    assert abs(q.V_points.mean()-z.V_points_gain)<1e-9 and abs(q.V_usd.mean()-z.V_usd_gain)<1e-9
assert (f.issued_CVaR95<=f.signed_clawback_CVaR95+1e-8).all()
assert (f.issued_mean_clawback<=f.mean_clawback+1e-8).all()
assert (f.issued_net_revenue>=f.net_revenue-1e-8).all()
assert (f.loc[(f.scheme=='Static')&(f.multiplier=='1.0'),'issued_CVaR95']==0).all()
for _,g in f.groupby(['model','portfolio','tail','scheme']):
    if len(g)==11:
        assert g.multiplier.astype(float).is_monotonic_increasing
        assert (g.issued_CVaR95.diff().dropna()<=1e-8).all()

def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-9)

# Reconstruct each column by indexed lookup, with no merge or producer flags.
ids=['model','portfolio','scheme','multiplier']
grid=set(product(models[:2],['F3','F4','F5'],
                 [(method,str(i/10)) for method in ['Conformal_S3','Static'] for i in range(11)]+[('ERM','fold_hot_cool')]))
keys={(m,t,method,l) for m,t,(method,l) in grid}
assert set(pair.set_index(ids).index)==keys
metrics=['issued_net_revenue','issued_ENGS','net_revenue','ENGS']
risks=['issued_CVaR95','total_CVaR95','signed_clawback_CVaR95']
columns=ids.copy()
for cohort,suffix,fields in [('all','all',metrics),('training_M90','tail',risks)]:
    source=f[f['tail']==cohort].set_index(ids)
    assert source.index.is_unique
    assert set(source.index)==keys|set(product(models[2:],['F3','F4','F5'],['Conformal_S3'],['0.0','1.0']))|set(product(models[2:],['F3','F4','F5'],['ERM'],['fold_hot_cool']))
    source=source.loc[pair.set_index(ids).index]
    for field,limit in product(fields,['','_lo','_hi']):
        col=field+limit+'_'+suffix
        columns.append(col)
        np.testing.assert_array_equal(pair[col],source[field+limit])
assert list(pair)==columns+[key+'_all_efficient' for key in metrics]

def check_efficiency(group,value,risk,flag):
    # Equal-value and equal-risk duplicates remain efficient together.
    a=group[value].to_numpy()
    b=group[risk].to_numpy()
    dominated=((a[:,None]>a)&(b[:,None]<=b))|((a[:,None]>=a)&(b[:,None]<b))
    np.testing.assert_array_equal(group[flag],~dominated.any(axis=0))

for key in metrics:
    risk=risks[0 if key.startswith('issued_') else 1]
    for _,group in pair.groupby('model'):
        check_efficiency(group,key+'_all',risk+'_tail',key+'_all_efficient')
    for _,group in f.groupby(['model','tail']):
        check_efficiency(group,key,risk,key+'_pareto')

f4=pair.query("model=='P4' and portfolio=='F4'").set_index(['scheme','multiplier'])
dominance=receipt['P4_F4_static_dominance']
assert [(z['conformal_lambda'],z['static_haircut']) for z in dominance]==[(.5,.6),(.6,.7),(.8,.8)]
for z in dominance:
    for scheme,prefix,param in [('Static','static','haircut'),('Conformal_S3','conformal','lambda')]:
        row=f4.loc[(scheme,str(z[prefix+'_'+param]))]
        assert row.issued_net_revenue_all==z[prefix+'_revenue'] and row.issued_CVaR95_tail==z[prefix+'_risk']
    assert z['static_revenue']>z['conformal_revenue'] and z['static_risk']<z['conformal_risk']

# Cross-check the two accounting panels, ranks, fees, and smallholder contrasts.
for frame in [r,p]:
    assert not frame.duplicated(['model','accounting','regime','window','buffer','area_ha','portfolio']).any()
    close(frame.ENGS,frame.EVSI-frame.cost+.02)
    for _,g in frame.groupby(['model','accounting','regime','window','buffer','area_ha']):
        assert len(g)==6
        np.testing.assert_array_equal(g.ENGS.rank(ascending=False),g['rank'])
        close(g.loss.iloc[0]-g.loss,g.EVSI)
    for key in ['ENGS','ENGS_lo','ENGS_hi','retention_pct','issued_tCO2e']:
        close(frame[frame.accounting=='signed'][key],frame[frame.accounting=='issued'][key])
for _,g in p.groupby(['model','accounting','regime','portfolio']):
    a,b=g.sort_values('area_ha').to_dict('records')
    assert (a['area_ha'],b['area_ha'])==(50,500)
    for field in ['ENGS','net_revenue']:
        close(g[field+'_pool_gain'],b[field]-a[field])
        assert (g[field+'_crosses_zero']==(a[field]<0<=b[field])).all()
pooled=p.query("accounting=='issued' and portfolio=='F3' and area_ha==500")
assert pooled[list(receipt['pooled_F3'][0])].to_dict('records')==receipt['pooled_F3']
assert set(zip(p.regime,p.window,p.n,p.blocks))=={('R_F2','inclusive',11165,346),('R_F3','full',17264,395)}
assert (pooled[pooled.model!='P4'].retention_pct==0).all()
p4pool=pooled.query("model=='P4' and regime=='R_F3'").iloc[0]
assert round(p4pool.retention_pct,3)==3.409 and round(p4pool.ENGS,4)==-.3335

assert not h.duplicated(['model','fold','window','portfolio']).any()
close(h.h_block,1.645006*h.sigma_block/h.mu_sink)
close(h.h_10000,1.645006*h.sigma_10000/h.mu_sink)
close(h.ART,(1-.524417*h.sigma_block/h.mu_sink).clip(lower=0))
close(h.VM,np.where(h.h_10000>1,0,np.minimum(1,1.1-h.h_10000)))
assert (c.max_abs_label_flip_drift==0).all() and (c.tail_rows==1727).all() and (c.tail_blocks==194).all()
assert set(zip(c.model,c.accounting))==set(product(models,modes))
for _,row in c.iterrows():
    for key,value in receipt['screener'][row.model].items():
        assert row[key]==value
    winners=r[(r.model==row.model)&(r.accounting==row.accounting)&(r.window=='full')&
              (r['rank']==1)&(r.buffer==np.where(r.regime=='R_F3','S3','Unbuffered'))]
    assert len(winners)==3
    for z in winners.itertuples():
        assert row[z.regime+'_winner']==z.portfolio and row[z.regime+'_ENGS']==z.ENGS
    panel=s[(s.model==row.model)&(s.accounting==row.accounting)&(s.stratum=='all')&
            (s.regime=='joint')&(s.router=='Router_With_Abstain')]
    for z in panel.itertuples():
        assert row.abstentions==z.abstain_count
        for key in ['gain','lo','hi']:
            assert row[z.comparator+'_'+z.unit+'_'+key]==getattr(z,key)
    for label,mult in [('raw','0.0'),('full','1.0'),('erm','fold_hot_cool')]:
        z=f[(f.model==row.model)&(f['tail']=='training_M90')&(f.portfolio=='F4')&
            (f.scheme!='Static')&(f.multiplier==mult)].iloc[0]
        for key in ['issued_CVaR95','issued_CVaR95_reduction','total_CVaR95','issued_trig_pct','issued_net_revenue']:
            assert row[label+'_'+key]==z[key]


# Reconstruct archived choices once from signed training losses, then freeze them.
tiers=['F'+str(j) for j in range(6)]+['M_abstain']
regimes=['R_F1','R_F2','R_F3']
losscols=['loss_'+t for t in tiers]
base=d.query("model=='P4' and accounting=='signed'").sort_values(['block','regime'])
scale=np.maximum(1,np.abs(base.net.to_numpy()[::3]))
fold=base.fold.to_numpy()[::3]
cost=np.stack([r[(r.model=='P4')&(r.accounting=='signed')&(r.regime==regime)&
                 (r.window=='full')&(r.buffer==('S3' if regime=='R_F3' else 'Unbuffered'))].sort_values('portfolio').cost
               for regime in regimes])
legacy=np.empty((395,3),int)
for k in range(5):
    train=fold!=k
    risk=base[losscols[:6]].to_numpy().reshape(395,3,6)[train].mean(axis=0)-cost
    legacy[~train]=(cost+(scale[~train]/scale[train].mean())[:,None,None]*risk).argmin(axis=2)
rng=random.Random(seed)
original=np.array([[rng.randrange(395) for _ in range(395)] for _ in range(B)],dtype=np.int32)

@lru_cache(None)
def bootstrap_counts(size):
    draws=np.random.default_rng(seed).integers(size,size=(B,size))
    return np.array([np.bincount(row,minlength=size) for row in draws],dtype=float)

assert not s.duplicated(['model','accounting','stratum','regime','unit','router','comparator']).any()
assert not v.duplicated(['model','accounting','stratum','regime']).any()
assert (s.wins+s.ties+s.losses==s.blocks).all()
for (model,mode),panel in d.groupby(['model','accounting']):
    panel=panel.sort_values(['block','regime'])
    assert set(panel.regime)==set(regimes) and panel.block.tolist()==base.block.tolist()
    pred=panel[['pred_'+t for t in tiers]].to_numpy()
    choice=pred.argmin(1)
    forced=pred[:,:6].argmin(1)
    np.testing.assert_array_equal(panel.choice,np.array(tiers)[choice])
    np.testing.assert_array_equal(panel.forced,np.array(tiers)[forced])
    raw=panel[losscols].to_numpy()
    positive=panel.positive_sink.to_numpy()[::3]
    assert positive.sum()==375
    for unit,amount in [('usd',raw),('points',100*raw/raw[:,:6].mean(axis=1,keepdims=True))]:
        def selected(index):
            return amount[np.arange(len(panel)),index]
        policies={'Router_With_Abstain':selected(choice),'Router_No_Abstain':selected(forced),
                  'F4':amount[:,4],'EqualWeight6':amount[:,:6].mean(1),'EqualWeight7':amount.mean(1)}
        for count in [6,7]:
            policies['BestFixed'+str(count)]=selected(pd.Index(tiers).get_indexer(panel['fixed'+str(count)]))
        if model=='P4':
            policies['Legacy_Forced_Entry']=selected(legacy.ravel())
            if mode=='signed':
                policies['Funnel_replay']=policies['Legacy_Forced_Entry']
        close(panel[unit],selected(choice))
        close(panel['V_'+unit],selected(forced)-selected(choice))
        rows=s[(s.model==model)&(s.accounting==mode)&(s.unit==unit)]
        for (stratum,regime),g in rows.groupby(['stratum','regime']):
            use={'all':np.ones(395,bool),'positive':positive,'zero':~positive}[stratum]
            columns=slice(None) if regime=='joint' else [regimes.index(regime)]
            block_means={key:arr.reshape(395,3)[use][:,columns].mean(axis=1) for key,arr in policies.items()}
            option_count=int((choice.reshape(395,3)[use][:,columns]==6).sum())
            delta=np.stack([block_means[z.comparator]-block_means[z.router] for z in g.itertuples()],axis=1)
            bounds=np.quantile(bootstrap_counts(len(delta))@delta/len(delta),[.025,.975],axis=0)
            for i,z in enumerate(g.itertuples()):
                value=delta[:,i]
                assert z.blocks==len(value) and z.abstain_count==(option_count if z.router=='Router_With_Abstain' else 0)
                assert z.wins==(value>1e-12).sum() and z.losses==(value< -1e-12).sum()
                close([z.router_loss,z.comparator_loss,z.gain],
                      [block_means[z.router].mean(),block_means[z.comparator].mean(),value.mean()])
                if z.router in ('Funnel_replay','Legacy_Forced_Entry') and (stratum,regime,unit)==('all','joint','points'):
                    bounds[:,i]=np.sort(value[original].mean(axis=1))[[250,9749]]
                if z.comparator=='Router_No_Abstain':
                    opt=v[(v.model==model)&(v.accounting==mode)&(v.regime==regime)&(v.stratum==stratum)].iloc[0]
                    close([opt['V_'+unit+'_'+key] for key in ('gain','lo','hi')],[z.gain,z.lo,z.hi])
                    close(opt['weighted_'+unit],z.gain*z.blocks/395)
                    assert opt.abstain_count==option_count
            close(g[['lo','hi']].to_numpy(),bounds.T)

joint=s.query("regime=='joint' and unit=='points' and router!='Funnel_replay'")
headline=joint.query("stratum=='all' and comparator=='F4'")
zero=joint.query("stratum=='zero' and comparator=='Router_No_Abstain'")
assert joint.loc[joint.index.isin(headline.index.union(zero.index))].to_dict('records')==receipt['within_accounting']
for model,wtl in zip(models,[(13,7,0),(14,6,0),(15,5,0)]):
    assert zero[zero.model==model][['wins','ties','losses']].values.tolist()==[list(wtl)]*2
for policy,target in [('Legacy_Forced_Entry',[.191,-.227]),('Router_No_Abstain',[2.411,4.565]),
                      ('Router_With_Abstain',[2.450,4.612])]:
    gains=headline[(headline.model=='P4')&(headline.router==policy)].set_index('accounting').loc[modes]
    close(gains.gain.round(3),target)
    if policy=='Legacy_Forced_Entry':
        close(gains.loc['signed',['gain','lo','hi']].to_numpy(float),receipt['continuity']['mean_lo_hi_W_T_L']['all'][:3])
print('Router, calibration, pooling, ranks, frontier and all 138 cross-cohort rows verified.',flush=True)

# The offline evidence contains per-block loss totals by tier and exposure counts.
# Raw refits independently regenerate that evidence before checking all 42 rows.
witness_path=audit/'m4_matched_block_losses.csv.gz'
raw_refit='--raw-refit' in sys.argv
assert '--write-witness' not in sys.argv, 'Run the M4 producer to write the witness and receipt together.'
if raw_refit:
    import m4_flux_abstention_and_nested as inputs
    from threadpoolctl import threadpool_limits
    inputs.read()
    inputs.raw()
    inputs.load_physics()
    assert inputs.audit['panel']==receipt['panel']
    with threadpool_limits(limits=1):
        forecasts=np.empty((3,len(inputs.y),7))
        forecasts[0]=inputs.frz
        for k in range(5):
            forecasts[1:,inputs.fold==k]=inputs.train((k,),inputs.Y)

populations={'positive_sinks_375':(14435,375), 'all_blocks_395':(17264,395)}
configs=[(rule,area,1.,'Unbuffered') for rule,area in product(['ART_TREES_pooled','VM0047'],[400000,10000])]
configs+=[('VM0047_clawback',10000,2.5,b) for b in ['Unbuffered','ERM_S3','Conformal_S3_lam1']]
scenario_keys=['model','population','rule','area_ha','kappa','buffer']
assert set(matched.set_index(scenario_keys).index)=={(m,pop,*cfg) for m,pop,cfg in product(models,populations,configs)}
assert (matched.accounting=='issued').all() and (matched.window=='full').all() and (matched.price==25).all()
dist_rng=np.random.default_rng(42)
distance=np.linalg.norm(dist_rng.random((4000,2))-dist_rng.random((4000,2)),axis=1)

def retention(cal,area,pooled):
    if pooled:
        return cal.ART.to_numpy()
    if area==10000:
        return cal.VM.to_numpy()
    # F0 uses the block sigma, F4 has no spatial residual and F5 is fixed.
    z=cal.loc['F3']
    def kernel(ha):
        ratio=np.minimum(distance*np.sqrt(ha/100)/z.net_range_km,1.)
        return (1-z.nugget_fraction)*np.mean(1-1.5*ratio+.5*ratio**3)
    # Recover F1's within-block term from its recorded 10,000 ha variance.
    # F2 has its own block variance and shares F3's within-block term.
    s1,s2=cal.loc[['F1','F2'],'sigma_block'].to_numpy()**2
    f10=.1/10000
    w1=(cal.loc['F1','sigma_10000']**2-s1-f10*(z.anchor-s1))/((1-f10)*kernel(10000))
    fraction=.1/area
    spatial=(1-fraction)*kernel(area)
    v1=s1+fraction*(z.anchor-s1)+spatial*w1
    v2=s2+fraction*(z.anchor-s2)+spatial*z.W
    v4=z.S+fraction*(z.anchor-z.S)
    v3=v4+spatial*z.W
    sigma=np.array([cal.loc['F0','sigma_block'],np.sqrt(v1),np.sqrt(v2),np.sqrt(v3),np.sqrt(v4),.62])
    halfwidth=1.645006*sigma/z.mu_sink
    return np.where(halfwidth>1,0,np.minimum(1,1.1-halfwidth))

def heldout_issuance(model,x):
    estimates={cfg:np.empty((len(x),6)) for cfg in configs}
    continent=inputs.D.CONTINENT
    for k in range(5):
        test=inputs.fold==k
        cal=h[(h.model==model)&(h.window=='full')&(h.fold==k)].set_index('portfolio').loc[tiers[:6]]
        z=cal.iloc[0]
        truth=pd.Series(inputs.truth[:,2])
        prior=continent[test].map(truth[~test].groupby(continent[~test]).mean()).fillna(truth[~test].mean())
        raw=np.column_stack([prior,x[test,5]]+[x[test,2]]*4).clip(min=0)
        sig=inputs.signals[test]
        hot=((sig.fire==1)|((sig.met_valid!=0)&(sig.hdi>=z.cut_hdi))|
             ((sig.loss_valid!=0)&(sig.loss>=z.cut_loss))).to_numpy()
        hot=hot|(x[test,1]>=z.cut_M)|(x[test,3]>=z.cut_sdM)|(x[test,4]>=z.cut_sdNet)
        width=(x[test,4]+.15)*np.where(hot,z.q_hot_net,z.q_cool_net)
        erm=np.where(hot[:,None],cal.full_hot_lambda.to_numpy(),cal.full_cool_lambda.to_numpy())
        for cfg in configs:
            rule,area,_,buf=cfg
            lam={'Unbuffered':0.,'ERM_S3':erm,'Conformal_S3_lam1':1.}[buf]
            rate=retention(cal,area,rule=='ART_TREES_pooled')
            estimates[cfg][test]=(raw-width[:,None]*lam).clip(min=0)*rate*(.47*44/12)
    return estimates

@lru_cache(None)
def contract_draws(size):
    return np.random.default_rng(seed).multinomial(size,[1/size]*size,size=B).astype(float)

loss_columns=losscols[:6]
meta=receipt['matched_witness']
assert hashlib.sha256(witness_path.read_bytes()).hexdigest()==meta['sha256']
witness=pd.read_csv(witness_path,float_precision='round_trip')
assert len(witness)==meta['rows']==7*3*(375+395)
assert not witness.duplicated(scenario_keys+['block_index']).any()
assert set(witness.set_index(scenario_keys).index)==set(matched.set_index(scenario_keys).index)
assert np.isfinite(witness[loss_columns]).all().all() and (witness[loss_columns]>=0).all().all()
assert pd.api.types.is_integer_dtype(witness.n)
witness=witness.set_index(scenario_keys).sort_index()
max_error=0.
max_block_error=0.
for i,model in enumerate(models):
    if raw_refit:
        x=forecasts[i]
        estimates=heldout_issuance(model,x)
        for j,key in enumerate(['P','M','Net']):
            close(c[c.model==model][key+'_RMSE'],np.sqrt(np.mean((x[:,j]-inputs.truth[:,j])**2)))
    for z in matched[matched.model==model].itertuples():
        nrows,nblocks=populations[z.population]
        assert (z.n,z.blocks)==(nrows,nblocks)
        key=tuple(getattr(z,column) for column in scenario_keys)
        rows=witness.loc[key,:].sort_values('block_index')
        assert rows.block_index.tolist()==list(range(nblocks))
        costs=rows[loss_columns]
        counts=rows.n.to_numpy()
        assert counts.sum()==nrows and (counts>0).all()
        if raw_refit:
            mask=inputs.y>0 if z.population=='positive_sinks_375' else np.ones(len(inputs.y),bool)
            issuance=estimates[z.rule,z.area_ha,z.kappa,z.buffer][mask]
            gap=pd.DataFrame(issuance-np.maximum(inputs.y[mask,None],0),index=inputs.block[mask])
            if z.rule=='ART_TREES_pooled':
                gap=gap.groupby(level=0).transform('mean')
            fees=np.array([.02,.08,.07,.1,1.3,18.])+np.array([0,0,0,1200,2500,5000])/z.area_ha
            loss=25*(gap.abs()+(z.kappa-1)*gap.clip(lower=0))+fees
            groups=loss.groupby(level=0)
            costs=groups.sum().set_axis(loss_columns,axis=1)
            counts=groups.size().to_numpy()
            np.testing.assert_array_equal(counts,rows.n)
            block_error=np.abs(costs.to_numpy()-rows[loss_columns].to_numpy()).max()
            assert block_error<1e-9,(key,block_error)
            max_block_error=max(max_block_error,block_error)
        gain=costs.rsub(costs.loss_F0,axis=0)
        gain.columns=[t+'_ENGS' for t in tiers[:6]]
        assert z.F0_ENGS==0 and (gain.F0_ENGS==0).all()
        first,second=np.argsort(costs.sum().to_numpy())[:2]
        assert (z.winner,z.runner_up)==(tiers[first],tiers[second]),key
        gain['winner_minus_runner_up']=gain.iloc[:,first]-gain.iloc[:,second]
        gain['F2_minus_F3']=gain.F2_ENGS-gain.F3_ENGS
        gain['F4_minus_F3']=gain.F4_ENGS-gain.F3_ENGS
        gain['F5_minus_F4']=gain.F5_ENGS-gain.F4_ENGS
        gain=gain.drop(columns='F0_ENGS')
        draws=contract_draws(nblocks)
        samples=(draws@gain.to_numpy())/(draws@counts)[:,None]
        reported=np.array([[getattr(z,col+suffix) for col in gain] for suffix in ('','_lo','_hi')])
        computed=np.vstack([gain.sum()/nrows,np.percentile(samples,[2.5,97.5],axis=0)])
        error=np.abs(reported-computed).max()
        assert error<1e-9,(key,error)
        max_error=max(max_error,error)
        # Link original scenario point estimates. The old positive-row table
        # sampled all 395 blocks, including 20 with no eligible observations.
        ref_regime={('positive_sinks_375','ART_TREES_pooled',400000):'R_F1',
                    ('positive_sinks_375','VM0047',10000):'R_F2',
                    ('all_blocks_395','VM0047_clawback',10000):'R_F3'}.get((z.population,z.rule,z.area_ha))
        if ref_regime:
            buf={'ERM_S3':'S3','Conformal_S3_lam1':'S3_full'}.get(z.buffer,z.buffer)
            ref=r[(r.model==model)&(r.accounting=='issued')&(r.window=='full')&
                  (r.regime==ref_regime)&(r.buffer==buf)].set_index('portfolio').loc[tiers[:6]]
            close(ref.ENGS,[getattr(z,t+'_ENGS') for t in ref.index])
            if ref_regime=='R_F3':
                for suffix in ['_lo','_hi']:
                    close(ref['ENGS'+suffix],[0.]+[getattr(z,t+'_ENGS'+suffix) for t in ref.index[1:]])

if raw_refit:
    print(f'Raw refit vs witness maximum block loss error {max_block_error:.3g}')
print(f'F0-F5 maximum matched estimate or CI error {max_error:.3g}')
print('PASS: All ten M4 tables and receipt verified, including 42 matched scenarios and 10,000-draw paired CIs.')
print(headline[headline.model=='P4'][['accounting','router','gain','lo','hi']].to_string(index=False,float_format=lambda x:f'{x:+.15f}'))
print(zero[zero.accounting=='issued'][['model','wins','ties','losses']].to_string(index=False))
display=matched[['model','blocks','area_ha','rule','kappa','buffer']].copy()
for t in tiers[:6]:
    display[t]=matched[t+'_ENGS']
display[['winner','runner_up']]=matched[['winner','runner_up']]
for col in ('F2_minus_F3','F5_minus_F4'):
    display[col+' [lo, hi]']=[f'{v:+.4f} [{lo:+.4f}, {hi:+.4f}]' for v,lo,hi in
                             zip(matched[col],matched[col+'_lo'],matched[col+'_hi'])]
print(display.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
print('P4 F4 conformal lambda and dominating static haircut, issued revenue vs tail CVaR95')
print(pd.DataFrame(dominance).to_string(index=False))
print(pooled[['model','regime','window','n','retention_pct','ENGS']].to_string(index=False))
if '--reports' not in sys.argv:
    sys.exit(0)

out=[]
def say(*lines):out.extend([*lines,''])
def table(head,rows):
    say('| '+' | '.join(head)+' |','|'+('---|'*len(head)),*['| '+' | '.join(map(str,row))+' |' for row in rows])
def ci(z,key):
    return f'{z[key]:.6f} [{z[key+"_lo"]:.6f}, {z[key+"_hi"]:.6f}]'
def gain(z):
    return f'{z.gain:.6f} [{z.lo:.6f}, {z.hi:.6f}]'
say('# Line 12 · Paper 8 · M4','The full panel spans five spatial folds, 395 blocks and 17,264 landscape-years. Intervals are paired 95% whole-block bootstrap intervals from 10,000 draws, conditional on the fitted policies. Tables retain full precision. Monetary values are USD per hectare per year at USD 25 per tCO₂e.')
say('## Forced-entry continuity','The original router used a forecast-scale adjustment and six tiers. The new forced-entry comparison uses the same expected-loss predictor as the seven-option router. Only the latter comparison isolates the value of having an abstention option.')
table(['Stratum','Blocks','Gain vs F4 in points','W / T / L'],[(z.stratum,z.blocks,gain(z),f'{z.wins} / {z.ties} / {z.losses}') for z in s.query("router=='Funnel_replay' and regime=='joint' and unit=='points'").itertuples()])
table(['Accounting','P4 policy','Gain vs F4 in points'],[(z.accounting,z.router,gain(z)) for z in headline[headline.model=='P4'].itertuples()])
table(['Model','Issued abstention vs forced W / T / L on 20 zero-sink blocks'],[(z.model,f'{z.wins} / {z.ties} / {z.losses}') for z in zero[zero.accounting=='issued'].itertuples()])
say('## Procurement','A positive gain means the comparator lost more than the router. Each contract is weighted equally within a block. The denominator remains the mean loss of F0–F5. BestFixed7 and BestFixed6 are selected on training blocks. EqualWeight6 and EqualWeight7 are uniform lotteries. R_F1 and R_F2 retain the funnel’s positive-row eligibility rule, with fees alone on zero-sink blocks for purchased tiers.',
    'The signed R_F3 loss exceeds issued-credit loss by 62.5 × max(−y, 0) for every action. Abstaining sets issuance and monitoring fees to zero. Under signed accounting a negative observation still creates a deficit. Under issued-credit accounting there is no clawback without issuance. The common deficit cancels in paired dollar differences for identical actions. It changes the normalized denominator.')
for name in c.model.unique():
    say('### '+name)
    q=s[(s.model==name)&(s.stratum=='all')&(s.regime=='joint')&(s.router=='Router_With_Abstain')]
    table(['Accounting','Reference','Gain in points','Gain in USD'],[(mode,comp,gain(g[g.unit=='points'].iloc[0]),gain(g[g.unit=='usd'].iloc[0])) for (mode,comp),g in q.groupby(['accounting','comparator'])])
    table(['Accounting','Stratum','Abstentions / decisions','Option value in points','Option value in USD'],[(z.accounting,z.stratum,f'{z.abstain_count} / {3*z.blocks}',f'{z.V_points_gain:.6f} [{z.V_points_lo:.6f}, {z.V_points_hi:.6f}]',f'{z.V_usd_gain:.6f} [{z.V_usd_lo:.6f}, {z.V_usd_hi:.6f}]') for _,z in v[(v.model==name)&(v.regime=='joint')].iterrows()])
say('## Screening and raw refits','The logistic classification threshold is 0.5. Purchase decisions minimize expected monetary loss. All three pipelines had zero changed decisions out of 1,185 per convention. P4 is conditional on the archived predictions. Both new pipelines refit using raw labels, with one further fold excluded for inner predictions. The raw targets match exactly. RMSE is in dry Mg per hectare per year.')
table(['Model','TP / FP / FN','Precision','Recall','AUROC','P RMSE','M RMSE','Net RMSE'],[(z.model,f'{z.TP} / {z.FP} / {z.FN}',*[f'{x:.6f}' for x in (z.precision,z.recall,z.AUROC,z.P_RMSE,z.M_RMSE,z.Net_RMSE)]) for z in c.query("accounting=='issued'").itertuples()])
say('### Full-window contract rankings','The order is by ENGS relative to F0. Both accounting conventions have the same order because the signed source charge is common to all tiers. S3 denotes the trained two-tier policy. S3_full applies one whole conformal width.')
table(['Model','Contract','Buffer','Best to worst','Winner ENGS'],[(name,reg,buf,' > '.join(g.sort_values('rank').portfolio),ci(g[g['rank']==1].iloc[0],'ENGS')) for (name,reg,buf),g in r.query("window=='full' and accounting=='issued'").groupby(['model','regime','buffer'])])
say('## Matched comparisons',receipt['interpretation']['matched'])
table(['Model','Blocks','Area','Rule','Buffer','Winner','F5 minus F4','F4 minus F3'],[(z.model,z.blocks,z.area_ha,z.rule,z.buffer,z.winner,ci(z,'F5_minus_F4'),ci(z,'F4_minus_F3')) for _,z in matched.iterrows()])
say('## Extreme mortality and the buffer sweep','The mortality threshold is the training-fold 90th percentile. The tail contains 1,727 rows across 194 blocks. The main tail intervals resample these 194 blocks. The separate upstream replication resamples all 395 blocks. Issued CVaR is the mean of the worst 5% of excess-credit clawbacks with fractional mass at the boundary. Total CVaR includes under-crediting and the signed deficit. The frontier CSV also reports signed clawback alone and flags nondominated policies separately for revenue and ENGS.')
for cohort in ['training_M90','all']:
    say('### '+('Extreme mortality' if cohort!='all' else 'All landscape-years'))
    q=f[(f['tail']==cohort)&(f.scheme!='Static')&f.multiplier.isin(['0.0','1.0','fold_hot_cool'])]
    table(['Model','Tier','Buffer','Issued CVaR95','Issued trigger %','Issued revenue','Total CVaR95'],[(z.model,z.portfolio,{'0.0':'None','1.0':'Full','fold_hot_cool':'ERM'}[z.multiplier],ci(z,'issued_CVaR95'),f'{z.issued_trig_pct:.6f}',ci(z,'issued_net_revenue'),ci(z,'total_CVaR95')) for _,z in q.iterrows()])
say('## Smallholder F3','Pooling assumes ten contiguous homogeneous 50 ha holdings satisfying R_nt ≤ 1. The parcel-level gate is unobserved. The source cycle costs are 120.25 and 12.25 per hectare. Annual portfolio fees are 24.10 and 2.50 per hectare. Incremental ENGS and absolute cash break-even are evaluated separately.')
table(['Model','Regime','Accounting','Area','ENGS','Net revenue'],[(z.model,z.regime,z.accounting,z.area_ha,ci(z,'ENGS'),ci(z,'net_revenue')) for _,z in p[p.portfolio=='F3'].iterrows()])
say('## Scope and reproducibility',receipt['nested']['controls'],receipt['nested']['timing'],receipt['nested']['dispersion'],'The receipt records input alignment, fold comparisons, bootstrap conventions, checksums and software versions. The block-decision table gives the seven predicted losses and the seven realized losses for every contract and block. The calibration table records the fold-specific spatial parameters, deductions and buffer choices.')
(audit/'M4_results.md').write_text('\n'.join(out),encoding='utf8')
out=[]
say('# M4 | Buyer decisions and mortality risk','The seven-option router beat fixed F4 in issued-credit loss under each forecast. Removing only abstention from the same predictor left the P4 and HGBR differences statistically uncertain. Ridge lost value from abstaining. All three pipelines chose F3 for R_F1, F5 for R_F2 and F4 for R_F3 with trained two-tier S3 at the full window.',
    '## All-year revenue versus extreme-mortality clawback',
    'The table lists distinct nondominated point estimates from F3–F5. It maximizes all-year issued-credit net revenue and minimizes issued-credit CVaR95 in the mortality tail. The CSV retains identical policies and both accounting conventions. Intervals are pointwise. This is a descriptive frontier, with no post-selection guarantee. All values are USD per hectare per year.')
q=pair[pair.issued_net_revenue_all_efficient==True].sort_values(['model','issued_CVaR95_tail']).drop_duplicates(['model','issued_net_revenue_all','issued_CVaR95_tail'])
table(['Model','Tier','Scheme','Multiplier','All-year revenue','Tail CVaR95'],[(z.model,z.portfolio,z.scheme,z.multiplier,f'{z.issued_net_revenue_all:.6f}',f'{z.issued_CVaR95_tail:.6f}') for z in q.itertuples()])
say('## P4 F4 static haircuts with higher issued revenue and lower tail CVaR95')
table(['Conformal multiplier','Static haircut'],[(z['conformal_lambda'],z['static_haircut']) for z in dominance])
say('## Interpretation','On F4, full conformal buffering lowers issued-credit tail CVaR95 by 286.761611 [245.160386, 329.350381] for P4 and 247.154267 [218.458308, 272.049794] for HGBR. This protection comes with lower full-panel revenue. Two-tier empirical risk minimization retains unbuffered F4 issuance in both pipelines.',
    'For P4 F3, 500 ha pooling passes the R_F2 break-even test under the stated eligibility conditions. R_F2 uses 11,165 inclusive-window observations. R_F3 uses all 17,264 observations. At 500 ha under R_F3, P4 F3 retains 3.409% and yields ENGS of −$0.3335. The two new fits yield zero smallholder F3 issuance after VM deductions and therefore do not reproduce positive pooled returns.',
    '## Files','[Results and confidence intervals](M4_results.md) · [Run receipt](m4_receipt.json) · [All-year revenue versus tail risk](../tables/M4_all_revenue_vs_tail_risk.csv) · [Within-cohort frontier](../tables/M4_conformal_s3_pareto_frontier.csv)',
    '## Local reproduction','Run the following PowerShell commands from the workspace root. The first script executes the complete analysis. The second independently checks the written tables and creates both reports when --reports is supplied.',
    '```sh','python -B code/m4_flux_abstention_and_nested.py','python -B code/verify_m4.py --reports','```')
(audit/'M4_readme.md').write_text('\n'.join(out),encoding='utf8')
print(q.groupby('model').size())

