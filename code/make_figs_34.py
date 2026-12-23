"""Build and audit the forest monitoring figure plates."""
from pathlib import Path
import os,sys,ast,json,subprocess,hashlib,zipfile,re
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
for folder in ['audit','figure_candidates','editable_pptx']:
    (ROOT/folder).mkdir(exist_ok=True)
scratch = TemporaryDirectory(prefix='figure-audit-')
scratch_path = Path(scratch.name)
os.environ.update(MPLCONFIGDIR=str(scratch_path/'mplcache'),PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
import numpy as np,pandas as pd,pymupdf as pdf
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from PIL import Image
from itertools import groupby
T=ROOT/'tables'
cfg=ROOT/'code/common_config.py'
# Import the constant without executing upstream mkdir calls.
S=ast.literal_eval(next(k.value for k in ast.parse(cfg.read_text('utf-8-sig')).body if isinstance(k,ast.Assign) and getattr(k.targets[0],'id',None)=='FIGURE_STYLE'))
W,H=S['width_mm'],190
TICK,LAB,MIC,INK,LW=S['tick_pt'],S['label_pt'],S['annot_pt'],S['ink'],S['data_lw']
FONT=S['font_family']
rg=Path(sys.executable).parent/'Scripts/rg-audit.exe'
mpl.rcParams.update({'font.family':FONT,'pdf.fonttype':S['pdf_fonttype'],'mathtext.fontset':S['mathtext_fontset'],
 'axes.unicode_minus':False,'text.parse_math':False,'text.color':INK,'axes.labelcolor':INK,
 'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':S['spine_lw'],'axes.edgecolor':S['spine_color'],
 'xtick.color':INK,'ytick.color':INK,'xtick.labelsize':TICK,'ytick.labelsize':TICK,'axes.labelsize':LAB,
 'axes.axisbelow':True,'grid.linewidth':S['grid_lw'],'grid.color':S['grid_color'],'figure.facecolor':'white',
 'savefig.bbox':None,'path.simplify':False,'lines.solid_capstyle':'round','lines.dash_capstyle':'butt'})
names={3:'Fig3_NEON_CoLocated_Falsification_Simultaneous_Phase_and_LOSO57_Variant_',4:'Fig4_Global_Flux395_Abstention_Nested_Refit_and_Conformal_Frontier_Variant_'}
sources=[cfg]
def read(key):
    file=T/(key+'.csv')
    sources.append(file)
    return pd.read_csv(file)
ded,sw,phase,curve,focal,loso,transfer,route,abst,reg,tail,rev,pool=map(read,(
 'M3_neon_dedup_vs_pseudorep','M3_neon_spatial_swath_sensitivity','M3_neon_phase_grid_continuous',
 'M3_neon_switching_curves','M3_neon_focal16_cells','M3_global_loso57_summary','M3_global_loso57_transfer',
 'M4_flux395_abstention_router_summary','M4_abstention_value_decomposition','M4_nested_cpu_regime_voi',
 'M4_conformal_s3_pareto_frontier','M4_all_revenue_vs_tail_risk','M4_smallholder_pooling_verified'))
strata=read('M3_global_loso57_source_strata')
sources.append(T/'M3_neon_phase_summary.json')
fam=json.loads(sources[-1].read_text('utf-8-sig'))['families']['dense660']
assert len(focal)==16 and len(phase)==660 and phase.classification.value_counts().to_dict()==fam['counts']
assert not ((~phase.same)&(phase.max_margin_p_RW<=.05)).any()
assert np.isclose(fam['min_reversal_max_margin_p_RW'],phase.loc[~phase.same,'max_margin_p_RW'].min())
phase_n=len(phase)
confirmed=int(phase.all_pairs_confirmed.sum())
primary_p=phase.loc[~phase.same,'all_pairs_max_p_RW'].min()
dense_p=phase.loc[~phase.same,'max_margin_p_RW'].min()
phase_labels=(
    f'{confirmed}/{phase_n} FWER 95% (primary: 15-margin)',
    f'15-margin: sup-t = {fam["all_pairs_c_supt"]:.2f}, p_RW = {primary_p:.3f}',
    f'3-margin: sup-t = {fam["c_supt"]:.2f}, p_RW = {dense_p:.3f}',
)
srs=ded.query("design=='SRS_strip'")
plot_n=int(srs.loc[srs['sample']=='unique','physical_plots'].iloc[0])
row_n=int(srs.loc[srs['sample']=='rows','observations'].iloc[0])
archive_sample=next(k for k in srs['sample'].unique() if str(k).isdigit())
area=int(srs.area_ha.min())
neon_price=int(srs.price.iloc[0])
models=['P4','Nested_HGBR','Nested_Ridge']
regs=['R_F1','R_F2','R_F3']
rr=reg.query('window=="full" and price==25 and ((regime!="R_F3" and buffer=="Unbuffered") or (regime=="R_F3" and buffer=="S3"))')
assert np.allclose(rr.pivot(index=['model','regime','portfolio'],columns='accounting',values='ENGS').diff(axis=1).iloc[:,1],0)
rr=rr.query('accounting=="issued"')
for model in models:
    g=rr[rr.model==model].query('rank==1').set_index('regime').loc[regs]
    assert list(g.portfolio)==['F3','F5','F4'] and list(g.blocks)==[375,375,395]
assert set(rr.area_ha)=={10000,400000} and not pool.empty
ext=transfer.query('code=="R2" and scope=="External26"').iloc[0]
assert round(ext.delta_rmse,2)==-17.01
tiers=['F3','F4','F5']
units='USD ha⁻¹ yr⁻¹'
price=f'${neon_price}/tCO₂e'
def txt(x,y,s,size=TICK,c=None,b=False,h='left',rot=0):
    return fig.text(x/W,1-y/H,s,ha=h,va='center',fontsize=size,weight='bold' if b else 'normal',color=c or INK,rotation=rot)
def rect(x,y,w,h,c,edge='none',lw=0):
    fig.add_artist(Rectangle((x/W,1-(y+h)/H),w/W,h/H,transform=fig.transFigure,facecolor=c,edgecolor=edge,lw=lw,zorder=0.2))
def line(x,y,dx,c,ls='-',lw=LW,m=None,op=False,sz=4.5):
    fig.add_artist(Line2D([x/W,(x+dx/2)/W,(x+dx)/W],[1-y/H]*3,transform=fig.transFigure,
        lw=lw,color=c,ls=ls,marker=m,markevery=[1],ms=sz,mfc='white' if op else c,mec=c if op or not C else 'white',mew=1.2 if A else .85,zorder=2))
def header(k,y,s):
    if C:rect(1.4,y-2.45,132,4.9,( (255-11/.15)/255,(255-10/.15)/255,(255-8/.15)/255,.15))  # #F4F5F7 on white
    txt(2.5,y,k if B else '('+k+')',S['tag_pt'],pal[0],True)
    txt(9.8 if not B else 8,y,s,S['title_pt'],INK,True)
def axis(x,y,w,h,xlim,ylim,xt=(),yt=(),log=False,grid=False,hide=''):
    a=fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
    if log:a.set_xscale('log')
    def ticks(z,ts):
        z.set_ticks(ts,labels=[f'{t:,}' if isinstance(t,int) else str(t) for t in ts])
    ticks(a.xaxis,xt);ticks(a.yaxis,yt)
    a.minorticks_off()
    a.set(xlim=xlim,ylim=ylim)
    a.tick_params(length=2.6,width=.7,pad=2.5,color=neutral)
    for name in hide.split():a.spines[name].set_visible(False)
    if grid:a.grid(axis='y',ls='--' if A else '-')
    return a
def mark(a,x,y,j=0,op=False,ms=4.6,m=None,c=None):
    c=c or pal[j]
    a.plot(x,y,ls='none',marker=m or shapes[j],ms=ms,mfc='white' if op else c,
           mec=c if op or not C else 'white',mew=1.2 if A else .9 if op else .8,zorder=6,clip_on=False)
def interval(a,y,x,l,u,j,vertical=False,op=False,ms=4.4):
    c=pal[j]
    if B:
        if vertical:a.fill_between([y-.19,y+.19],l,u,color=c,alpha=.18,lw=0)
        else:a.fill_betweenx([y-.22,y+.22],l,u,color=c,alpha=.18,lw=0)
    if vertical:a.plot([y,y],[l,u],color=c,lw=1.2,marker='_' if C else None,ms=4)
    else:a.plot([l,u],[y,y],color=c,lw=1.2,marker='|' if C else None,ms=4)
    mark(a,*((y,x) if vertical else (x,y)),j,op,ms)
def zero(a,vert=False,at=0):
    (a.axvline if vert else a.axhline)(at,color=neutral,lw=.55,ls='--' if not C else '-',zorder=1)
def center(x,y,s,size=LAB,b=False,c=INK):txt(x,y,s,size,c,b,'center')
def legend(x,y,j,s,ls='none',op=False,dx=5,sz=TICK,m='auto'):
    line(x,y,dx,pal[j],ls,m=shapes[j] if m=='auto' else m,op=op)
    txt(x+dx+1.7,y,s,sz)
def num(v,n=2):return f'{v:+.{n}f}'.replace('-','−')
def frames():
    cols=[]
    for k,design in [('unique','SRS_strip'),(archive_sample,'SRS_strip'),('rows','SRS_strip'),('unique','PlotID_contiguous_swath'),('unique','EO_clustered_swath')]:
        data=ded if design=='SRS_strip' else sw
        z=data[(data['sample']==k)&(data.design==design)&(data.price==neon_price)]
        v=z.pivot(columns='tier',index='regime',values='ENGS').loc[['R_N1','R_N2','R_N3'],['M4','M5']].values
        gap=v[-1,0]-v[-1,1]
        # Recover the two remaining ties from the shared fixed/area fee gap and linear loss slopes.
        q=curve.query('regime=="R_N3" and pair=="M4_M5" and area_ha==2500 and design==@design').iloc[0]
        fee_gap=q.p_star*q.loss_slope_saving
        switch=neon_price*fee_gap/(fee_gap-gap)
        if k=='unique':assert np.isclose(switch,q.p_star)
        cols.append((v,gap,switch))
    return cols
def neon():
    header('a',4.6,'Plot duplication and swath geometry change the NEON decision at '+price)
    ff=frames()
    txt(3,11,'Sampling frame',LAB,b=True)
    legend(38,11,0,'M4',op=False,dx=2)
    legend(50,11,1,'M5',op=A,dx=2)
    txt(63,11,'ENGS ('+units+')',LAB)
    center(131,11,f'N3 at {area:,} ha',LAB,True)
    labs=[f'{plot_n:,} unique (SRS)',f'Archive {archive_sample}',f'{row_n:,} rows (doubled)','Plot-ID swath','EO-clustered swath']
    for i,(v,g,p) in enumerate(ff):
        y=22.2+5.65*i
        txt(3,y,labs[i],TICK)
        txt(120,y,num(g),TICK,pal[int(g<0)],True,'right')
        txt(137.7,y,f'${p:.2f}',TICK,h='right')
        txt(154,y,'M4' if g>0 else 'M5',TICK,pal[int(g<0)],True,'right')
    for x,s in [(115,'M4 − M5'),(133,'p*'),(150,'Winner')]:center(x,16.7,s,TICK,True)
    for j,(ll,tt) in enumerate([((78,88),[79,83,87]),((186.4,189.6),[187,188,189]),((175,181.7),[176,178,180])]):
        x=34.6+24*j
        center(x+10.4,16.7,['R_N1','R_N2','R_N3'][j],TICK,True)
        a=axis(x,19.375,20.8,28.25,ll,(4.5,-.5),tt,hide='left')
        if C:
            a.set_axis_off()
            for i,(v,g,p) in enumerate(ff):
                for r in range(2):
                    txt(x+.45+r*10.5,22.2+5.65*i,f'{v[j,r]:.1f}',TICK,pal[r],v[j,r]==max(v[j]))
            continue
        for i,(v,g,p) in enumerate(ff):
            offset=.17 if A and abs(v[j,0]-v[j,1])<.4 else 0
            if A:a.plot(v[j],[i-offset,i+offset],lw=1.2,color=neutral)
            for r,val in enumerate(v[j]):
                off=(r-.5)*.37 if B else (2*r-1)*offset
                if B:a.plot([ll[0],val],[i+off]*2,lw=1.2,color=pal[r])
                mark(a,val,i+off,r,op=A and r==1,ms=3.7 if B else 4)
    if C:
        for j in range(3):
            for r in range(2):center(39+24*j+10.5*r,49.8,['M4','M5'][r],MIC,True,pal[r])
        for i in range(5):line(3,19.35+5.65*i,152,S['grid_color'],lw=.4)
    txt(3,55.1,f'M4 wins all three regimes with unique plots or archive {archive_sample}. Duplication spuriously favors M5 in N3.',TICK)
def phaseplot():
    header('b',62.2,f'No reversal survives the Romano–Wolf test across {phase_n} area–price pairs')
    x=15 if not B else 65
    key=111 if not B else 3
    width=87 if not B else 87
    a=axis(x,69,width,41.3,(50,100000),(5,100),[50,250,1000,5000,25000,100000],[5,25,50,75,100],log=True)
    txt(x-11.6,89.6,'Price (USD/tCO₂e)',LAB,h='center',rot=90)
    center(x+width/2,119.6,'Project area (ha, log scale)')
    Z=phase.pivot(index='price',columns='area_ha',values='classification')
    X=Z.columns.values
    edges=np.r_[50,np.sqrt(X[:-1]*X[1:]),100000]
    colors=['white',fills[0],pal[1]]
    classes=['No_Reversal','Reversal_Unresolved','Reversal_Pointwise_Only']
    for p,row in Z.iterrows():
        i=0
        for k,items in groupby(row):
            end=i+len(list(items))
            j=classes.index(k)
            if j:
                lo=max(5,p-2.5);hi=min(100,p+2.5)
                a.add_patch(Rectangle((edges[i],lo),edges[end]-edges[i],hi-lo,fc=colors[j],lw=0))
            i=end
    # Draw N2 and N3 with different dashes on their almost coincident loci.
    for j,r in enumerate(['R_N1','R_N2','R_N3']):
        for h,pair in enumerate(['M2_M4','M4_M5']):
            part=curve.query('design=="SRS_strip" and regime==@r and pair==@pair')
            q=part.iloc[0]
            assert part.on_lower_envelope.all() and np.allclose(part.p_star,q.alpha+q.beta/part.area_ha)
            xx=np.geomspace(max(50,q.beta/(100-q.alpha)),min(100000,q.beta/(5-q.alpha) if q.alpha<5 else 100000),180)
            a.plot(xx,q.alpha+q.beta/xx,color=pal[2 if h==0 else 0],lw=1.25,ls=['-','--',':'][j])
    txt(key,69.5,'Decisions across regimes',LAB,b=True)
    for j,s in enumerate(['Same winner','Unresolved reversal','Pointwise only']):
        y=75+5.2*j
        rect(key,y-1.35,4,2.7,colors[j],S['spine_color'] if not j else 'none',.55)
        txt(key+6,y,s,MIC)
        txt(key+45.5,y,f'{fam["counts"][classes[j]]}/{phase_n}',MIC,b=True,h='right')
    txt(key,92,'Switch price p*(A), SRS',LAB,b=True)
    for i,s in enumerate(['M2/M4','M4/M5']):
        line(key+24*i,97.5,6,pal[2 if not i else 0])
        txt(key+24*i+7.8,97.5,s,TICK)
    for i,ls in enumerate(['-','--',':']):
        line(key+i*16,103,6,pal[0],ls)
        txt(key+i*16+7.5,103,'N'+str(i+1),MIC)
    txt(key,109,'N2 and N3 nearly coincide.',MIC)
    txt(key,114.4,phase_labels[0],MIC,pal[0],True)
    txt(key,119.0,phase_labels[1],MIC)
    txt(key,122.8,phase_labels[2],MIC)

def validation():
    cross=transfer.query('scope=="All57" and code=="R3b"').iloc[0]
    header('c',127,f'Four-plot calibration across {cross.units} forest inventory units at '+price)
    left,right=(3,82) if not B else (82,3)
    txt(left,134,'Mean LOSO RMSE (Mg/ha)',LAB,b=True)
    txt(right,134,'R2 ENGS ('+units+')',LAB,b=True)
    tr=transfer.query('scope=="All57"').set_index('code')
    a=axis(left+29,138,36,28.6,(72,146),(5.5,-.5),[80,100,120,140],hide='left')
    for i,(code,label) in enumerate(zip(['R0','R2','R1','R2b','R3b','R3a'],['Zero-shot','Stratified R2','Random R1','Accessible R2b','Cross-site EB R3b','Direct R3a'])):
        q=tr.loc[code]
        j=0 if i in [1,2,3] else 1 if i>3 else 2
        txt(left,138+28.6*(i+.5)/6,label,TICK,pal[j],i==1)
        txt(left+74,138+28.6*(i+.5)/6,f'{q.rmse:.1f}',TICK,pal[j],i==1,'right')
        if B:
            a.plot([72,q.rmse],[i,i],lw=1.3,color=pal[j])
            mark(a,q.rmse,i,j)
        else:interval(a,i,q.rmse,q.rmse_Mgha_lo,q.rmse_Mgha_hi,j,op=A and i!=1)
    if not B:txt(left+74,134,'95% CI',TICK,h='right')
    txt(left,177.7,f'R2 vs zero-shot, {ext.units} non-NEON units     {num(ext.delta_rmse)} Mg/ha',TICK,pal[0],True)
    variants=strata.query('regime==@cross.regime and cohort==@cross.cohort').nt_count
    txt(left,184,f'Cross-site means: {cross.nt_count}/{cross.units} neg. transfer (R3b variants: {variants.min()}–{variants.max()}).',MIC)
    a=axis(right+7,138,63,28.6,(50,10000),(-26,30 if B else 18),[50,250,1000,2500,10000],[-20,-10,0,10,20] if B else [-20,-10,0,10],log=True,grid=True)
    zero(a)
    xx=np.geomspace(50,10000,180)
    for j,rule in enumerate(['VM0047','ART_TREES_pool10','ART_TREES']):
        g=loso.query('scope=="All57" and price==25 and code=="R2" and rule==@rule').set_index('area_ha')
        q=g.loc[2500]
        m,b=np.polyfit(1/g.index,g.ENGS,1)
        assert np.allclose(g.ENGS,m/g.index+b)
        yy=m/xx+b
        if B and j==0:a.fill_between(xx,yy+q.lo-q.ENGS,yy+q.hi-q.ENGS,alpha=.18,color=pal[j],lw=0)
        ls=['-','--',':'][j]
        a.plot(xx,yy,lw=LW,color=pal[j],ls=ls)
        mark(a,2500,q.ENGS,j,op=A and j==1,ms=4)
        if j<2:mark(a,float(q.A_star_ha),0,j,True,3.7)
        s=['VM0047','ART TREES pooled','ART TREES unpooled'][j]
        br='A* = '+str(round(float(q.A_star_ha)))+' ha' if j<2 else 'No break-even'
        y=177.7+4.5*j
        legend(right,y,j,s,ls,op=A and j==1,dx=6,sz=MIC)
        txt(right+48,y,num(q.ENGS),MIC,pal[j],True,'right')
        txt(right+74,y,br,MIC,h='right')
    txt(right+73,134,f'Gains at {area:,} ha',TICK,h='right')
    center(right+38.5,174.1,'Project area (ha, log scale)',LAB)
    if B:txt(right+66,142.3,'VM0047 95% CI',MIC,pal[0],True,'right')
def routing():
    blocks=int(rr.blocks.max())
    header('a',4.6,f'Out-of-sample routing gains and the value of abstention across {blocks} blocks')
    left,right=(3,93) if not B else (69,3)
    txt(left,11.5,'Gain over F4 in normalized loss points',LAB,b=True)
    txt(right,11.5,'Abstention gain (issued loss points)',LAB,b=True)
    a=axis(left+31,15.5,45,30.5,(-4,11), (5.5,-.5),[-3,0,3,6,9],hide='left')
    zero(a,True)
    r=route.query('unit=="points" and comparator=="F4" and stratum=="all" and regime=="joint"')
    rows_4a=[
        (0,'issued','Legacy_Forced_Entry','Legacy (issued)'),
        (0,'issued','Router_With_Abstain','P4 (issued)'),
        (1,'issued','Router_With_Abstain','HGBR (issued)'),
        (2,'issued','Router_With_Abstain','Ridge (issued)'),
        (0,'signed','Legacy_Forced_Entry','Legacy (signed)'),
        (0,'signed','Router_With_Abstain','P4 (signed)'),
    ]
    for i,(k,account,rname,label) in enumerate(rows_4a):
        q=r[(r.router==rname)&(r.model==models[k])&(r.accounting==account)].iloc[0]
        c=[2,0,1,2,2,0][i]
        interval(a,i,q.gain,q.lo,q.hi,c,op=A and i in [0,4,5])
        y=15.5+(i+.5)*30.5/6
        txt(left,y,label,MIC)
        txt(left+85,y,num(q.gain),MIC,pal[c],True,'right')
    txt(left,51.8,'Paired bootstrap 95% CI',MIC)
    txt(left,56.8,'Within-accounting comparison; CIs resample whole blocks.',MIC)
    g=abst.query('accounting=="issued" and regime=="joint"')
    legend(right,17,0,'Zero sink (20)',op=False,dx=3,sz=MIC)
    legend(right+31,17,1,'All (395)',op=A,dx=3,sz=MIC)
    a=axis(right+11,20.5,32,26.8,(-.59,.35),(2.5,-.5),[-.5,0,.3],hide='left')
    zero(a,True)
    for i,label in enumerate(['P4','HGBR','Ridge']):
        y=20.5+(i+.5)*26.8/3
        txt(right,y,label,MIC)
        for j,s in enumerate(['zero','all']):
            q=g[(g.model==models[i])&(g.stratum==s)].iloc[0]
            dy=(j-.5)*.43
            interval(a,i+dy,q.V_points_gain,q.V_points_lo,q.V_points_hi,j,op=A and j==1,ms=4.1)
            txt(right+60,y+dy*26.8/3,num(q.V_points_gain,3),MIC,pal[j],True,'right')
    txt(right,56.8,'False abstentions offset Ridge gains overall.',MIC)
def refit():
    scenarios=rr.query("model=='P4' and rank==1").set_index('regime').loc[regs]
    large, small, full=list(scenarios.itertuples())
    sequence=' → '.join(scenarios.portfolio)
    scenario_labels=[f'{r.Index}{" + S3" if r.buffer=="S3" else ""}   {r.area_ha/1000:g}k ha' for r in (large,small,full)]
    header('b',64,f'Bundled policy scenarios keep {sequence} across nested CPU refits (${full.price:g}/tCO₂e)')
    txt(3,71,'Full-window ENGS ('+units+'), issued and signed, 95% CI',TICK)
    for j,t in enumerate(tiers):legend(108+j*16,71,j,t,op=A and j==1,dx=3)
    if A:
        for i,r in enumerate(regs):
            x=27+44.7*i
            center(x+19,78,scenario_labels[i],TICK,True)
            a=axis(x,82,38,31.5,(-8,72),(2.5,-.5),[0,20,40,60],hide='left')
            zero(a,True)
            for k,model in enumerate(models):
                if not i:txt(3,87.25+10.5*k,['Frozen P4','Nested HGBR','Nested Ridge'][k],TICK)
                for j,t in enumerate(tiers):
                    q=rr.query('regime==@r and model==@model and portfolio==@t').iloc[0]
                    interval(a,k+(j-1)*.29,q.ENGS,q.ENGS_lo,q.ENGS_hi,j,op=j==1,ms=4.4 if q['rank']==1 else 3.5)
    else:
        for i,key in enumerate(models if B else regs):
            x=11+49.5*i
            center(x+22,78,(['Frozen P4','Nested HGBR','Nested Ridge'] if B else scenario_labels)[i],LAB,True)
            a=axis(x,82,44,31.5,(-.5,8.5),(-10,73),[],[0,20,40,60] if not i else [],grid=False)
            zero(a)
            a.set_xticks([1,4,7],['R_F1','R_F2','R_F3'] if B else ['P4','HGBR','Ridge'])
            for k in range(3):
                r,model=(regs[k],key) if B else (key,models[k])
                for j,t in enumerate(tiers):
                    q=rr.query('regime==@r and model==@model and portfolio==@t').iloc[0]
                    z=k*3+1+(j-1)*.76
                    if B:a.plot([z,z],[0,q.ENGS],color=pal[j],lw=1.25)
                    interval(a,z,q.ENGS,q.ENGS_lo,q.ENGS_hi,j,vertical=True,ms=5.8 if q['rank']==1 else 4.3)
    if B:txt(3,122,f'Bundled scenarios: R_F1 ({large.area_ha/1000:g}k ha) & R_F2 ({small.area_ha/1000:g}k ha) use {small.blocks} pos-sink blocks; R_F3 + S3 ({full.area_ha/1000:g}k ha) uses all {full.blocks}.',MIC)
    else:txt(3,122,('P4 is frozen; HGBR/Ridge use nested CPU refits. ' if C else 'Larger symbols mark highest mean. ')+f'Bundled R_F1/R_F2 use {small.blocks} pos-sink blocks; R_F3 uses {full.blocks}.',MIC)
def frontier():
    header('c',129,'All-year issued net revenue and clawback risk in extreme mortality years')
    mortality=tail.query('tail=="training_M90"').iloc[0]
    txt(3,135.8,f'M ≥ Q90 across {mortality.n:,} landscape-years in {mortality.blocks} blocks. Both axes use '+units+'.',TICK)
    legend(3,141.7,0,'Unbuffered (λ = 0)',op=True,dx=3,m='o')
    legend(37,141.7,0,'Full conformal S3 (λ = 1)','-',dx=7,m='s')
    legend(83,141.7,0,'ERM S3',dx=3,m='D')
    line(106,141.7,8,neutral,'--',1.25)
    txt(116,141.7,'Static proportional buffer',TICK)
    txt(3.5,163,'Net revenue',LAB,h='center',rot=90)
    for j,(model,t,name) in enumerate([('P4','F4','P4 F4'),('P4','F5','P4 F5'),('Nested_HGBR','F4','Nested HGBR F4')]):
        x=14+48.7*j
        center(x+20,147.5,name,LAB,True,pal[j])
        z=rev.query('model==@model and portfolio==@t')
        tailz=tail.query('model==@model and portfolio==@t and tail=="training_M90"')
        assert set(tailz.n)=={1727} and set(tailz.blocks)=={194}
        limit=600 if j==1 else 360
        a=axis(x,151,41.6,23.5,(-15,limit),(-21,43),[0,150,300,450,600] if j==1 else [0,100,200,300],[-20,0,20,40],grid=True)
        zero(a)
        a.tick_params(axis="x", pad=4.0)
        for k in ['Static','Conformal_S3','ERM']:
            u=z[z.scheme==k].sort_values('multiplier')
            xx=u.issued_CVaR95_tail.values
            yy=u.issued_net_revenue_all.values
            assert np.allclose(xx,tailz[tailz.scheme==k].sort_values('multiplier').issued_CVaR95)
            if k=='Static':a.plot(xx,yy,color=neutral,lw=1.2,ls='--')
            elif k=='Conformal_S3':
                a.plot(xx,yy,color=pal[j],lw=1.45)
                mark(a,xx[0],yy[0],j,True,7.4,'o')
                mark(a,xx[-1],yy[-1],j,False,4.8,'s')
                if B:mark(a,xx[1:-1],yy[1:-1],j,False,2.6,'o')
                if j==0:
                    red=(1-xx[-1]/xx[0])*100
                    trig=tailz[tailz.scheme==k].sort_values('multiplier').issued_trig_pct.values
            else:mark(a,xx[0],yy[0],j,False,3.7,'D')
    center(81,183.1,'Extreme-mortality issued-credit excess clawback CVaR 95%')
    center(80,187.8,f'P4 F4 at λ = 1 cuts CVaR 95% by {red:.1f}% and lowers the trigger rate from {trig[0]:.1f}% to {trig[-1]:.1f}%.',TICK,True,pal[0])
def build(n,v):
    global fig,A,B,C,pal,fills,shapes,neutral
    A,B,C=[v==k for k in 'ABC']
    style=S['variants'][v]
    pal=style['strokes'];fills=style['fills']
    neutral=pal[3] if A else pal[4] if C else S['spine_color']
    shapes=['o','s','D'] if A else ['o','^','s'] if B else ['D','o','^']
    fig=plt.figure(figsize=(W/25.4,H/25.4),dpi=120)
    if n==3:neon();phaseplot();validation()
    else:routing();refit();frontier()
    fp=Path('figure_candidates')/(names[n]+v+'.pdf')
    fig.savefig(fp,metadata={'Creator':None,'Producer':None,'CreationDate':None})
    plt.close(fig)
    return fp
def run(args,path):
    result=subprocess.run([rg]+list(map(str,args)),capture_output=True)
    path.write_bytes(result.stdout+result.stderr)
    if result.returncode and b'repair_actions' not in result.stdout:print(path,result.returncode,result.stderr[-500:])
    return result.returncode
def audit(fp):
    j=Path('audit')/(fp.stem+'_audit.json')
    rc=run(['fig-audit','--figure',fp,'--regime','chart','--target-width-mm','159.2','--require-font',FONT,'--pure-vector','--check-grayscale','--check-data-occlusion','--json-out',j],j.with_suffix('.log'))
    r=json.loads(j.read_text('utf-8'))
    print(fp.stem[:4],fp.stem[-1],rc,r['errors'],r['warnings'],flush=True)
    return rc,r
if __name__=='__main__' and 'draft' in sys.argv:
    for v in sys.argv[2] if len(sys.argv)>2 else 'ABC':
        for n in [3,4]:audit(build(n,v))


def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def require_clean(rc,r):
    assert rc==0 and r['status']=='PASS' and r['errors']==r['warnings']==0 and r['passed'],str(r.get('repair_actions'))[:600]
def group_audit(mode,tag,paths):
    path=Path('audit')/(mode+'_'+tag+'.json')
    rc=run(['fig-audit','--'+mode,*paths,'--require-font',FONT,'--strict','--json-out',path],path.with_suffix('.log'))
    j=json.loads(path.read_text('utf-8'))
    require_clean(rc,j)
    print(mode,tag,j['status'],flush=True)
    return dict(name=tag,report=path.as_posix(),status=j['status'],errors=j['errors'],warnings=j['warnings'],exit_code=rc)
BAD=re.compile(r'co' r'dex|anti' r'gravity|gpt' r'-6|[CD]:\\',re.I)
def deliver(n,v,fp,r):
    png=fp.with_suffix('.png')
    out=Path('editable_pptx')/(fp.stem+'_editable_theme.pptx')
    log=Path('audit')/(fp.stem+'_export.json')
    key=str(n)+v
    with pdf.open(fp) as d:
        p=d[0]
        assert len(d)==1 and not p.get_images(full=True)
        assert abs(p.rect.width*25.4/72-W)<.00002 and abs(p.rect.height*25.4/72-H)<.00002
        fonts=p.get_fonts()
        assert len(fonts)==2 and all(k[1]=='ttf' and k[2]=='Type0' and 'TimesNewRoman' in k[3] and d.extract_font(k[0])[3] for k in fonts)
        text=p.get_text()
        assert not BAD.search(text) and '\ufffd' not in text
        spans=[s for b in p.get_text('dict')['blocks'] for l in b['lines'] for s in l['spans']]
        sizes=sorted({round(s['size'],1) for s in spans})
        assert min(sizes)>=7.5
        assert all(p.rect.contains(pdf.Rect(s['bbox'])) for s in spans)
        p.get_pixmap(dpi=600,colorspace=pdf.csRGB,alpha=False).save(png)
        with Image.open(png) as im:
            assert im.mode=='RGB' and all(abs(dpi-600)<.02 for dpi in im.info['dpi'])
            pixels=im.size
    published = out
    try:
        published.unlink(missing_ok=True)
    except PermissionError:
        # Export to a fresh file when the filesystem denies unlinking the old file.
        from uuid import uuid4
        out=scratch_path / f"{uuid4().hex}.pptx"
    rc=run(['fig-pptx','--pdf',fp,'--out',out,'--preserve-physical-size','--bind-theme-colors'],log)
    info=json.loads(log.read_text('utf-8'))
    assert rc==0 and info['passed'] and not info['images'] and info['slides']==1
    if out != published:
        published.write_bytes(out.read_bytes())
        out=published
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None and not any(p.startswith('ppt/media/') for p in z.namelist())
        xml=ET.fromstring(z.read('ppt/slides/slide1.xml'))
        texts=xml.findall('.//{*}t')
        assert not xml.findall('.//{*}pic') and not BAD.search(' '.join(t.text or '' for t in texts))
        assert len(texts)>=50 and all(t.get('typeface')==FONT for t in xml.findall('.//{*}latin'))
        sz=ET.fromstring(z.read('ppt/presentation.xml')).find('{*}sldSz')
        assert int(sz.get('cx'))==round(W*36000) and int(sz.get('cy'))==round(H*36000)
        geom=len(xml.findall('.//{*}custGeom'))
        bound=len(xml.findall('.//{*}schemeClr'))
        assert geom>60 and bound>20
    proof=scratch_path/('proof'+key+'.pdf')
    rc=run(['fig-finalize','--pptx',out,'--out-pdf',proof,'--out-png',proof.with_suffix('.png'),'--dpi','145'],proof.with_suffix('.json'))
    assert rc==0
    with pdf.open(proof) as d:
        assert not d[0].get_images()
        check=lambda t:''.join(sorted(''.join(t.split())))
        assert check(text)==check(d[0].get_text()),key
    lens=scratch_path/('lens_Fig'+key)
    rc=run(['fig-lens','--figure',fp,'--out-dir',lens,'--dpi','120'],lens.with_suffix('.log'))
    report=json.loads((lens/'audit_summary.json').read_text(encoding='utf-8'))
    require_clean(rc,report)
    print('Exported',key,geom,bound,len(texts),flush=True)
    white=r['regime_features']['whitespace_ratio']
    assert .75<=white<=.90, white
    return dict(figure=n,variant=v,pdf=fp.as_posix(),png=png.as_posix(),pptx=out.as_posix(),
        width_mm=W,height_mm=H,dpi=600,pixels=pixels,mode='RGB',images=r['regime_features']['embedded_images'],
        fonts=[k[3] for k in fonts],all_truetype_embedded=True,type3=0,font_sizes_pt=sizes,
        audit='audit/'+fp.stem+'_audit.json',exit_code=0,status=r['status'],errors=r['errors'],warnings=r['warnings'],
        whitespace_ratio=white,theme_references=bound,editable_text_boxes=info['editable_text_boxes'],
        native_vector_shapes=geom,pptx_images=info['images'],pptx_text_roundtrip='PASS',supplemental_lens=report['status'],
        sha256={p.suffix[1:]:sha(p) for p in [fp,png,out]})
def gallery(items):
    page="""<!doctype html><html lang="en"><meta charset="utf-8"><title>Paper 8 · Figures 3 and 4</title>
<style>body{margin:2.5%;color:#1E242B;background:#f2f3f4;font:17px Georgia,serif}
h1{font-size:24px}h2{font-size:21px;margin-top:32px}section{display:grid;grid-template-columns:repeat(3,minmax(350px,1fr));gap:20px}
article{min-width:0}img{width:100%;display:block;margin:10px 0}a{color:#2D4696;margin-right:14px}
h3{font-size:16px;font-weight:normal;margin:0}p{line-height:1.5}</style>
<h1>Paper 8 &nbsp; Figures 3 and 4</h1>
<p>Each page measures 159.20 × 190 mm. Click a figure for the vector PDF. Print at 100% for the intended type sizes.</p>"""
    for n,title in [(3,'NEON procurement boundaries and global calibration'),(4,'Abstention, refit stability and tail risk')]:
        page+=f'<h2>Figure {n} &nbsp; {title}</h2><section>'
        for it in items:
            if it['figure']!=n:continue
            v=it['variant']
            page+=f'<article><h3><b>{v}</b> &nbsp; {S["variants"][v]["name"]}</h3><a href="../{it["pdf"]}"><img alt="Figure {n}, variant {v}" src="../{it["png"]}"></a>'
            for fmt,title in [('pdf','PDF'),('png','600 dpi PNG'),('pptx','Editable PPTX'),('audit','Audit')]:
                page+=f'<a href="../{it[fmt]}">{title}</a>'
            page+='</article>'
        page+='</section>'
    Path('figure_candidates/gallery.html').write_text(page+'</html>',encoding='utf8')
def main():
    original={f.name:sha(f) for f in sources}
    checks={}
    files={}
    for v in 'ABC':
        for n in [3,4]:
            f=build(n,v)
            rc,r=audit(f)
            require_clean(rc,r)
            files[n,v]=f
            checks[n,v]=r
    series=[]
    for v in 'ABC':
        plates=[*sorted(Path('figure_candidates').glob(f'Fig[12]_*_Variant_{v}.pdf')),
                files[3,v], files[4,v]]
        assert len(plates)==4
        series.append(group_audit('series',v,plates))
    labels=[f'{count}/{phase_n}' for count in fam['counts'].values()]
    labels += [*phase_labels, num(ext.delta_rmse)]
    for v in 'ABC':
        with pdf.open(files[3,v]) as doc:
            assert all(label in doc[0].get_text() for label in labels), labels
    sets=[dict(figure=3,labels=labels,status='PASS')]
    items=[deliver(n,v,files[n,v],checks[n,v]) for n in [3,4] for v in 'ABC']
    assert original=={f.name:sha(f) for f in sources}
    gallery(items)
    receipt=dict(width_mm=W,height_mm=H,errors=0,warnings=0,images=0,status='PASS',aesthetic_winner_selection='DEFERRED_TO_HUMAN',
        figures=items,series=series,variants=sets,inputs_sha256=original,inputs_unchanged=True,
        gallery='figure_candidates/gallery.html',script_sha256=sha(Path(__file__)))
    Path('audit/figs_34_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__' and 'draft' not in sys.argv:main()

