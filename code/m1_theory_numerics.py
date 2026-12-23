"""Finite numerical witnesses and identity checks for second-order pricing."""
from pathlib import Path
import json, time, sys, os
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'tables'
tol=1e-10
def check(x):
    e=float(np.max(np.abs(x)))
    assert e<tol,e
    return e

def table(rows,name):
    df=pd.DataFrame(rows)
    assert df.notna().all().all() and np.isfinite(df.select_dtypes('number')).all().all()
    df.to_csv(T/('M1_'+name+'.csv'),index=False)

def phase():
    # Delta D = p*A*d. C = F+c*A. Index 0 is the free prior.
    F=np.array([0.,2,5,9])
    c=np.array([0.,.08,.14,.24])
    d=np.array([[0.,.48,.64,.76],[0.,.17,.71,.88],[0.,.12,.29,.94]])
    rows=[]
    err=[]
    for r,v in enumerate(d):
        for i,j in combinations(range(4),2):
            dd=v[i]-v[j]
            for A in np.geomspace(.5,500,81):
                b=(c[i]-c[j])/dd
                k=(F[i]-F[j])/dd
                p=b+k/A
                N=p*A*v-(F+A*c)
                err.append(N[i]-N[j])
                for step in [-.001,.001]:
                    g=(p+step)*A*v-(F+A*c)
                    assert np.sign(g[i]-g[j])==np.sign(step*dd)
                rows.append(dict(regime=r+1,i=i,j=j,A=A,Delta_d=dd,Delta_c=c[i]-c[j],
                                 Delta_F=F[i]-F[j],asymptote=b,inverse_area_coef=k,p_star=p,
                                 gap=N[i]-N[j],on_menu_envelope=N[i]>=max(N)-tol))
    table(rows,'analytical_phase_boundaries')
    rev=switch=hidden_configs=hidden_pairs=threshold_checks=below_threshold=0
    for A in np.geomspace(.5,500,51):
        for p in np.geomspace(.08,8,51):
            N=p*A*d-(F+c*A)
            G=N[:,:,None]-N[:,None,:]
            err.extend((G-((d[:,:,None]-d[:,None,:])*p*A-
                         ((F+c*A)[:,None]-(F+c*A)[None,:]))).ravel())
            for u,v in combinations(range(3),2):
                cross=(G[u]*G[v]<0)
                pair_count=0
                for i,j in combinations(range(4),2):
                    fee=F[i]-F[j]+A*(c[i]-c[j])
                    x,y=sorted(p*A*(d[r,i]-d[r,j]) for r in [u,v])
                    assert cross[i,j]==(x<fee<y)
                    pair_count+=int(cross[i,j])
                rev+=pair_count
                w=N[u].argmax()
                changed=w!=N[v].argmax()
                assert changed==bool(np.any(G[v,w]<0))
                switch+=int(changed)
                if not changed and pair_count:
                    hidden_configs+=1
                    hidden_pairs+=pair_count
            for value in (p*d[:,1:]-c[1:]).ravel():
                if value<=0: continue
                for fee in F[1:]:
                    star=fee/value
                    err.append(star*value-fee)
                    for scale in [.2,.99,1.01,2.]:
                        S=scale*star
                        assert (0<S<star)==(S*value-fee<0)
                        threshold_checks+=1
                        below_threshold+=int(S*value-fee<0)
    assert (rev,switch,hidden_configs,hidden_pairs)==(6050,2111,389,500)
    assert (threshold_checks,below_threshold)==(198288,99144)
    return dict(max_error=check(err),boundaries=len(rows),pair_reversals=rev,menu_switches=switch,
                configs_with_reversal_no_menu_switch=hidden_configs,
                individual_pair_reversals_without_menu_switch=hidden_pairs,
                threshold_checks=threshold_checks,below_threshold_trap_states=below_threshold,
                counting_units='One configuration per contract pair and (A,p) grid point. Each unordered option pair can reverse once per configuration. Legacy reversals_without_menu_switch counts configurations and trap_checks counts all threshold checks.',
                reversals_without_menu_switch=hidden_configs,trap_checks=threshold_checks,F=F.tolist(),c=c.tolist(),d=d.tolist(),
                rule='G=N_i-N_j, N=A*(p*d-c)-F. Strict reversal iff incremental cost lies between gross gaps. Unique winner loses iff a rival beats it. S*=F/(p*d-c) for positive margin, otherwise no positive break-even.')

def cliff():
    # Finite squared-loss decision problem under nested partitions of 8 states.
    y=np.array([1,4,2,7,8,5,9,11.])
    L=(y[:,None]-np.arange(13))**2
    risk=[L.reshape(k,-1,13).mean(1).min(1).mean() for k in [1,2,4,8]]
    assert np.all(np.diff(risk)<0)
    def vm(mu,se):
        h=1.645*se/mu
        return np.where(h>1,0.,mu*(1-np.clip(h-.1,0,1)))
    # Conditional dispersion is fixed, conditional means differ. Coarse SE by total variance.
    mus=np.array([.99,1.01])
    se=.995/1.645
    coarse=float(vm(mus.mean(),np.sqrt(se**2+mus.var())))
    fine=float(vm(mus,se).mean())
    assert coarse>fine and vm(mus,se)[0]==0
    err=[max(0,max(np.diff(risk))),vm(1,1/1.645)-.1]
    rows=[]
    for h in np.unique(np.r_[np.linspace(0,1.2,121),1-1e-8,1+1e-8]):
        value=float(vm(1,h/1.645))
        err.append(value-(1 if h<=.1 else 1.1-h if h<=1 else 0))
        rows.append(['VM0047',h,h/1.645,'not_applicable','not_applicable','not_applicable','not_applicable','not_applicable',value])
    # A second channel adds a discordant reading. Truth 100, candidate flows spaced 20 apart.
    payoffs=[]
    for tau in [1,2,5,8]:
        for eps in range(11):
            for sign in [-1,1]:
                candidate=np.arange(60,141,20)
                z=np.array([100,100+sign*eps])
                ok=np.all(abs(candidate[:,None]-z)<=tau,axis=1)
                empty=not ok.any()
                excluded=100 not in candidate[ok]
                assert empty==excluded==(eps>tau)
                payoff=1-2*int(empty)-int(excluded)
                payoffs.append(payoff)
                rows.append(['two_readings','not_applicable','not_applicable',sign*eps,tau,int(ok.sum()),empty,excluded,payoff])
    negative=sum(x<0 for x in payoffs)
    positive=sum(x>0 for x in payoffs)
    assert (len(payoffs),negative,positive)==(88,48,40)
    table([dict(zip('model h SE_mu1 signed_error_pct tolerance_pct compatible_states empty truth_excluded payoff'.split(),x)) for x in rows],
          'prop2_cliff_and_tolerance_curves')
    return dict(max_error=check(err),nested_Bayes_risks=risk,VM_coarse=coarse,VM_fine=fine,
        VM_at_1=float(vm(1,1/1.645)),VM_above_1=float(vm(1,(1+1e-8)/1.645)),
        VM_source='https://verra.org/wp-content/uploads/2025/05/VM0047-v1.1_Final.pdf Eq. 28 and section 8.5 eligibility. Two-sided 90% large-sample normal approximation (1.645) to the Student t procedure.',
        tolerance='Bound in units per 100 true units. First reading exact, second signed. Grid spacing 20. Mandatory joint acceptance can fail. Error above tolerance alone need not imply emptiness for other grids. Payoff 1 minus 2 for empty and 1 for exclusion.',
        compatibility_checks=len(payoffs),tolerance_grid_total=len(payoffs),
        tolerance_negative_payoff_count=negative,tolerance_positive_payoff_count=positive)

def issuance():
    cases=[]
    err=[]
    # 200 equally likely outcomes for each of three signals, plus a zero atom test.
    residual=norm.ppf((np.arange(200)+.5)/200)
    q=np.quantile(-residual,.95,method='higher')
    lam=np.linspace(0,1,201)
    for k in [1.,2.,2.5,3.,3.5,4.]:
        alpha=1/(1+k)
        err.append((1+k)*norm.cdf(norm.ppf(alpha))-1)
        opt=[]
        def loss(x,outcomes):
            return (np.maximum(outcomes-x,0)+k*np.maximum(x-outcomes,0)).mean(-1)
        for mu in [-1.,.5,2.]:
            # The signed empirical loss is piecewise linear on a >= 0.
            signed=mu+residual
            quantile=np.quantile(signed,alpha,method='inverted_cdf')
            constrained=max(0.,quantile)
            knots=np.r_[0.,signed[signed>0]]
            err.append(loss(constrained,signed)-loss(knots[:,None],signed).min())
            y=np.maximum(0,signed)
            a=np.quantile(y,alpha,method='inverted_cdf')
            err.append(a-constrained)
            left=(1+k)*np.mean(y<a)-1
            right=(1+k)*np.mean(y<=a)-1
            err.extend([max(0,left),min(0,right)])
            assert (a==0)==(np.mean(y==0)>=alpha)
            err.append(loss(a,y)-loss(np.r_[0,y][:,None],y).min())
            opt.append(dict(mu=mu,a_star=a,P_zero=np.mean(y==0),left=left,right=right,
                            signed_quantile=quantile,constrained_a_star=constrained))
        # Exact equality case for the zero atom, including non-integer k.
        for p0 in [alpha-.01,alpha,alpha+.01]:
            losses=np.array([1-p0,k*p0])
            assert (losses[0]<=losses[1]+1e-14)==(p0>=alpha)
            err.append((losses[1]-losses[0])-((1+k)*p0-1))
        # Non-binding floor. Gross issuance is affine, loss CVaR is a convex function of it.
        y=np.maximum(0,np.array([2.,3.,4.])[:,None]+residual)
        a=np.array([2.,3.,4.])[None,:,None]-q*lam[:,None,None]
        assert a.min()>0
        revenue=a.mean((1,2))
        over=k*np.maximum(a-y,0)
        loss=over+np.maximum(y-a,0)
        tails=[]
        for arr in [over,loss]:
            x=np.sort(arr.reshape(len(lam),-1),axis=1)
            tail=x[:,-30:].mean(1)
            eta=x[:,-31]
            err.extend(tail-eta-20*np.maximum(x-eta[:,None],0).mean(1))
            err.extend(np.minimum(np.diff(tail,2),0))
            err.extend(np.minimum(np.diff(np.diff(tail)/np.diff(revenue))[::-1]*(-1),0))
            tails.append([tail[0],tail[-1],float(tail.min()),float(lam[tail.argmin()])])
        err.extend(np.diff(revenue,2))
        err.extend(np.maximum(np.diff(revenue-over.mean((1,2)),2),0))
        cases.append(dict(kappa=k,alpha=alpha,signals=opt,CVaR95_clawback=tails[0],CVaR95_asymmetric=tails[1]))
    return dict(max_error=check(err),cases=cases,lambda_grid=[0,1,201],buffer=q,
        constrained_optimum='a* = max(0, F^{-1}(1/(1+kappa))). For signed outcomes, the lower quantile clipped at zero is checked against zero and every positive loss breakpoint.',
        convexity_assumptions='CVaR convexity is verified on the buffer grid under a nonbinding issuance floor and affine gross revenue. This check does not extend to clipped issuance or a net-revenue frontier.',
        model='Y is nonnegative credited quantity. Minimize E[(Y-a)+ + k*(a-Y)+]. Lower quantile selects zero at equality. Independent buffer example uses one-sided order statistic 191/200 and forecasts 2,3,4. Revenue is gross issuance at unit price. Tail vectors report start, end, minimum, minimizing lambda. Net revenue after clawback is concave.')

def abstention():
    rows=[]
    err=[]
    for r,A,p,d,F,c,K in [(1,10,2,.7,2,.1,4),(2,20,1,.55,5,.1,2),(3,4,1,.5,4,.1,1)]:
        D=p*A*d
        C=F+c*A
        assert D+K>0
        star=(C+K)/(D+K)
        err.append(star*D-(1-star)*K-C)
        for pi in np.unique(np.r_[np.linspace(0,1,101),min(star,1)]):
            forced=pi*(D-C)+(1-pi)*(-K-C)
            flexible=max(0,forced)
            option=flexible-forced
            # Relative to abstention, the sole entry action incurs expected cost minus avoided loss.
            relative_risk=C+(1-pi)*K-pi*D
            err.append(option-max(0,relative_risk))
            err.extend([forced-(pi-star)*(D+K),option-max(0,star-pi)*(D+K)])
            assert option>=0 and (abs(pi-star)<tol or (forced<0)==(pi<star))
            rows.append(dict(regime=r,menu=r,A=A,p=p,Delta_D_plus=D,C_m=C,K_minus=K,pi_plus=pi,
                   pi_star=star,forced_net_gain=forced,forced_loss=-forced,flexible_gain=flexible,
                   V_abstain=option,enter=pi>=star))
    assert len(rows)==305
    table(rows,'prop4_abstention_frontier')
    return dict(max_error=check(err),thresholds=sorted(set(x['pi_star'] for x in rows)),
                option_value='V_abstain = [min_m R_r(m) - D_r(Abstain)]_+',
                single_alternative_scenarios=len(rows),denominator_condition='Delta_D^+ + K_- > 0',
                verification='Each scenario checks one entry action relative to abstention. Entry is selected at equality. The value is ex ante.',
                rows=len(rows),identity='Forced net gain = (pi-pi_star)*(D+K). Ex ante option equals the positive part of forced loss. Threshold above one means always abstain.')

if __name__=='__main__':
    start=time.perf_counter()
    assert sys.flags.dont_write_bytecode and __debug__
    result={f'P{i}':fn() for i,fn in enumerate([phase,cliff,issuance,abstention],1)}
    result.update(max_error=max(x['max_error'] for x in result.values()),tolerance=tol,
                  elapsed_seconds=time.perf_counter()-start,scope='Illustrative finite verification, not a universal proof')
    (T/'M1_proposition_checks.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print('M1 passed',result['max_error'])

