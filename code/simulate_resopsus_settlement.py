"""Replay the 180-dam settlement scenarios from public ResOpsUS daily data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import StringIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from common_config import REPL_DIR, ROOT, SEED, input_path

SENSORS = ("W0", "W1", "W2", "W3", "W4", "W5", "W2_noisy5")
REGIMES = ("R_W1", "R_W2", "R_W3")
COLUMNS = "DAM_ID year regime sensor complete V_MCM target_MCM action_MCM loss C_obs EVSI".split()
EXPECTED_ROWS = {"dam_year": 52146, "dam_mean": 3240, "W2_noisy5_dam_year": 8691}
USD_COLUMNS = {"C_obs", "loss", "total_loss", "EVSI", "ENGS", "CVaR_95"}
USD_TOLERANCE = 1e-6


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


def simulate(r, daily, costs):
    dam=r.DAM_ID
    rng=np.random.default_rng([SEED,int(dam)])
    years=np.array(list(map(int, (r.train + '|' + r.test).split('|'))))
    n=len(years)
    assert n == r.n_years and np.all(np.diff(years) > 0)
    k = r.n_train
    assert k == max(6, n * 3 // 5) and n - k == r.n_test
    raw,qc=read_daily(daily/f'ResOpsUS_{dam}.csv')
    f=raw[raw.index.year.isin(years)]
    dt=f.index
    y=np.searchsorted(years,dt.year)
    m=12*y+dt.month.to_numpy()-1
    tr=y<k
    nt=tr.sum()
    assert (~tr).sum() == r.test_days and np.all(np.bincount(y)==365+pd.to_datetime(years.astype(str)).is_leap_year)
    i,o,s=f[['inflow','outflow','storage']].to_numpy().T
    assert np.isfinite(i+o).all() and np.isfinite(s).sum()==r.storage_valid_days
    annual=lambda x: np.bincount(y,x)
    months=lambda x: np.bincount(m,x)
    yr=lambda x:x.reshape(n,12).sum(1)
    g=np.minimum(i,o)
    V,G=annual(o),annual(g)
    np.testing.assert_allclose(
        [V[:k].mean(), V[k:].mean(), 1 - G.sum() / V.sum()],
        [r.Q_train, r.Q_test, r.GMS_obs], atol=1e-10,
    )
    d=np.quantile(o[tr],.3)
    ends=np.cumsum(np.bincount(m))-1
    consecutive=np.r_[False,np.diff(dt.to_numpy().astype('datetime64[D]').astype(int))==1]
    starts=np.r_[0,ends[:-1]+1]
    delta=s[ends]-np.roll(s[ends],1)
    # At the start of a block no previous endpoint is admitted.
    boundary=~consecutive[starts]
    delta[boundary]=(s[ends]-s[starts])[boundary]
    proxy=~np.isfinite(delta)
    swing=np.where(proxy,months(i-o),delta)*(1+rng.normal(0,.15,n*12))
    cloud=rng.random(n*12)<.2
    for j in range(12):
        a=swing[j::12]
        bad=cloud[j::12]
        known=a[:k][~bad[:k]]
        a[bad]=known.mean() if len(known) else 0
    err=rng.uniform(-1,1,n*12)
    om=months(o)*(1+.02*err)
    noisy=months(o)*(1+.05*err)
    ih=np.maximum(0,i*(1+rng.normal(0,.05,len(f))))
    oh=np.maximum(0,o*(1+rng.normal(0,.015,len(f))))
    # Fixed monthly ratios estimated from paired training flows only.
    def seasonal(x):
        denom=x[:12*k].reshape(k,12).sum(0)
        num=months(g)[:12*k].reshape(k,12).sum(0)
        return (x.reshape(n,12)*np.divide(num,denom,out=np.zeros(12),where=denom>0)).sum(1)
    vs=[np.zeros(n),yr(abs(swing)),yr(om),annual(ih),annual(oh),annual(oh),yr(noisy)]
    gs=[np.zeros(n),yr(abs(swing)),seasonal(om),seasonal(months(ih)),seasonal(months(oh)),annual(np.minimum(ih,oh)),seasonal(noisy)]
    # Build immutable features before any evaluation. Gaps start a new history.
    md=dt.month.to_numpy()*100+dt.day.to_numpy()
    theta=2*np.pi*(dt.dayofyear.to_numpy()-1)/365.25
    def previous(x):
        return np.where(consecutive[starts][m],np.roll(x,1)[m],np.nan)
    def past(x,h):
        return pd.Series(x).groupby((~consecutive).cumsum()).shift(h).to_numpy()
    def history(x,h):
        return np.column_stack([past(x,j) for j in range(1,h+1)])
    il,ol=past(ih,1),past(oh,1)
    states=[[],[previous(swing)],[previous(om/np.bincount(m))],
            [il,history(ih,7).mean(1)],[ol,ol-past(oh,3)],
            [ol,il,history(ih-oh,7).sum(1)],[previous(noisy/np.bincount(m))]]
    def design(cols):
        # Signed compression and scale fixed before seeing any test state.
        X=[.45*np.cos(theta),.45*np.sin(theta)]
        for x in cols:
            z=np.arcsinh(x/max(np.nanmedian(abs(x[:nt])),np.nanstd(x[:nt])*.05,1e-10))
            X.append((z-np.nanmean(z[:nt]))/max(np.nanstd(z[:nt]),1e-8))
        return np.column_stack(X)
    designs=list(map(design,states))
    def certify(target,signals,q,fit):
        out=[]
        for j,x in enumerate(signals):
            if j in fit:
                xx=np.column_stack((np.ones(n),x))
                pred=xx@np.linalg.lstsq(xx[:k],target[:k],rcond=None)[0]
            else:
                pred=x
            out.append(np.maximum(0,pred[k:]+np.quantile(target[:k]-pred[:k],q)))
        return np.array(out)
    def decide(v,ot,green):
        short=np.maximum(d-ot[:nt],0)
        lookup=np.zeros(1232)
        for day in np.unique(md[:nt]):
            lookup[day]=np.quantile(short[md[:nt]==day],.75)
        if 229 not in md[:nt]:
            lookup[229]=lookup[228]
        prior=lookup[md[nt:]]
        acts=[prior]
        for X in designs[1:]:
            ok=np.isfinite(X).all(1)
            learn=ok[:nt]
            test=ok[nt:]
            # Local empirical distribution, 41 training neighbours.
            ids=cKDTree(X[:nt][learn]).query(X[nt:][test],k=41)[1]
            a=prior.copy()
            a[test]=np.partition(short[learn][ids],30,axis=1)[:,30]
            acts.append(a)
        return certify(v,vs,.25,{1,3}),np.array(acts),certify(green,gs,1/3,{1})
    act=decide(V,o,G)
    def flip(x,h):
        return np.r_[x[:h],rng.permutation(x[h:])]
    rerun=decide(flip(V,k),flip(o,nt),flip(G,k))
    drift=max(float(np.max(abs(x-z))) for x,z in zip(act,rerun))
    assert drift==0
    def loss(x,under):
        return 1e6*(under*np.maximum(x,0)+.06*np.maximum(-x,0))
    s_true=np.maximum(0,d-o[nt:])
    backup=act[1]
    dispatch=60000*backup+240000*np.maximum(0,s_true-backup)
    sumtest=lambda matrix:np.array([np.bincount(y[nt:]-k,row) for row in matrix])
    losses=[loss(V[k:]-act[0],.02),sumtest(dispatch),loss(G[k:]-act[2],.03)]
    complete = r.storage_valid_days == len(f)
    assert complete == r.complete and all(value == getattr(r, key) for key, value in qc.items())
    rows=[]
    for reg,L,actions,target in zip(REGIMES,losses,[act[0],sumtest(backup),act[2]],[V[k:],np.bincount(y[nt:]-k,s_true),G[k:]]):
        for j,w in enumerate(SENSORS):
            for col,year in enumerate(years[k:]):
                rows.append((dam,year,reg,w,complete,V[col+k],target[col],actions[j,col],L[j,col],costs[j],L[0,col]-L[j,col]))
    return rows


def threshold(unit_value, cost):
    return np.where(cost == 0, 0, np.divide(
        cost, unit_value, out=np.full_like(unit_value, np.inf, dtype=float),
        where=unit_value > 0,
    ))


def upper_tail_mean(values):
    descending = np.sort(values)[::-1]
    tail_count = .05 * len(descending)
    whole = int(tail_count)
    return (descending[:whole].sum() + (tail_count - whole) * descending[whole]) / tail_count


def summarize(rows):
    # Replay the original intermediate CSV round trip in memory.
    raw = pd.DataFrame(rows, columns=COLUMNS)
    annual = pd.read_csv(StringIO(raw.to_csv(index=False)))
    annual["ENGS"] = annual.EVSI - annual.C_obs
    annual["total_loss"] = annual.loss + annual.C_obs
    annual["trap"] = (annual.EVSI > 0) & (annual.ENGS < 0)
    annual["Q_star_MCM"] = threshold(
        (annual.EVSI / annual.V_MCM.replace(0, np.nan)).to_numpy(), annual.C_obs.to_numpy(),
    )

    groups = annual.groupby(["DAM_ID", "regime", "sensor"], sort=False)
    mean = groups[["V_MCM", "C_obs", "loss", "total_loss", "EVSI", "ENGS"]].mean().reset_index()
    mean["trap"] = (mean.EVSI > 0) & (mean.ENGS < 0)
    mean["unit_EVSI"] = mean.EVSI / mean.V_MCM
    mean["Q_star_MCM"] = threshold(mean.unit_EVSI.to_numpy(), mean.C_obs.to_numpy())
    mean["CVaR_95"] = groups.total_loss.agg(upper_tail_mean).to_numpy()
    baseline = mean.groupby(["DAM_ID", "regime"]).CVaR_95.transform("first")
    mean["CVaR_reduction_pct"] = 100 * (1 - mean.CVaR_95 / baseline.replace(0, np.nan))

    noisy = annual.loc[annual.sensor == SENSORS[-1]].copy()
    annual = annual.loc[annual.sensor != SENSORS[-1]].copy()
    mean = mean.loc[mean.sensor != SENSORS[-1]].copy()
    annual["rank"] = annual.groupby(["DAM_ID", "year", "regime"]).ENGS.rank(
        ascending=False, method="first",
    ).astype(int)
    mean["rank"] = mean.groupby(["DAM_ID", "regime"]).ENGS.rank(
        ascending=False, method="first",
    ).astype(int)
    return {"dam_year": annual, "dam_mean": mean, "W2_noisy5_dam_year": noisy}


def verify_table(actual, path):
    expected = pd.read_csv(path, float_precision="round_trip")
    keys = ["DAM_ID", "regime", "sensor"]
    if "year" in actual:
        keys.append("year")
    if list(actual.columns) != list(expected.columns):
        raise ValueError(f"{path.name}: columns differ")
    if len(actual) != len(expected):
        raise ValueError(f"{path.name}: row count differs")
    actual = actual.set_index(keys).sort_index()
    expected = expected.set_index(keys).sort_index()
    if not actual.index.is_unique or not expected.index.is_unique:
        raise ValueError(f"{path.name}: duplicate settlement keys")
    pd.testing.assert_index_equal(actual.index, expected.index)
    matched = np.ones(len(actual), dtype=bool)
    max_abs_diff = 0.0
    for column in actual:
        a, b = actual[column].to_numpy(), expected[column].to_numpy()
        if column in USD_COLUMNS:
            diff = np.abs(a - b)
            matched &= diff < USD_TOLERANCE
            max_abs_diff = max(max_abs_diff, float(diff.max()))
        elif expected[column].dtype.kind == "f":
            matched &= np.isclose(a, b, atol=1e-9, rtol=1e-12, equal_nan=True)
        else:
            matched &= a == b
    count = int(matched.sum())
    print(f"{path.name}: {count:,}/{len(expected):,} rows match, "
          f"max_abs_diff={max_abs_diff:.10g} USD")
    if count != len(expected):
        raise ValueError(f"{path.name}: settlement replay differs")
    return {"matched_rows": count, "expected_rows": len(expected), "max_abs_diff_usd": max_abs_diff}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-against-bundled", action="store_true",
                      help="Compare in memory with the two bundled settlement tables")
    mode.add_argument("--out-dir", type=Path, help="Write regenerated settlement CSVs here")
    parser.add_argument("--include-noisy", action="store_true",
                        help="Also write the 8,691 W2_noisy5 sensitivity rows to a separate CSV")
    args = parser.parse_args()
    if args.include_noisy and args.out_dir is None:
        parser.error("--include-noisy requires --out-dir")

    daily = input_path("RESOPSUS_DAILY", "resopsus/time_series_all")
    water = input_path("WATER_TABLES", "water/tables")
    splits = pd.read_csv(water / "splits.csv")
    if len(splits) != 180 or not splits.DAM_ID.is_unique:
        raise ValueError("Expected the 180 unique dams in splits.csv")
    schedule = pd.read_csv(water / "annual_cost_schedule.csv").set_index("sensor")
    costs = schedule.loc[list(SENSORS[:-1]), "C_obs_USD_yr"].tolist()
    costs.append(schedule.at["W2", "C_obs_USD_yr"])
    replay = partial(simulate, daily=daily, costs=costs)
    with ThreadPoolExecutor(max_workers=4) as pool:
        tables = summarize([row for dam_rows in pool.map(replay, splits.itertuples())
                            for row in dam_rows])
    for name, table in tables.items():
        if len(table) != EXPECTED_ROWS[name]:
            raise ValueError(f"{name}: expected {EXPECTED_ROWS[name]} rows, got {len(table)}")

    if args.verify_against_bundled:
        release = ROOT if (ROOT / "EXTERNAL_INPUT_MANIFEST.json").is_file() else REPL_DIR
        bundled = release / "inputs" / "water" / "tables"
        results = {name: verify_table(tables[name], bundled / f"{name}.csv")
                   for name in ("dam_year", "dam_mean")}
        print(json.dumps({"status": "PASS", "dams": len(splits), **results}))
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        names = tables if args.include_noisy else ("dam_year", "dam_mean")
        for name in names:
            tables[name].to_csv(args.out_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(json.dumps({"status": "PASS", "dams": len(splits),
                          "rows_written": {name: len(tables[name]) for name in names}}))


if __name__ == "__main__":
    main()
