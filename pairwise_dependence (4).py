from __future__ import annotations
from collections.abc import Callable, Mapping, Sequence
import warnings
import numpy as np
import pandas as pd
from scipy import stats, optimize, special
from sklearn.feature_selection import mutual_info_regression
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller, kpss, coint
from statsmodels.tsa.api import VAR
MATURITIES = ('1M', '2M', '3M', '6M', '12M')
PARAMETERS = ('IV', 'SMILE', 'CURVE')
SURFACE_COLUMNS = tuple(f'{p}_{m}' for p in PARAMETERS for m in MATURITIES)
DEFAULT_COLUMNS = ('SPOT',) + SURFACE_COLUMNS
METHODS = ('pearson', 'spearman', 'kendall', 'mutual_information', 'distance_correlation')

def standardize_asset(data, column_map=None, date_col='Date', iv_unit='decimal', required=DEFAULT_COLUMNS):
    if iv_unit not in ('decimal', 'percent'):
        raise ValueError('iv_unit must be decimal or percent')
    raw = data.copy()
    if date_col is not None:
        dates = pd.to_datetime(raw.pop(date_col), errors='raise')
    else:
        if isinstance(raw.index, pd.RangeIndex):
            raise ValueError('Supply a real date column or a date index.')
        dates = pd.to_datetime(raw.index, errors='raise')
    raw.index = pd.DatetimeIndex(dates, name='Date')
    if raw.index.hasnans or raw.index.has_duplicates:
        raise ValueError('Missing or duplicate dates: resolve explicitly before analysis.')
    raw = raw.rename(columns=dict(column_map or {}))
    if raw.columns.has_duplicates:
        raise ValueError('Duplicate column names after mapping.')
    absent = set(required) - set(raw.columns)
    if absent:
        raise ValueError(f'Missing canonical columns: {sorted(absent)}')
    out = raw.loc[:, list(required)].apply(pd.to_numeric, errors='raise').sort_index()
    out = out.astype(float).replace([np.inf, -np.inf], np.nan)
    for c in out.columns:
        if c.startswith('IV_') and iv_unit == 'percent':
            out[c] /= 100
        if c == 'SPOT' or c.startswith('IV_'):
            bad = out[c].le(0)
            if bad.any():
                warnings.warn(f'{c}: {bad.sum()} nonpositive observations set to NaN.', stacklevel=2)
                out.loc[bad, c] = np.nan
    return out

def data_quality(data, mad_threshold=8.0):
    rows = []
    for c, s in data.items():
        s = s.replace([np.inf, -np.inf], np.nan)
        med = s.median(); mad = (s-med).abs().median()
        robust_z = (s-med).abs() / (1.4826*mad) if mad > 0 else pd.Series(np.nan, index=s.index)
        rows.append(dict(feature=c, n=len(s), missing=int(s.isna().sum()),
                         missing_pct=s.isna().mean()*100, unique=s.nunique(),
                         mean=s.mean(), std=s.std(), min=s.min(), max=s.max(),
                         skew=s.skew(), excess_kurtosis=s.kurt(),
                         mad_flags=int((robust_z > mad_threshold).sum())))
    return pd.DataFrame(rows).set_index('feature')

def prepare_pair(a, b, mode='changes', iv_change='difference', max_gap_days=7):
    if mode not in ('levels', 'changes') or iv_change not in ('difference', 'log_difference'):
        raise ValueError('Invalid transformation mode')
    for d in (a, b):
        if not isinstance(d.index, pd.DatetimeIndex) or d.index.has_duplicates:
            raise ValueError('Use unique DatetimeIndex inputs from standardize_asset')
    if a.index.tz != b.index.tz:
        raise ValueError('Normalize information timestamps to the same timezone first.')
    idx = a.index.intersection(b.index).sort_values()
    if len(idx) < 3:
        raise ValueError('Insufficient overlapping dates')
    a, b = a.reindex(idx), b.reindex(idx)
    if mode == 'levels':
        return a.copy(), b.copy()
    def transform(d):
        out = d.diff()
        for c in d.columns:
            if c == 'SPOT' or (c.startswith('IV_') and iv_change == 'log_difference'):
                out[c] = np.log(d[c].where(d[c] > 0)).diff()
        if max_gap_days is not None:
            out.loc[idx.to_series().diff() > pd.Timedelta(days=max_gap_days)] = np.nan
        return out
    return transform(a), transform(b)

def pair_sample(x, y, min_n=20, warn_gaps=True):
    if isinstance(x, pd.Series) != isinstance(y, pd.Series):
        raise TypeError('Use two Series or two arrays, not a mixture.')
    if not isinstance(x, pd.Series):
        x, y = np.asarray(x), np.asarray(y)
        if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
            raise ValueError('Arrays must be one-dimensional and equally long')
        x, y = pd.Series(x), pd.Series(y)
    if x.index.has_duplicates or y.index.has_duplicates:
        raise ValueError('Duplicate sample index')
    raw = pd.concat([x.rename('X'), y.rename('Y')], axis=1, join='inner').sort_index()
    raw = raw.astype(float).replace([np.inf, -np.inf], np.nan)
    valid = raw.notna().all(axis=1).to_numpy()
    ids = np.flatnonzero(valid)
    if warn_gaps and len(ids) and not valid[ids[0]:ids[-1]+1].all():
        warnings.warn('Internal missing rows removed. Check session gaps before time-series inference.', stacklevel=2)
    out = raw.dropna()
    if len(out) < min_n or (out.nunique() < 2).any():
        raise ValueError(f'Need >= {min_n} valid pairs and two nonconstant series; n={len(out)}')
    return out

def stationarity_report(data, regression='c', lags=10, alpha=0.05):
    if regression not in ('c', 'ct') or lags < 1:
        raise ValueError('regression must be c/ct, lags positive')
    rows = []
    for name, s in data.items():
        v = s.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
        row = dict(feature=name, n=len(v))
        if len(v) < max(30, 3*lags+3) or np.std(v) == 0:
            row['status'] = 'insufficient / constant'; rows.append(row); continue
        for label, func in [('adf', lambda: adfuller(v, regression=regression, autolag='AIC')[:2]),
                            ('kpss', lambda: kpss(v, regression=regression, nlags='auto')[:2]),
                            ('jb', lambda: stats.jarque_bera(v)),
                            ('ljung_box', lambda: acorr_ljungbox(v, lags=[lags], return_df=True).iloc[-1].to_numpy()),
                            ('arch_lm', lambda: het_arch(v-v.mean(), nlags=lags)[:2])]:
            try:
                st, p = func(); row.update({f'{label}_stat':st, f'{label}_p':p})
            except (ValueError, np.linalg.LinAlgError) as exc:
                row[f'{label}_error'] = str(exc)
        adf, kp = row.get('adf_p', np.nan), row.get('kpss_p', np.nan)
        row['stationarity'] = ('consistent with stationarity' if adf < alpha <= kp else
            'consistent with nonstationarity' if kp < alpha <= adf else 'inconclusive')
        row['status'] = 'ok'; rows.append(row)
    return pd.DataFrame(rows).set_index('feature')

def _dcor(x, y, chunk=256):
    n = len(x); mx = np.empty(n); my = np.empty(n)
    for i in range(0,n,chunk):
        j = min(i+chunk,n)
        mx[i:j] = np.abs(x[i:j,None]-x).mean(axis=1)
        my[i:j] = np.abs(y[i:j,None]-y).mean(axis=1)
    cross = xx = yy = 0.
    for i in range(0,n,chunk):
        j = min(i+chunk,n)
        ax = np.abs(x[i:j,None]-x)-mx[i:j,None]-mx+mx.mean()
        ay = np.abs(y[i:j,None]-y)-my[i:j,None]-my+my.mean()
        cross += np.sum(ax*ay); xx += np.sum(ax*ax); yy += np.sum(ay*ay)
    return float(np.sqrt(np.clip(cross / np.sqrt(xx*yy), 0, 1))) if xx*yy > 0 else np.nan

def _measure(x, y, method, k=5, seed=42):
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    if method == 'pearson': return float(np.corrcoef(x,y)[0,1])
    if method == 'spearman': return float(stats.spearmanr(x,y).statistic)
    if method == 'kendall': return float(stats.kendalltau(x,y).statistic)
    if method == 'distance_correlation': return _dcor(x,y)
    if method == 'mutual_information':
        if not 1 <= k < len(x): raise ValueError('Require 1 <= k < sample size')
        f = lambda u,v: mutual_info_regression(u.reshape(-1,1),v, discrete_features=False,
                                             n_neighbors=k, random_state=seed)[0]
        return float((f(x,y)+f(y,x))/2)
    raise ValueError(f'Unknown method: {method}')

def dependence_measures(x, y, methods=METHODS, k=5, seed=42):
    d = pair_sample(x,y); u,v = d.to_numpy().T
    return pd.DataFrame([dict(method=m, estimate=_measure(u,v,m,k,seed), n=len(d))
                         for m in methods]).set_index('method')

def _block_indices(n, block_length, rng):
    if not 2 <= block_length <= n//2:
        raise ValueError('Require 2 <= block_length <= n//2')
    starts = rng.integers(0,n,size=int(np.ceil(n/block_length)))
    return ((starts[:,None]+np.arange(block_length))%n).ravel()[:n]

def _interval(values, confidence):
    values = np.asarray(values,float); values = values[np.isfinite(values)]
    if len(values) < 10: return np.nan, np.nan, len(values)
    lo, hi = np.quantile(values, [(1-confidence)/2, (1+confidence)/2])
    return float(lo), float(hi), len(values)

def adjust_pvalues(pvalues, method='fdr_by', alpha=0.05):
    p = pd.Series(pvalues,dtype=float); ok = p.notna()
    if ((p[ok]<0)|(p[ok]>1)).any(): raise ValueError('p-values must lie in [0,1]')
    out = pd.DataFrame({'p_raw':p,'p_adjusted':np.nan,'reject':pd.Series(pd.NA,index=p.index,dtype='boolean')})
    if ok.any():
        reject, adj, _, _ = multipletests(p[ok], alpha=alpha, method=method)
        out.loc[ok,'p_adjusted'] = adj; out.loc[ok,'reject'] = reject
    return out

def dependence_inference(x, y, methods=('pearson', 'spearman', 'kendall'), n_boot=499, n_shift=499, block_length=20, confidence=0.95, min_shift=None, correction='fdr_by', k=5, seed=42):
    d = pair_sample(x,y); u,v = d.to_numpy().T; n=len(d)
    if not 0 < confidence < 1 or n_boot < 0 or n_shift < 0:
        raise ValueError('Invalid confidence or number of replicates')
    if n_boot and not 2 <= block_length <= n//2:
        raise ValueError('Invalid block_length')
    ms = block_length if min_shift is None else min_shift
    if n_shift and not 1 <= ms <= n//2: raise ValueError('Invalid min_shift')
    rng=np.random.default_rng(seed)
    shifts = rng.choice(np.arange(ms,n-ms+1),size=min(n_shift,n-2*ms+1),replace=False) if n_shift else []
    boot_ids = [_block_indices(n,block_length,rng) for _ in range(n_boot)]
    rows=[]
    for m in methods:
        f=lambda a,b: _measure(a,b,m,k,seed)
        est=f(u,v)
        lo,hi,nb=_interval([f(u[i],v[i]) for i in boot_ids],confidence)
        null=np.array([f(u,np.roll(v,int(j))) for j in shifts]); null=null[np.isfinite(null)]
        p=(1+np.sum(np.abs(null)>=abs(est)))/(1+len(null)) if len(null) else np.nan
        rows.append(dict(method=m,estimate=est,ci_low=lo,ci_high=hi,p_shift=p,n=n,
                         valid_boot=nb,valid_shifts=len(null),block_length=block_length))
    out=pd.DataFrame(rows).set_index('method'); adj=adjust_pvalues(out.p_shift,correction,1-confidence)
    return out.join(adj[['p_adjusted','reject']])

def cross_asset_matrix(a, b, method='pearson', columns_a=SURFACE_COLUMNS, columns_b=SURFACE_COLUMNS, min_n=60, common_sample=True, n_shift=0, min_shift=20, correction='fdr_by', k=5, seed=42, p_method='shift', hac_lags=20):
    if method not in METHODS or p_method not in ('shift','hac','none') or (p_method=='hac' and method!='pearson'):
        raise ValueError('Invalid matrix method or inference option')
    aa,bb=a.loc[:,list(columns_a)].align(b.loc[:,list(columns_b)],join='inner',axis=0)
    if common_sample:
        good=aa.replace([np.inf,-np.inf],np.nan).notna().all(axis=1)&bb.replace([np.inf,-np.inf],np.nan).notna().all(axis=1)
        aa,bb=aa.loc[good],bb.loc[good]
    rows=[]
    for ca in columns_a:
        for cb in columns_b:
            row=dict(feature_a=ca,feature_b=cb,estimate=np.nan,n_obs=0,p_raw=np.nan,status='ok')
            try:
                row['n_obs']=int((aa[ca].replace([np.inf,-np.inf],np.nan).notna() & bb[cb].replace([np.inf,-np.inf],np.nan).notna()).sum())
                d=pair_sample(aa[ca],bb[cb],min_n,warn_gaps=False); u,v=d.to_numpy().T
                row['estimate']=_measure(u,v,method,k,seed)
                if p_method=='hac':
                    row['p_raw']=pearson_hac_test(d.X,d.Y,hac_lags=hac_lags)['p_hac']
                elif p_method=='shift' and n_shift:
                    tab=dependence_inference(d.X,d.Y,[method],n_boot=0,n_shift=n_shift,
                                             block_length=min_shift,min_shift=min_shift,k=k,seed=seed)
                    row['p_raw']=tab.loc[method,'p_shift']
            except ValueError as exc:
                row['status']=str(exc)
            rows.append(row)
    long=pd.DataFrame(rows); adj=adjust_pvalues(long.p_raw,correction)
    long['p_adjusted']=adj.p_adjusted; long['reject']=adj.reject
    out={'long':long}
    for col in ('estimate','n_obs','p_raw','p_adjusted','reject'):
        out[col]=long.pivot(index='feature_a',columns='feature_b',values=col).reindex(index=columns_a,columns=columns_b)
    return out

def matched_dependence(a, b, method='pearson', columns=DEFAULT_COLUMNS, min_n=60):
    rows=[]
    for c in columns:
        row=dict(feature=c,estimate=np.nan,n_obs=0,status='ok')
        try:
            d=pair_sample(a[c],b[c],min_n); row.update(estimate=_measure(*d.to_numpy().T,method),n_obs=len(d))
        except ValueError as exc: row['status']=str(exc)
        rows.append(row)
    return pd.DataFrame(rows).set_index('feature')

def compare_correlations(x1, y1, x2, y2, method='pearson', n_boot=999, block_length=20, confidence=0.95, seed=42):
    if method not in ('pearson','spearman','kendall') or n_boot < 20 or not 0<confidence<1:
        raise ValueError('Invalid method, replicates or confidence')
    if not all(isinstance(s,pd.Series) for s in (x1,y1,x2,y2)):
        raise TypeError('Supply four indexed Series')
    d=pd.concat([s.rename(str(i)) for i,s in enumerate((x1,y1,x2,y2))],axis=1,join='inner').sort_index().replace([np.inf,-np.inf],np.nan).dropna()
    if len(d)<30 or (d.nunique()<2).any(): raise ValueError('Insufficient joint observations')
    z=d.to_numpy(float); rng=np.random.default_rng(seed)
    f=lambda q: _measure(q[:,0],q[:,1],method)-_measure(q[:,2],q[:,3],method)
    r1=_measure(z[:,0],z[:,1],method); r2=_measure(z[:,2],z[:,3],method); est=r1-r2
    boot=np.array([f(z[_block_indices(len(z),block_length,rng)]) for _ in range(n_boot)])
    lo,hi,nb=_interval(boot,confidence); boot=boot[np.isfinite(boot)]
    p=(1+np.sum(np.abs(boot-est)>=abs(est)))/(1+len(boot)) if nb else np.nan
    return dict(corr_1=r1,corr_2=r2,difference=est,ci_low=lo,ci_high=hi,p_bootstrap=p,n=len(z),valid_boot=nb)

def _pseudo_obs(x):
    return stats.rankdata(x,method='average')/(len(x)+1.)

def _tail(u, v, q, side):
    a,b=(u>=q,v>=q) if side=='upper' else (u<=1-q,v<=1-q)
    both=int(np.sum(a&b)); nx=int(a.sum()); ny=int(b.sum())
    return both/nx if nx else np.nan, both/ny if ny else np.nan, both,nx,ny

def tail_dependence(x, y, quantiles=(0.9, 0.95, 0.975), n_boot=499, block_length=20, confidence=0.95, min_exceedances=20, seed=42):
    if not 0<confidence<1 or n_boot<0: raise ValueError('Invalid bootstrap settings')
    d=pair_sample(x,y,min_n=40); a,b=d.to_numpy().T; n=len(d)
    u,v=_pseudo_obs(a),_pseudo_obs(b); rng=np.random.default_rng(seed)
    boots=[]
    for _ in range(n_boot):
        i=_block_indices(n,block_length,rng); boots.append((_pseudo_obs(a[i]),_pseudo_obs(b[i])))
    rows=[]
    for q in quantiles:
        if not .5<q<1: raise ValueError('quantiles must lie in (.5,1)')
        for side in ('upper','lower'):
            yx,xy,both,nx,ny=_tail(u,v,q,side)
            reps=[_tail(ub,vb,q,side)[:2] for ub,vb in boots]
            c1=_interval([r[0] for r in reps],confidence); c2=_interval([r[1] for r in reps],confidence)
            rows.append(dict(quantile=q,tail=side,p_y_given_x=yx,p_x_given_y=xy,
                y_given_x_ci_low=c1[0],y_given_x_ci_high=c1[1],x_given_y_ci_low=c2[0],x_given_y_ci_high=c2[1],
                joint_count=both,x_count=nx,y_count=ny,n=n,independence_benchmark=1-q,
                sparse=min(nx,ny)<min_exceedances))
    return pd.DataFrame(rows).set_index(['quantile','tail'])

def fit_copulas(x, y, df_bounds=(2.05, 100.0)):
    if not 2<df_bounds[0]<df_bounds[1]: raise ValueError('Require 2 < lower < upper df')
    d=pair_sample(x,y,min_n=60); a,b=d.to_numpy().T; n=len(d)
    u=np.column_stack([_pseudo_obs(a),_pseudo_obs(b)]); z=stats.norm.ppf(u)
    def gauss_nll(r):
        rho=float(r); det=1-rho*rho
        q=(z[:,0]**2-2*rho*z[:,0]*z[:,1]+z[:,1]**2)/det
        return float(.5*np.sum(np.log(det)+q-(z*z).sum(axis=1)))
    g=optimize.minimize_scalar(gauss_nll,bounds=(-.995,.995),method='bounded')
    def t_nll(p):
        rho,nu=p; zz=stats.t.ppf(u,df=nu); det=1-rho*rho
        q=(zz[:,0]**2-2*rho*zz[:,0]*zz[:,1]+zz[:,1]**2)/det
        log_joint=(special.gammaln((nu+2)/2)-special.gammaln(nu/2)-np.log(nu*np.pi)
                   -.5*np.log(det)-(nu+2)/2*np.log1p(q/nu))
        return float(-np.sum(log_joint-stats.t.logpdf(zz,df=nu).sum(axis=1)))
    fits=[optimize.minimize(t_nll,[g.x,np.clip(nu,*df_bounds)],bounds=[(-.995,.995),df_bounds],method='L-BFGS-B') for nu in (4.,10.,30.)]
    t=min([r for r in fits if r.success] or fits,key=lambda r:r.fun)
    rho,nu=t.x; tail=2*stats.t.cdf(-np.sqrt((nu+1)*(1-rho)/(1+rho)),df=nu+1)
    rows=[]
    for name,r,df,nll,k,td,success in [('Gaussian',g.x,np.inf,g.fun,1,0.,g.success),('Student_t',rho,nu,t.fun,2,tail,t.success)]:
        rows.append(dict(copula=name,rho=r,df=df,pseudo_loglik=-nll,pseudo_aic=2*k+2*nll,
                         pseudo_bic=np.log(n)*k+2*nll,lambda_lower=td,lambda_upper=td,converged=bool(success),n=n))
    return pd.DataFrame(rows).set_index('copula')

def rolling_dependence(x, y, windows=(21, 63, 126, 252), method='pearson', min_fraction=1.0):
    if method not in ('pearson','spearman') or not 0<min_fraction<=1: raise ValueError('Invalid rolling options')
    pair_sample(x,y,min_n=3)
    if not isinstance(x,pd.Series): x,y=pd.Series(x),pd.Series(y)
    d=pd.concat([x.rename('X'),y.rename('Y')],axis=1,join='inner').sort_index().replace([np.inf,-np.inf],np.nan)
    out=pd.DataFrame(index=d.index)
    for w in windows:
        if w<3: raise ValueError('window must be >=3')
        minimum=max(3,int(np.ceil(w*min_fraction)))
        if method=='pearson': s=d.X.rolling(w,min_periods=minimum).corr(d.Y)
        else:
            vals=[]
            for i in range(len(d)):
                z=d.iloc[max(0,i-w+1):i+1].dropna()
                vals.append(_measure(*z.to_numpy().T,'spearman') if len(z)>=minimum else np.nan)
            s=pd.Series(vals,index=d.index)
        out[f'{method}_{w}']=s.clip(-1,1)
    return out

def ewma_dependence(x, y, decay=0.94, warmup=30):
    if not 0<decay<1 or warmup<5: raise ValueError('Invalid EWMA settings')
    d=pair_sample(x,y,min_n=warmup+2); z=d.to_numpy(); cov=z[:warmup].T@z[:warmup]/warmup
    records=np.full((len(z),4),np.nan)
    for t in range(warmup,len(z)):
        records[t]=cov[0,1],cov[0,0],cov[1,1],cov[0,1]/np.sqrt(cov[0,0]*cov[1,1])
        cov=decay*cov+(1-decay)*np.outer(z[t],z[t])
    return pd.DataFrame(records,index=d.index,columns=['covariance','variance_x','variance_y','correlation'])

def lead_lag_dependence(x, y, max_lag=10, method='pearson', n_shift=499, min_shift=20, correction='fdr_by', seed=42):
    if max_lag<0 or n_shift<0 or method not in ('pearson','spearman','kendall'): raise ValueError('Invalid lead-lag settings')
    d=pair_sample(x,y,min_n=max(30,2*max_lag+10)); a,b=d.to_numpy().T; n=len(d)
    ms=max(min_shift,max_lag+1)
    if n_shift and ms>n//2: raise ValueError('Not enough observations for requested shifts')
    rng=np.random.default_rng(seed)
    shifts=rng.choice(np.arange(ms,n-ms+1),min(n_shift,n-2*ms+1),replace=False) if n_shift else []
    def align(u, v, k):
        if k>0:return u[:-k],v[k:]
        if k<0:return u[-k:],v[:k]
        return u,v
    rows=[]
    for lag in range(-max_lag,max_lag+1):
        u,v=align(a,b,lag); est=_measure(u,v,method)
        null=np.array([_measure(*align(a,np.roll(b,int(s)),lag),method) for s in shifts]); null=null[np.isfinite(null)]
        p=(1+(np.abs(null)>=abs(est)).sum())/(1+len(null)) if len(null) else np.nan
        rows.append(dict(lag=lag,estimate=est,n_obs=len(u),p_shift=p,valid_shifts=len(null)))
    out=pd.DataFrame(rows).set_index('lag'); return out.join(adjust_pvalues(out.p_shift,correction)[['p_adjusted','reject']])

def partial_dependence(x, y, controls, hac_lags=10, n_boot=499, block_length=20, confidence=0.95, seed=42):
    if controls.columns.has_duplicates or controls.shape[1]==0 or hac_lags<0 or n_boot<0 or not 0<confidence<1: raise ValueError('Invalid controls/settings')
    c=controls.copy(); c.columns=[f'C{i}' for i in range(c.shape[1])]
    d=pd.concat([x.rename('X'),y.rename('Y'),c],axis=1,join='inner').sort_index().replace([np.inf,-np.inf],np.nan).dropna()
    if len(d)<max(30,5*(c.shape[1]+2)): raise ValueError('Insufficient observations for controls')
    z=d.to_numpy(float)
    def resid_corr(v):
        ctrl=np.column_stack([np.ones(len(v)),v[:,2:]])
        if np.linalg.matrix_rank(ctrl)<ctrl.shape[1]: return np.nan
        res=v[:,:2]-ctrl@np.linalg.lstsq(ctrl,v[:,:2],rcond=None)[0]
        if np.any(np.std(res,axis=0)<1e-12*np.maximum(1e-12,np.std(v[:,:2],axis=0))): return np.nan
        return _measure(res[:,0],res[:,1],'pearson')
    est=resid_corr(z)
    design=sm.add_constant(d.drop(columns='Y'),has_constant='add')
    if np.linalg.matrix_rank(design)<design.shape[1] or not np.isfinite(est): raise ValueError('Collinear controls or zero residual variance')
    fit=sm.OLS(d.Y,design).fit(cov_type='HAC',cov_kwds={'maxlags':min(hac_lags,len(d)-1)},use_t=True)
    rng=np.random.default_rng(seed); ci=_interval([resid_corr(z[_block_indices(len(z),block_length,rng)]) for _ in range(n_boot)],confidence)
    return dict(partial_corr=est,ci_low=ci[0],ci_high=ci[1],beta_x=fit.params['X'],hac_se=fit.bse['X'],
                p_hac=fit.pvalues['X'],r2=fit.rsquared,n=len(d),valid_boot=ci[2],model=fit)

def var_granger(x, y, max_lag=10, criterion='bic', force_min_lag=False, correction='holm'):
    if criterion not in ('aic','bic','hqic','fpe') or max_lag<1: raise ValueError('Invalid VAR settings')
    d=pair_sample(x,y,min_n=max(60,5*max_lag+10)); d=(d-d.mean())/d.std()
    model=VAR(d.reset_index(drop=True)); selection=model.select_order(maxlags=max_lag)
    selected=int(selection.selected_orders[criterion]); lag=max(1,selected) if force_min_lag else selected
    fit=model.fit(lag); rows=[]
    for cause,effect in [('X','Y'),('Y','X')]:
        if lag==0: st=p=np.nan
        else:
            test=fit.test_causality(effect,[cause],kind='f'); st,p=float(test.test_statistic),float(test.pvalue)
        rows.append(dict(direction=f'{cause} -> {effect}',statistic=st,p_raw=p))
    tab=pd.DataFrame(rows).set_index('direction'); tab=tab.join(adjust_pvalues(tab.p_raw,correction)[['p_adjusted','reject']])
    whiteness=None
    if lag>0:
        try: whiteness=fit.test_whiteness(nlags=max(lag+1,min(20,lag+10)),adjusted=True)
        except (ValueError,np.linalg.LinAlgError): pass
    return dict(selected_lag=selected,fitted_lag=lag,stable=bool(fit.is_stable()) if lag else True,
                whiteness_p=float(whiteness.pvalue) if whiteness is not None else np.nan,
                tests=tab,selection=selection,model=fit,n=len(d))

def hac_granger(x, y, lags=5, hac_lags=10, correction='holm'):
    if lags<1 or hac_lags<0: raise ValueError('Invalid lag settings')
    d=pair_sample(x,y,min_n=max(60,5*lags+10)); d=(d-d.mean())/d.std()
    lagged=pd.concat([d]+[d.shift(i).add_suffix(f'_L{i}') for i in range(1,lags+1)],axis=1).dropna()
    design=sm.add_constant(lagged.drop(columns=['X','Y']),has_constant='add')
    if np.linalg.matrix_rank(design)<design.shape[1]: raise ValueError('Singular lag design')
    rows=[]
    for cause,effect in [('X','Y'),('Y','X')]:
        fit=sm.OLS(lagged[effect],design).fit(cov_type='HAC',cov_kwds={'maxlags':min(hac_lags,len(lagged)-1)})
        r=np.zeros((lags,len(design.columns)))
        for i in range(1,lags+1):r[i-1,design.columns.get_loc(f'{cause}_L{i}')]=1
        w=fit.wald_test(r,use_f=False,scalar=True)
        rows.append(dict(direction=f'{cause} -> {effect}',wald=float(w.statistic),p_raw=float(w.pvalue),n=len(lagged)))
    tab=pd.DataFrame(rows).set_index('direction'); return tab.join(adjust_pvalues(tab.p_raw,correction)[['p_adjusted','reject']])

def cointegration_test(x, y, trend='c', maxlag=None, autolag='aic'):
    d=pair_sample(x,y,min_n=60); st,p,crit=coint(d.X,d.Y,trend=trend,maxlag=maxlag,autolag=autolag)
    return dict(statistic=float(st),p_value=float(p),critical_1pct=crit[0],critical_5pct=crit[1],critical_10pct=crit[2],n=len(d))

def _garch_variance(e, omega, alpha, beta, h0):
    from scipy.signal import lfilter
    h=np.empty(len(e)); h[0]=h0
    if len(e)>1:
        h[1:]=lfilter([1.],[1.,-beta],omega+alpha*e[:-1]**2,zi=[beta*h0])[0]
    return np.maximum(h,1e-12)

def _fit_garch(e, maxiter):
    h0=max(float(np.mean(e**2)),1e-8)
    def loss(p):
        h=_garch_variance(e,*p,h0)
        return .5*np.mean(np.log(h)+e**2/h)
    cons={'type':'ineq','fun':lambda p:.999-p[1]-p[2]}
    candidates=[optimize.minimize(loss,[h0*(1-a-b),a,b],method='SLSQP',
                    bounds=[(1e-8,10*h0),(0.,.998),(0.,.998)],constraints=cons,
                    options={'maxiter':maxiter,'ftol':1e-10}) for a,b in [(0.05,.90),(.15,.65),(.02,.2)]]
    valid=[r for r in candidates if r.success and np.isfinite(r.fun) and r.x[1]+r.x[2]<=.999001]
    if not valid: raise RuntimeError('GARCH optimization failed; inspect data or simplify model.')
    return min(valid,key=lambda r:r.fun).x,h0

def _dcc_path(z, a, b, qbar):
    from scipy.signal import lfilter
    n=len(z); q=np.empty((n,2,2)); q[0]=qbar
    if n>1:
        shock=z[:-1,:,None]*z[:-1,None,:]
        drive=(1-a-b)*qbar+a*shock
        q[1:]=lfilter([1.],[1.,-b],drive,axis=0,zi=(b*qbar)[None,:,:])[0]
    return np.clip(q[:,0,1]/np.sqrt(q[:,0,0]*q[:,1,1]),-.999999,.999999)

def _corr_loss(z, r):
    det=1-r*r
    return .5*(np.log(det)+(z[:,0]**2-2*r*z[:,0]*z[:,1]+z[:,1]**2)/det)

def dcc_garch(x, y, train_end=None, maxiter=300, diagnostic_lag=10):
    if maxiter<1 or diagnostic_lag<1: raise ValueError('Invalid optimization options')
    d=pair_sample(x,y,min_n=120); zraw=d.to_numpy(float)
    if train_end is None: nt=len(d)
    else:
        end=pd.Timestamp(train_end) if isinstance(d.index,pd.DatetimeIndex) else train_end
        nt=int((d.index<=end).sum())
    if nt<max(120,3*diagnostic_lag+3): raise ValueError('Insufficient GARCH calibration observations')
    mu=zraw[:nt].mean(axis=0); scale=zraw[:nt].std(axis=0)
    if np.any(scale<=0): raise ValueError('Constant training series')
    e=(zraw-mu)/scale; h=np.empty_like(e); pars=[]
    for i,name in enumerate(('X','Y')):
        p,h0=_fit_garch(e[:nt,i],maxiter); h[:,i]=_garch_variance(e[:,i],*p,h0)
        pars.append(dict(series=name,mean=mu[i],omega=p[0]*scale[i]**2,alpha=p[1],beta=p[2],persistence=p[1]+p[2]))
    z=e/np.sqrt(h); qbar=z[:nt].T@z[:nt]/nt
    if np.linalg.eigvalsh(qbar).min()<1e-8: raise ValueError('Nearly singular standardized shocks; DCC not identified')
    rho0=qbar[0,1]/np.sqrt(qbar[0,0]*qbar[1,1])
    def loss(p):return float(np.mean(_corr_loss(z[:nt],_dcc_path(z[:nt],*p,qbar))))
    cons={'type':'ineq','fun':lambda p:.999-p.sum()}
    fits=[optimize.minimize(loss,p,method='SLSQP',bounds=[(0.,.998),(0.,.998)],constraints=cons,
                 options={'maxiter':maxiter,'ftol':1e-10}) for p in ([.03,.94],[.1,.7],[.02,.1])]
    valid=[r for r in fits if r.success and np.isfinite(r.fun) and r.x.sum()<=.999001]
    if not valid: raise RuntimeError('DCC optimization failed; inspect residuals.')
    fit=min(valid,key=lambda r:r.fun); a,b=fit.x; rho=_dcc_path(z,a,b,qbar)
    var=h*scale**2
    base=np.log(2*np.pi)+.5*np.log(var).sum(axis=1)
    path=pd.DataFrame(dict(rho_dcc=rho,rho_ccc=rho0,variance_x=var[:,0],variance_y=var[:,1],
        covariance=rho*np.sqrt(var[:,0]*var[:,1]),z_x=z[:,0],z_y=z[:,1],
        nll_dcc=base+_corr_loss(z,rho),nll_ccc=base+_corr_loss(z,rho0),
        sample=np.where(np.arange(len(z))<nt,'train','test')),index=d.index)
    diag=[]
    for i,name in enumerate(('X','Y')):
        u=z[:nt,i]
        diag.append(dict(series=name,lb_z_p=acorr_ljungbox(u,lags=[diagnostic_lag],return_df=True).iloc[-1,1],
             lb_z2_p=acorr_ljungbox(u**2,lags=[diagnostic_lag],return_df=True).iloc[-1,1],
             arch_lm_p=het_arch(u,nlags=diagnostic_lag)[1]))
    summary=path.groupby('sample')[['nll_dcc','nll_ccc']].agg(['mean','count'])
    return dict(path=path,garch_params=pd.DataFrame(pars).set_index('series'),
                dcc_params=pd.Series(dict(a=a,b=b,persistence=a+b,target_rho=rho0)),
                diagnostics=pd.DataFrame(diag).set_index('series'),score_summary=summary,
                train_end=d.index[nt-1],n_train=nt,n_test=len(d)-nt,converged=True)

def plot_dependence_matrix(matrix, title='Cross-asset dependence', signed=True, annotate=False, ax=None):
    import matplotlib.pyplot as plt
    if ax is None: _,ax=plt.subplots(figsize=(11,9))
    values=matrix.to_numpy(float)
    im=ax.imshow(values,cmap='RdBu_r' if signed else 'viridis',vmin=-1 if signed else 0,vmax=1 if signed else None,aspect='auto')
    ax.set_xticks(np.arange(len(matrix.columns)),labels=matrix.columns,rotation=70,ha='right')
    ax.set_yticks(np.arange(len(matrix.index)),labels=matrix.index)
    ax.set(xlabel='Asset B',ylabel='Asset A',title=title); ax.figure.colorbar(im,ax=ax,shrink=.8)
    if annotate:
        for i,j in np.ndindex(values.shape):
            if np.isfinite(values[i,j]): ax.text(j,i,f'{values[i,j]:.2f}',ha='center',va='center',fontsize=7)
    ax.figure.tight_layout(); return ax

def plot_dynamic_dependence(rolling, ewma=None, dcc=None, title='Dynamic dependence', ax=None):
    import matplotlib.pyplot as plt
    if ax is None: _,ax=plt.subplots(figsize=(12,4))
    rolling.plot(ax=ax,alpha=.75)
    if ewma is not None: ewma.correlation.rename('EWMA (t-1)').plot(ax=ax,linewidth=1.5)
    if dcc is not None:
        dcc['path'].rho_dcc.rename('DCC (t-1)').plot(ax=ax,linewidth=1.8)
        if dcc['n_test']: ax.axvline(dcc['train_end'],color='gray',linestyle='--',label='Calibration end')
    ax.axhline(0,color='gray',linewidth=.8); ax.set_ylim(-1.05,1.05); ax.set_title(title); ax.set_ylabel('Correlation'); ax.legend(); ax.figure.tight_layout(); return ax

def plot_lead_lag(table, ax=None):
    import matplotlib.pyplot as plt
    if ax is None: _,ax=plt.subplots(figsize=(9,4))
    ax.bar(table.index,table.estimate,alpha=.7)
    if 'reject' in table:
        sig=table.reject.fillna(False).astype(bool)
        ax.scatter(table.index[sig],table.loc[sig,'estimate'],marker='*',s=90,label='Adjusted rejection')
        if sig.any(): ax.legend()
    ax.axhline(0,color='gray',linewidth=.8); ax.set(xlabel='Lag (+k: X leads Y)',ylabel='Dependence estimate',title='Cross-correlation'); ax.figure.tight_layout(); return ax

def synthetic_asset_pair(n=1000, seed=42):
    if n<120: raise ValueError('n must be >=120')
    rng=np.random.default_rng(seed); dates=pd.bdate_range('2010-01-04',periods=n,name='Date')
    f=rng.standard_t(7,n); g=rng.standard_normal(n); scale=1+.8*(np.sin(np.arange(n)/55)>0)
    def asset():
        r=.007*scale*(.65*f+.75*rng.standard_normal(n))
        spot=100*np.exp(np.cumsum(r)); latent=np.zeros(n); asym=np.zeros(n)
        for t in range(1,n):
            latent[t]=.94*latent[t-1]+.025*(-.7*f[t]+.6*rng.normal())
            asym[t]=.90*asym[t-1]+.025*(.4*g[t]-.4*f[t]+rng.normal())
        out={'SPOT':spot}
        for j,m in enumerate(MATURITIES):
            out[f'IV_{m}']=.2*np.exp(latent*(1-.09*j)+.025*rng.normal(size=n)+.025*j)
            out[f'SMILE_{m}']=-.12+asym*(1-.1*j)+.015*rng.normal(size=n)
            out[f'CURVE_{m}']=.1+.35*latent+.018*rng.normal(size=n)+.003*j
        return pd.DataFrame(out,index=dates).loc[:,list(DEFAULT_COLUMNS)]
    return asset(),asset()

def pearson_hac_test(x, y, hac_lags=20, confidence=0.95):
    if hac_lags<0 or not 0<confidence<1: raise ValueError('Invalid HAC options')
    d=pair_sample(x,y,min_n=30); z=(d.to_numpy()-d.to_numpy().mean(axis=0))/d.to_numpy().std(axis=0); u,v=z.T
    r=float(np.clip(np.mean(u*v),-1,1)); n=len(z)
    influence=u*v-.5*r*(u*u+v*v)
    fit=sm.OLS(influence,np.ones((n,1))).fit(cov_type='HAC',cov_kwds={'maxlags':min(hac_lags,n-1),'use_correction':True})
    se=float(fit.bse[0]); lo=hi=p=np.nan
    if se>0 and abs(r)<1-1e-12:
        q=stats.norm.ppf((1+confidence)/2); center=np.arctanh(r); width=q*se/(1-r*r)
        lo,hi=np.tanh([center-width,center+width]); p=2*stats.norm.sf(abs(r/se))
    return dict(estimate=r,hac_se=se,ci_low=float(lo),ci_high=float(hi),p_hac=float(p),n=n,hac_lags=hac_lags)

def surface_dependence(a, b, columns_a=SURFACE_COLUMNS, columns_b=SURFACE_COLUMNS, train_end=None, ridge=0.1, n_components=3):
    ca,cb=list(columns_a),list(columns_b)
    if ridge<=0 or not 1<=n_components<=min(len(ca),len(cb)):
        raise ValueError('Require positive ridge and valid component count')
    if len(set(ca))!=len(ca) or len(set(cb))!=len(cb): raise ValueError('Duplicate feature names')
    aa,bb=a.loc[:,ca].align(b.loc[:,cb],join='inner',axis=0)
    good=aa.replace([np.inf,-np.inf],np.nan).notna().all(axis=1)&bb.replace([np.inf,-np.inf],np.nan).notna().all(axis=1)
    aa,bb=aa.loc[good].sort_index(),bb.loc[good].sort_index()
    if aa.index.has_duplicates or bb.index.has_duplicates: raise ValueError('Duplicate dates')
    if train_end is None: nt=len(aa)
    else:
        end=pd.Timestamp(train_end) if isinstance(aa.index,pd.DatetimeIndex) else train_end
        nt=int((aa.index<=end).sum())
    if nt<max(60,3*(len(ca)+len(cb))): raise ValueError('Insufficient complete training rows for multivariate analysis')
    x,y=aa.to_numpy(float),bb.to_numpy(float)
    mx,my=x[:nt].mean(axis=0),y[:nt].mean(axis=0); sx,sy=x[:nt].std(axis=0,ddof=1),y[:nt].std(axis=0,ddof=1)
    if np.any(sx<=0) or np.any(sy<=0): raise ValueError('Constant training features: remove explicitly')
    x,y=(x-mx)/sx,(y-my)/sy
    xx=x[:nt].T@x[:nt]/(nt-1); yy=y[:nt].T@y[:nt]/(nt-1); xy=x[:nt].T@y[:nt]/(nt-1)
    def invsqrt(s):
        eig,vec=np.linalg.eigh(s+ridge*np.eye(len(s)))
        return (vec*(1/np.sqrt(eig)))@vec.T
    ix,iy=invsqrt(xx),invsqrt(yy); u,s,vt=np.linalg.svd(ix@xy@iy,full_matrices=False)
    wx,wy=ix@u[:,:n_components],iy@vt.T[:,:n_components]
    xs,ys=x@wx,y@wy
    labels=[f'CC{i+1}' for i in range(n_components)]
    def corr_set(u, v):
        return [_measure(u[:,i],v[:,i],'pearson') for i in range(n_components)] if len(u)>=3 else [np.nan]*n_components
    def rv(u, v):
        if len(u)<3:return np.nan
        u=u-u.mean(axis=0);v=v-v.mean(axis=0)
        den=np.linalg.norm(u.T@u,'fro')*np.linalg.norm(v.T@v,'fro')
        return float(np.clip(np.linalg.norm(u.T@v,'fro')**2/den,0,1)) if den>0 else np.nan
    return dict(canonical_corr=pd.DataFrame({'regularized_root':s[:n_components],
            'train_corr':corr_set(xs[:nt],ys[:nt]),'test_corr':corr_set(xs[nt:],ys[nt:])},index=labels),
        rv=pd.Series({'train':rv(x[:nt],y[:nt]),'test':rv(x[nt:],y[nt:])},name='RV_coefficient'),
        weights_a=pd.DataFrame(wx,index=ca,columns=labels),weights_b=pd.DataFrame(wy,index=cb,columns=labels),
        scores_a=pd.DataFrame(xs,index=aa.index,columns=labels),scores_b=pd.DataFrame(ys,index=bb.index,columns=labels),
        mean_a=pd.Series(mx,index=ca),mean_b=pd.Series(my,index=cb),scale_a=pd.Series(sx,index=ca),scale_b=pd.Series(sy,index=cb),
        train_end=aa.index[nt-1],n_train=nt,n_test=len(aa)-nt,ridge=ridge)

def run_pairwise_analysis(asset_a, asset_b, features=None, *, pair_mode='matched', feature_pairs=None, methods=METHODS, matrix_methods=('pearson', 'spearman'), n_boot=199, n_shift=199, block_length=20, min_shift=None, confidence=0.95, correction='fdr_by', k=5, seed=42, min_n=60, iv_change='difference', max_gap_days=7, nonlinear_inference=False, matrix_tests=False, hac_matrix=True, hac_lags=20, partial_hac_lags=10, diagnostic_lag=10, max_lag=10, granger_lags=5, quantiles=(0.9, 0.95, 0.975), windows=(21, 63, 126, 252), ewma_decay=0.94, ewma_warmup=30, train_fraction=0.7, train_end=None, ridge=0.1, n_components=3, cca_include_spot=False, run_dcc=True, cointegration=False, innovation_copula=False, show=True, plots=True, plot_features=None):
    from itertools import product
    import matplotlib.pyplot as plt
    settings={k:v for k,v in locals().copy().items() if k not in ('asset_a','asset_b','product','plt')}
    if any(not isinstance(d,pd.DataFrame) or d.columns.has_duplicates for d in (asset_a,asset_b)): raise ValueError('Use DataFrames with unique columns')
    cols=[c for c in DEFAULT_COLUMNS if c in asset_a and c in asset_b] if features is None else ([features] if isinstance(features,str) else list(features))
    if not cols or len(set(cols))!=len(cols) or any(c not in asset_a or c not in asset_b for c in cols): raise ValueError('Invalid features')
    if pair_mode not in ('matched','all'): raise ValueError('Invalid pair_mode')
    methods=(methods,) if isinstance(methods,str) else tuple(methods)
    matrix_methods=(matrix_methods,) if isinstance(matrix_methods,str) else tuple(matrix_methods)
    if not methods or not set(methods+matrix_methods)<=set(METHODS) or len(set(methods))!=len(methods) or len(set(matrix_methods))!=len(matrix_methods): raise ValueError('Invalid methods')
    if not 0<confidence<1 or not 0<train_fraction<1 or n_boot<20 or n_shift<0 or min_n<30 or block_length<2: raise ValueError('Invalid settings')
    min_shift=block_length if min_shift is None else min_shift
    if min_shift<1 or ridge<=0 or n_components<1 or k<1 or hac_lags<0 or partial_hac_lags<0: raise ValueError('Invalid settings')
    adjust_pvalues([.5],correction,alpha=1-confidence)
    pairs=([(c,c) for c in cols] if pair_mode=='matched' else list(product(cols,cols))) if feature_pairs is None else list(map(tuple,feature_pairs))
    if not pairs or len(set(pairs))!=len(pairs) or any(len(p)!=2 or not set(p)<=set(cols) for p in pairs): raise ValueError('Invalid pairs')
    plot_set=set(cols) if plot_features is None else ({plot_features} if isinstance(plot_features,str) else set(plot_features))
    if not plot_set<=set(cols): raise ValueError('Invalid plot_features')
    issues=[]
    def note(scope, name, msg, kind='warning'): issues.append(dict(scope=scope,analysis=name,kind=kind,message=str(msg)))
    def attempt(scope, name, fn, *args, **kw):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try: value=fn(*args,**kw)
            except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError,ZeroDivisionError) as e: note(scope,name,e,'error'); value=None
        for w in dict.fromkeys(str(w.message) for w in caught): note(scope,name,w)
        return value
    def gaps(df, scope, name):
        valid=df.replace([np.inf,-np.inf],np.nan).notna().all(axis=1).to_numpy(); ids=np.flatnonzero(valid)
        if len(ids) and not valid[ids[0]:ids[-1]+1].all(): note(scope,name,'Internal missing rows may compress trading-session lags')
    def split(idx):
        if len(idx)<2: raise ValueError('Insufficient dates')
        return train_end if train_end is not None else idx[max(1,min(len(idx)-1,int(train_fraction*len(idx))))-1]
    if features is None and len(cols)<len(DEFAULT_COLUMNS): note('global','features','Unavailable canonical features omitted')
    if not nonlinear_inference: note('global','configuration','Nonlinear resampling disabled')
    if not matrix_tests: note('global','configuration','Matrix shift tests disabled')
    needed=cols+(['SPOT'] if 'SPOT' not in cols and 'SPOT' in asset_a and 'SPOT' in asset_b else [])
    al,bl=prepare_pair(asset_a[needed],asset_b[needed],mode='levels')
    a,b=prepare_pair(asset_a[needed],asset_b[needed],iv_change=iv_change,max_gap_days=max_gap_days)
    settings.update(min_shift=min_shift,methods=methods,matrix_methods=matrix_methods)
    out=dict(features=cols,feature_pairs=pairs,settings=settings,data=dict(a=a,b=b,a_level=al,b_level=bl),quality={},stationarity={},matrices={},pairs={},tables={},figures={},cca=None)
    t=out['tables']; mats=out['matrices']
    for tag,raw,lev,chg in [('A',asset_a,al,a),('B',asset_b,bl,b)]:
        out['quality'][tag]=data_quality(raw[cols])
        for mode,df in [('levels',lev),('changes',chg)]:
            for c in cols: gaps(df[[c]],f'{tag}.{c}',mode)
            out['stationarity'][tag,mode]=attempt(tag,mode,stationarity_report,df[cols],lags=diagnostic_lag,alpha=1-confidence)
    gaps(pd.concat([a[cols],b[cols]],axis=1),'global','matrices')
    for name in matrix_methods+('pearson_levels',)+(('pearson_hac',) if hac_matrix else ()):
        lev=name=='pearson_levels'; hac=name=='pearson_hac'
        mat=mats[name]=attempt('global',name,cross_asset_matrix,al if lev else a,bl if lev else b,method='pearson' if lev or hac else name,columns_a=cols,columns_b=cols,min_n=min_n,common_sample=True,n_shift=n_shift if matrix_tests and not (lev or hac) else 0,min_shift=min_shift,correction=correction,k=k,seed=seed,p_method='none' if lev else ('hac' if hac else 'shift'),hac_lags=hac_lags)
        if mat is not None:
            adj=adjust_pvalues(mat['long'].p_raw,correction,alpha=1-confidence)
            for key in ('p_adjusted','reject'):
                mat['long'][key]=adj[key]; mat[key]=mat['long'].pivot(index='feature_a',columns='feature_b',values=key).reindex(index=cols,columns=cols)
    cc=[c for c in cols if cca_include_spot or c!='SPOT']
    if cc:
        idx=pd.concat([a[cc],b[cc]],axis=1).replace([np.inf,-np.inf],np.nan).dropna().index
        out['cca']=attempt('global','CCA/RV',lambda:surface_dependence(a,b,columns_a=cc,columns_b=cc,train_end=split(idx),ridge=ridge,n_components=min(n_components,len(cc))))
    controls=pd.DataFrame({'return_A':a.SPOT,'return_B':b.SPOT}) if 'SPOT' in a and 'SPOT' in b else None
    infer=tuple(m for m in methods if nonlinear_inference or m in ('pearson','spearman','kendall'))
    boot=dict(n_boot=n_boot,block_length=block_length,confidence=confidence,seed=seed)
    shift=dict(n_shift=n_shift,min_shift=min_shift,correction=correction)
    for i,(ca,cb) in enumerate(pairs,1):
        scope=f'{ca} vs {cb}'; x,y=a[ca],b[cb]; res=out['pairs'][ca,cb]={}
        if show: print(f'[{i}/{len(pairs)}] {scope}')
        gaps(pd.concat([x,y],axis=1),scope,'time_series')
        sample=attempt(scope,'sample',pair_sample,x,y,min_n=min_n)
        if sample is None: continue
        res['sample']=dict(n=len(sample),start=sample.index[0],end=sample.index[-1],train_end=split(sample.index))
        def run(name, fn, *args, **kw): res[name]=attempt(scope,name,fn,x,y,*args,**kw)
        run('static',dependence_measures,methods=methods,k=k,seed=seed)
        if infer: run('inference',dependence_inference,methods=infer,k=k,**boot,**shift)
        run('hac',pearson_hac_test,hac_lags=hac_lags,confidence=confidence)
        run('tail',tail_dependence,quantiles=quantiles,**boot)
        run('copulas',fit_copulas)
        if controls is not None:
            gaps(pd.concat([x,y,controls],axis=1),scope,'spot_controls')
            if (ca,cb)!=('SPOT','SPOT'): run('comparison_to_spot',compare_correlations,a.SPOT,b.SPOT,**boot)
            if 'SPOT' not in (ca,cb): run('partial',partial_dependence,controls,hac_lags=partial_hac_lags,**boot)
        run('lead_lag',lead_lag_dependence,max_lag=max_lag,seed=seed,**shift)
        run('var',var_granger,max_lag=max_lag,criterion='bic')
        run('hac_granger',hac_granger,lags=granger_lags,hac_lags=diagnostic_lag)
        for tab,pcol,method in [(res.get('lead_lag'),'p_shift',correction),(res['var']['tests'] if res.get('var') is not None else None,'p_raw','holm'),(res.get('hac_granger'),'p_raw','holm')]:
            if tab is not None:
                adj=adjust_pvalues(tab[pcol],method,alpha=1-confidence); tab['p_adjusted']=adj.p_adjusted; tab['reject']=adj.reject
        if cointegration:
            gaps(pd.concat([al[ca],bl[cb]],axis=1),scope,'cointegration')
            res['cointegration']=attempt(scope,'cointegration',cointegration_test,al[ca],bl[cb])
        run('rolling',rolling_dependence,windows=windows)
        run('ewma',ewma_dependence,decay=ewma_decay,warmup=ewma_warmup)
        if run_dcc:
            run('dcc',dcc_garch,train_end=res['sample']['train_end'],diagnostic_lag=diagnostic_lag)
            if innovation_copula and res.get('dcc') is not None:
                z=res['dcc']['path'].query("sample == 'test'"); res['innovation_copula']=attempt(scope,'innovation_copula',fit_copulas,z.z_x,z.z_y)
    def stack(name, extract=lambda v: v):
        parts={}
        for pair,res in out['pairs'].items():
            if res.get(name) is None: continue
            v=extract(res[name]); parts[pair]=pd.DataFrame([v]) if isinstance(v,dict) else (v.to_frame().T if isinstance(v,pd.Series) else v)
        return pd.concat(parts,names=['feature_a','feature_b']) if parts else pd.DataFrame()
    t['quality']=pd.concat(out['quality'],names=['asset'])
    diag={p:v for p,v in out['stationarity'].items() if v is not None}; t['stationarity']=pd.concat(diag,names=['asset','mode']) if diag else pd.DataFrame()
    for name in ('sample','static','inference','hac','comparison_to_spot','tail','copulas','lead_lag','hac_granger','cointegration','innovation_copula','rolling','ewma'): t[name]=stack(name)
    t['partial']=stack('partial',lambda v:{k:x for k,x in v.items() if k!='model'})
    t['var_summary']=stack('var',lambda v:{k:v[k] for k in ('selected_lag','fitted_lag','stable','whiteness_p','n')})
    t['var_tests']=stack('var',lambda v:v['tests'])
    for name in ('garch_params','dcc_params','diagnostics','score_summary','path'): t['dcc_'+name]=stack('dcc',lambda v:v[name])
    for name,pcol in dict(inference='p_shift',hac='p_hac',comparison_to_spot='p_bootstrap',partial='p_hac',lead_lag='p_shift',var_tests='p_raw',hac_granger='p_raw',cointegration='p_value').items():
        if pcol in t[name]:
            adj=adjust_pvalues(t[name][pcol].reset_index(drop=True),correction,alpha=1-confidence)
            t[name]['p_adjusted_all_pairs']=adj.p_adjusted.to_numpy(); t[name]['reject_all_pairs']=pd.array(adj.reject,dtype='boolean')
    t['static_summary']=t['static'].estimate.unstack(level=-1) if not t['static'].empty else pd.DataFrame()
    if out['cca'] is not None:
        for name in ('canonical_corr','rv','weights_a','weights_b','scores_a','scores_b'): t['cca_'+name]=out['cca'][name]
    t['issues']=pd.DataFrame(issues,columns=['scope','analysis','kind','message'])
    if show:
        from IPython.display import display,Markdown
        for name in ['static_summary']+[n for n in t if n not in ('static_summary','static','rolling','ewma','dcc_path','cca_scores_a','cca_scores_b')]:
            if not t[name].empty: display(Markdown('### '+name.replace('_',' ').title()),t[name])
        for name,mat in mats.items():
            if mat is not None:
                display(Markdown('### '+name+' matrix'),mat['estimate'])
                if mat['p_raw'].notna().any().any(): display(mat['p_raw'],mat['p_adjusted'],mat['reject'])
    def savefig(key, ax):
        out['figures'][key]=ax.figure
        if show: plt.show()
        else: plt.close(ax.figure)
    if plots:
        for name,mat in mats.items():
            if mat is not None: savefig(('matrix',name),plot_dependence_matrix(mat['estimate'],title=name,signed=name not in ('mutual_information','distance_correlation'),annotate=len(cols)<=6))
        for pair,res in out['pairs'].items():
            if not set(pair)<=plot_set: continue
            if res.get('lead_lag') is not None:
                ax=plot_lead_lag(res['lead_lag']); ax.set_title('Lead-lag: '+' vs '.join(pair)); savefig(('lead_lag',*pair),ax)
            if res.get('rolling') is not None: savefig(('dynamic',*pair),plot_dynamic_dependence(res['rolling'],res.get('ewma'),res.get('dcc'),title='Dynamic: '+' vs '.join(pair)))
    return out

def regime_dynamic_dependence(results, regimes, features=None, *, test_only=True, plots=True):
    reg=regimes[['state','stress']].copy().sort_index()
    if not isinstance(reg.index,pd.DatetimeIndex) or reg.index.has_duplicates or reg.index.hasnans: raise ValueError('Use unique dated HMM scores')
    reg=reg.dropna()
    if reg.empty or not reg.stress.between(0,1).all(): raise ValueError('Invalid or empty stress scores')
    selected=set(results['features']) if features is None else ({features} if isinstance(features,str) else set(features))
    if not selected or not selected<=set(results['features']): raise ValueError('Invalid features')
    idx=results['data']['a'].index
    if idx.tz!=reg.index.tz: raise ValueError('Use the same timestamp/timezone convention')
    paths,figures,skipped={},{},{}
    for pair,r in results['pairs'].items():
        if not set(pair)<=selected: continue
        parts=[]
        if r.get('rolling') is not None: parts.append(r['rolling'])
        if r.get('ewma') is not None: parts.append(r['ewma']['correlation'].rename('ewma'))
        if r.get('dcc') is not None: parts.append(r['dcc']['path']['rho_dcc'])
        if not parts or (test_only and 'sample' not in r): skipped[pair]='No dynamic results or train boundary'; continue
        z=pd.concat(parts,axis=1).reindex(idx).join(reg).loc[reg.index.min():reg.index.max()]
        if test_only: z=z.loc[z.index>pd.Timestamp(r['sample']['train_end'])]
        cols=[c for c in z if c not in ('state','stress')]
        if not (z[cols].notna().any(axis=1)&z.state.notna()).any(): skipped[pair]='No aligned evaluation dates'; continue
        paths[pair]=z.rename_axis('date')
        if plots:
            fig,ax=plt.subplots(3,1,figsize=(12,7),sharex=True)
            z[cols].plot(ax=ax[0],title=' vs '.join(pair)); ax[0].set(ylabel='Correlation',ylim=(-1.05,1.05))
            z.stress.plot(ax=ax[1],color='tab:orange'); ax[1].set(ylabel='Stress',ylim=(0,1))
            z.state.plot(ax=ax[2],drawstyle='steps-post'); ax[2].set(ylabel='State',yticks=sorted(reg.state.unique()))
            fig.tight_layout(); figures[pair]=fig; plt.show()
    if not paths: raise ValueError(f'No usable pairs: {skipped}')
    panel=pd.concat(paths,names=['feature_a','feature_b','date'])
    long=panel.reset_index().melt(id_vars=['feature_a','feature_b','date','state','stress'],var_name='method',value_name='rho').dropna(subset=['state','stress','rho'])
    long['stress_band']=pd.cut(long.stress,[0,.25,.5,.75,1],include_lowest=True,labels=['0–0.25','0.25–0.50','0.50–0.75','0.75–1'])
    def summarize(group):
        return long.groupby(['feature_a','feature_b','method',group],observed=True).rho.agg(n='count',mean='mean',median='median',std='std')
    return dict(panel=panel,paths=paths,by_state=summarize('state'),by_stress=summarize('stress_band'),figures=figures,skipped=skipped)

def _regime_table(regimes, index):
    reg=regimes[['Date','state','stress']].copy() if 'Date' in regimes else regimes[['state','stress']].copy()
    dates=pd.DatetimeIndex(pd.to_datetime(reg.pop('Date') if 'Date' in reg else reg.index))
    if dates.hasnans or dates.tz!=index.tz: raise ValueError('Check regime dates and timezone')
    reg.index=dates.normalize()
    if reg.index.has_duplicates or index.normalize().has_duplicates: raise ValueError('Duplicate daily dates')
    reg=reg.apply(pd.to_numeric,errors='raise').astype(float)
    if np.isinf(reg.to_numpy(float)).any() or not reg.stress.dropna().between(0,1).all(): raise ValueError('Invalid stress or state')
    s=reg.state.dropna()
    if (s.lt(0)|(s%1!=0)).any(): raise ValueError('State must be a nonnegative integer')
    reg=reg.reindex(index.normalize()); reg.index=index
    return reg


def _regime_bootstrap(x, y, state, states, methods, min_n, n_boot, block_length, confidence, k, seed):
    from itertools import combinations
    z=np.column_stack([x,y,state]); n=len(z)
    if not n_boot or n<2*block_length: return []
    rng=np.random.default_rng(seed)
    def estimates(v):
        out=np.full((len(states),len(methods)),np.nan)
        for i,s in enumerate(states):
            q=v[(v[:,2]==s)&np.isfinite(v[:,:2]).all(axis=1),:2]
            if len(q)>=min_n and np.std(q,axis=0).min()>0:
                out[i]=[_measure(q[:,0],q[:,1],m,k,seed) for m in methods]
        return out
    est=estimates(z)
    reps=np.array([estimates(z[_block_indices(n,block_length,rng)]) for _ in range(n_boot)])
    rows=[]
    for i,j in combinations(range(len(states)),2):
        for h,m in enumerate(methods):
            r1,r2=est[i,h],est[j,h]; diff=r2-r1
            boot=reps[:,j,h]-reps[:,i,h]; boot=boot[np.isfinite(boot)]
            lo=hi=p=np.nan
            if np.isfinite(diff) and len(boot)>=max(20,int(.8*n_boot)):
                lo,hi=np.quantile(boot,[(1-confidence)/2,(1+confidence)/2]); p=(1+np.sum(np.abs(boot-diff)>=abs(diff)))/(1+len(boot))
            rows.append(dict(state_1=states[i],state_2=states[j],method=m,corr_1=r1,corr_2=r2,difference=diff,ci_low=lo,ci_high=hi,p_bootstrap=p,valid_boot=len(boot),n_1=int(((z[:,2]==states[i])&np.isfinite(z[:,:2]).all(axis=1)).sum()),n_2=int(((z[:,2]==states[j])&np.isfinite(z[:,:2]).all(axis=1)).sum())))
    return rows


def _stress_regression(rho, stress, min_n, hac_lags, confidence):
    from statsmodels.stats.sandwich_covariance import S_hac_simple
    q=pd.concat([rho.rename('rho'),stress.rename('stress')],axis=1).replace([np.inf,-np.inf],np.nan)
    valid=q.notna().all(axis=1).to_numpy(); z=q.loc[valid]; n=len(z)
    row=dict(n=n,status='insufficient or constant data',hac_lags=min(hac_lags,max(0,len(q)-1)),pearson=np.nan,spearman=np.nan,alpha=np.nan,beta=np.nan,hac_se=np.nan,ci_low=np.nan,ci_high=np.nan,p_hac=np.nan,r2=np.nan)
    if n<min_n or z.nunique().min()<2: return row
    X=sm.add_constant(z.stress.to_numpy(),has_constant='add'); fit=sm.OLS(z.rho.to_numpy(),X).fit()
    scores=np.zeros((len(q),2)); scores[valid]=X*fit.resid[:,None]
    inv=np.linalg.inv(X.T@X); cov=inv@S_hac_simple(scores,nlags=min(hac_lags,len(q)-1))@inv*n/(n-2)
    se=np.sqrt(max(0.,cov[1,1])); beta=fit.params[1]; crit=stats.norm.ppf((1+confidence)/2)
    row.update(status='ok' if se>0 else 'zero HAC variance',pearson=z.rho.corr(z.stress),spearman=z.rho.corr(z.stress,method='spearman'),alpha=fit.params[0],beta=beta,hac_se=se,ci_low=beta-crit*se,ci_high=beta+crit*se,p_hac=2*stats.norm.sf(abs(beta/se)) if se>0 else np.nan,r2=fit.rsquared)
    return row


def regime_conditional_dependence(results, regimes, features=None, *, methods=METHODS, matrix_methods=('pearson','spearman'), min_n=60, n_boot=499, block_length=20, confidence=.95, correction='fdr_by', k=5, seed=42, quantiles=(.90,.95,.975), hac_lags=20, test_only=True, regime_train_end=None, plots=True, plot_features=None, show=True):
    import matplotlib.pyplot as plt
    if min_n<60 or k<1 or k>=min_n or (n_boot!=0 and n_boot<20) or block_length<2 or hac_lags<0 or not 0<confidence<1: raise ValueError('Invalid settings')
    methods=(methods,) if isinstance(methods,str) else tuple(methods)
    matrix_methods=(matrix_methods,) if isinstance(matrix_methods,str) else tuple(matrix_methods)
    if not methods or not set(methods+matrix_methods)<=set(METHODS): raise ValueError('Invalid methods')
    adjust_pvalues([.5],correction,alpha=1-confidence)
    a,b=results['data']['a'],results['data']['b']; idx=a.index
    if not isinstance(idx,pd.DatetimeIndex) or not idx.equals(b.index) or idx.has_duplicates or not idx.is_monotonic_increasing: raise ValueError('Use aligned, sorted pairwise results')
    cols=list(results['features']) if features is None else ([features] if isinstance(features,str) else list(features))
    if not cols or len(cols)!=len(set(cols)) or not set(cols)<=set(results['features']): raise ValueError('Invalid features')
    pairs={p:r for p,r in results['pairs'].items() if set(p)<=set(cols)}
    if not pairs: raise ValueError('No selected feature pairs in results')
    plot_set=set(cols) if plot_features is None else ({plot_features} if isinstance(plot_features,str) else set(plot_features))
    if not plot_set<=set(cols): raise ValueError('Invalid plot_features')
    reg=_regime_table(regimes,idx); issues=[]; figures={}
    def note(scope,analysis,message): issues.append(dict(scope=scope,analysis=analysis,message=str(message)))
    def attempt(scope,analysis,fn,*args,**kw):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try: value=fn(*args,**kw)
            except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError,ZeroDivisionError) as e: note(scope,analysis,e); value=None
        for w in dict.fromkeys(str(w.message) for w in caught): note(scope,analysis,w)
        return value
    ends=[pd.Timestamp(r['sample']['train_end']) for r in pairs.values() if 'sample' in r]
    ends.extend(pd.Timestamp(r['dcc']['train_end']) for r in pairs.values() if r.get('dcc') is not None)
    base_cca=results.get('cca')
    if base_cca is not None: ends.append(pd.Timestamp(base_cca['train_end']))
    if test_only and not ends: raise ValueError('No pairwise calibration boundary')
    pair_end=max(ends) if ends else idx[int(.7*len(idx))-1]
    evaluation_end=max(pair_end,pd.Timestamp(regime_train_end)) if regime_train_end is not None else pair_end
    evaluation=idx[idx>evaluation_end] if test_only else idx
    if not len(evaluation): raise ValueError('Empty evaluation period')
    states=sorted(reg.state.dropna().astype(int).unique().tolist())
    a,b,reg=a.reindex(evaluation),b.reindex(evaluation),reg.reindex(evaluation)
    if not reg.state.notna().any(): raise ValueError('No aligned regime states in evaluation period')
    groups={'Full':reg.state.notna(),**{f'State {s}':reg.state.eq(s) for s in states}}
    out=dict(coverage=pd.DataFrame([dict(regime=g,n_dates=int(m.sum()),n_stress=int((m&reg.stress.notna()).sum())) for g,m in groups.items()]).set_index('regime'),matrices={},figures=figures)
    out['settings']=dict(test_only=test_only,pairwise_train_end=pair_end,evaluation_start=evaluation[0],evaluation_end=evaluation[-1],regime_train_end=regime_train_end,n_dates=len(evaluation),n_missing_state=int(reg.state.isna().sum()),n_missing_stress=int(reg.stress.isna().sum()),block_length=block_length,n_boot=n_boot,confidence=confidence,correction=correction)
    if test_only and regime_train_end is None: note('global','evaluation','HMM calibration end not supplied; only pairwise holdout boundary verified')
    if n_boot and len(evaluation)<2*block_length: note('global','bootstrap','Evaluation period too short for requested block length')
    if len(states)<2: note('global','bootstrap','Only one state available; no regime comparison possible')
    if (evaluation.to_series().diff().dt.days>7).any(): note('global','calendar','Calendar gaps >7 days: inspect session continuity before block/HAC inference')
    tables={name:[] for name in ('pair_coverage','static','tail_dependence','copulas','partial','cca','rv','regime_comparison','stress_analysis')}
    def add(name,tab,**labels):
        if tab is not None:
            if isinstance(tab,dict): tab=pd.DataFrame([tab])
            tables[name].append(tab.reset_index().assign(**labels) if not isinstance(tab.index,pd.RangeIndex) else tab.assign(**labels))
    def save(key,fig):
        fig.tight_layout(); figures[key]=fig
        if show: plt.show()
        plt.close(fig)
    surface_cols=[c for c in cols if c!='SPOT']
    if surface_cols:
        for g,mask in groups.items():
            for m in matrix_methods:
                mat=attempt(g,m,cross_asset_matrix,a.loc[mask],b.loc[mask],method=m,columns_a=surface_cols,columns_b=surface_cols,min_n=min_n,common_sample=True,p_method='none',k=k,seed=seed)
                if mat is not None: out['matrices'][g,m]=mat
        if plots:
            for m in matrix_methods:
                available=[g for g in groups if (g,m) in out['matrices']]
                if not available: continue
                fig,axes=plt.subplots(1,len(available),figsize=(5*len(available),4.8),squeeze=False)
                for g,ax in zip(available,axes.ravel()): plot_dependence_matrix(out['matrices'][g,m]['estimate'],title=f'{m} | {g}',signed=m not in ('mutual_information','distance_correlation'),ax=ax)
                save(('matrices',m),fig)
        if base_cca is None or list(base_cca['weights_a'].index)!=surface_cols or list(base_cca['weights_b'].index)!=surface_cols:
            cfg=results.get('settings',{})
            base_cca=attempt('global','CCA calibration',surface_dependence,results['data']['a'],results['data']['b'],columns_a=surface_cols,columns_b=surface_cols,train_end=pair_end,ridge=cfg.get('ridge',.1),n_components=min(cfg.get('n_components',3),len(surface_cols)))
        if base_cca is not None:
            sa=base_cca['scores_a'].reindex(evaluation); sb=base_cca['scores_b'].reindex(evaluation)
            aa=(a[surface_cols]-base_cca['mean_a'])/base_cca['scale_a']; bb=(b[surface_cols]-base_cca['mean_b'])/base_cca['scale_b']
            valid=np.isfinite(aa).all(axis=1)&np.isfinite(bb).all(axis=1)&np.isfinite(sa).all(axis=1)&np.isfinite(sb).all(axis=1)
            for g,mask in groups.items():
                ok=mask&valid; n=int(ok.sum()); u=aa.loc[ok].to_numpy(); v=bb.loc[ok].to_numpy()
                for c in sa.columns: add('cca',dict(regime=g,component=c,estimate=sa.loc[ok,c].corr(sb.loc[ok,c]) if n>=min_n and sa.loc[ok,c].nunique()>1 and sb.loc[ok,c].nunique()>1 else np.nan,n=n))
                rv=np.nan
                if n>=min_n:
                    u=u-u.mean(axis=0); v=v-v.mean(axis=0); den=np.linalg.norm(u.T@u,'fro')*np.linalg.norm(v.T@v,'fro')
                    if den>0: rv=float(np.clip(np.linalg.norm(u.T@v,'fro')**2/den,0,1))
                add('rv',dict(regime=g,estimate=rv,n=n))
            out['settings']['cca_train_end']=base_cca['train_end']
    controls=pd.DataFrame({'return_A':a.SPOT,'return_B':b.SPOT}) if 'SPOT' in a and 'SPOT' in b else None
    paths={}; signed=tuple(m for m in methods if m in ('pearson','spearman','kendall'))
    for (ca,cb),r in pairs.items():
        labels=dict(feature_a=ca,feature_b=cb); scope=f'{ca} vs {cb}'; x=a[ca]; y=b[cb]
        for g,mask in groups.items():
            xy=pd.concat([x[mask].rename('X'),y[mask].rename('Y')],axis=1).replace([np.inf,-np.inf],np.nan).dropna(); n=len(xy)
            add('pair_coverage',dict(regime=g,n=n,n_dates=int(mask.sum()),**labels))
            if n<min_n or xy.nunique().min()<2:
                note(f'{scope} | {g}','static','Insufficient or constant paired data'); continue
            kw=dict(regime=g,**labels)
            add('static',attempt(scope,g,dependence_measures,xy.X,xy.Y,methods=methods,k=k,seed=seed),**kw)
            add('tail_dependence',attempt(scope,g,tail_dependence,xy.X,xy.Y,quantiles=quantiles,n_boot=0,seed=seed),**kw)
            add('copulas',attempt(scope,g,fit_copulas,xy.X,xy.Y),**kw)
            if controls is not None and 'SPOT' not in (ca,cb):
                ctrl=controls.reindex(xy.index).replace([np.inf,-np.inf],np.nan).dropna()
                if len(ctrl)>=min_n:
                    p=attempt(scope,g,partial_dependence,xy.X.reindex(ctrl.index),xy.Y.reindex(ctrl.index),ctrl,n_boot=0)
                    if p is not None: add('partial',{j:p[j] for j in ('partial_corr','beta_x','r2','n')},**kw)
                else: note(f'{scope} | {g}','partial','Insufficient complete controls')
        if signed and len(states)>1:
            rows=_regime_bootstrap(x.to_numpy(float),y.to_numpy(float),reg.state.to_numpy(float),states,signed,min_n,n_boot,block_length,confidence,k,seed)
            if rows: add('regime_comparison',pd.DataFrame(rows),**labels)
        parts=[]
        if r.get('rolling') is not None: parts.append(r['rolling'])
        if r.get('ewma') is not None: parts.append(r['ewma']['correlation'].rename('ewma'))
        if r.get('dcc') is not None: parts.append(r['dcc']['path']['rho_dcc'])
        if not parts: note(scope,'dynamic','No dynamic estimates available'); continue
        z=pd.concat(parts,axis=1).reindex(evaluation).join(reg); rho_cols=[c for c in z if c not in ('state','stress')]
        paths[ca,cb]=z
        for m in rho_cols:
            fit=attempt(scope,m,_stress_regression,z[m],z.stress,min_n,hac_lags,confidence)
            add('stress_analysis',fit,method=m,**labels)
            if fit is not None and fit['status']!='ok': note(scope,m,fit['status'])
        if plots and {ca,cb}<=plot_set:
            fig,ax=plt.subplots(3,1,figsize=(12,7),sharex=True)
            z[rho_cols].plot(ax=ax[0],title=scope); ax[0].set(ylabel='Correlation',ylim=(-1.05,1.05))
            z.stress.plot(ax=ax[1],color='tab:orange'); ax[1].set(ylabel='Stress',ylim=(-.02,1.02))
            z.state.plot(ax=ax[2],drawstyle='steps-post'); ax[2].set(ylabel='State',yticks=states)
            save(('dynamic',ca,cb),fig)
            fig,axes=plt.subplots(int(np.ceil(len(rho_cols)/2)),2,figsize=(10,3*int(np.ceil(len(rho_cols)/2))),squeeze=False)
            for m,ax in zip(rho_cols,axes.ravel()):
                q=z[[m,'stress']].dropna(); ax.scatter(q.stress,q[m],s=7,alpha=.25); ax.set(title=m,xlabel='Stress',ylabel='Correlation',xlim=(-.02,1.02),ylim=(-1.05,1.05))
                if len(q)>=min_n and q.stress.nunique()>1:
                    beta,alpha=np.polyfit(q.stress,q[m],1); xx=np.array([q.stress.min(),q.stress.max()]); ax.plot(xx,alpha+beta*xx,color='tab:red')
            for ax in axes.ravel()[len(rho_cols):]: ax.set_visible(False)
            save(('stress',ca,cb),fig)
    for name,parts in tables.items(): out[name]=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame()
    for name,pcol in [('regime_comparison','p_bootstrap'),('stress_analysis','p_hac')]:
        if pcol in out[name]:
            adj=adjust_pvalues(out[name][pcol],correction,alpha=1-confidence); out[name]['p_adjusted']=adj.p_adjusted; out[name]['reject']=adj.reject
    panel=pd.concat(paths,names=['feature_a','feature_b','date']) if paths else pd.DataFrame()
    by_state=by_stress=pd.DataFrame()
    if paths:
        long=panel.reset_index().melt(id_vars=['feature_a','feature_b','date','state','stress'],var_name='method',value_name='rho').dropna(subset=['rho'])
        long['stress_band']=pd.cut(long.stress,[0,.25,.5,.75,1],include_lowest=True,labels=['0–0.25','0.25–0.50','0.50–0.75','0.75–1'])
        def summarize(group): return long.groupby(['feature_a','feature_b','method',group],observed=True).rho.agg(n='count',mean='mean',median='median',std='std')
        by_state=summarize('state'); by_stress=summarize('stress_band')
    out['dynamic']=dict(paths=paths,panel=panel,by_state=by_state,by_stress=by_stress)
    out['issues']=pd.DataFrame(issues,columns=['scope','analysis','message'])
    return out
