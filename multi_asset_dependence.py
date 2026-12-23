"""Multi-asset volatility-surface dependence. Requires pairwise_dependence.py.
All factor parameters are fitted on training dates only. Descriptive analyses
use matched held-out observations by default; no iid significance claims.
"""
from itertools import combinations
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.covariance import LedoitWolf, OAS, GraphicalLasso
import pairwise_dependence as dep


# def prepare_multi_assets(assets, features=None, *, iv_change='difference', max_gap_days=7, input_mode='levels'):
#     """Canonical dated asset frames; intersect ALL calendars before differencing.
#     input_mode='changes' accepts already synchronized changes; never difference twice.
#     """
#     if max_gap_days is not None and max_gap_days<1: raise ValueError('max_gap_days must be positive')
#     if len(assets)<3: raise ValueError('Supply at least three assets')
#     if any(not isinstance(k,str) or not k for k in assets): raise ValueError('Use nonempty string asset names')
#     if input_mode not in ('levels','changes'): raise ValueError('Invalid input_mode')
#     cols=[c for c in dep.SURFACE_COLUMNS if all(c in a for a in assets.values())] if features is None else ([features] if isinstance(features,str) else list(features))
#     if not cols or len(set(cols))!=len(cols) or not set(cols)<=set(dep.DEFAULT_COLUMNS): raise ValueError('Supply unique canonical features')
#     raw={}
#     for name,a in assets.items():
#         if input_mode=='levels': raw[name]=dep.standardize_asset(a,date_col=None,required=cols)
#         else:
#             if not isinstance(a.index,pd.DatetimeIndex) or a.index.has_duplicates or a.index.hasnans: raise ValueError('Unique dated input required')
#             raw[name]=a[cols].astype(float).sort_index().replace([np.inf,-np.inf],np.nan)
#     idx=next(iter(raw.values())).index
#     for a in raw.values():
#         if a.index.tz!=idx.tz: raise ValueError('Normalize information timestamps first')
#         idx=idx.intersection(a.index)
#     idx=idx.sort_values()
#     if len(idx)<3: raise ValueError('Insufficient shared dates')
#     aligned={k:a.reindex(idx) for k,a in raw.items()}
#     changes={k:dep.prepare_pair(a,a,iv_change=iv_change,max_gap_days=max_gap_days)[0] if input_mode=='levels' else a.copy() for k,a in aligned.items()}
#     panel=pd.concat(changes,axis=1,names=['asset','feature']).rename_axis('date')
#     quality=pd.DataFrame({'original_rows':{k:len(a) for k,a in raw.items()},'shared_rows':len(idx),'complete_asset_rows':{k:int(a.notna().all(axis=1).sum()) for k,a in changes.items()}})
#     return dict(panel=panel,assets=changes,features=cols,quality=quality,complete=panel.notna().all(axis=1))

def prepare_multi_assets(assets, features=None, *,
                         iv_change='difference',
                         max_gap_days=7,
                         input_mode='levels'):

    cols = list(dep.SURFACE_COLUMNS) if features is None else (
        [features] if isinstance(features, str) else list(features)
    )

    raw = {}

    for name, df in assets.items():
        a = df.copy()

        if 'Date' in a.columns:
            a = a.set_index('Date')

        a.index = pd.to_datetime(a.index)
        a = a.sort_index()
        a = a[cols].astype(float)
        raw[name] = a.replace([np.inf, -np.inf], np.nan)

    idx = next(iter(raw.values())).index

    for a in raw.values():
        idx = idx.intersection(a.index)

    idx = idx.sort_values()

    aligned = {k: a.reindex(idx) for k, a in raw.items()}

    changes = {
        k: dep.prepare_pair(
            a, a,
            iv_change=iv_change,
            max_gap_days=max_gap_days
        )[0] if input_mode == 'levels' else a.copy()
        for k, a in aligned.items()
    }

    panel = pd.concat(changes, axis=1, names=['asset', 'feature'])
    panel = panel.rename_axis('date')

    quality = pd.DataFrame({
        'original_rows': {k: len(a) for k, a in raw.items()},
        'shared_rows': len(idx),
        'complete_asset_rows': {
            k: int(a.notna().all(axis=1).sum())
            for k, a in changes.items()
        }
    })

    return dict(
        panel=panel,
        assets=changes,
        features=cols,
        quality=quality,
        complete=panel.notna().all(axis=1)
    )


def _split(panel, train_end=None, train_fraction=.7):
    good=panel.dropna().index
    if not 0<train_fraction<1: raise ValueError('Invalid train_fraction')
    if len(good)<90: raise ValueError('Need at least 90 complete common observations')
    end=good[max(0,int(len(good)*train_fraction)-1)] if train_end is None else pd.Timestamp(train_end)
    if (good<=end).sum()<60 or (good>end).sum()<20: raise ValueError('Need >=60 train and >=20 test complete rows')
    return end


def _factor_output(panel, scaler, scores, loadings, **extra):
    z=pd.DataFrame(scaler.transform(panel),index=panel.index,columns=panel.columns)
    common_z=pd.DataFrame(scores.to_numpy()@loadings.to_numpy().T,index=panel.index,columns=panel.columns)
    common=pd.DataFrame(scaler.inverse_transform(common_z),index=panel.index,columns=panel.columns)
    return dict(scores=scores,loadings=loadings,common=common,residuals=panel-common,standardized=z,common_standardized=common_z,scaler=scaler,**extra)


def global_pca(panel, train_end, n_components=None, *, variance_target=.8, max_components=8):
    """Train-only PCA on standardized changes. Complete rows only for scores.
    common includes training mean; residual + common reconstructs observed data.
    """
    train=panel.loc[:train_end].dropna(); p=panel.shape[1]
    if len(train)<max(30,p//2) or (train.std()<=1e-14).any(): raise ValueError('Insufficient train rows or constant features')
    if not 0<variance_target<=1 or max_components<1: raise ValueError('Invalid component settings')
    sc=StandardScaler().fit(train); z=sc.transform(train); model=PCA(svd_solver='full').fit(z)
    rank=int(np.linalg.matrix_rank(z)); limit=min(rank,p-1,len(train)-1)
    if limit<1: raise ValueError('No nontrivial factor decomposition')
    k=min(limit,max_components,int(np.searchsorted(np.cumsum(model.explained_variance_ratio_),variance_target)+1)) if n_components is None else int(n_components)
    if not 1<=k<=limit: raise ValueError(f'n_components must be in [1,{limit}]')
    w=model.components_[:k].T.copy(); w*=np.where(w[np.argmax(abs(w),axis=0),np.arange(k)]<0,-1.,1.)
    labels=[f'PC{i+1}' for i in range(k)]; load=pd.DataFrame(w,index=panel.columns,columns=labels)
    scores=pd.DataFrame(np.nan,index=panel.index,columns=labels); valid=panel.notna().all(axis=1)
    scores.loc[valid]=sc.transform(panel.loc[valid])@w
    spectrum=pd.DataFrame({'explained':model.explained_variance_ratio_,'cumulative':np.cumsum(model.explained_variance_ratio_)})
    spectrum.index=[f'PC{i+1}' for i in range(len(spectrum))]
    return _factor_output(panel,sc,scores,load,model=model,n_components=k,spectrum=spectrum,train_end=train_end)


def _adjacent(idx, max_gap_days=7):
    return np.asarray(idx.to_series().diff().dt.total_seconds().div(86400).le(max_gap_days))


def dynamic_factor_model(panel, train_end, n_components=None, *, pca=None, variance_target=.8, max_components=8, max_gap_days=7):
    """Two-step approximate DFM: PCA loadings, diagonal AR(1) factors, diagonal
    idiosyncratic noise, then causal Kalman filtering. NOT joint ML/EM.
    Parameters fixed after training. Missing measurements are skipped, not filled.
    A long calendar gap resets the filter to its stationary prior.
    """
    pc=global_pca(panel,train_end,n_components,variance_target=variance_target,max_components=max_components) if pca is None else pca
    if pc['train_end']!=train_end or not pc['loadings'].index.equals(panel.columns) or not pc['scores'].index.equals(panel.index): raise ValueError('PCA fit must use same panel and train boundary')
    sc=pc['scaler']; w=pc['loadings'].to_numpy(); f=pc['scores'].to_numpy(); k=w.shape[1]
    z=sc.transform(panel); tr=np.asarray(panel.index<=train_end); adj=_adjacent(panel.index,max_gap_days)
    ok=tr[1:]&tr[:-1]&adj[1:]&np.isfinite(f[1:]).all(1)&np.isfinite(f[:-1]).all(1)
    if ok.sum()<30: raise ValueError('Too few adjacent training factor observations')
    prev,cur=f[:-1][ok],f[1:][ok]
    phi=np.clip((prev*cur).sum(0)/np.maximum((prev**2).sum(0),1e-12),-.98,.98)
    q=np.maximum(np.mean((cur-prev*phi)**2,axis=0),1e-6)
    complete=tr&np.isfinite(z).all(1); r=np.maximum(np.mean((z[complete]-f[complete]@w.T)**2,axis=0),1e-5)
    A=np.diag(phi); Q=np.diag(q); P0=np.diag(q/(1-phi**2)); I=np.eye(k); m=np.zeros(k); P=P0.copy(); filtered=[]; predicted=[]
    for t,row in enumerate(z):
        if not adj[t]: m=np.zeros(k); P=P0.copy()
        else: m=A@m; P=A@P@A.T+Q
        predicted.append(m.copy()); obs=np.isfinite(row)
        if obs.any():
            H=w[obs]; R=np.diag(r[obs]); K=np.linalg.solve(H@P@H.T+R,H@P).T
            m=m+K@(row[obs]-H@m); J=I-K@H; P=J@P@J.T+K@R@K.T; P=(P+P.T)/2
        filtered.append(m.copy())
    labels=[f'F{i+1}' for i in range(k)]; scores=pd.DataFrame(filtered,index=panel.index,columns=labels)
    load=pd.DataFrame(w,index=panel.columns,columns=labels); prior=pd.DataFrame(predicted,index=panel.index,columns=labels)
    return _factor_output(panel,sc,scores,load,train_end=train_end,n_components=k,ar=pd.Series(phi,index=labels),factor_noise=pd.Series(q,index=labels),measurement_noise=pd.Series(r,index=panel.columns),predicted_scores=prior,estimator='two_step_PCA_AR1_Kalman')


def factor_decomposition(fit, dates=None):
    """Variance identity Var(z)=Var(common)+Var(residual)+2Cov(common,residual).
    R2 about training mean (zero standardized baseline), may be negative OOS.
    """
    z=fit['standardized']; c=fit['common_standardized']
    if dates is not None: z,c=z.loc[dates],c.loc[dates]
    ok=z.notna().all(1)&c.notna().all(1); z,c=z.loc[ok],c.loc[ok]; e=z-c
    v=z.var(ddof=0); vc=c.var(ddof=0); ve=e.var(ddof=0); cross=2*((c-c.mean())*(e-e.mean())).mean()
    return pd.DataFrame({'n':len(z),'total_variance':v,'common_variance':vc,'residual_variance':ve,'cross_term':cross,'common_share':vc/v.replace(0,np.nan),'r2_train_baseline':1-e.pow(2).sum()/z.pow(2).sum().replace(0,np.nan)})


def _precision(frame, estimator, ridge=.1, glasso_alpha=.05):
    """Descriptive covariance estimate on the given sample, standardized within it."""
    x=frame.dropna(); p=x.shape[1]; n=len(x)
    if n<max(20,2) or p<2 or (x.std()<=1e-14).any(): raise ValueError('Insufficient observations or constant feature')
    z=StandardScaler().fit_transform(x); s=z.T@z/n; shrinkage=np.nan
    if estimator=='empirical':
        if n<=p or np.linalg.cond(s)>1e10: raise ValueError('Empirical covariance singular/ill-conditioned')
        cov=s
    elif estimator=='ridge':
        if ridge<=0: raise ValueError('ridge must be positive')
        cov=s+ridge*np.eye(p)
    elif estimator in ('ledoit_wolf','oas'):
        m=(LedoitWolf() if estimator=='ledoit_wolf' else OAS()).fit(z); cov=m.covariance_; shrinkage=m.shrinkage_
    elif estimator=='graphical_lasso':
        if glasso_alpha<=0: raise ValueError('glasso_alpha must be positive')
        cov=GraphicalLasso(alpha=glasso_alpha,max_iter=500).fit(z).covariance_
    else: raise ValueError('Unknown precision estimator')
    omega=np.linalg.solve(cov,np.eye(p)); a=-omega/np.sqrt(np.outer(np.diag(omega),np.diag(omega))); np.fill_diagonal(a,1)
    return dict(partial=pd.DataFrame(np.clip(a,-1,1),index=x.columns,columns=x.columns),pearson=x.corr(),precision=pd.DataFrame(omega,index=x.columns,columns=x.columns),n=n,condition=float(np.linalg.cond(cov)),shrinkage=shrinkage)


def partial_correlation_matrix(frame, estimators=('empirical','ridge','ledoit_wolf'), *, ridge=.1, glasso_alpha=.05):
    """All-other-variable partial correlations; shrinkage versions are regularized estimates."""
    out,errors={},{}
    for method in estimators:
        try: out[method]=_precision(frame,method,ridge,glasso_alpha)
        except (ValueError,np.linalg.LinAlgError,FloatingPointError) as e: errors[method]=str(e)
    return dict(estimates=out,errors=errors)


def _groups(panel, features, levels):
    for f in features:
        if 'feature' in levels: yield ('feature',f),panel.loc[:,panel.columns.get_level_values('feature')==f]
    if 'family' in levels:
        for family in ('IV','SMILE','CURVE'):
            cols=panel.columns.get_level_values('feature').str.startswith(family+'_')
            if cols.any(): yield ('family',family),panel.loc[:,cols]
    if 'full' in levels: yield ('full','all'),panel


def multi_asset_partial(panel, features, train_end, *, estimators=('empirical','ridge','ledoit_wolf'), levels=('feature','family','full'), ridge=.1, glasso_alpha=.05):
    """Matched complete sample for every scope; estimates train and test separately."""
    if not set(levels)<= {'feature','family','full'}: raise ValueError('Invalid partial matrix level')
    panel=panel.where(panel.notna().all(axis=1),np.nan); out={}
    for key,frame in _groups(panel,features,levels):
        out[key]={seg:partial_correlation_matrix(q,estimators,ridge=ridge,glasso_alpha=glasso_alpha) for seg,q in [('train',frame.loc[:train_end]),('test',frame.loc[frame.index>train_end])]}
    return out


def _valid_regimes(regimes,index):
    if regimes is None: return None
    if not isinstance(regimes.index,pd.DatetimeIndex) or regimes.index.has_duplicates or regimes.index.hasnans or regimes.index.tz!=index.tz: raise ValueError('Use unique HMM dates and matching timezone')
    r=regimes[['state','stress']].apply(pd.to_numeric,errors='raise').copy()
    if not r.stress.dropna().between(0,1).all() or not (r.state.dropna()>=0).all() or not (r.state.dropna()%1==0).all(): raise ValueError('Invalid HMM state/stress')
    r['stress_band']=pd.cut(r.stress,[0,.25,.5,.75,1],include_lowest=True,labels=['low','mid_low','mid_high','high'])
    return r.reindex(index)


def regime_factor_analysis(fits, regimes, train_end, *, min_n=30):
    """Fixed factors; descriptive decomposition on held-out dates, by state/stress."""
    rows=[]
    for name,fit in fits.items():
        r=_valid_regimes(regimes,fit['scores'].index); r=r.loc[r.index>train_end]
        for col in ('state','stress_band'):
            for label,g in r.dropna(subset=[col]).groupby(col,observed=True):
                d=factor_decomposition(fit,g.index); n=int(d.n.iloc[0]); total=d.total_variance.sum()
                if n<min_n or total<=0: continue
                rows.append(dict(model=name,group=col,regime=label,n=n,common_share=d.common_variance.sum()/total,residual_share=d.residual_variance.sum()/total,cross_share=d.cross_term.sum()/total,mean_stress=g.stress.mean()))
    return pd.DataFrame(rows,columns=['model','group','regime','n','common_share','residual_share','cross_share','mean_stress'])


def factor_stability(panel, fit, train_end):
    """Fixed train PCA directions; compare test explained variance and subspaces.
    Test PCA is descriptive diagnostic only, never used to construct residuals.
    """
    test=panel.loc[panel.index>train_end].dropna(); z=fit['scaler'].transform(test); w=fit['loadings'].to_numpy(); k=w.shape[1]
    if len(z)<=k: raise ValueError('Insufficient test rows for stability')
    centered=z-z.mean(0); tw=PCA(n_components=k).fit(centered).components_.T
    cos=np.linalg.svd(w.T@tw,compute_uv=False).clip(0,1)
    denom=np.sum(centered**2)
    return dict(principal_angles_deg=np.degrees(np.arccos(cos)),train_explained=float(fit['spectrum'].explained.iloc[:k].sum()),test_fixed_explained=float(np.sum((centered@w)**2)/denom) if denom>0 else np.nan)


def _leave_pair_out(panel, pair, train_end, n_components, use_dfm):
    other=panel.loc[:,~panel.columns.get_level_values('asset').isin(pair)]; targets=panel.loc[:,panel.columns.get_level_values('asset').isin(pair)]
    k=min(n_components,other.shape[1]-1)
    if k<1: raise ValueError('Leave-pair-out requires at least two external features')
    pc=global_pca(other,train_end,k); fits={'pca_external':pc}
    if use_dfm: fits['dfm_external']=dynamic_factor_model(other,train_end,pca=pc)
    out={}
    for name,f in fits.items():
        scores=f['scores']; good=(scores.index<=train_end)&scores.notna().all(1)&targets.notna().all(1)
        X=np.column_stack([np.ones(len(scores)),scores.to_numpy()]); beta=np.linalg.lstsq(X[good],targets.loc[good].to_numpy(),rcond=None)[0]
        out[name]=targets-pd.DataFrame(X@beta,index=targets.index,columns=targets.columns)
    return out


def residual_dependence(panel, fits, train_end, *, features=None, methods=dep.METHODS, detail_features=('IV_3M',), windows=(21,63), tails=True, copulas=True, ewma=True, dcc=False, use_external=False, cca=True, seed=42):
    """Compare original and residual dependence on identical complete dates.
    Detailed tail/copula/rolling outputs only for detail_features. No iid tests.
    Optional external factors exclude both assets of each pair (training regression).
    """
    features=list(dict.fromkeys(panel.columns.get_level_values('feature'))) if features is None else ([features] if isinstance(features,str) else list(features))
    detail_features=(detail_features,) if isinstance(detail_features,str) else tuple(detail_features)
    names=list(dict.fromkeys(panel.columns.get_level_values('asset'))); rows=[]; whole=[]; details={}; errors={}
    for pair in combinations(names,2):
        versions={'original':panel,**{name:f['residuals'] for name,f in fits.items()}}
        if use_external:
            try: versions.update(_leave_pair_out(panel,pair,train_end,fits['pca']['n_components'],'dfm' in fits))
            except (ValueError,np.linalg.LinAlgError) as e: errors[(pair,'external')]=str(e)
        a,b=pair; cols=[(n,c) for n in pair for c in features]
        valid=panel.notna().all(1)
        for v in versions.values(): valid &= v[cols].notna().all(1)
        test=valid&(panel.index>train_end)
        if test.sum()<20: errors[(pair,'sample')]='Fewer than 20 common held-out rows'; continue
        for name,v in versions.items():
            for f in features:
                x,y=v.loc[test,(a,f)],v.loc[test,(b,f)]
                try:
                    tab=dep.dependence_measures(x,y,methods=methods,seed=seed)
                    rows.extend(dict(asset_a=a,asset_b=b,feature=f,version=name,method=m,estimate=row.estimate,n=int(row.n)) for m,row in tab.iterrows())
                except ValueError as e: errors[(pair,name,f,'static')]=str(e)
                if f in detail_features:
                    d={}; details[(a,b,f,name)]=d
                    if tails:
                        try: d['tail']=dep.tail_dependence(x,y,n_boot=0)
                        except ValueError as e: errors[(pair,name,f,'tail')]=str(e)
                    if copulas:
                        try: d['copulas']=dep.fit_copulas(x,y)
                        except ValueError as e: errors[(pair,name,f,'copulas')]=str(e)
                    try: d['rolling']=dep.rolling_dependence(v[(a,f)].where(valid),v[(b,f)].where(valid),windows=windows).loc[panel.index>train_end]
                    except ValueError as e: errors[(pair,name,f,'rolling')]=str(e)
                    # EWMA/DCC remove missing rows internally: refuse internal holes.
                    ids=np.flatnonzero(valid.to_numpy()); contiguous=len(ids)>0 and valid.iloc[ids[0]:ids[-1]+1].all()
                    if (ewma or dcc) and not contiguous: errors[(pair,name,f,'dynamic')]='EWMA/DCC skipped: internal missing common rows'
                    if contiguous:
                        xx,yy=v.loc[valid,(a,f)],v.loc[valid,(b,f)]
                        if ewma:
                            try: d['ewma']=dep.ewma_dependence(xx,yy).loc[lambda q:q.index>train_end]
                            except ValueError as e: errors[(pair,name,f,'ewma')]=str(e)
                        if dcc:
                            try:
                                fit=dep.dcc_garch(xx,yy,train_end=train_end); d['dcc']=fit['path'].loc[lambda q:q.index>train_end]; d['dcc_params']=fit['dcc_params']
                            except (ValueError,RuntimeError,np.linalg.LinAlgError) as e: errors[(pair,name,f,'dcc')]=str(e)
            if cca:
                try:
                    c=dep.surface_dependence(v.loc[valid,a],v.loc[valid,b],columns_a=features,columns_b=features,train_end=train_end,n_components=min(3,len(features)))
                    for component,row in c['canonical_corr'].iterrows(): whole.append(dict(asset_a=a,asset_b=b,version=name,measure=component,train=row.train_corr,test=row.test_corr,n_test=c['n_test']))
                    whole.append(dict(asset_a=a,asset_b=b,version=name,measure='RV',train=c['rv']['train'],test=c['rv']['test'],n_test=c['n_test']))
                except (ValueError,np.linalg.LinAlgError) as e: errors[(pair,name,'CCA/RV')]=str(e)
    return dict(matched=pd.DataFrame(rows,columns=['asset_a','asset_b','feature','version','method','estimate','n']),whole_surface=pd.DataFrame(whole,columns=['asset_a','asset_b','version','measure','train','test','n_test']),details=details,errors=errors)


def external_surface_partial(panel, train_end, *, ridge=.1):
    """For each pair, control ALL features of all OTHER assets, not own features.
    Train-only ridge regressions of both surfaces on external surfaces; report
    held-out residual correlation and raw correlation on identical dates.
    Ridge residual correlation is not an exact classical partial correlation.
    """
    if ridge<0: raise ValueError('ridge must be nonnegative')
    x=panel.dropna(); train=x.loc[:train_end]; test=x.loc[x.index>train_end]
    names=list(dict.fromkeys(x.columns.get_level_values('asset'))); rows=[]
    for a,b in combinations(names,2):
        other=~x.columns.get_level_values('asset').isin((a,b)); controls=train.loc[:,other]; targets=train.loc[:,~other]
        if ridge==0 and (len(train)<=controls.shape[1]+1 or np.linalg.matrix_rank(controls-controls.mean())<controls.shape[1]): raise ValueError('OLS controls rank deficient; use positive ridge')
        sc=StandardScaler().fit(controls); reg=Ridge(alpha=ridge*len(train)).fit(sc.transform(controls),targets)
        truth=test.loc[:,~other]; pred=reg.predict(sc.transform(test.loc[:,other])); residual=truth-pd.DataFrame(pred,index=truth.index,columns=truth.columns)
        for f in x[a].columns:
            rows.append(dict(asset_a=a,asset_b=b,feature=f,n_train=len(train),n_test=len(test),n_controls=controls.shape[1],ridge=ridge,pearson=truth[a][f].corr(truth[b][f]),external_residual_corr=residual[a][f].corr(residual[b][f])))
    return pd.DataFrame(rows)


def plot_partial_comparison(partials, key=('feature','IV_3M'), segment='test', estimator='ledoit_wolf'):
    import matplotlib.pyplot as plt
    d=partials[key][segment]['estimates'][estimator]; fig,ax=plt.subplots(1,2,figsize=(12,5))
    for a,k,title in zip(ax,['pearson','partial'],['Pearson','Partial: '+estimator]):
        m=d[k].copy(); m.index=m.columns=[' / '.join(v) if isinstance(v,tuple) else str(v) for v in m.columns]
        dep.plot_dependence_matrix(m,title=title,annotate=len(m)<=8,ax=a)
    fig.tight_layout(); return fig


def run_multi_asset_analysis(assets, features=None, regimes=None, n_components=None, train_end=None, *, train_fraction=.7, input_mode='levels', iv_change='difference', max_gap_days=7, variance_target=.8, max_components=8, run_dfm=True, use_external=False, estimators=('empirical','ridge','ledoit_wolf'), levels=('feature','family','full'), ridge=.1, glasso_alpha=.05, methods=dep.METHODS, detail_features=('IV_3M',), windows=(21,63), tails=True, copulas=True, ewma=True, dcc=False, cca=True, min_regime_n=30, plots=True, seed=42):
    """One call for the multi-asset study; train-only factor extraction.
    All static residual comparisons use held-out dates. Partial matrices on test
    are descriptive estimates, not trained prediction features. No inference.
    """
    detail_features=(detail_features,) if isinstance(detail_features,str) else tuple(detail_features)
    data=prepare_multi_assets(assets,features,iv_change=iv_change,max_gap_days=max_gap_days,input_mode=input_mode); panel=data['panel']; end=_split(panel,train_end,train_fraction)
    pca=global_pca(panel,end,n_components,variance_target=variance_target,max_components=max_components); fits={'pca':pca}; errors={}
    if run_dfm:
        try: fits['dfm']=dynamic_factor_model(panel,end,pca=pca,max_gap_days=max_gap_days or 7)
        except (ValueError,np.linalg.LinAlgError,FloatingPointError) as e: errors['dfm']=str(e); warnings.warn('DFM skipped: '+str(e))
    partials=multi_asset_partial(panel,data['features'],end,estimators=estimators,levels=levels,ridge=ridge,glasso_alpha=glasso_alpha)
    residual=residual_dependence(panel,fits,end,features=data['features'],methods=methods,detail_features=detail_features,windows=windows,tails=tails,copulas=copulas,ewma=ewma,dcc=dcc,use_external=use_external,cca=cca,seed=seed)
    decomposition={name:{'train':factor_decomposition(f,panel.index[panel.index<=end]),'test':factor_decomposition(f,panel.index[panel.index>end])} for name,f in fits.items()}
    regime=regime_factor_analysis(fits,regimes,end,min_n=min_regime_n) if regimes is not None else pd.DataFrame()
    stability=factor_stability(panel,pca,end); figures={}
    if plots:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(11,4)); pca['spectrum'].explained.head(12).plot.bar(ax=ax[0],title='Training PCA explained variance'); pca['spectrum'].cumulative.plot(ax=ax[1],title='Cumulative explained variance'); ax[1].axhline(variance_target,ls='--',color='gray'); fig.tight_layout(); figures['spectrum']=fig
        fig,ax=plt.subplots(figsize=(12,4)); pca['scores'].plot(ax=ax,alpha=.8); ax.axvline(end,color='gray',ls='--'); ax.set_title('Global PCA factor scores'); fig.tight_layout(); figures['scores']=fig
        key=next((k for k in partials if k[0]=='feature' and k[1] in detail_features),next(iter(partials),None))
        if key and partials[key]['test']['estimates']:
            est='ledoit_wolf' if 'ledoit_wolf' in partials[key]['test']['estimates'] else next(iter(partials[key]['test']['estimates'])); figures['partial']=plot_partial_comparison(partials,key,estimator=est)
        if not regime.empty:
            fig,ax=plt.subplots(figsize=(9,4)); regime[regime.group=='state'].pivot(index='regime',columns='model',values='common_share').plot.bar(ax=ax) if (regime.group=='state').any() else regime.pivot(index='regime',columns='model',values='common_share').plot.bar(ax=ax); ax.set_title('Common variance share by regime (descriptive)'); fig.tight_layout(); figures['regime']=fig
    return dict(data=data,train_end=end,pca=pca,dfm=fits.get('dfm'),factor_scores={k:f['scores'] for k,f in fits.items()},factor_loadings={k:f['loadings'] for k,f in fits.items()},common_components={k:f['common'] for k,f in fits.items()},residuals={k:f['residuals'] for k,f in fits.items()},decomposition=decomposition,residual_dependence=residual,partial_correlations=partials,external_surface_partial=external_surface_partial(panel,end,ridge=ridge),regime_analysis=regime,stability=stability,figures=figures,errors=errors)


def synthetic_multi_assets(n=900, seed=42):
    """Artificial common factors + asset-specific shocks; states are simulated truth, NOT HMM estimates."""
    rng=np.random.default_rng(seed); idx=pd.bdate_range('2018-01-02',periods=n,name='date'); states=np.zeros(n,dtype=int)
    A=np.array([[.96,.035,.005],[.04,.92,.04],[.015,.065,.92]])
    for t in range(1,n): states[t]=rng.choice(3,p=A[states[t-1]])
    f=np.zeros((n,3))
    for t in range(1,n): f[t]=np.array([.65,.35,.2])*f[t-1]+rng.normal(size=3)*(1+.45*states[t])
    out={}
    for j,name in enumerate(('SP500','STOXX','NIKKEI')):
        u=rng.normal(size=(n,3)); frame=pd.DataFrame(index=idx)
        frame['SPOT']=100*np.exp(np.cumsum(.006*(.5*f[:,0]+u[:,0])))
        for family,h in [('IV',0),('SMILE',1),('CURVE',2)]:
            for m,mat in enumerate(dep.MATURITIES):
                shock=.0015*((1-.08*m)*f[:,h]+.25*f[:,(h+1)%3]+.5*u[:,h]+.5*rng.normal(size=n)); level=np.cumsum(shock)
                frame[f'{family}_{mat}']=(.5 if family=='IV' else 0)+level
                if family=='IV': frame[f'{family}_{mat}']=np.exp(level/.5)*.25
        out[name]=frame
    regimes=pd.DataFrame({'state':states,'stress':np.clip(states/2+rng.normal(0,.08,n),0,1)},index=idx)
    return out,regimes
