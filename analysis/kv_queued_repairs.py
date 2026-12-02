"""Cross-fitted two-GPU queue estimates with the same incoming donor rule in all arms."""
from statistics import mean
import numpy as np
from scipy.optimize import nnls
from analysis.kv_cache_residency import digest,read
from analysis.kv_history_report import paired
from analysis.kv_measured_queue import inputs,trace
from analysis.kv_overnight_screen import OUT,atomic_json
from analysis.kv_queue_oracles import slope_from_training
from analysis.kv_remaining_queue import calibrate,paired_seeds,replay


ARMS=('token','quadratic','row_metadata','mse','known_failures')


def fit_forecasts(train,lengths,eligible,observed,pred,measured,paired_gap):
    avg=measured.mean(axis=(1,2)); slope=slope_from_training(train,observed[:,0]-observed[:,1],paired_gap)
    x=lengths/1000.;X=np.column_stack([x,x*x]);dense_equivalent=avg[train]+slope*(eligible[train]-observed[train].mean(axis=1))
    shape=nnls(X[train],avg[train])[0];dense_shape=nnls(X[train],dense_equivalent)[0]
    two=lambda y:np.column_stack((y,y))
    result={'quadratic':two(np.maximum(1.,X@shape)),'token':two(calibrate(train,lengths,measured)['tokens'])}
    for m,y in dict(pred,known_failures=observed).items():
        result[m]=np.maximum(1.,(X@dense_shape)[:,None]-slope*(eligible[:,None]-y))
    return result,dict(shape=shape.tolist(),dense_equivalent_shape=dense_shape.tolist(),ms_per_row=slope)


def run():
    ids,physical,choices=inputs();raw=read(OUT/'row-history-results.json')['arms']['development_median']['rows']
    assert [r['id'] for r in raw]==ids
    true=np.array([r['failed'] for r in raw]);pred={m:np.array([r['counts'][m] for r in raw]) for m in ('mse','row_metadata')}
    fam=read(OUT/'physical-swap-device-0.json')['rows'];length=np.array([r['n'] for r in fam]);eligible=np.array([r['n']+r['flags']['A']['failed']-r['flags']['A']['active'] for r in fam]);assert np.all(eligible>0)
    g=read(OUT/'physical-swap-result.json')['metrics']['wall_ms']['family'];gap=np.array([g[k]['gap'] for k in ids]);splits=[np.argsort(ids)[i::2] for i in (0,1)]
    models=[];fold_meta=[];error={m:[] for m in ARMS};bias={m:[] for m in ARMS}
    for k,h in enumerate(splits):
        fs,coeff=fit_forecasts(splits[1-k],length,eligible,true,pred,physical,gap);models.append(fs);fold_meta.append(dict(heldout=[ids[f] for f in h],coefficients=coeff))
        for m,est in fs.items():
            residual=est[h,None,:]-physical[h];error[m].extend(abs(residual).mean(axis=(1,2)).tolist());bias[m].extend(residual.mean(axis=(1,2)).tolist())
    absolute={m:dict(mae=paired(error[m]),bias=paired(bias[m]),mae_saved_by_history=paired((np.array(error[m])-np.array(error['mse'])).tolist())) for m in ARMS}
    out=dict(protocol=digest(OUT/'queued-repair-protocol.md'),folds=fold_meta,physical=digest(OUT/'physical-swap-result.json'),families=len(ids),service_forecast=absolute,loads={})
    def aggregate(seeds):
        arm_means={a:{k:mean(seed[a][k] for seed in seeds) for k in seeds[0][a]} for a in ARMS}
        comp=[(a,'mse') for a in ARMS if a!='mse']+[('token','quadratic'),('quadratic','row_metadata'),('row_metadata','known_failures')]
        dif={a+'__minus__'+b:{k:paired_seeds([s[a][k]-s[b][k] for s in seeds]) for k in ('p95_ms','mean_wait_ms','mean_service_ms')} for a,b in comp}
        return dict(means=arm_means,savings=dif)
    for load in (.7,.25,.95):
        byfold=[]
        for h,fs in zip(splits,models):
            seeds=[]
            for seed in range(96741,96741+64):
                t,f,m=trace(seed,h,load,physical);res={}
                for a in ARMS:
                    pair=[replay(t,f,o,physical,fs[a],choices['signed_metadata'],'tokens',prefer_idle=True) for o in (m,1-m)]
                    res[a]={k:mean(x[k] for x in pair) for k in pair[0]}
                seeds.append(res)
            byfold.append(seeds)
        pooled=[{a:{k:sum(len(h)*ss[i][a][k] for h,ss in zip(splits,byfold))/len(ids) for k in byfold[0][i][a]} for a in ARMS} for i in range(64)]
        out['loads'][str(load)]=dict(pooled=aggregate(pooled),folds=[aggregate(s) for s in byfold])
        if load==.7:
            r=out['loads']['0.7']['pooled'];old=read(OUT/'idle-queue-results.json')['loads']['0.7']['pooled']['means']['idle_tokens_signed_metadata']
            assert abs(r['means']['token']['p95_ms']-old['p95_ms'])<1e-8
            out['passes_primary_screen']=all(r['savings'][m+'__minus__mse']['p95_ms']['arrival_seed_bootstrap_95'][0]>0 for m in ('quadratic','row_metadata'))
        atomic_json(OUT/'queued-repair-results.json',out);print(load,'ready',flush=True)
    return out


if __name__=='__main__':run()
