"""Fit on the original RAG-shaped panel and test historical score transport on unused identities."""
import argparse
from statistics import mean

import numpy as np

from analysis.kv_cache_residency import read,digest
from analysis.kv_history_report import paired
from analysis.kv_overnight_device import prepare_inputs
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,private_rows
from analysis.kv_rag_transfer_eval import cases,fit_model,meta,pred,select


def independent():
    seal=read(OUT/'transport-cohort.json');raw=PRIVATE/'transport-surrogate.json.gz'
    assert digest(raw)==seal['private']
    rows=private_rows(raw);original=cases()
    assert len(rows)>=16 and [r['id'] for r in rows]==[r['id'] for r in seal['rows']]
    for key in ('passage','article_sha256','session_sha256','id'):
        assert len({r[key] for r in rows})==len(rows)
        assert not {r[key] for r in rows}&{r[key] for r in original}
    return rows


def prepare(stage):
    keys=('A','B','A2','B2') if stage=='history' else ('A','B','Z')
    rows=[dict(id=r['id'],length=r['length'],views={k:r['views'][k] for k in keys}) for r in independent()]
    prepare_inputs(stage,rows,'transport',None if stage=='history' else digest(OUT/'transport-lock.json'))


def ratios(e):
    def geometry(view):
        # Center coordinate in token counts, with count one at the first input token.
        center=len(view['tokens'])-15.5
        passage_center=view['start']+(e['length']+1)/2
        return np.array([center,1+center-passage_center])
    views=e['views'];target=geometry(views['Z'])
    return np.stack([geometry(views[w+'2'])/target for w in 'AB'])


def features(e,data,tau):
    scales=ratios(e)
    scores=[data[e['id']+'/'+w] for w in 'AB']
    assert all(v.shape==(e['length'],) and np.isfinite(v).all() for v in scores)
    def rate(mult):
        return np.array([np.count_nonzero(v*s>tau)/len(v) for v,s in zip(scores,mult)])
    rates={'raw':rate([1,1]),'length':rate(scales[:,0]),'distance':rate(scales[:,1])}
    x=np.column_stack([meta(e),np.log(scales)])
    return {'metadata':x,'augmented':np.column_stack([x,rates['length']])},rates


def freeze():
    original=cases();new=independent();locked={}
    devhist=OUT/'rag-device-history-scores.npz';truth=OUT/'rag-device-reveal-scores.npz'
    raw=OUT/'transport-device-history-scores.npz';acct=read(OUT/'transport-device-history-accounting.json')
    assert digest(raw)==acct['scores_sha256']
    with np.load(devhist) as dh,np.load(truth) as dt,np.load(raw) as nh:
        assert set(nh.files)=={e['id']+'/'+w for e in new for w in 'AB'}
        for key,old in read(OUT/'rag-fit-lock.json')['arms'].items():
            tau=old['threshold'];models={}
            train=[features(e,dh,tau)[0] for e in original]
            y=np.array([[np.count_nonzero(dt[e['id']+'/'+w]>tau)/e['length'] for w in 'AB'] for e in original])
            for arm in ('metadata','augmented'):
                xx=np.stack([x[arm] for x in train])
                models[arm]={'gap':fit_model(xx[:,0]-xx[:,1],y[:,0]-y[:,1],False),
                             'absolute':fit_model(xx.reshape(-1,xx.shape[-1]),y.ravel(),True)}
            rows=[]
            for e in new:
                xs,rates=features(e,nh,tau);fallback=int(xs['metadata'][0,0]<xs['metadata'][1,0])
                choices={};gaps={};counts={}
                for arm in rates:
                    g=(rates[arm][0]-rates[arm][1])*e['length']
                    gaps[arm]=float(g);counts[arm]=(rates[arm]*e['length']).tolist()
                for arm,m in models.items():
                    x=xs[arm];gx=x[0]-x[1]
                    g=float(pred(m['gap'],gx))
                    assert np.isclose(g,-pred(m['gap'],-gx))
                    gaps[arm]=g*e['length'];counts[arm]=(np.clip(pred(m['absolute'],x),0,1)*e['length']).tolist()
                for arm,g in gaps.items():
                    choices[arm]=select(g,fallback)
                    assert choices[arm]==1-select(-g,1-fallback)
                choices['suffix']=fallback
                rows.append(dict(id=e['id'],length=e['length'],choices=choices,count_predictions=counts,gap_predictions=gaps))
            locked[key]=dict(threshold=tau,models=models,rows=rows)
    return dict(arms=locked,protocol=digest(OUT/'transport-protocol.md'),training_scores=digest(truth),
                historical_scores=digest(raw),roster=digest(OUT/'transport-cohort.json'))


def report():
    lock=read(OUT/'transport-lock.json');p=OUT/'transport-device-reveal-scores.npz';results={}
    assert digest(p)==read(OUT/'transport-device-reveal-accounting.json')['scores_sha256']
    with np.load(p) as data:
        for kind,a in lock['arms'].items():
            rows=[];tau=a['threshold']
            for r in a['rows']:
                failed=[int(np.count_nonzero(data[r['id']+'/'+w]>tau)) for w in 'AB']
                rows.append(dict(r,failed=failed))
            stats={}
            for arm in rows[0]['choices']:
                def chosen(r):
                    return r['failed'][r['choices'][arm]]
                stat=dict(excess_rows=mean(chosen(r)-min(r['failed']) for r in rows))
                if arm!='suffix':
                    stat.update(count_mae=mean(abs(p-v) for r in rows for p,v in zip(r['count_predictions'][arm],r['failed'])),
                            gap_mae=mean(abs(r['gap_predictions'][arm]-(r['failed'][0]-r['failed'][1])) for r in rows))
                stats[arm]=stat
            contrasts={}
            for baseline,arm in [('metadata','augmented'),('raw','length'),('raw','distance'),('metadata','length'),('suffix','metadata')]:
                gains=[r['failed'][r['choices'][baseline]]-r['failed'][r['choices'][arm]] for r in rows]
                switches=sum(r['choices'][baseline]!=r['choices'][arm] for r in rows)
                wins=sum(s>0 for s in gains);losses=sum(s<0 for s in gains)
                contrasts[baseline+'_minus_'+arm]=dict(rows_saved=paired(gains),changed=switches,wins=wins,losses=losses,changed_ties=switches-wins-losses)
            primary=contrasts['metadata_minus_augmented']
            results[kind]=dict(families=len(rows),ties=sum(r['failed'][0]==r['failed'][1] for r in rows),
                  mean_absolute_gap=mean(abs(r['failed'][0]-r['failed'][1]) for r in rows),stats=stats,contrasts=contrasts,
                  passes_geometry_gate=primary['rows_saved']['family_bootstrap_95'][0]>0 and primary['wins']+primary['losses']>=4,rows=rows)
    return dict(lock=digest(OUT/'transport-lock.json'),scores=digest(p),arms=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('history','freeze','reveal','report'));s=p.parse_args().stage
    if s in ('history','reveal'):prepare(s)
    else:
        name='lock' if s=='freeze' else 'results'
        path=OUT/('transport-'+name+'.json');data=freeze() if s=='freeze' else report()
        if path.exists():assert read(path)==data
        else:atomic_json(path,data)
        print(name,len(data['arms']))
