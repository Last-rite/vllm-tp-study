"""Compare the best donor by actual repairs to the best by measured two-H100 time."""
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_history_report import paired
from analysis.kv_overnight_screen import OUT,atomic_json
from analysis.kv_queue_oracles import slope_from_training


def run():
    source=OUT/'physical-swap-result.json';measured=read(source)['metrics']['wall_ms'];families=measured['family'];raw=read(OUT/'row-history-results.json')['arms']['development_median']['rows']
    ids=[r['id'] for r in raw];assert set(ids)==set(families)
    dr=np.array([r['failed'][0]-r['failed'][1] for r in raw]);ms=np.array([families[k]['gap'] for k in ids]);groups=[np.argsort(ids)[i::2] for i in (0,1)];est=np.empty(len(ids));slopes=[]
    for i,held in enumerate(groups):
        slope=slope_from_training(groups[1-i],dr,ms);slopes.append(slope);est[held]=slope*dr[held]
    rows=[]
    for i,r in enumerate(raw):
        f=families[r['id']];t=float(ms[i]);d=int(dr[i]);choice=r['choices'];row_oracle=int(d>0) if d else choice['signed_metadata']
        selectors=dict(signed_metadata=choice['signed_metadata'],row_metadata=choice['row_metadata'],mse=choice['mse'],row_oracle=row_oracle)
        regret={k:max(0.,t*(1-2*p)) for k,p in selectors.items()};repeat=all(np.sign(x)==np.sign(t) for x in f['by_card']+f['by_half']) and abs(t)>f['noise']
        rows.append(dict(id=r['id'],signed_rows=d,measured_ms=t,predicted_ms=est[i],choices=selectors,regret=regret,repeatable=bool(repeat),
                         both_cards_match_rows=bool(d and all(np.sign(d)==np.sign(x) for x in f['by_card']))))
    stat={}
    for arm in rows[0]['regret']:
        costs=[r['regret'][arm] for r in rows];saving=[r['regret']['signed_metadata']-r['regret'][arm] for r in rows]
        stat[arm]=dict(excess_ms=paired(costs),saving_vs_signed=paired(saving))
    ma=np.abs(ms-est);zero=np.abs(ms)
    return dict(protocol=digest(OUT/'physical-row-oracle-protocol.md'),physical=digest(source),row_result=digest(OUT/'row-history-results.json'),families=len(ids),
                strict_same=int(np.sum(dr*ms>0)),strict_reverse=int(np.sum(dr*ms<0)),equal_rows=int(np.sum(dr==0)),
                both_cards_match_rows=sum(r['both_cards_match_rows'] for r in rows),repeatable=sum(r['repeatable'] for r in rows),
                repeatable_reverse=sum(r['repeatable'] and r['signed_rows']*r['measured_ms']<0 for r in rows),
                equal_count_time_ms=[r['measured_ms'] for r in rows if not r['signed_rows']],arms=stat,
                captured_headroom=stat['row_oracle']['saving_vs_signed']['mean']/stat['signed_metadata']['excess_ms']['mean'],
                training_slopes=slopes,cross_fitted_mae=paired(ma),zero_gap_mae=paired(zero),paired_mae_gain=paired(zero-ma),rows=rows)


if __name__=='__main__':
    d=run();atomic_json(OUT/'physical-row-oracle-results.json',d)
    print(d['strict_same'],d['strict_reverse'],d['equal_rows'],d['both_cards_match_rows'],d['repeatable_reverse'],d['captured_headroom'],d['arms']['row_oracle'],d['cross_fitted_mae'],d['paired_mae_gain'])
