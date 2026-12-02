"""Combine independently sourced spans into one pre-dispatch replica decision."""
from .kv_long_dispatch import prefix, overlap, score


def score_request(arm, spans, fit):
    if len(spans)!=2:
        raise ValueError('the two-passage policy requires two spans')
    gap=sum(score(arm,target,workers,fit)[1] for target,workers in spans)
    if abs(gap)>1e-12:
        return int(gap>0),gap
    suffix_difference=0.
    for target,workers in spans:
        nearby=prefix(target)
        suffix_difference+=overlap(nearby,workers[0]['origin'])[0]-overlap(nearby,workers[1]['origin'])[0]
    return int(suffix_difference<0),gap
