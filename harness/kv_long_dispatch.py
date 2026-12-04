"""Score two immutable local donor histories before either worker executes the incoming prompt."""
import numpy as np


def prefix(view):
    start=view['start']
    tail=view['tokens'][max(0,start-512):start]
    return (tail,set(tail[-128:]),start,len(view['tokens']))


def overlap(a,b):
    s=0
    for u,v in zip(reversed(a[0]),reversed(b[0])):
        if u!=v:break
        s+=1
    return s/512,len(a[1]&b[1])/max(1,len(a[1]|b[1]))


def prepare_worker(origin,prior,past_scores,scale,tau):
    old=np.asarray(past_scores)
    assert old.ndim==2 and old.shape[1]==3
    return dict(origin=prefix(origin),prior=prefix(prior),anchors=set(prior['tokens'][-32:]),
                mse=np.log1p(old[:,1]/scale),margin=np.clip(1-old[:,0]/tau,-10,10))


def score(arm,z,workers,fit):
    # z is an already-tokenized incoming request and a certified shared span.
    target=prefix(z);n=z['length'];center=target[3]-15.5
    half_center=z['start']+(n+1)/2
    x=[];est=[]
    if arm in ('mse','row_metadata'):
        rows=np.arange(n);off=(rows+.5)/n
        offdist=off*np.log((center-z['start']-rows)/1024)
        anchors=set(z['tokens'][-32:])
        co=fit['row_coef']
    for w in workers:
        origin=w['origin'];past=w['prior']
        so,jo=overlap(target,origin);sp,jp=overlap(target,past)
        prior_center=past[3]-15.5
        delta=np.asarray([so,sp,jo,jp,abs(target[2]-origin[2])/6144,abs(target[3]-origin[3])/6144,
                     np.log(prior_center/center),np.log((1+prior_center-past[2]-(n+1)/2)/(1+center-half_center))])
        x.append(delta)
        if arm in ('mse','row_metadata'):
            dis=1-len(anchors&w['anchors'])/max(1,len(anchors|w['anchors']))
            intercept=fit['row_intercept']+delta@co[:8]+dis*co[12]
            linear=intercept+(co[8]+co[10]*so+co[11]*sp)*off+co[9]*offdist
            if arm=='mse':
                linear=linear+(co[13]+co[15]*dis)*w['mse']+(co[14]+co[16]*dis)*w['margin']
            est.append(float(np.sum(1/(1+np.exp(-np.clip(linear,-500,500))))))
    if arm in ('mse','row_metadata'):gap=est[0]-est[1]
    elif arm=='signed_metadata':gap=float((x[0]-x[1])@fit['signed_coef']+fit['signed_intercept'])*n
    else:raise ValueError(arm)
    fallback=int(x[0][0]<x[1][0])
    return int(gap>0) if abs(gap)>1e-12 else fallback,gap


def coefficients(lock):
    return dict(row_coef=np.array(lock['models']['mse']['coef']),row_intercept=lock['models']['mse']['intercept'],
                signed_coef=np.array(lock['signed_metadata']['coef']),signed_intercept=lock['signed_metadata']['intercept'])
