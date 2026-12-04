"""Assemble one worker's disjoint cached spans for the existing selective-prefill kernel."""
import torch


def layout(spans,worker):
    if worker not in ('A','B') or len(spans)<2:
        raise ValueError('select a replica and at least two cached spans')
    target=spans[0]['views']['Z']['tokens']
    by_target=sorted(spans,key=lambda s:s['views']['Z']['start'])
    end=0;pieces=[];matched=[]
    for s in by_target:
        v=s['views'];src=v[worker];z=v['Z'];n=s['length'];start=z['start'];offset=src['start']
        if n<=0 or z['tokens']!=target or start<end or start+n>len(target)-32:
            raise ValueError('invalid target interval or inconsistent request')
        if offset<0 or offset+n>len(src['tokens']) or src['tokens'][offset:offset+n]!=target[start:start+n]:
            raise ValueError('resident source rows do not match the selected target tokens')
        positions=list(range(start,start+n))
        pieces.append(dict(matched=positions,donors={worker:dict(tokens=src['tokens'],
                          map=dict(zip(positions,range(offset,offset+n),strict=True)))}))
        matched.extend(positions);end=start+n
    return dict(tokens=target,matched=matched,anchors=list(range(len(target)-32,len(target)))),pieces


@torch.inference_mode()
def materialize(spans,worker,reference):
    case,pieces=layout(spans,worker)
    payload=[reference.donor_kv(piece,worker) for piece in pieces]
    layers=sorted(payload[0][0])
    if any(sorted(kv)!=layers for kv,_ in payload):
        raise ValueError('inconsistent upper-layer sets across donors')
    # Donor K/V is indexed [kv head, matched row, width]. Each piece is
    # already rotated from its own source positions by the reference loader.
    kv={layer:tuple(torch.cat([part[0][layer][j] for part in payload],dim=1) for j in (0,1))
        for layer in layers}
    return case,(kv,torch.cat([part[1] for part in payload],dim=1))
