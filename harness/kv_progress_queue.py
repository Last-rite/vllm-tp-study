"""Two-worker FIFO scheduler using only received start and finish notifications."""
from collections import deque
from queue import Empty
from time import perf_counter_ns


class ProgressQueue:
    def __init__(self):
        self.pending=[deque(),deque()]
        self.total_ns=[0,0]
        self.running=[None,None]

    def assign(self,w,key,predicted_ns):
        if predicted_ns<=0:raise ValueError('service forecast must be positive')
        self.pending[w].append((key,predicted_ns));self.total_ns[w]+=predicted_ns

    def started(self,w,key,at_ns):
        if not self.pending[w] or self.pending[w][0][0]!=key or self.running[w] is not None:
            raise ValueError('unexpected worker start')
        self.running[w]=at_ns

    def finished(self,w,key,at_ns):
        if not self.pending[w] or self.pending[w][0][0]!=key or self.running[w] is None or at_ns<self.running[w]:
            raise ValueError('unexpected worker completion')
        _,duration=self.pending[w].popleft();self.total_ns[w]-=duration;self.running[w]=None

    def remaining(self,w,now):
        if self.running[w] is None:return self.total_ns[w]
        elapsed=now-self.running[w]
        if elapsed<0:raise ValueError('arrival clock precedes a received start')
        return self.total_ns[w]-min(elapsed,self.pending[w][0][1])

    def choose(self,now,tiebreak,rule="remaining"):
        if rule not in ("remaining","count"):raise ValueError("unknown queue rule")
        debt=[self.remaining(w,now) for w in (0,1)]
        if rule=="count":debt=[len(q) for q in self.pending]
        busy=[bool(q) for q in self.pending]
        tied=False
        if busy[0]!=busy[1]:w=int(busy[0])
        elif debt[0]!=debt[1]:w=int(debt[0]>debt[1])
        else:w=int(tiebreak());tied=True
        if w not in (0,1):raise ValueError('invalid worker')
        return w,tied,debt


class AnnounceStart:
    """Wrap a worker's usual blocking receive without changing its request or completion payload."""
    def __init__(self,requests,replies,rank):
        self.requests=requests;self.replies=replies;self.rank=rank

    def get(self):
        item=self.requests.get()
        if item is not None:
            block,ix,f,*_=item
            self.replies.put(dict(type='start',rank=self.rank,block=block,ix=ix,f=f,at=perf_counter_ns()))
        return item


def run_block(block,ids,offsets,forecast,tiebreak,payload,queues,replies,rule="remaining"):
    if len(ids)!=len(offsets) or not ids or offsets!=sorted(offsets) or offsets[0]<0:
        raise ValueError('invalid open-loop arrivals')
    state=ProgressQueue();rows=[];events=[];done=set();origin=perf_counter_ns()
    def accept(msg):
        received=perf_counter_ns()-origin
        if msg['type']=='error':raise RuntimeError(msg.get('detail'))
        ix=msg['ix'];w=msg['rank'];family=msg['f']
        if msg['block']!=block or not 0<=ix<len(rows) or rows[ix]['worker']!=w or rows[ix]['f']!=family:
            raise ValueError('unknown or misrouted request')
        if msg['type']=='start':
            when=msg['at']-origin;state.started(w,ix,when)
            rows[ix]['observed_start']=when
        elif msg['type']=='finish':
            when=msg['end']-origin;state.finished(w,ix,when);done.add(ix)
            rows[ix].update(worker_start=msg['start']-origin,worker_end=when,received=received,
                            result={k:v for k,v in msg.items() if k not in ('start','end','rank','block','ix','f','type')})
        else:raise ValueError('unknown worker message')
        assert 0<=when<=received
        events.append(dict(kind=msg['type'],ix=ix,w=w,at=when,received=received))
    for ix,(f,offset) in enumerate(zip(ids,offsets,strict=True)):
        while True:
            left=(origin+offset-perf_counter_ns())/1e9
            if left<=0:break
            try:accept(replies.get(timeout=left))
            except Empty:break
        while True:
            try:accept(replies.get_nowait())
            except Empty:break
        now=perf_counter_ns()-origin;w,tie,debt=state.choose(now,lambda:tiebreak(f),rule)
        est=int(forecast(f));chosen=perf_counter_ns()-origin
        rows.append(dict(ix=ix,f=f,scheduled=offset,decision=now,dispatched=chosen,worker=w,
                         estimated_ns=est,tie=tie,queue_comparison=debt))
        events.append(dict(kind='dispatch',ix=ix,w=w,at=now));state.assign(w,ix,est)
        queues[w].put(payload(block,ix,f))
    while len(done)<len(rows):accept(replies.get(timeout=45))
    assert not any(state.pending) and state.total_ns==[0,0]
    return dict(rows=rows,events=events,queue_rule=rule)
