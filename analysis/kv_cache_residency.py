"""Chronological CPU replay of dense prefix caches and worker-local verification records."""
import argparse
from array import array
from collections import Counter, OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import groupby, zip_longest
import json
from pathlib import Path

from analysis.ragpulse_history_replay import read_records

OUT = Path('results/kv/cache_residency')
FINAL = Path('results/kv/exact_policy_confirmation')
WORK = Path('../kv-confirm-policy-work')
BLOCK = 16


def digest(path):
    with path.open('rb') as f:
        from hashlib import file_digest
        return file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def rank(shard, row):
    return sha256(f'residency-v1/{shard}/{row}'.encode()).digest()


@dataclass(frozen=True)
class Event:
    task: str
    group: str
    length: int
    blocks: tuple
    prompt: bytes
    span: bytes | None
    size: int
    target: bool

    @property
    def usable(self):
        return (self.length - 1) // BLOCK


class PrefixCache:
    def __init__(self, capacity):
        self.blocks = OrderedDict()
        self.limit = capacity // BLOCK

    def match(self, event):
        for i, block in enumerate(event.blocks[:event.usable]):
            if block not in self.blocks:
                return i
        return min(event.usable,len(event.blocks))

    def dense_completion(self, event):
        for block in event.blocks:
            self.blocks[block] = None
        # All accessed at one logical instant. Evict deepest first when tied, so a
        # child can never survive its parent. IDs already include the full prefix.
        for block in reversed(event.blocks):
            self.blocks.move_to_end(block)
        while len(self.blocks) > self.limit:
            self.blocks.popitem(last=False)


class Origins:
    def __init__(self, capacity):
        self.cache = OrderedDict()
        self.limit = capacity
        self.used = 0

    def admit(self, event):
        span = event.span
        if span is None:
            return
        if span not in self.cache:
            self.cache[span] = [event.prompt, None, event.size]
            self.used += event.size
        self.cache.move_to_end(span)
        while self.used > self.limit:
            _, evicted = self.cache.popitem(last=False)
            self.used -= evicted[2]

    def verify(self, event):
        self.cache[event.span][1] = event.prompt
        self.cache.move_to_end(event.span)


def make_event(task, group, tokens, unit, is_target, block_ids):
    data = array('I', tokens).tobytes()
    prompt = sha256(data).digest()
    span = None
    if len(tokens) == 1024 and 288 <= len(unit) <= 452:
        span = sha256(data[-len(unit)*4:]).digest()
    blocks = []
    parent = 0
    for start in range(0, len(tokens)-BLOCK+1, BLOCK):
        key = parent, data[4*start:4*(start+BLOCK)]
        parent = block_ids.setdefault(key, len(block_ids)+1)
        blocks.append(parent)
    return Event(task, group, len(tokens), tuple(blocks), prompt, span, len(unit), is_target)


def load_swe(replication=False):
    import gzip
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from analysis.kv_chronological_history import ROLES, TOKENIZER

    assert array('I').itemsize == 4
    assert digest(TOKENIZER) == 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
    cohort = read(FINAL/'cohort.json')
    assert digest(WORK/'episodes.json.gz') == cohort['episodes']
    with gzip.open(WORK/'episodes.json.gz', 'rt') as f:
        frozen = {(r['shard'], r['row']):r for r in json.load(f)}
    assert len(frozen) == 24
    target_ids = {r['task'] for r in frozen.values()}
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    @lru_cache(maxsize=128)
    def encode(role, text):
        return tokenizer.encode(f'\n\n[{ROLES.get(role,role)}]\n'+text.strip(), add_special_tokens=False).ids

    first, work, per_shard = 9, WORK, 32
    if replication:
        target_ids = {r['task'] for r in read(OUT/'swe.json')['manifest']}
        earlier = read(OUT.parent/'exact_history_transfer/cohort.json')
        target_ids.update(r['task'] for r in earlier['roster'])
        frozen = {}
        first, work, per_shard = 6, Path('../kv-exact-transfer-work'), 256
    shard_specs = read(OUT.parent/'chronological_history/shards.json')[first:first+3]
    streams, manifest, block_ids = [], [], {}
    nchecked = 0
    for shard, spec in enumerate(shard_specs, first):
        path = work/f'shard{shard}.parquet'
        assert digest(path) == spec['sha256']
        parquet = pq.ParquetFile(path)
        ids = parquet.read(columns=['instance_id']).column(0).to_pylist()
        pool = sorted((i for i,t in enumerate(ids) if t not in target_ids), key=lambda i: rank(shard,i))
        selected = set(pool[:per_shard]) | {i for s,i in frozen if s==shard}
        start = 0
        for batch in parquet.iter_batches(batch_size=32, columns=['instance_id','trajectory']):
            for idx in sorted(i for i in selected if start <= i < start+len(batch)):
                rec = batch.slice(idx-start,1).to_pylist()[0]
                task, tr = rec['instance_id'], rec['trajectory']
                if isinstance(tr,str):
                    tr = json.loads(tr)
                old = frozen.get((shard,idx))
                roles = dict(zip(old['positions'],('A','B','A2','B2','Z'),strict=True)) if old else {}
                group = 'timed_trajectory' if old else 'background'
                if old:
                    assert task == old['task']
                past, stream = [], []
                for pos in range(1,len(tr)):
                    msg = tr[pos]
                    s = msg['text'] or ''
                    unit = encode(msg['role'],s)
                    tokens = (past+unit[-1024:])[-1024:]
                    if pos >= 2 and msg['role']=='user' and s.strip():
                        if pos in roles:
                            assert old['views'][roles[pos]] == dict(tokens=tokens,start=len(tokens)-len(unit))
                            nchecked += 1
                        stream.append(make_event(task,group,tokens,unit,roles.get(pos)=='Z',block_ids))
                    past = tokens
                key = rank(shard,idx)
                streams.append((key,stream))
                manifest.append(dict(shard=shard,row=idx,task=task,group=group,arrivals=len(stream)))
                encode.cache_clear()
            start += len(batch)
        assert start == len(ids)
    assert nchecked == 5*len(frozen) and len(streams)==3*per_shard+len(frozen)
    streams.sort(key=lambda item:item[0])
    return [s for _,s in streams],manifest


def preferred(scores, tie):
    if scores[0] == scores[1]:
        return tie
    return int(scores[1] > scores[0])


def replay(streams, budget, width, placement, detail=None, archived=None, observe=None, origin_factory=Origins):
    dense = [PrefixCache(budget) for _ in range(2)]
    local = [PrefixCache(budget//2) for _ in range(2)]
    origins = [origin_factory(budget//2) for _ in range(2)]
    groups = {k:Counter() for k in ('all','timed_trajectory','background','frozen_target')}
    qualified = set()
    targets = []
    turn = 0
    for start in range(0,len(streams),width):
        cohort = streams[start:start+width]
        for batch in zip_longest(*cohort):
            for e in batch:
                if e is None:
                    continue
                tie = turn % 2
                turn += 1
                prefix = [c.match(e) for c in dense]
                dworker = preferred(prefix,tie)
                covered = max(prefix)>0 and max(prefix)==e.usable
                hybrid = [c.match(e) for c in local]
                resident = [w.cache.get(e.span) for w in origins]
                distinct = all(resident) and resident[0][0] != resident[1][0] and all(r[0] != e.prompt for r in resident)
                histories = bool(distinct and any(r[1]==e.prompt for r in resident))
                hybrid_hit = max(hybrid)>0 and max(hybrid)==e.usable
                if observe is not None:
                    observe(e, resident, distinct, histories, covered, hybrid_hit)
                residual = histories and not covered and not hybrid_hit
                if residual:
                    qualified.add(e.task)
                    if detail is not None:
                        detail.append((e.task,e.prompt.hex()))
                if e.target and archived is not None:
                    pair, records = archived
                    recorded = set(pair[e.task])
                    actual = {r[0] for r in resident if r}
                    records.append(dict(task=e.task, both_original=recorded==actual,
                                        distinct=distinct, history=histories, residual=residual))
                metrics = dict(arrivals=1, eligible_span=e.span is not None, dense_near_full=covered,
                               two_local_origins=all(resident), two_distinct_nontarget=distinct,
                               exact_history=histories, exact_history_dense_miss=histories and not covered,
                               residual=residual, dense_reusable_tokens=max(prefix)*BLOCK)
                if e.target:
                    targets.append(dict(task=e.task, dense_tokens=max(prefix)*BLOCK, hybrid_tokens=max(hybrid)*BLOCK,
                                        distinct=distinct, exact_history=histories,residual=residual))
                # Read both states before either architecture commits its completion.
                worker = tie if placement=='round_robin' else preferred([(n,int(r is not None)) for n,r in zip(hybrid,resident)],tie)
                local_hit = hybrid[worker]>0 and hybrid[worker]==e.usable
                sparse = resident[worker] is not None and not local_hit
                metrics.update(sparse=sparse)
                if sparse:
                    origins[worker].verify(e)
                else:
                    local[worker].dense_completion(e)
                    origins[worker].admit(e)
                dense[dworker].dense_completion(e)
                for group in ('all',e.group,*(['frozen_target'] if e.target else [])):
                    groups[group].update(metrics)
    return dict(budget=budget,width=width,placement=placement,groups=groups,qualified_tasks=sorted(qualified),targets=targets)


def swe():
    streams,manifest = load_swe()
    runs = [replay(streams,b,w,p) for b in (4096,16384,65536) for w in (1,8,24) for p in ('round_robin','affinity')]
    assert all(len(r['targets'])==24 for r in runs)
    primary = next(r for r in runs if (r['budget'],r['width'],r['placement'])==(16384,8,'round_robin'))
    return dict(protocol=digest(OUT/'protocol.md'),cohort=digest(FINAL/'cohort.json'),manifest=manifest,
                checked_views=120,families_passing_primary=len(primary['qualified_tasks']),
                qualifies=len(primary['qualified_tasks'])>=8,runs=runs)


def replicate():
    streams, manifest = load_swe(replication=True)
    runs = []
    primary_events = []
    for budget, width in ((16384,8),(4096,8),(65536,8),(16384,1),(16384,24)):
        for p in ('round_robin','affinity'):
            detail = primary_events if (budget,width,p)==(16384,8,'round_robin') else None
            runs.append(replay(streams,budget,width,p,detail))
    primary = runs[0]
    assert len(primary_events)==primary['groups']['all']['residual']
    families = Counter(task for task,_ in primary_events)
    return dict(protocol=digest(OUT/'replication-protocol.md'),original=digest(OUT/'swe.json'),
                manifest=manifest,runs=runs,primary_family_counts=families,
                primary_repositories=len({s.rsplit('-',1)[0] for s in families}),
                primary_unique_prompts=len({p for _,p in primary_events}),
                qualifies=len(families)>=8)


def provenance():
    import gzip
    streams,_ = load_swe()
    with gzip.open(WORK/'episodes.json.gz','rt') as f:
        episodes = json.load(f)
    pair = {e['task']:[sha256(array('I',e['views'][w]['tokens']).tobytes()).digest() for w in 'AB'] for e in episodes}
    records = []
    result = replay(streams,16384,8,'round_robin',archived=(pair,records))
    ref = next(r for r in read(OUT/'swe.json')['runs'] if (r['budget'],r['width'],r['placement'])==(16384,8,'round_robin'))
    assert result == ref and len(records)==24
    return dict(protocol=digest(OUT/'replication-protocol.md'),records=records,
                both_original=sum(r['both_original'] for r in records),
                residual_with_both_original=sum(r['residual'] and r['both_original'] for r in records))


COMPONENTS = ('sys_prompt','passages_ids','history','web_search','user_input')


def rag_counts(records):
    counts = Counter()
    seen_passages, seen_lists, seen_signatures = set(), set(), set()
    last_time = -1
    for time, batch in groupby(records,key=lambda r:int(r['timestamp'])):
        assert time>last_time
        last_time = time
        pending = []
        for r in batch:
            keys = r['hash_ids']
            assert set(keys)==set(COMPONENTS)
            passages = tuple(keys['passages_ids'])
            full = (r['input_length'], *(tuple(keys[k]) for k in COMPONENTS))
            counts.update(dict(arrivals=1,with_passages=bool(passages),prior_passage=any(p in seen_passages for p in passages),
                               previous_list=bool(passages) and passages in seen_lists,previous_full=full in seen_signatures,
                               previous_full_with_passages=bool(passages) and full in seen_signatures))
            pending.append((passages,full))
        for passages,full in pending:
            seen_passages.update(passages)
            seen_lists.add(passages)
            seen_signatures.add(full)
    return counts


def rag():
    path = Path('../RAGPulse-kv-study/data/0_trace.jsonl')
    expected = read(Path('results/kv/e0.json'))
    assert digest(path) == expected['sha256'][path.name]
    counts = rag_counts(read_records(path))
    assert counts['arrivals']==expected['arrivals'] and counts['with_passages']==expected['arrivals_with_passages']
    return dict(protocol=digest(OUT/'protocol.md'),trace=digest(path),counts=counts)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',choices=('swe','rag','replication','provenance'))
    mode = parser.parse_args().study
    out = {'swe':swe,'rag':rag,'replication':replicate,'provenance':provenance}[mode]()
    path = OUT/f'{mode}.json'
    if path.exists() and read(path)!=out:
        raise ValueError(f'Existing evidence differs in {path}')
    path.write_text(json.dumps(out,indent=2)+'\n')
    print(mode, out.get('counts',out.get('families_passing_primary')))
