"""Build disjoint text families whose two resident origins use the very same words in reverse block order."""
from pathlib import Path
from tokenizers import Tokenizer
from analysis.kv_cache_residency import read,digest
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,fingerprint
from analysis.kv_rag_transfer_inputs import CORPUS,ENC

PROTO=OUT/'retrieval-order-protocol.md'
COHORT=OUT/'retrieval-order-cohort.json'
ROOT=PRIVATE/'retrieval-order'


def make():
    tok=Tokenizer.from_file(str(ENC));enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    extra=Path('../kv-e1-inputs/dev-v1.1.json');data=read(CORPUS)['data']+read(extra)['data']
    by={fingerprint(a['title']):a for a in data}
    previous=set(read(OUT/'topic-continuity-cohort.json')['study_titles'])
    for stem in ('rag-transfer','transport','row-history','capacity-transfer'):
        previous.update(r['article_sha256'] for r in read(OUT/(stem+'-cohort.json'))['rows'])
    for stem in ('multi-passage','online-context'):
        previous.update(s['article_sha256'] for r in read(OUT/(stem+'-cohort.json'))['rows'] for s in r['spans'])
    ranked=sorted(set(by)-previous,key=lambda s:fingerprint('ordered-fresh-titles-v1',s))
    # Reserve enough long texts for 13 disjoint 256-token blocks before assigning shorter support titles.
    topics=[];sep=enc('\n\n')
    for k in ranked:
        full=[]
        for p in by[k]['paragraphs']:
            full+=enc(p['context'])+sep
            if len(full)>=13*256:break
        if len(full)>=13*256:topics.append((k,full))
        if len(topics)==64:break
    assert len(topics)==64,(len(topics),len(ranked))
    occupied={k for k,_ in topics};supports=[]
    for k in ranked:
        if k in occupied:continue
        pars=by[k]['paragraphs'];full=[];question=enc('\nQuestion: '+pars[0]['qas'][0]['question']+'\nAnswer:')
        for p in pars:
            full+=enc(p['context'])+sep
            if len(full)>=2080:break
        if len(full)<2080:continue
        supports.append((k,full,question[-32:]));occupied.add(k)
        if len(supports)==32:break
    assert len(supports)==32,(len(supports),len(ranked))
    rows=[];public=[]
    for i,(art,content,anchor) in enumerate(supports):
        x,y=topics[2*i:2*i+2];fid=fingerprint('order-family-v1',art,x[0],y[0])
        support=content[128:448];tail=(content[448:]+content)[:1536-len(anchor)]+anchor
        def view(step,orientation):
            blocks=[source[1][step*256:(step+1)*256] for source in (x,y)]
            if orientation:blocks.reverse()
            # Equal-length components, common local bridge, equal full bag across both orders.
            prefix=blocks[0]+blocks[1]+content[:128]
            return dict(tokens=prefix+support+tail,start=640)
        origins={w:view(0,j) for j,w in enumerate('AB')}
        assert sorted(origins['A']['tokens'])==sorted(origins['B']['tokens']) and origins['A']!=origins['B']
        legs=[]
        for step in range(1,13):
            for j in (0,1):
                z=view(step,j);assert z['tokens'][640:960]==support and len(z['tokens'])==2496
                assert all(v!=z for v in origins.values())
                legs.append(dict(id=fingerprint('order-step-v1',fid,step,j),length=320,views=dict(origins,Z=z)))
        rows.append(dict(id=fid,legs=legs))
        public.append(dict(id=fid,support=art,topics=[x[0],y[0]],legs=[e['id'] for e in legs]))
    ranked_f=sorted((r['id'] for r in rows),key=lambda f:fingerprint('order-split-v1',f))
    dev=set(ranked_f[:12]);private={}
    ROOT.mkdir(exist_ok=True)
    for name,items in [('development',[r for r in rows if r['id'] in dev]),('test',[r for r in rows if r['id'] not in dev])]:
        p=ROOT/(name+'.json.gz');atomic_json(p,items);private[name]=digest(p)
    assert len(occupied)==96 and not occupied&previous
    return dict(protocol=digest(PROTO),inputs=[digest(CORPUS),digest(extra),digest(ENC)],private=private,development=sorted(dev),
                heldout=ranked_f[12:],families=public,eligible_title_pool=len(ranked),earlier_named_cohort_title_overlap=len(occupied&previous))


if __name__=='__main__':
    d=make();atomic_json(COHORT,d);print('families',len(d['families']),'eligible titles',d['eligible_title_pool'])
