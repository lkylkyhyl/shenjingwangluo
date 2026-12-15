"""Reconstruct the original 52087cd vocabulary and audit its archived score arrays."""
from pathlib import Path
import csv, io, json, hashlib
from vqa_io import iter_zip_array, read_zip_single_json
from collections import Counter, defaultdict
import numpy as np
from full_config import FULL_DOWNLOADS_DIR
from vqa_scoring import normalize_vqa_answer, SCORE_TENTHS, strip_answer

project = Path(__file__).resolve().parent
data = FULL_DOWNLOADS_DIR
out = project / "diagnostics"
assets = out / "rebuilt_assets"


def blob(key):
    return (project/key).read_bytes()

def save(file, x):
    file.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    assets.mkdir(parents=True, exist_ok=True)
    train_ids=sorted({q['image_id'] for q in iter_zip_array(data/'v2_Questions_Train_mscoco.zip','questions')})
    tr=set(np.random.default_rng(42).permutation(train_ids).tolist()[:-4000])
    votes=Counter()
    ntr=0
    for a in iter_zip_array(data/'v2_Annotations_Train_mscoco.zip','annotations'):
        if a['image_id'] in tr:
            ntr+=1
            votes.update(normalize_vqa_answer(x['answer']) for x in a['answers'])
    votes.pop('',None)
    v=sorted(votes,key=lambda x:(-votes[x],x))[:3000]
    vocab={k:set(v[:k]) for k in (1000,3000)}
    for k in vocab: save(assets/f'vocab_{k}.json',v[:k])
    print('vocab',len(tr),ntr,v[:20], 'non-idempotent',[x for x in v if normalize_vqa_answer(x)!=x], flush=True)
    slice_qids=sorted({int(r['question_id']) for r in csv.DictReader(io.StringIO(blob('results/predictions_A.csv').decode('utf-8-sig')))})
    save(assets/'small_test_question_ids.json',slice_qids)
    qs={q['question_id']:q['question'].lower().strip() for q in iter_zip_array(data/'v2_Questions_Val_mscoco.zip','questions')}
    qid=sorted(qs)
    ids={q:i for i,q in enumerate(qid)}
    d,e=[np.load(io.BytesIO(blob(f'full_results_l336/scores_tenths_{a}_L336.npy')),allow_pickle=False) for a in 'DE']
    if len(qid)!=len(e) or len(qid)!=len(d) or len(slice_qids)!=4504:
        raise ValueError('Score arrays or question IDs do not match the expected splits.')
    stats=defaultdict(lambda:np.zeros(10,dtype='int64'))
    official=Counter()
    unanimous=Counter()
    votesets={}
    ranks={x:i+1 for i,x in enumerate(v)}
    for a in iter_zip_array(data/'v2_Annotations_Val_mscoco.zip','annotations'):
        i=ids[a['question_id']]
        q=qs[a['question_id']]
        ref=a['multiple_choice_answer']
        t=a['answer_type']
        gg=[strip_answer(x['answer']) for x in a['answers']]
        cc=Counter(map(normalize_vqa_answer,gg))
        cc.pop("",None)
        anymax=max([SCORE_TENTHS[n] for n in cc.values()],default=0)
        max1,max3=[max([SCORE_TENTHS[n] for x,n in cc.items() if x in vocab[k]],default=0) for k in vocab]
        votesets[a['question_id']]=frozenset(x for x,n in cc.items() if n>=4)
        if len(set(gg))==1 and normalize_vqa_answer(gg[0])!=gg[0]:
            official['unanimous_raw_diff']+=1
            if e[i]>0:
                official['E_changed_match']+=1
                unanimous[(gg[0],normalize_vqa_answer(gg[0]))]+=1
            if d[i]>0: official['D_changed_match']+=1
        groups=['all','answer '+t,'type '+a['question_type']]
        if q.startswith('how many'):
            groups.append('how many')
            n=int(ref) if ref.isascii() and ref.isdigit() else -1
            groups.append('how many '+('other' if n<0 else '0' if n==0 else '1-2' if n<=2 else '3-5' if n<=5 else '6+'))
        elif t=='number': groups.append('number not how many')
        if q.startswith(('what color','what colour')):groups.append('color')
        if q.startswith(('what is','what are','what kind','what type','which')):groups.append('object_attr')
        if q.startswith(('where','who')):groups.append('where_who')
        if q.startswith('what time'):groups.append('what time')
        if q.startswith('what number'):groups.append('what number')
        if normalize_vqa_answer(ref) not in vocab[3000]: groups.append('main reference oov')
        if not max3:groups.append('all 10 oov')
        if max1==0 and max3>0:groups.append('gained coverage')
        if max3>max1:groups.append('gained ceiling')
        if max3>0 and max3<10:groups.append('max <1 and >0')
        if max3==10:groups.append('max 1')
        if normalize_vqa_answer(ref) in vocab[3000]:
            rank=ranks[normalize_vqa_answer(ref)]
            groups.append('ref rank '+('1-50' if rank<=50 else '51-200' if rank<=200 else '201-1000' if rank<=1000 else '1001-3000'))
        vals=np.array([1,int(d[i]),int(e[i]),max1,max3,anymax,int(d[i]>e[i]),int(d[i]==10 and e[i]==0),int(e[i]==0),int(max3>0)])
        for g in groups: stats[g]+=vals
    print('unanimous diff',official,unanimous.most_common(12))
    print('slice',len(slice_qids),e[[ids[x] for x in slice_qids]].mean()*10)
    pairs=read_zip_single_json(data/'v2_Complementary_Pairs_Val_mscoco.zip')
    pairs=sorted(set(tuple(sorted((a,b))) for a,b in pairs if a in ids and b in ids and a!=b))
    pt=Counter()
    for a,b in pairs:
        l,r=ids[a],ids[b]
        pt['all']+=1
        pt['both_D']+=int(d[l]==10 and d[r]==10)
        pt['both_E']+=int(e[l]==10 and e[r]==10)
        pt['matched_question']+=int(qs[a]==qs[b])
        pt['both_full_possible']+=int(bool(votesets[a]&vocab[3000]) and bool(votesets[b]&vocab[3000]))
        left=votesets[a]&vocab[3000]
        right=votesets[b]&vocab[3000]
        if left and right and left.isdisjoint(right) and qs[a]==qs[b]:
            pt['answerable_distinct']+=1
            pt['D_answerable_distinct']+=int(d[l]==10 and d[r]==10)
            pt['E_answerable_distinct']+=int(e[l]==10 and e[r]==10)
        if not votesets[a]&votesets[b] and qs[a]==qs[b]:
            pt['same_question_disjoint']+=1
            pt['D_disjoint']+=int(d[l]==10 and d[r]==10)
            pt['E_disjoint']+=int(e[l]==10 and e[r]==10)
    print('pairs',pt)
    summary={}
    for g,line in stats.items():
        n,sd,se,s1,s3,sa,better,win,zero,covered=map(int,line)
        summary[g]=dict(n=n,D=round(10*sd/n,4),E=round(10*se/n,4),oracle_1k=round(10*s1/n,4),oracle_3k=round(10*s3/n,4),oracle_any=round(10*sa/n,4),opportunity_pp=round(10*(s3-se)/len(e),4),D_better=better,D_full_E_zero=win,E_zero=zero,covered_3k=covered)
        if not g.startswith('type '):print(g,n,*[round(10*x/n,2) for x in (sd,se,s1,s3,sa)],round(10*(s3-se)/len(e),2),better,win,zero,covered)
    print('types',[(key,x['n'],x['E'],x['oracle_3k'],x['opportunity_pp']) for key,x in sorted(summary.items(),key=lambda kv:-kv[1]['opportunity_pp']) if key.startswith('type ')][:20])
    save(out/'diagnostics.json',dict(commit='52087cda27465e5c8fda46b0f549c821608f270c',by_group=summary,pairs=dict(pt),unanimous=dict(official),asset_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in assets.glob('*.json')}))


if __name__ == "__main__":
    main()
