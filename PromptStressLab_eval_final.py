#!/usr/bin/env python3
"""Read-only full evaluation of PromptStressLab recovered responses. CPU audit + optional RQ report."""
import argparse
import copy
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

VERSION = 'evaluation-v3-20261221'
EXPECTED = (29076, 27906, 19926, 140196)
POLICY = {
    'literal': 'original schema validity on the actual first assistant turn, before wrapper extraction',
    'recovered': 'original strict schema on recovered evaluation JSON; reference label case canonicalized',
    'normalized': 'extract one complete JSON object, prompt-declared legacy key mapping, unique case-only ontology mapping; full original schema constraints remain',
    'independent': 'score explicit field arrays independently; malformed/out-of-range/unknown-label items count as unmatched predictions; no inferred items; unavailable fields score zero; missing CUAD windows do not earn empty-empty credit',
    'labels': 'exact spelling wins; casefold only if unique in the frozen schema; no fuzzy matching or synonym substitution; DocRED IDs and relation codes remain exact',
    'relationships': 'independent scientific relation score does not require membership in the predicted entity array; dangling endpoints counted separately; normalized schema still requires membership',
    'gold': 'normalize representational label case against frozen ontology; never use gold to transform predictions',
    'timing': 'historical timing only, including Gemma post-turn overrun; no corrected-latency claim',
    'primary': 'normalized schema-gated F1; independent content F1 is a separate diagnostic estimand',
    'per_type': 'micro counts over well-formed items with permitted labels; malformed items remain penalized in overall independent F1 and are tabulated separately',
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def canonical(label, allowed, fold=True):
    if not isinstance(label, str):
        return label, 'malformed'
    if label in allowed:
        return label, 'exact'
    hits = [v for v in allowed if fold and v.casefold() == label.casefold()]
    if len(hits) == 1:
        return hits[0], 'case_only'
    return label, 'ambiguous' if len(hits) > 1 else 'unknown'


def normalise(obj, setting, spec, labels=None, source='prediction'):
    """Only change labels with a unique, schema-defined case equivalent."""
    x = copy.deepcopy(obj)
    if not isinstance(x, dict):
        return x, 0
    changed = 0
    for field, key in [('entities','entity_types'), ('relations','relation_types')]:
        arr = x.get(field)
        if not isinstance(arr, list):
            continue
        for item in arr:
            if not isinstance(item, dict) or 'type' not in item:
                continue
            old = item['type']
            new, state = canonical(old, spec.get(key, []), setting != 'DocRED')
            if labels is not None:
                labels[(source, field, str(old), str(new), state)] += 1
            if state == 'case_only':
                item['type'] = new
                changed += 1
    return x, changed


def extract(raw, prompt, setting, spec, M, R):
    try:
        obj, rule = R.unpack_wrappers(raw)
    except R.FAIL:
        return None, 'unresolved_json'
    if not isinstance(obj, dict):
        return None, 'not_object'
    # Preserve the canonical fields if present; only use explicitly declared aliases.
    if setting in ('SciERC','SciER','EBM-NLP'):
        try:
            adapted = R.adapt_declared(obj, R.declared_layout(prompt), setting, spec)
            if adapted != obj:
                obj, rule = adapted, rule + '+declared_keys'
        except R.FAIL:
            pass
    return obj, rule


def schema_error(r, obj, spec, M):
    if obj is None:
        return 'json_or_object'
    try:
        M.schema(r, obj, spec)
        return ''
    except (ValueError,TypeError,KeyError,OverflowError,RecursionError) as e:
        return 'schema ' + str(e)


def merge_valid(r, objects):
    if any(x is None for x in objects):
        return None
    if r['setting'] == 'CUAD':
        return {'answers': list(dict.fromkeys(t for x in objects for t in x['answers']))}
    require(len(objects)==1, 'Multiple windows on non-CUAD task')
    return objects[0]


def nonblank(v):
    return isinstance(v,str) and bool(v.strip())


def content(r, objects, spec, M, field):
    """No gold access until explicit predicted items and invalid-item counts are fixed."""
    s = r['setting']
    allowed = spec.get('entity_types' if field=='entities' else 'relation_types', [])
    pred, bad, available, dangling, unsupported = [], 0, 0, 0, 0
    reasons = Counter()
    ids = {c['id'] for c in r.get('clusters',[])}
    for obj in objects:
        arr = obj.get(field) if isinstance(obj,dict) else None
        if not isinstance(arr,list):
            reasons['missing_array'] += 1
            continue
        available += 1
        mentions = {M.norm(e['text']) for e in obj.get('entities',[]) if isinstance(e,dict) and nonblank(e.get('text'))} if isinstance(obj.get('entities'),list) else set()
        for item in arr:
            reason = None
            if field == 'answers':
                if nonblank(item):
                    pred.append((item,'answers'))
                else:
                    reason = 'malformed_answer'
            elif not isinstance(item,dict):
                reason = 'malformed_item'
            elif not isinstance(item.get('type'),str) or item['type'] not in allowed:
                reason = 'invalid_label'
            elif field == 'entities':
                if s in ('SciERC','SciER','EBM-NLP'):
                    if nonblank(item.get('text')):
                        t = M.norm(item['text'])
                        pred.append((t,item['type']))
                        unsupported += int(t not in M.norm(r['input_text']))
                    else:
                        reason = 'malformed_text'
                else:
                    a,b = item.get('start'),item.get('end')
                    if type(a) is int and type(b) is int and 0 <= a < b <= len(r['tokens']):
                        pred.append(((a,b),item['type']))
                    else:
                        reason = 'invalid_span'
            else:
                h,t = item.get('head'),item.get('tail')
                if not (nonblank(h) and nonblank(t)):
                    reason = 'malformed_endpoint'
                elif s == 'DocRED' and (h not in ids or t not in ids):
                    reason = 'invalid_cluster_id'
                else:
                    if s != 'DocRED':
                        h,t = M.norm(h),M.norm(t)
                        dangling += int(h not in mentions or t not in mentions)
                    pred.append((h,item['type'],t))
            if reason:
                bad += 1
                reasons[reason] += 1
    if s == 'CUAD' or s == 'DocRED':
        pred = list(dict.fromkeys(pred))
    if s == 'CUAD':
        unsupported = sum(t not in r['input_text'] for t,_ in pred)
    return pred,bad,available,dangling,unsupported,reasons


def score_content(r, objects, spec, M, field, type_counts=None):
    pred,bad,available,dangling,unsupported,reasons = content(r,objects,spec,M,field)
    gold = M.triples(r['setting'],r['gold']) if field=='relations' else M.entities(r['setting'],r['gold'])
    if r['setting']=='DocRED':
        gold = list(dict.fromkeys(gold))
    g,p = len(gold),len(pred)+bad
    matched=Counter(gold)&Counter(pred)
    tp = sum(matched.values())
    if type_counts is not None:
        for kind,items in [('gold',Counter(gold)),('pred',Counter(pred)),('tp',matched)]:
            for item,n in items.items(): type_counts[(field,item[1],kind)]+=n
    complete = int(available == len(objects))
    f1 = 2*tp/(g+p) if g+p else float(complete)
    out = dict(f1=f1, tp=tp, gold=g, pred=p, malformed=bad, available_windows=available,
               complete=complete, dangling=dangling, unsupported=unsupported)
    if field!='relations':
        partial_tp = M.partial(gold,pred)*(g+len(pred))/2 if g+len(pred) else 0.0
        out['partial_tp'] = round(partial_tp)
        out['partial_f1'] = 2*out['partial_tp']/(g+p) if g+p else float(complete)
    if field=='answers':
        soft_tp = M.answer_soft(gold,pred)*(g+len(pred))/2 if g+len(pred) else 0.0
        out['soft_f1'] = 2*soft_tp/(g+p) if g+p else float(complete)
        out['answerability'] = float(complete and not bad and bool(g)==bool(pred))
    return out, reasons


def evaluate(db, specs, M, S, R, diagnostics=False):
    """Return original RQ-engine-compatible rows, fields and vocabulary, plus audit sidecars."""
    rows, outputs, vocab, windows = [],{},set(),[]
    label_counts, issue_counts, gold_counts, demo_counts, type_counts = Counter(),Counter(),Counter(),Counter(),Counter()
    prompt_samples = {}
    db.row_factory = sqlite3.Row
    for setting, data in specs.items():
        spec=data['spec']
        for demo in data.get('demos',[]):
            if isinstance(demo,dict):
                c=Counter(); normalise(demo.get('gold',demo),setting,spec,c,'demo')
                for key,n in c.items(): demo_counts[(setting,*key)] += n
    # Materialize each read before CPU work so rollback-journal writers are not blocked.
    for idx, rec in enumerate(db.execute('SELECT * FROM records ORDER BY k').fetchall(),1):
        r=S.unpack(rec['body']); setting=r['setting']; k=r['k']; spec=specs[setting]['spec']
        rg=dict(r); c=Counter(); rg['gold'],gold_changes=normalise(r['gold'],setting,spec,c,'gold')
        for key,n in c.items(): gold_counts[(setting,rec['split'],*key)] += n
        jobs=defaultdict(list)
        for j in db.execute('''SELECT j.id,j.m,j.c,j.w,j.lo,j.hi,j.prompt,j.ninput,j.budget,
                    p.raw,p.ids,p.stop,p.seconds,p.origin,
                    v.first_turn_raw,v.old_valid,v.first_turn_strict_valid,v.new_valid,v.old_n,v.new_n
                    FROM jobs j JOIN pred p USING(id) JOIN recovery_pred v USING(id)
                    WHERE j.k=? ORDER BY j.m,j.c,j.w''',(k,)).fetchall():
            jobs[j['m'],j['c']].append(j)
        expected={(m,c) for m in S.LLMS for c in S.P+(S.A if rec['abl'] else ())}
        require(set(jobs)==expected, f'Incomplete model/condition grid: {k}')
        for (m,cond),js in jobs.items():
            require(len(js)==rec['nwin'] and [j['w'] for j in js]==list(range(rec['nwin'])),f'Missing windows: {k}/{m}/{cond}')
            objs, valid_objs, errors=[],[],[]; extracted=0; changed=0
            oldx, oldj, olderr = M.parse(r,[j['raw'] for j in js],spec)
            require(int(oldx is not None)==min(j['new_valid'] for j in js),f'Recovery validity mismatch {k}/{m}/{cond}')
            for j in js:
                require(len(S.unpack(j['ids']))==j['new_n'],f'Token count mismatch {j["id"]}')
                p=S.unpack(j['prompt'])
                # Saved recovered view already passed the old schema; otherwise inspect the actual first turn.
                if j['new_valid']:
                    obj,rule=M.strict(j['raw']),'recovered_valid'
                else:
                    obj,rule=extract(j['first_turn_raw'],p,setting,spec,M,R)
                pre=schema_error(r,obj,spec,M); extracted+=int(obj is not None)
                c=Counter(); obj,n=normalise(obj,setting,spec,c)
                for key,count in c.items(): label_counts[(setting,m,rec['split'],cond,*key)]+=count
                changed+=n; err=schema_error(r,obj,spec,M)
                objs.append(obj); valid_objs.append(obj if not err else None)
                if err: errors.append(err)
                if diagnostics:
                    windows.append(dict(id=j['id'],k=k,setting=setting,model=m,split=rec['split'],condition=cond,window=j['w'],
                         original_valid=j['old_valid'],literal_first_turn_valid=j['first_turn_strict_valid'],recovered_valid=j['new_valid'],
                         extracted_object=int(obj is not None),normalized_valid=int(not err),case_changes=n,
                         extraction_rule=rule,pre_normalization_failure=pre,remaining_failure=err,
                         old_tokens=j['old_n'],new_tokens=j['new_n'],truncated=int(j['stop']=='limit')))
                    pk=(setting,cond)
                    if pk not in prompt_samples:
                        found=Counter(re.findall(r'"type"\s*:\s*"([^"\n]+)"',p))
                        declared={v.casefold() for v in spec.get('relation_types',[])}
                        prompt_samples[pk]=dict(setting=setting,condition=cond,job_id=j['id'],relation_label_spellings={v:n for v,n in found.items() if v.casefold() in declared})
            x=merge_valid(r,valid_objs)
            require(not (oldx is not None and x is None),f'Normalization lost a valid answer: {k}/{m}/{cond}')
            prev=M.evaluate(r,oldx); strict=M.evaluate(rg,oldx); values=M.evaluate(rg,x)
            primary_field='relations' if setting=='DocRED' else 'answers' if setting=='CUAD' else 'entities'
            fields_to_score=[primary_field]+(['relations'] if setting in ('SciERC','SciER') else [])
            independent={}
            for field in fields_to_score:
                c=Counter() if diagnostics else None
                q,reasons=score_content(rg,objs,spec,M,field,c)
                if c is not None:
                    for key,n in c.items():type_counts[(setting,m,rec['split'],cond,*key)]+=n
                for reason,n in reasons.items(): issue_counts[(setting,m,rec['split'],cond,field,reason)]+=n
                for name,val in q.items(): independent['content_'+field+'_'+name]=val
                if field==primary_field:
                    independent.update(content_quality=q['f1'],content_primary_tp=q['tp'],content_primary_gold=q['gold'],content_primary_pred=q['pred'],content_primary_complete=q['complete'])
            origins={j['origin'] for j in js}; origin=next(iter(origins)) if len(origins)==1 else 'mixed_windows'
            fresh=origins.issubset({'fresh','fresh_batch'})
            row=dict(**M.meta(r,m),condition=cond,block='main' if cond in S.P else 'ablation',origin=origin,nwin=len(js),
              input_tokens=sum(j['ninput'] for j in js),output_tokens=sum(j['new_n'] for j in js),
              latency=sum(j['seconds'] for j in js) if origin=='fresh' else None,
              amortized_seconds=sum(j['seconds'] for j in js) if fresh else None,
              batch_windows=sum(j['origin']=='fresh_batch' for j in js),truncated=int(any(j['stop']=='limit' for j in js)) if fresh else None,
              original_valid=min(j['old_valid'] for j in js),literal_first_turn_valid=min(j['first_turn_strict_valid'] for j in js),
              recovered_valid=int(oldx is not None),recovered_json_valid=oldj,extracted_object=int(extracted==len(js)),
              valid=int(x is not None),normalized_valid=int(x is not None),json_valid=int(extracted==len(js)),
              failure=' | '.join(sorted(set(errors))),recovered_failure=olderr,case_changes=changed,gold_case_changes=gold_changes,
              old_reference_quality=prev['quality'],recovered_quality=strict['quality'],
              old_reference_relation_f1=prev.get('relation_f1'),recovered_relation_f1=strict.get('relation_f1'),
              recovered_exact=strict.get('exact'),recovered_partial=strict.get('partial'),**values,**independent)
            if setting=='CUAD':
                ans=r['gold']['answers']; row['gold_offsets']=len(ans)
                row['gold_in_window']=sum(any(j['lo']<=a['start_char'] and j['hi']>=a['end_char'] for j in js) for a in ans)
            fi=M.fields(r,x,spec)
            if fi is not None:
                for items in fi.values(): vocab.update(items)
            rows.append(row); outputs.setdefault((k,m),{})[cond]=(row,fi)
        if idx%100==0: print('[CPU] records',idx,'logical outputs',len(rows),flush=True)
    side=dict(windows=windows,label_counts=label_counts,gold_counts=gold_counts,demo_counts=demo_counts,issue_counts=issue_counts,type_counts=type_counts,prompt_samples=list(prompt_samples.values()))
    return rows,outputs,sorted(vocab),side


def measure_for_engine(db,specs,M):
    import shared as S
    import recovery_reference as R
    rows,outputs,vocab,_=evaluate(db,specs,M,S,R)
    require(len(rows)==EXPECTED[1],'Unexpected full report grid')
    return rows,outputs,vocab


def install_engine(src,dest,root):
    """Install an isolated analysis-only engine; generation code and frozen snapshots untouched."""
    hook='''\n# Final evaluation overlay (does not change generation or likelihood).\ndef measure(db, specs):\n    import sys\n    from evaluation_final import measure_for_engine\n    return measure_for_engine(db, specs, sys.modules[__name__])\n'''
    base=(src/'metrics.py').read_text(); patched=base+hook
    payloads={'metrics.py':patched.encode(),'evaluation_final.py':Path(__file__).read_bytes(),'recovery_reference.py':(root/'PromptStressLab_recover.py').read_bytes()}
    # Include the overlay itself in the existing analysis-version fingerprint via a source digest.
    digest=hashlib.sha256(payloads['evaluation_final.py']+payloads['recovery_reference.py']).hexdigest()
    payloads['metrics.py']+=f'\n# evaluation overlay SHA256: {digest}\n'.encode()
    stats=(src/'stats.py').read_text(); needle='        "quality",\n        "exact",'
    require(stats.count(needle)==1,'Unexpected statistics layout')
    payloads['stats.py']=stats.replace(needle,'        "quality",\n        "literal_first_turn_valid",\n        "recovered_valid",\n        "recovered_quality",\n        "normalized_valid",\n        "content_quality",\n        "content_entities_f1",\n        "content_relations_f1",\n        "content_answers_soft_f1",\n        "exact",',1).encode()
    if dest.exists():
        require(all((dest/n).is_file() and (dest/n).read_bytes()==v for n,v in payloads.items()),f'Existing evaluator differs: {dest}; choose another --engine-out')
        return
    temp=Path(tempfile.mkdtemp(prefix=dest.name+'.tmp-',dir=dest.parent))
    try:
        shutil.copytree(src,temp,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
        for n,v in payloads.items(): (temp/n).write_bytes(v)
        for n in ('shared.py','inputs.py','templates.py','freeze.py','engine.py','fast_engine.py'):
            require((temp/n).read_bytes()==(src/n).read_bytes(),f'Generation source changed: {n}')
        temp.rename(dest)
    except BaseException:
        shutil.rmtree(temp,ignore_errors=True); raise


def summary_tables(df,out,boot):
    import numpy as np
    import pandas as pd
    main=df[(df.split=='evaluation')&(df.block=='main')].copy()
    cols=['original_valid','literal_first_turn_valid','recovered_valid','extracted_object','normalized_valid','old_reference_quality','recovered_quality','quality','content_quality','exact','partial','old_reference_relation_f1','recovered_relation_f1','relation_f1','content_entities_f1','content_entities_partial_f1','content_relations_f1','content_answers_f1','content_answers_soft_f1','content_primary_complete','truncated']
    cols=[c for c in cols if c in df]
    def ci(g,c):
        d=g.groupby('group',sort=True)[c].agg(['sum','count']); d=d[d['count']>0]
        if len(d)<2 or boot==0: return (np.nan,np.nan)
        rng=np.random.default_rng(42); ids=rng.integers(0,len(d),size=(boot,len(d)))
        v=d['sum'].to_numpy()[ids].sum(1)/d['count'].to_numpy()[ids].sum(1)
        return tuple(np.quantile(v,[.025,.975]))
    def summarize(data,keys,bootstrap=False):
        res=[]
        for key,g in data.groupby(keys,sort=True):
            row=dict(zip(keys,key)); row.update(n=len(g),documents=g.k.nunique(),groups=g['group'].nunique())
            row.update({c:g[c].mean() for c in cols})
            for prefix,t,p,n in [('normalized','tp','pred_n','gold_n'),('independent','content_primary_tp','content_primary_pred','content_primary_gold'),('independent_relation','content_relations_tp','content_relations_pred','content_relations_gold')]:
                if t not in g or not g[t].notna().any(): continue
                a,b,c=g[t].sum(),g[p].sum(),g[n].sum()
                row.update({prefix+'_micro_precision':a/b if b else np.nan,prefix+'_micro_recall':a/c if c else np.nan,prefix+'_micro_f1':2*a/(b+c) if b+c else np.nan})
            nonempty=g[g.content_primary_gold>0]
            row.update(nonempty_gold_n=len(nonempty),independent_f1_nonempty=nonempty.content_quality.mean(),normalized_f1_nonempty=nonempty.quality.mean())
            if bootstrap:
                for c in ['normalized_valid','quality','content_quality']:
                    row[c+'_lo'],row[c+'_hi']=ci(g,c)
            res.append(row)
        return pd.DataFrame(res)
    a=summarize(main,['setting','model'],True); a.to_csv(out/'dataset_model.csv',index=False)
    b=summarize(main,['setting','model','condition']); b.to_csv(out/'dataset_model_condition.csv',index=False)
    summarize(df[df.split=='calibration'],['setting','model','condition']).to_csv(out/'calibration.csv',index=False)
    # Ablation comparisons on the exact matched subset, including P anchors.
    ab=df[(df.split=='evaluation') & df.k.isin(df.loc[df.block=='ablation','k'])]
    summarize(ab,['setting','model','condition']).to_csv(out/'ablation_matched.csv',index=False)
    main[main.normalized_valid==0].groupby(['setting','model','condition','failure']).size().rename('n').reset_index().to_csv(out/'remaining_failures.csv',index=False)
    supp=[]; comparisons=[]; per_pair=[]
    for (s,m),g in df[df.split=='evaluation'].groupby(['setting','model']):
        by=g.pivot(index='k',columns='condition',values=['quality','content_quality','recovered_valid','normalized_valid'])
        p=by['normalized_valid'][[f'P{i}' for i in range(1,7)]]; q=by['recovered_valid'][p.columns]
        supp.append(dict(setting=s,model=m,documents=len(p),all6_recovered=int(q.eq(1).all(axis=1).sum()),all6_normalized=int(p.eq(1).all(axis=1).sum()),adjacent_recovered=int(sum((q[a]*q[b]).sum() for a,b in zip(p.columns[:-1],p.columns[1:]))),adjacent_normalized=int(sum((p[a]*p[b]).sum() for a,b in zip(p.columns[:-1],p.columns[1:]))),adjacent_total=5*len(p)))
        group=g.drop_duplicates('k').set_index('k')['group']
        pairs=list(itertools.combinations(p.columns,2))+[('P3',a) for a in ('A2','A3','A4','A5','A6')]+[('P4','A2'),('A2','P5'),('A5','P6'),('A6','P6')]
        for src,tgt in pairs:
            if src not in by['quality'] or tgt not in by['quality']: continue
            z=pd.DataFrame({'group':group,'normalized_delta':by['quality'][tgt]-by['quality'][src],'content_delta':by['content_quality'][tgt]-by['content_quality'][src]}).dropna()
            if z.empty: continue
            z=z.reset_index(); z['setting']=s;z['model']=m;z['source']=src;z['target']=tgt;per_pair.append(z)
            row=dict(setting=s,model=m,source=src,target=tgt,n=len(z),groups=z['group'].nunique())
            for c in ('normalized_delta','content_delta'):
                row[c]=z[c].mean();row[c+'_lo'],row[c+'_hi']=ci(z,c);row[c+'_drop_rate']=(z[c]<=-.1+1e-12).mean()
            comparisons.append(row)
    pd.DataFrame(supp).to_csv(out/'paired_support.csv',index=False)
    pd.DataFrame(comparisons).to_csv(out/'paired_contrasts.csv',index=False)
    pd.concat(per_pair,ignore_index=True).to_csv(out/'paired_per_record.csv',index=False)
    return a,b


def figures(a,b,out,S):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    out.mkdir(exist_ok=True)
    plt.rcParams.update({'figure.facecolor':'#FAF8F2','axes.facecolor':'#FFFEF9','font.size':13,'axes.edgecolor':'black','axes.linewidth':1.2,'pdf.fonttype':42})
    def plot(data,cols,titles,name,by_condition=False):
        fig,axes=plt.subplots(1,len(cols),figsize=(6*len(cols)+1,8),squeeze=False,layout='constrained'); axes=axes[0]
        for i,(ax,c,title) in enumerate(zip(axes,cols,titles)):
            if by_condition:
                m=data[data.model==S.LLMS[i]].pivot(index='setting',columns='condition',values=c).reindex(index=S.SETS,columns=S.P); xl=list(S.P)
            else:
                m=data.pivot(index='setting',columns='model',values=c).reindex(index=S.SETS,columns=S.LLMS);xl=['Qwen','Gemma','Mistral']
            im=ax.imshow(m.to_numpy(),vmin=0,vmax=1,cmap='viridis',aspect='auto',alpha=.92)
            ax.set_xticks(range(len(xl)),xl); ax.set_yticks(range(len(S.SETS)),S.SETS if i==0 else ['']*len(S.SETS));ax.set_title(title,weight='bold',pad=12)
            for (r,k),v in np.ndenumerate(m.to_numpy()):
                if np.isfinite(v):
                    ax.text(k,r,f'{v:.2f}',ha='center',va='center',color='white' if v<.55 else 'black',bbox=dict(boxstyle='round,pad=.12',fc='black' if v<.55 else 'white',alpha=.20,ec='black',lw=.8))
            for y in (2.5,7.5):ax.axhline(y,color='black',lw=1.2)
        fig.colorbar(im,ax=list(axes),shrink=.82,pad=.02)
        for fmt in ('png','pdf'):fig.savefig(out/(name+'.'+fmt),dpi=240,bbox_inches='tight',pad_inches=.18)
        plt.close(fig)
    plot(a,['literal_first_turn_valid','recovered_valid','normalized_valid'],['Literal first turn','Extracted JSON + strict schema','Case-normalized schema'],'01_schema_validity')
    plot(a,['recovered_quality','quality','content_quality'],['Recovered strict F1','Normalized full-answer F1','Independent content F1'],'02_quality_comparison')
    plot(b,['content_quality']*3,[S.NAMES[m] for m in S.LLMS],'03_content_by_prompt',True)
    plot(b,['normalized_valid']*3,[S.NAMES[m] for m in S.LLMS],'04_validity_by_prompt',True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['audit','report','status']);ap.add_argument('--root',default='/home/tahiti/PromptStressLab');ap.add_argument('--run');ap.add_argument('--engine');ap.add_argument('--engine-out');ap.add_argument('--boot',type=int,default=2000);ap.add_argument('--no-figures',action='store_true');args=ap.parse_args()
    root=Path(args.root).resolve();base=root/'EXTENDED_V2';run=Path(args.run).resolve() if args.run else base/'RQ_RUN_1_RECOVERED';src=Path(args.engine).resolve() if args.engine else base/'engine_fast_5883c18ac453';dest=Path(args.engine_out).resolve() if args.engine_out else base/'engine_eval_final_v3'
    require(src!=dest and src not in dest.parents and dest not in src.parents and src.is_dir(),'Invalid source/target engine');require(args.boot>=0,'Invalid bootstrap count')
    os.environ.update(ROOT=str(root),RUN=str(run));sys.path[:0]=[str(src),str(root)]
    import shared as S,metrics as M,PromptStressLab_recover as R
    dbpath=run/'run.sqlite';require(dbpath.is_file(),'Run database not found')
    db=sqlite3.connect(dbpath.as_uri()+'?mode=ro',uri=True,timeout=120);db.row_factory=sqlite3.Row;db.execute('PRAGMA query_only=ON')
    config=S.config(db);specfile=run/'manifests/training_demos_and_schemas.json';require(S.fh(specfile)==config['schemas_sha256'],'Frozen schema changed');specs=S.read(specfile)
    require(set(specs)==set(S.SETS),'Incorrect settings');require(config['code']==S.codeid(),'Original engine mismatch')
    counts={n:db.execute('SELECT count(*) FROM '+n).fetchone()[0] for n in ('jobs','pred','recovery_pred','ll')};require(counts['jobs']==counts['pred']==counts['recovery_pred']==EXPECTED[0],'Incomplete or changed run')
    print('[COUNTS]',counts,'LL remaining',EXPECTED[3]-counts['ll'],flush=True)
    for m in S.LLMS:
        n=db.execute('SELECT count(*) FROM ll WHERE m=?',(m,)).fetchone()[0];print('[POSIX]',m,n,'/',config['ll_model'],flush=True)
    if args.stage=='status':db.close();return
    install_engine(src,dest,root)
    if args.stage=='report':
        require(counts['ll']==EXPECTED[3],'Finish missing POSIX scores before complete RQ report')
        require(args.boot>=10,'Full RQ report requires at least 10 bootstrap replicates')
        audit_dir=run/'EVAL_FINAL/LATEST'
        require((audit_dir/'policy.json').is_file(),'Run audit first')
        audit_policy=S.read(audit_dir/'policy.json')
        require(audit_policy['evaluator_sha256']==S.fh(Path(__file__)),'CPU audit is from another evaluator version; re-run audit')
        db.close();env=dict(os.environ,BOOT=str(args.boot))
        subprocess.run([sys.executable,'-u',str(root/'PromptStressLab_recover.py'),'report','--root',str(root),'--dest',str(run),'--engine',str(dest)],env=env,check=True)
        latest=run/'LATEST'; audit_file=latest/'audit.json'; report_audit=S.read(audit_file)
        report_audit['final_evaluation']=audit_policy
        report_audit['primary_quality_note']='Normalized full-schema F1 and independent field-content F1 are separate estimands. RQ1-RQ4 use normalized full-schema F1 and only normalized valid pairs for PSI.'
        report_audit['raw_export_note']='Raw export is the previously recovered view; evaluation-only label canonicalization does not modify any saved response.'
        S.write(audit_file,report_audit)
        import zipfile
        archive=latest/'RQ_summary.zip';tmp=latest/'RQ_summary.final.tmp'
        with zipfile.ZipFile(archive) as oldzip, zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as newzip:
            for info in oldzip.infolist():
                if info.filename!='audit.json':newzip.writestr(info,oldzip.read(info.filename))
            newzip.write(audit_file,'audit.json')
            for f in audit_dir.iterdir():
                if f.is_file() and f.name not in ('per_output.csv','per_window.csv','paired_per_record.csv'):
                    newzip.write(f,'EVAL_FINAL/'+f.name)
            if (audit_dir/'FIGURES').is_dir():
                for f in (audit_dir/'FIGURES').glob('*.pdf'):newzip.write(f,'EVAL_FINAL/FIGURES/'+f.name)
        os.replace(tmp,archive)
        print('[RQ REPORT]',latest.resolve(),flush=True)
        print('[RQ SUMMARY]',archive.resolve(),flush=True)
        return
    import pandas as pd
    from datetime import datetime
    out=run/'EVAL_FINAL'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True,exist_ok=False)
    # The complete predictions and recovery sidecar are immutable during likelihood rescoring.
    # No long-lived read transaction: POSIX writes may proceed between short reads.
    rows,_,_,side=evaluate(db,specs,M,S,R,True)
    require(all(db.execute('SELECT count(*) FROM '+n).fetchone()[0]==counts[n] for n in ('jobs','pred','recovery_pred')),'Prediction tables changed during evaluation')
    db.close();df=pd.DataFrame(rows)
    require(len(df)==EXPECTED[1] and len(df[(df.split=='evaluation')&(df.block=='main')])==EXPECTED[2],'Logical grid mismatch')
    require(not df.duplicated(['k','model','condition']).any(),'Duplicate logical outputs')
    require(len(side['windows'])==EXPECTED[0],'Window grid mismatch')
    df.to_csv(out/'per_output.csv',index=False);pd.DataFrame(side['windows']).to_csv(out/'per_window.csv',index=False)
    for name,prefix in [('label_counts',['setting','model','split','condition','source','field','original','canonical','status']),('gold_counts',['setting','split','source','field','original','canonical','status']),('demo_counts',['setting','source','field','original','canonical','status']),('issue_counts',['setting','model','split','condition','field','reason'])]:
        pd.DataFrame([(*k,n) for k,n in sorted(side[name].items())],columns=prefix+['n']).to_csv(out/(name+'.csv'),index=False)
    types=pd.DataFrame([(*k,n) for k,n in sorted(side['type_counts'].items())],columns=['setting','model','split','condition','field','label','kind','n'])
    types=types.pivot_table(index=['setting','model','split','condition','field','label'],columns='kind',values='n',aggfunc='sum',fill_value=0).reset_index()
    for key in ('gold','pred','tp'):
        if key not in types:types[key]=0
    types['micro_f1']=2*types.tp/(types.gold+types.pred).replace(0,float('nan'))
    types['precision']=types.tp/types.pred.replace(0,float('nan'));types['recall']=types.tp/types.gold.replace(0,float('nan'))
    types.to_csv(out/'per_type_micro.csv',index=False)
    (out/'prompt_label_examples.json').write_text(json.dumps(side['prompt_samples'],indent=2,ensure_ascii=False))
    (out/'policy.json').write_text(json.dumps(dict(version=VERSION,policy=POLICY,physical_outputs=EXPECTED[0],logical_outputs=len(df),new_generations=0,likelihood_cells_at_start=counts['ll'],schema_sha256=S.fh(specfile),evaluator_sha256=S.fh(Path(__file__)),bootstrap=args.boot,engine=str(dest)),indent=2))
    a,b=summary_tables(df,out,args.boot)
    if not args.no_figures:figures(a,b,out/'FIGURES',S)
    cols=['setting','model','n','literal_first_turn_valid','recovered_valid','normalized_valid','recovered_quality','quality','content_quality','independent_micro_f1','independent_f1_nonempty']
    print('\n=== ALL DATASETS x MODELS (P1-P6) ===\n'+a[cols].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\n=== ALL SETTINGS x MODELS x PROMPTS ===\n'+b[['setting','model','condition','normalized_valid','quality','content_quality']].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\n=== PSI PAIRED SUPPORT ===\n'+pd.read_csv(out/'paired_support.csv').to_string(index=False))
    g=pd.read_csv(out/'gold_counts.csv')
    print('\n=== GOLD LABEL SPELLING AUDIT ===\n'+g[g.split=='evaluation'].groupby(['setting','field','status']).n.sum().to_string())
    lab=pd.read_csv(out/'label_counts.csv');bad=lab[(lab.split=='evaluation') & (lab.status!='exact')]
    print('\n=== NONEXACT LABELS: COUNTS ===\n'+bad.groupby(['setting','model','field','status']).n.sum().to_string())
    print('\n=== SciERC: EXAMPLES OF RELATION LABELS IN FROZEN PROMPTS ===')
    for x in side['prompt_samples']:
        if x['setting']=='SciERC' and x['condition'].startswith('P'):print(x['condition'],x['relation_label_spellings'])
    failures=pd.read_csv(out/'remaining_failures.csv')
    if not failures.empty: print('\n=== REMAINING FULL-SCHEMA FAILURES ===\n'+failures.groupby(['setting','model','failure']).n.sum().to_string())
    import zipfile
    with zipfile.ZipFile(out/'EVAL_FINAL_SUMMARY.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in out.iterdir():
            if f.suffix in ('.csv','.json') and f.name not in ('per_output.csv','per_window.csv','paired_per_record.csv'):
                z.write(f,f.name)
        if (out/'FIGURES').is_dir():
            for f in (out/'FIGURES').glob('*.pdf'):z.write(f,'FIGURES/'+f.name)
    # Publish only a completed audit via an atomic relative symlink.
    link=out.parent/'LATEST';tmp=out.parent/('.LATEST-'+out.name);tmp.symlink_to(out.name,target_is_directory=True);os.replace(tmp,link)
    print('[DONE]',out,'\n[ENGINE]',dest,'\n[NEW GENERATIONS] 0\n[DATABASE] READ ONLY',flush=True)


if __name__=='__main__':main()
