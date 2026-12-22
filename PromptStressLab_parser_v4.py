#!/usr/bin/env python3
"""CPU-only, additive parser sensitivity audit. Never writes the run database or changes V3."""
import argparse
import csv
import itertools
import json
import math
import os
import re
import sqlite3
import sys
import time
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

VERSION='parser-v4-content-sensitivity'
LEGACY={'SciERC','SciER','EBM-NLP'}
FAIL=(ValueError,TypeError,KeyError,OverflowError,RecursionError)
S=M=R=E=DB=SPECS=None


def require(ok,msg):
    if not ok: raise RuntimeError(msg)


def open_ro(path):
    require(path.is_file(),f'Missing database: {path}')
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=120)
    db.row_factory=sqlite3.Row
    db.execute('PRAGMA query_only=ON')
    db.execute('PRAGMA busy_timeout=120000')
    return db


def init(root,run,engine):
    global S,M,R,E,DB,SPECS
    os.environ.update(ROOT=str(root),RUN=str(run))
    sys.path[:0]=[str(engine),str(root)]
    import shared as S, metrics as M, PromptStressLab_recover as R, PromptStressLab_eval_final as E
    DB=open_ro(Path(run)/'run.sqlite')
    SPECS=S.read(Path(run)/'manifests/training_demos_and_schemas.json')


def field_for(s):
    return 'relations' if s=='DocRED' else 'answers' if s=='CUAD' else 'entities'


def unwrap_fence(raw):
    t=raw.strip()
    m=re.match(r'(?is)^```(?:json)?[ \t]*\r?\n?',t)
    if m:t=t[m.end():].lstrip()
    return t


def root_array(obj,setting):
    """Only one task-declared field is inferable; never infer type or coordinates."""
    if not isinstance(obj,list):return None
    field=field_for(setting)
    expected={'entities','relations'} if setting in LEGACY else {field}
    if len(obj)==1 and isinstance(obj[0],dict) and set(obj[0])==expected and all(isinstance(v,list) for v in obj[0].values()):
        return obj[0], 'singleton_object_array'
    if setting in LEGACY:return None
    if field=='answers':
        if all(isinstance(v,str) for v in obj):return {field:obj},'bare_array'
    else:
        needed={'start','end','type'} if field=='entities' else {'head','tail','type'}
        if all(isinstance(v,dict) and needed<=set(v) for v in obj):return {field:obj},'bare_array'
    return None


def complete_adapter(raw,prompt,setting,spec):
    """Complete JSON structures only. Strict schema validity is not altered."""
    try:
        x,_=R.unpack_wrappers(raw)
        q=root_array(x,setting)
        if q is not None:return q
    except FAIL:pass
    t=unwrap_fence(raw)
    dec=R.strict_json(t)
    if not t.startswith('{'):return None,'none'
    try:x,end=dec.raw_decode(t)
    except FAIL:return None,'none'
    if not isinstance(x,dict):return None,'none'
    suffix=t[end:].strip()
    # Existing parser rejects trailing structural delimiters. Here allow exactly
    # one superfluous closing brace, only for the content-only sensitivity.
    if suffix=='}':return x,'single_extra_brace'
    # A second object is not accepted unless explicitly labelled Schema and
    # exactly equal to the actual prompt's declared JSON prototype.
    m=re.match(r'(?i)^Schema\s*:\s*',suffix)
    if m:
        try:echo=dec.decode(suffix[m.end():].strip());layout=R.declared_layout(prompt)
        except FAIL:return None,'none'
        if layout is not None and echo==layout and x!=layout:
            return x,'exact_schema_echo'
    return None,'none'


def observed_prefix(raw,setting):
    """Read complete array items until the first truncation/syntax interruption.
    Never append braces, close strings, infer a field, or invent an item.
    A prefix is diagnostic only and never schema-valid.
    """
    allowed={'entities','relations'} if setting in LEGACY else {field_for(setting)}
    t=unwrap_fence(raw); dec=R.strict_json(t)
    if not t.startswith('{'):return None
    def ws(i):
        while i<len(t) and t[i].isspace():i+=1
        return i
    out={};i=1
    def finish():
        # Do not award empty-empty credit for an unfinished response.
        nonempty={k:v for k,v in out.items() if v}
        return nonempty or None
    while True:
        i=ws(i)
        if i>=len(t):return finish()
        try:key,i=dec.raw_decode(t,i)
        except FAIL:return finish()
        # Never choose between duplicate canonical fields.
        if not isinstance(key,str) or key in out:return None
        if key not in allowed:return finish()
        i=ws(i)
        if i>=len(t) or t[i]!=':':return finish()
        i=ws(i+1)
        if i>=len(t) or t[i]!='[':return finish()
        i+=1;out[key]=[]
        while True:
            i=ws(i)
            if i>=len(t):return finish()
            if t[i]==']':i+=1;break
            try:item,k=dec.raw_decode(t,i)
            except FAIL:return finish()
            k=ws(k)
            if k<len(t) and t[k] not in ',]':return finish()
            # Scalars at EOF could be truncated numeric/literal tokens.
            if k>=len(t) and not isinstance(item,(dict,list,str)):return finish()
            out[key].append(item)
            if k>=len(t):return finish()
            if t[k]==']':i=k+1;break
            i=k+1
        i=ws(i)
        if i>=len(t) or t[i]=='}':return finish()
        if t[i]!=',':return finish()
        i+=1


def unit(k):
    rec=DB.execute('SELECT * FROM records WHERE k=?',(k,)).fetchone()
    require(rec is not None,f'Missing record {k}')
    r=S.unpack(rec['body']);s=r['setting'];spec=SPECS[s]['spec']
    rg=dict(r);rg['gold'],_=E.normalise(r['gold'],s,spec)
    jobs=defaultdict(list)
    for j in DB.execute('''SELECT j.id,j.m,j.c,j.w,j.prompt,j.sha,p.raw,p.ids,p.stop,
          v.first_turn_raw,v.new_valid,v.first_turn_strict_valid,v.new_n
          FROM jobs j JOIN pred p USING(id) JOIN recovery_pred v USING(id)
          WHERE j.k=? ORDER BY j.m,j.c,j.w''',(k,)).fetchall():
        jobs[j['m'],j['c']].append(j)
    expected={(m,c) for m in S.LLMS for c in S.P+(S.A if rec['abl'] else ())}
    require(set(jobs)==expected,f'Incomplete grid: {k}')
    rows=[];win=[]
    for (model,cond),group in jobs.items():
        require([j['w'] for j in group]==list(range(rec['nwin'])),f'Incomplete windows: {k}/{model}/{cond}')
        baseline=[];improved=[];observed=[];valid=[];rules=[];prules=[]
        for j in group:
            require(len(S.unpack(j['ids']))==j['new_n'],f'Token count mismatch {j["id"]}')
            prompt=S.unpack(j['prompt']);require(S.H(prompt)==j['sha'],f'Prompt mismatch {j["id"]}')
            if j['new_valid']:
                x=M.strict(j['raw']);source='recovered_valid'
            else:
                x,source=E.extract(j['first_turn_raw'],prompt,s,spec,M,R)
            x,_=E.normalise(x,s,spec);err=E.schema_error(r,x,spec,M)
            valid.append(x if not err else None)
            better=x;rule='unchanged'
            if x is None:
                candidate,crule=complete_adapter(j['first_turn_raw'],prompt,s,spec)
                if candidate is not None:
                    better,_=E.normalise(candidate,s,spec);rule=crule
            prefix=better;prule='unchanged'
            if better is None and j['stop']=='limit':
                candidate=observed_prefix(j['first_turn_raw'],s)
                if candidate is not None:
                    prefix,_=E.normalise(candidate,s,spec);prule='observed_prefix'
            baseline.append(x);improved.append(better);observed.append(prefix)
            rules.append(rule);prules.append(prule)
            win.append(dict(job_id=j['id'],k=k,setting=s,model=model,split=rec['split'],condition=cond,window=j['w'],stop=j['stop'],literal_valid=j['first_turn_strict_valid'],recovered_valid=j['new_valid'],normalized_schema_valid=int(not err),baseline_object=int(x is not None),complete_adapter=rule,observed_prefix_adapter=prule,baseline_rule=source,baseline_schema_error=err,output_tokens=j['new_n']))
        strict=E.merge_valid(r,valid);strict_scores=M.evaluate(rg,strict)
        primary=field_for(s);fields=[primary]+(['relations'] if s in ('SciERC','SciER') else [])
        for field in fields:
            row=dict(k=k,record_id=rec['rid'],setting=s,model=model,split=rec['split'],condition=cond,block='main' if cond in S.P else 'ablation',field=field,primary=int(field==primary),nwin=len(group),normalized_valid=int(strict is not None),strict_f1=strict_scores['relation_f1' if field=='relations' else 'exact'],complete_adapters=sum(v!='unchanged' for v in rules),prefix_adapters=sum(v!='unchanged' for v in prules),truncated_windows=sum(j['stop']=='limit' for j in group))
            for name,objs in [('v3',baseline),('v4',improved),('prefix',observed)]:
                q,reasons=E.score_content(rg,objs,spec,M,field)
                for key,val in q.items():row[f'{name}_{key}']=val
            row['delta_v4']=row['v4_f1']-row['v3_f1'];row['delta_prefix']=row['prefix_f1']-row['v4_f1']
            rows.append(row)
    return rows,win,len(jobs)


def check_baseline(rows,run):
    path=run/'EVAL_FINAL/LATEST/per_output.csv'
    if not path.is_file():return {'status':'no_saved_v3_csv','comparisons':0}
    saved={}
    with path.open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):saved[r['k'],r['model'],r['condition']]=r
    require(len(saved)==len({(r['k'],r['model'],r['condition']) for r in rows}),'V3 baseline grid differs')
    checked=0
    for r in rows:
        key=r['k'],r['model'],r['condition'];require(key in saved,f'V3 baseline missing {key}');old=saved[key];field=r['field']
        pairs=[('normalized_valid','normalized_valid'),('strict_f1','relation_f1' if field=='relations' else 'exact'),('v3_f1',f'content_{field}_f1'),('v3_tp',f'content_{field}_tp'),('v3_gold',f'content_{field}_gold'),('v3_pred',f'content_{field}_pred')]
        if field!='relations':pairs.append(('v3_partial_f1',f'content_{field}_partial_f1'))
        for a,b in pairs:
            require(b in old and old[b]!='',f'V3 missing metric {key}/{b}')
            require(math.isclose(float(r[a]),float(old[b]),rel_tol=0,abs_tol=1e-8),f'V3 mismatch {key}/{field}/{a}: {r[a]} != {old[b]}');checked+=1
    return {'status':'exact_baseline_reproduced','comparisons':checked,'logical_outputs':len(saved),'saved_v3_sha256':S.fh(path)}


def summarize(df,keys):
    import pandas as pd
    rows=[]
    for key,g in df.groupby(keys,sort=True,dropna=False):
        key=key if isinstance(key,tuple) else (key,);r=dict(zip(keys,key));r['n']=len(g);r['normalized_valid_rate']=g.normalized_valid.mean();r['strict_macro_f1']=g.strict_f1.mean()
        for a in ('v3','v4','prefix'):
            t=int(g[f'{a}_tp'].sum());den=int(g[f'{a}_gold'].sum()+g[f'{a}_pred'].sum())
            r[f'{a}_macro_f1']=g[f'{a}_f1'].mean();r[f'{a}_micro_f1']=2*t/den if den else float(g[f'{a}_complete'].mean());r[f'{a}_tp']=t
        r.update(v4_gain=(g.delta_v4>1e-12).sum(),v4_loss=(g.delta_v4<-1e-12).sum(),prefix_gain=(g.delta_prefix>1e-12).sum(),prefix_loss=(g.delta_prefix<-1e-12).sum(),complete_adapter_windows=int(g.complete_adapters.sum()),prefix_adapter_windows=int(g.prefix_adapters.sum()),delta_v4=g.delta_v4.mean(),delta_prefix=g.delta_prefix.mean())
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',default='/home/tahiti/PromptStressLab');ap.add_argument('--run');ap.add_argument('--engine');ap.add_argument('--workers',type=int,default=4);ap.add_argument('--out');args=ap.parse_args()
    require(1<=args.workers<=32,'Invalid worker count');root=Path(args.root).resolve();run=Path(args.run).resolve() if args.run else root/'EXTENDED_V2/RQ_RUN_1_RECOVERED';engine=Path(args.engine).resolve() if args.engine else root/'EXTENDED_V2/engine_fast_5883c18ac453'
    init(root,run,engine);cfg=S.config(DB);schema=run/'manifests/training_demos_and_schemas.json';require(cfg['schemas_sha256']==S.fh(schema),'Frozen schema mismatch');require(cfg['code']==S.codeid(),'Original engine changed')
    counts={n:DB.execute('SELECT count(*) FROM '+n).fetchone()[0] for n in ('jobs','pred','recovery_pred','ll')};require(counts['jobs']==counts['pred']==counts['recovery_pred']==E.EXPECTED[0],'Incomplete or changed run')
    keys=[x[0] for x in DB.execute('SELECT k FROM records ORDER BY k').fetchall()];DB.close();print(f'[PLAN] {len(keys)} records, {counts["pred"]} window outputs, workers={args.workers}, GPU=none',flush=True)
    import multiprocessing as mp
    started=time.monotonic();rows=[];wins=[];logical=0
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),initializer=init,initargs=(root,run,engine)) as pool:
        for i,(r,w,n) in enumerate(pool.map(unit,keys,chunksize=4),1):
            rows.extend(r);wins.extend(w);logical+=n
            if i%50==0 or i==len(keys):
                dt=time.monotonic()-started;print(f'[CPU] records={i}/{len(keys)} windows={len(wins)}/{counts["pred"]} logical={logical} ETA~{(len(keys)-i)*dt/i/60:.1f}min',flush=True)
    require(len(wins)==counts['pred'] and logical==E.EXPECTED[1],'Audit count mismatch')
    baseline=check_baseline(rows,run);print('[BASELINE]',baseline,flush=True)
    import pandas as pd
    df=pd.DataFrame(rows);wf=pd.DataFrame(wins);require(not df.duplicated(['k','model','condition','field']).any(),'Duplicate scores');require(not wf.job_id.duplicated().any(),'Duplicate window audit')
    parent=Path(args.out).resolve() if args.out else run/'PARSER_V4';parent.mkdir(parents=True,exist_ok=True);out=parent/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir()
    df.to_csv(out/'per_output_field.csv',index=False);wf.to_csv(out/'per_window.csv',index=False)
    summary=summarize(df,['split','setting','model','condition','field']);summary.to_csv(out/'dataset_model_prompt_field.csv',index=False)
    primary=df[(df.primary==1)&(df.split=='evaluation')].copy();summarize(primary,['setting','model','condition']).to_csv(out/'dataset_model_prompt_primary.csv',index=False)
    changes=df[(df.complete_adapters>0)|(df.prefix_adapters>0)];changes.to_csv(out/'changed_outputs.csv',index=False)
    wf.groupby(['setting','model','split','condition','complete_adapter','observed_prefix_adapter'],dropna=False).size().rename('windows').reset_index().to_csv(out/'adapter_counts.csv',index=False)
    # Report paired gains/losses, never select a parser by test F1 and never reclassify schema validity.
    status=dict(version=VERSION,counts_at_start=counts,logical_outputs=logical,field_rows=len(df),baseline_check=baseline,strict_schema_policy='unchanged V3',content_policy='complete task-shaped root arrays, single surplus brace, exact labelled prompt-schema echo; no label/offset invention',prefix_policy='separate diagnostic only, complete emitted values while stop=limit; no synthetic closure',new_generations=0,new_likelihoods=0,database_open_mode='read-only',schema_sha256=S.fh(schema),script_sha256=S.fh(Path(__file__)))
    (out/'audit.json').write_text(json.dumps(status,indent=2)+'\n')
    link=parent/'LATEST';tmp=parent/('.LATEST-'+out.name);tmp.symlink_to(out.name,target_is_directory=True);os.replace(tmp,link)
    main_table=summary[(summary.split=='evaluation')&summary.condition.str.startswith('P')];cols=['setting','model','condition','field','n','normalized_valid_rate','strict_macro_f1','v3_macro_f1','v4_macro_f1','prefix_macro_f1','v4_gain','v4_loss','prefix_gain','prefix_loss'];print('\n=== AUDIT PER DATASET / MODEL / PROMPT / FIELD ===');print(main_table[cols].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\n=== ADAPTER COUNTS ===');print(wf.complete_adapter.value_counts().to_string());print(wf.observed_prefix_adapter.value_counts().to_string());print('[DONE]',out,'\n[DATABASE] READ ONLY\n[NEW LLM GENERATIONS] 0\n[NEW POSIX SCORES] 0',flush=True)

if __name__=='__main__':main()
