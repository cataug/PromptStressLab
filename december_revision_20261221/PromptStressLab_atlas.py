#!/usr/bin/env python3
"""Read-only atlas of frozen prompts and archived outputs; no LLM/encoder calls."""
import argparse
import csv
import hashlib
import json
import math
import os
import sqlite3
import sys
import textwrap
import zlib
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

plt.rcParams.update({'pdf.fonttype': 42, 'font.family': 'DejaVu Sans',
                     'text.usetex': False})
if 'text.parse_math' in plt.rcParams: plt.rcParams['text.parse_math']=False
MODELS = {'qwen3_8b': 'Qwen3-8B', 'gemma_3_12b_it': 'Gemma-3-12B-IT',
          'mistral_7b_instruct_v03': 'Mistral-7B-Instruct-v0.3'}
SETS = ['SciERC','EBM-NLP','SciER','CrossNER-ai','CrossNER-literature',
        'CrossNER-music','CrossNER-politics','CrossNER-science','FiNER-139','CUAD','DocRED']
P = [f'P{i}' for i in range(1,7)]
A = [f'A{i}' for i in range(2,7)]
NAMES = dict(zip(P+A, ['Minimal task and schema','Formatting rules','Grounding rules',
                      'One demonstration','Definitions and three demonstrations',
                      'Additional checks and reminders','Three demonstrations','Definitions',
                      'Negative examples/checklist','Length-matched repetition','Compressed rules']))
BG='#FAF8F2'; INK='#142B32'; TEAL='#0C746D'; MUTED='#48636B'; LINE='#CCDAD7'
WIDTH=8.27; HEIGHT=11.69

def require(ok, message):
    if not ok: raise RuntimeError(message)

def sha(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()
def unpack(b): return json.loads(zlib.decompress(b))
def pretty(x): return json.dumps(x,ensure_ascii=False,indent=2)

def ro(path):
    require(path.is_file(),f'Missing database: {path}')
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=60)
    db.row_factory=sqlite3.Row
    db.execute('PRAGMA query_only=ON')
    return db

class Atlas:
    """Fixed-width vector text with explicit pagination and continuation headers."""
    def __init__(self,path):
        self.pdf=PdfPages(path,metadata={'Title':'PromptStressLab | Extraction Atlas',
            'Subject':'Frozen prompts and archived model replies; qualitative examples'})
        self.n=0; self.f=None; self.y=0; self.context=None
    def close_page(self):
        if self.f is not None:
            self.pdf.savefig(self.f,facecolor=BG); plt.close(self.f); self.f=None
    def page(self,section,title,sub=''):
        self.close_page(); self.n+=1; self.context=(section,title,sub)
        f=plt.figure(figsize=(WIDTH,HEIGHT),facecolor=BG); self.f=f
        f.add_artist(Rectangle((0,0.985),1,0.015,transform=f.transFigure,color=TEAL))
        f.text(.065,.956,'PROMPTSTRESSLAB  /  '+section.upper(),fontsize=9.7,fontweight='bold',color=TEAL,va='top')
        f.text(.065,.921,title,fontsize=17,fontweight='bold',color=INK,va='top')
        if sub: f.text(.065,.884,sub,fontsize=9.1,color=MUTED,va='top')
        f.add_artist(Rectangle((.065,.86),.87,.0014,transform=f.transFigure,color=LINE))
        f.add_artist(Rectangle((.065,.051),.87,.0014,transform=f.transFigure,color=LINE))
        f.text(.065,.035,'Archived evaluation data  |  No new inference',fontsize=8,color=MUTED,va='center')
        f.text(.935,.035,f'{self.n:03d}',fontsize=9.5,fontweight='bold',ha='right',va='center',color=INK)
        self.y=.843
    def space(self,needed):
        if self.y-needed < .075:
            section,title,sub=self.context
            self.page(section,title,sub+'  |  continued' if sub and not sub.endswith('continued') else sub)
    def heading(self,label,meta='',color=TEAL):
        self.space(.075); f=self.f
        f.add_artist(Rectangle((.065,self.y-.026),.87,.027,transform=f.transFigure,
                               facecolor='white',edgecolor=LINE,linewidth=.7))
        f.text(.076,self.y-.012,label,fontsize=10.4,fontweight='bold',color=color,va='center')
        if meta: f.text(.924,self.y-.012,meta,fontsize=8.1,color=MUTED,ha='right',va='center')
        self.y-=.036
    def block(self,value,mono=False):
        # Wrap by characters in a conservative fixed-width font; no truncation.
        font='DejaVu Sans Mono'; size=9.0 if mono else 9.2
        cols=92 if mono else 90
        step=1.28*size/(HEIGHT*72)
        lines=[]
        for raw in str(value).expandtabs(4).splitlines() or ['']:
            lines.extend(textwrap.wrap(raw,width=cols,replace_whitespace=False,
                drop_whitespace=False,break_long_words=True,break_on_hyphens=False) or [''])
        i=0
        while i<len(lines):
            self.space(2*step)
            n=min(len(lines)-i,max(1,int((self.y-.077)/step)))
            for k,line in enumerate(lines[i:i+n]):
                self.f.text(.076,self.y-k*step,line,fontsize=size,fontfamily=font,color=INK,va='top')
            self.y-=n*step+.010; i+=n
    def finish(self): self.close_page(); self.pdf.close()

def select(db,settings,seed,main_only):
    cases=[]
    for s in settings:
        rows=[(dict(v),unpack(v['body'])) for v in db.execute(
            "SELECT * FROM records WHERE s=? AND split='evaluation'",(s,)).fetchall()]
        require(len(rows)>=3,f'{s}: fewer than 3 evaluation records')
        rows.sort(key=lambda t:(len(t[1]['input_text']),sha(str(seed)+'|'+t[0]['k'])))
        chosen=[]; groups=set()
        for q,band in ((.20,'Short'),(.50,'Medium'),(.80,'Long')):
            target=round(q*(len(rows)-1))
            available=[(i,x) for i,x in enumerate(rows) if x[0]['k'] not in {a[0]['k'] for a in chosen}]
            # Include an existing ablation-cohort record at the middle quantile when possible.
            if band=='Medium' and not main_only and any(x[0]['abl'] for _,x in available):
                available=[(i,x) for i,x in available if x[0]['abl']]
            distinct=[(i,x) for i,x in available if x[0]['grp'] not in groups]
            i,(rec,r)=min(distinct or available,key=lambda v:(abs(v[0]-target),v[0]))
            groups.add(rec['grp']); chosen.append((rec,r,band))
        cases.extend(chosen)
    return cases

def get_metrics(run,keys):
    p=run/'EVAL_FINAL/LATEST/per_output.csv'; out={}
    if p.is_file():
        with p.open(encoding='utf-8',newline='') as f:
            for row in csv.DictReader(f):
                if row.get('k') in keys and row.get('split')=='evaluation':
                    out[(row['k'],row['model'],row['condition'])]=row
    return out

def metric_label(row):
    if not row:return ''
    parts=[]
    for field,label in [('content_quality','content F1'),('content_relations_f1','relation F1'),('normalized_valid','schema valid')]:
        if row.get(field) not in ('',None):
            try:
                v=float(row[field])
                if math.isfinite(v): parts.append(f'{label}={v:.3f}')
            except ValueError: pass
    return ' | '.join(parts)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',default='/home/tahiti/PromptStressLab')
    ap.add_argument('--run'); ap.add_argument('--engine'); ap.add_argument('--out'); ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--main-only',action='store_true'); ap.add_argument('--include-original',action='store_true')
    ap.add_argument('--settings',nargs='+',choices=SETS,default=SETS)
    args=ap.parse_args(); root=Path(args.root).resolve()
    run=Path(args.run).resolve() if args.run else root/'EXTENDED_V2/RQ_RUN_1_RECOVERED'
    eng=Path(args.engine).resolve() if args.engine else root/'EXTENDED_V2/engine_fast_5883c18ac453'
    out=Path(args.out).resolve() if args.out else run/'ATLAS/PromptStressLab_Atlas.pdf'; out.parent.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(eng)); from templates import task_input
    db=ro(run/'run.sqlite')
    original=ro(root/'EXTENDED_V2/RQ_RUN_1/run.sqlite') if args.include_original else None
    cases=select(db,args.settings,args.seed,args.main_only)
    metrics=get_metrics(run,{rec['k'] for rec,r,b in cases})
    catalog={}; material=[]; total=0
    for number,(rec,r,band) in enumerate(cases,1):
        conditions=P+(A if rec['abl'] and not args.main_only else [])
        jobs=defaultdict(list); inputs={}
        query='''SELECT j.id,j.m,j.c,j.w,j.lo,j.hi,j.prompt,j.sha,j.ninput,j.budget,p.raw,p.stop,
                 v.first_turn_raw,v.old_raw_sha,v.old_n,v.new_n,v.old_stop,v.first_turn_strict_valid,v.new_valid,v.rule
                 FROM jobs j JOIN pred p USING(id) JOIN recovery_pred v USING(id) WHERE j.k=? ORDER BY j.m,j.c,j.w'''
        for x in db.execute(query,(rec['k'],)).fetchall():
            j=dict(x)
            if j['c'] not in conditions: continue
            p=unpack(j['prompt']); require(sha(p)==j['sha'],f'Prompt SHA mismatch: {j["id"]}')
            w=j['w']; lo,hi=j['lo'],j['hi']; t=r['input_text'][lo:hi]
            actual=task_input(r,t); tail='\nINPUT:\n'+actual
            require(p.endswith(tail),f'Frozen prompt input suffix mismatch: {j["id"]}')
            prefix=p[:-len(actual)] if actual else p
            v=(rec['s'],j['c'],sha(prefix))
            if v not in catalog: catalog[v]={'prefix':prefix,'models':set(),'jobs':0}
            catalog[v]['models'].add(j['m']);catalog[v]['jobs']+=1
            j['template']=v; j['raw']=str(j['raw']); jobs[j['m'],j['c']].append(j)
            if w in inputs: require(inputs[w]==(lo,hi,actual),f'Window mismatch: {rec["k"]}')
            inputs[w]=(lo,hi,actual)
            if original is not None:
                value=original.execute('SELECT raw FROM pred WHERE id=?',(j['id'],)).fetchone()
                require(value is not None and sha(value[0])==j['old_raw_sha'],f'Original hash mismatch: {j["id"]}')
                j['original']=value[0]
        require(set(jobs)=={(m,c) for m in MODELS for c in conditions},f'Missing model/condition: {rec["k"]}')
        require(set(inputs)==set(range(rec['nwin'])),f'Missing windows: {rec["k"]}')
        for pair,js in jobs.items():require([j['w'] for j in js]==list(range(rec['nwin'])),f'Missing outputs: {rec["k"]}/{pair}')
        total+=sum(map(len,jobs.values())); material.append((number,rec,r,band,conditions,jobs,inputs))
    db.close()
    if original:original.close()
    print(f'[AUDIT] cases={len(material)} stored responses={total} unique templates={len(catalog)}; prompt SHA verified',flush=True)
    tmp=out.with_name(out.stem+'.partial.pdf'); a=Atlas(tmp); pages={}; index=[]
    a.page('Overview','Extraction example atlas','Frozen prompt conditions and archived generations')
    a.heading('Experimental coverage')
    a.block(f'{len(material)} evaluation records | {len(args.settings)} dataset settings | {len(MODELS)} models\n{total} archived window-level responses | {len(catalog)} distinct prompt templates\nP1-P6; '+('main conditions only' if args.main_only else 'A2-A6 when present in the selected ablation cohort'))
    a.heading('Reading order')
    a.block('Part I: exact frozen prompt prefixes (the final INPUT field is displayed with each case).\nPart II: original record, gold annotation, exact model-visible input window(s), followed by model replies in condition order.\nThe cases were selected using input-length quantiles without inspecting model performance. Middle examples preferentially come from an existing ablation cohort, when available. Distinct source groups are preferred.')
    a.heading('Response provenance')
    a.block('The primary reply is the archived first-turn text, not the normalized evaluation representation. Where different, the latter is printed separately. '+('Full original generations are also shown when different.' if args.include_original else 'Post-turn-EOS overruns are omitted; original token counts are retained.')+'\nIf available, record-level F1 values come from EVAL_FINAL. They are not window-level scores. No model or encoder is called.')
    a.heading('Models');a.block('\n'.join(MODELS.values()))
    a.heading('Dataset settings');a.block(', '.join(args.settings))
    for key,v in sorted(catalog.items(),key=lambda z:(args.settings.index(z[0][0]),(P+A).index(z[0][1]),z[0][2])):
        s,c,h=key; pages[key]=a.n+1
        a.page('I. Prompt catalogue',f'{s}  |  {c}',NAMES[c]+'  |  '+','.join(MODELS[m].split('-')[0] for m in sorted(v['models'])))
        a.heading('Exact prompt prefix',f'ID {h[:12]}')
        a.block(v['prefix']+'[CASE-SPECIFIC INPUT: see Part II]',mono=True)
    for number,rec,r,band,conditions,jobs,inputs in material:
        tag=f'Case {number:02d} / {rec["s"]}'; input_page=a.n+1
        a.page('II. Case study',tag,f'{band} input  |  {len(r["input_text"]):,} characters  |  {rec["nwin"]} window(s)')
        a.heading('Source record');a.block(f'Record ID: {rec["rid"]}\nSource group: {rec["grp"]}\nSource split: {r.get("source_split","unspecified")}\nAblation cohort: {bool(rec["abl"])}')
        a.heading('Original input text');a.block(r['input_text'])
        a.heading('Reference annotation (gold)');a.block(pretty(r['gold']),mono=True)
        window_pages={}
        for w,(lo,hi,actual) in sorted(inputs.items()):
            a.page('II. Frozen model input',tag,f'Window {w+1}/{len(inputs)}  |  source characters [{lo}, {hi})')
            window_pages[w]=a.n
            a.heading('Input suffix used by every model and condition');a.block(actual,mono=True)
        first_reply=a.n+1
        for m in MODELS:
            a.page('II. Archived replies',tag,MODELS[m]+f'  |  original record p. {input_page}')
            excerpt=r['input_text'][:280]
            if len(r['input_text'])>280: excerpt+=' ... [see full source record]'
            a.heading('Source excerpt',f'Full input and gold p. {input_page}');a.block(excerpt)
            for c in conditions:
                ll=metric_label(metrics.get((rec['k'],m,c)))
                for j in jobs[m,c]:
                    a.heading(f'{c}  |  Window {j["w"]+1}/{len(inputs)}',f'Prompt p. {pages[j["template"]]}  |  Input p. {window_pages[j["w"]]}')
                    a.block(f'Job {j["id"]} | input tokens {j["ninput"]} | first-turn output {j["new_n"]}/{j["budget"]} tokens\nStop: {j["stop"]} | original tokens: {j["old_n"]} | literal schema-valid: {bool(j["first_turn_strict_valid"])} | recovered schema-valid: {bool(j["new_valid"])}'+('\nRecord-level metrics: '+ll if ll else ''),mono=True)
                    a.heading('Actual model reply (first turn)');a.block(j['first_turn_raw'] or '[Empty first-turn reply]',mono=True)
                    if j['raw']!=j['first_turn_raw']:
                        a.heading('Recovered evaluation view (not raw)',color='#9A5A24');a.block(j['raw'] or '[Empty]',mono=True)
                    if args.include_original and j['original']!=j['first_turn_raw']:
                        a.heading('Full original generation (before recovery)',color='#9A5A24');a.block(j['original'] or '[Empty]',mono=True)
        index.append((number,rec['s'],str(rec['rid']),input_page,first_reply,a.n))
        print(f'[ATLAS] {tag} pages={input_page}-{a.n}',flush=True)
    a.page('Index','Case locator','Source and reply page ranges')
    for number,s,rid,src,first,last in index:
        a.heading(f'{number:02d}  {s}',f'Source p. {src}  |  Replies pp. {first}-{last}')
        a.block(rid,mono=True)
    a.finish();require(tmp.stat().st_size>5000,'PDF appears incomplete');os.replace(tmp,out)
    print(f'[DONE] {out} | {a.n} pages | {out.stat().st_size/2**20:.2f} MiB',flush=True)

if __name__=='__main__':main()
