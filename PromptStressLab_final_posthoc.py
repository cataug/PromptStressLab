#!/usr/bin/env python3
"""CPU-only final PromptStressLab analysis. Read-only inputs, no model imports.
Uses the frozen recovered V3 statistics and independently audited V4 content scores.
Primary RQ2–RQ4 outcomes remain strict-schema utility; V4/prefix are separate RQ1 diagnostics.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, hashlib, json, math, sys, time, warnings
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.optimize import minimize
from scipy.special import expit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

P = [f'P{i}' for i in range(1,7)]
A = [f'A{i}' for i in range(2,7)]
T = [f'P{i}->P{i+1}' for i in range(1,6)]
SETS = ['SciERC','EBM-NLP','SciER','CrossNER-ai','CrossNER-literature','CrossNER-music','CrossNER-politics','CrossNER-science','FiNER-139','CUAD','DocRED']
MODELS = ['qwen3_8b','gemma_3_12b_it','mistral_7b_instruct_v03']
MN = dict(zip(MODELS,['Qwen3-8B','Gemma-3-12B-IT','Mistral-7B-Instruct-v0.3']))
BASE = ['clip','mpnet','specter','set_jaccard','token_jaccard']
RAW = BASE + [s+'_active' for s in BASE] + ['posix']
DETECTORS = RAW + ['fusion']
LAB = {'mpnet':'MPNet','specter':'SPECTER','clip':'CLIP','token_jaccard':'Token Jaccard','set_jaccard':'Set Jaccard','posix':'POSIX','fusion':'Fusion','schema':'Schema only','random':'Random'}
LAB.update({x+'_active':LAB[x]+' (active)' for x in BASE})
BUDGETS = [.10,.20,.30]
TAUS = [.05,.10,.20]
KEY = ['k','setting','model','split','condition']
PAIRKEY = ['k','setting','model','split','transition']
GROUP = ['setting','model']
COL = '#FAF8F2'; PANEL = '#FFFDF8'; INK='#161616'
CI_ALPHA=.95

def require(ok,msg):
    if not bool(ok): raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def rng(*key):
    raw='|'.join(map(str,key)).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(raw).digest()[:8],'little'))

def read(p, columns):
    require(p.is_file(),f'Missing required file: {p}')
    a=pd.read_csv(p,dtype={'k':str,'rid':str,'record_id':str,'group':str,'text_hash':str},low_memory=False)
    missing=set(columns)-set(a.columns); require(not missing,f'{p.name}: missing columns {sorted(missing)}')
    print(f'[READ] {p.name}: {len(a):,} rows',flush=True)
    return a

def unique(a,key,label): require(not a.duplicated(key).any(),f'Duplicate keys: {label}: {key}')
def assert_eq(a,b,label): require(np.allclose(np.asarray(a,float),np.asarray(b,float),rtol=0,atol=2e-8,equal_nan=True),label)
def finite(a,cols): return np.isfinite(a[cols].to_numpy(dtype=float)).all(axis=1)
def div(a,b):
    a,b=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float)); out=np.full(a.shape,np.nan)
    np.divide(a,b,out=out,where=b>0);return out

def fnum(a): return float(a) if np.isfinite(a) else np.nan

def save(folder,name,rows):
    d=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);d.to_csv(folder/name,index=False,float_format='%.10g')
    print(f'[CSV] {name}: {len(d):,}',flush=True);return d

def family(s): return 'CrossNER' if s.startswith('CrossNER-') else s

def load(run,fixture=False):
    st=run/'STATS'; pv=run/'PARSER_V4'/'LATEST'; paths=[st/'quality.csv',pv/'per_output_field.csv',st/'adjacent.csv',pv/'audit.json']
    for path in paths: require(path.is_file(),f'Missing {path}')
    audit=json.loads(paths[-1].read_text()); require(audit.get('baseline_check',{}).get('status')=='exact_baseline_reproduced','V4 baseline not reproduced')
    require(audit.get('new_generations')==0 and audit.get('new_likelihoods')==0,'Unexpected V4 generation/LL counts')
    q=read(paths[0],KEY+['block','valid','quality','gold_n','pred_n','tp','gold_rel','pred_rel','tp_rel','exact','relation_f1','partial','group','family','truncated','json_valid','input_tokens','output_tokens'])
    vcols=[f'{p}_{c}' for p in ['v3','v4','prefix'] for c in ['f1','gold','pred','tp','complete','malformed']]
    v=read(paths[1],KEY+['block','field','primary','normalized_valid','strict_f1','delta_v4','delta_prefix','complete_adapters','prefix_adapters']+vcols)
    a=read(paths[2],PAIRKEY+['src','tgt','family','group','text_hash','invalid_from','invalid_to','both_valid','schema_break','from_quality','to_quality','delta','magnitude','drop','change','gold_nonempty','both_pred_nonempty','active_fields','empty_switches']+RAW)
    unique(q,KEY,'quality');unique(v,KEY+['field'],'V4');unique(a,PAIRKEY,'adjacent')
    require(set(q.setting)==set(SETS) and set(q.model)==set(MODELS),'Unexpected setting/model inventory')
    require(set(q.split)=={'evaluation','calibration'},'Unexpected splits')
    require(set(q.condition)==set(P+A),'Unexpected conditions')
    require(set(a.transition)==set(T),'Unexpected transitions')
    require(set(a.family)==set(map(family,SETS)),'Unexpected family inventory')
    require((q.family==q.setting.map(family)).all() and (a.family==a.setting.map(family)).all(),'Family mismatch')
    require(set(v.primary.unique())<={0,1},'Invalid primary flags')
    require(not q[['group','k']].isna().any().any() and not a[['group','k','text_hash']].isna().any().any(),'Missing identifiers')
    prim=v[v.primary==1]; unique(prim,KEY,'V4 primary')
    require(len(prim)==len(q)==audit.get('logical_outputs'),'V4/strict logical count mismatch')
    check=q[KEY+['quality','valid','gold_n']].merge(prim[KEY+['strict_f1','normalized_valid','v4_gold']],on=KEY,how='outer',indicator=True,validate='one_to_one')
    require((check._merge=='both').all(),'V4/quality grid mismatch');assert_eq(check.quality,check.strict_f1,'Primary V4 strict F1 differs');assert_eq(check.valid,check.normalized_valid,'Primary V4 validity differs');assert_eq(check.gold_n,check.v4_gold,'Primary gold counts differ')
    qmain=q[q.condition.isin(P)].copy(); en=qmain.groupby(['split','k','setting']).size();require((en==18).all(),'Incomplete 3 models × 6 prompts')
    an=a.groupby(['split','k','setting']).size();require((an==15).all(),'Incomplete 3 models × 5 transitions')
    require(set(en.index)==set(an.index),'Main/transition record sets differ')
    ev=qmain[qmain.split=='evaluation']; ae=a[a.split=='evaluation']
    if not fixture:
        require(len(q)==27906 and len(v)==30714 and len(a)==21255 and len(ev)==19926 and len(ae)==16605,'Input counts differ from December 2026 run')
        require(audit['counts_at_start']['pred']==29076 and audit['counts_at_start']['ll']==140196,'Generation/LL audit mismatch')
        expect={s:100 for s in SETS};expect.update({'EBM-NLP':191,'SciER':16});require(ev.groupby('setting').k.nunique().to_dict()==expect,'Evaluation set sizes differ')
    meta=qmain[KEY+['quality','valid','gold_n','pred_n','group']]
    for side in ['src','tgt']:
        k=['k','setting','model','split',side];m=meta.rename(columns={'condition':side,'quality':'qcheck','valid':'vcheck','gold_n':'gcheck','pred_n':'pcheck','group':'groupcheck'})
        ch=a.merge(m,on=k,how='left',validate='many_to_one');require(ch.qcheck.notna().all(),'Missing transition endpoint');assert_eq(ch.qcheck,ch['from_quality' if side=='src' else 'to_quality'],'Endpoint quality mismatch');assert_eq(1-ch.vcheck,ch['invalid_from' if side=='src' else 'invalid_to'],'Endpoint validity mismatch');assert_eq((ch.gcheck>0).astype(int),ch.gold_nonempty,'Gold support mismatch');require((ch.group==ch.groupcheck).all(),'Cluster mismatch')
    assert_eq(a.delta,a.to_quality-a.from_quality,'Delta mismatch');assert_eq(a.magnitude,abs(a.delta),'Magnitude mismatch');assert_eq(a.both_valid,(1-a.invalid_from)*(1-a.invalid_to),'Both_valid mismatch');assert_eq(a['drop'],(a.delta<=-.1+1e-12).astype(int),'Drop definition mismatch');assert_eq(a['change'],(a.magnitude>=.1-1e-12).astype(int),'Change definition mismatch')
    # Audit every field, including separate relation fields in SciERC/SciER.
    vm=v.merge(q[KEY+['group','valid','exact','partial','relation_f1','gold_n','pred_n','tp','gold_rel','pred_rel','tp_rel','input_tokens','output_tokens','truncated','json_valid']],on=KEY,how='left',validate='many_to_one')
    relation=vm.field.eq('relations');vm['strict_gold']=np.where(relation,vm.gold_rel,vm.gold_n);vm['strict_pred']=np.where(relation,vm.pred_rel,vm.pred_n);vm['strict_tp']=np.where(relation,vm.tp_rel,vm.tp);vm['strict_complete']=vm.valid
    assert_eq(vm.strict_f1,np.where(relation,vm.relation_f1,vm.exact),'Field strict F1 differs')
    for p in ['v3','v4','prefix']:
        assert_eq(vm.strict_gold,vm[p+'_gold'],f'{p} field gold mismatch')
        require((vm[p+'_tp']<=np.minimum(vm[p+'_gold'],vm[p+'_pred'])).all(),f'{p} invalid count')
    assert_eq(vm.delta_v4,vm.v4_f1-vm.v3_f1,'V4 delta mismatch');assert_eq(vm.delta_prefix,vm.prefix_f1-vm.v4_f1,'Prefix delta mismatch')
    require(np.isfinite(vm[['strict_gold','strict_pred','strict_tp']]).all().all(),'Missing strict field counts');require((vm.groupby(['split','setting','k','field']).strict_gold.nunique()==1).all(),'Gold count changes across prompts/models')
    require((vm.strict_tp<=np.minimum(vm.strict_gold,vm.strict_pred)).all(),'Invalid strict counts')
    print(f'[AUDIT] logical={len(q):,}, eval={len(ev):,}, adjacent={len(a):,}, test_adjacent={len(ae):,}; V4 strict + counts matched',flush=True)
    return q,vm,a,audit,paths

# RQ1: no prompt pooling. The same gold cohort is held fixed across parsers.
def quality_summary(v,folder):
    rows=[];diag=[]
    for (sp,s,m,c,b,f,pr),g in v.groupby(['split','setting','model','condition','block','field','primary'],sort=True):
        gold=g.strict_gold.to_numpy(float);info=dict(split=sp,setting=s,model=m,condition=c,block=b,field=f,primary=pr)
        for scope,mask in [('all',np.ones(len(g),bool)),('gold_nonempty',gold>0),('gold_empty',gold==0)]:
            h=g[mask]; n=len(h)
            if not n:continue
            for parser in ['strict','v3','v4','prefix']:
                z=h[parser+'_gold'].to_numpy(float);p=h[parser+'_pred'].to_numpy(float);tp=h[parser+'_tp'].to_numpy(float);complete=h[parser+'_complete'].to_numpy(bool);f1=h[parser+'_f1'].to_numpy(float);bad=np.zeros(n) if parser=='strict' else h[parser+'_malformed'].to_numpy(float);well=complete&(bad==0)
                G,Pd,TP=z.sum(),p.sum(),tp.sum(); nz=z>0;ez=z==0
                rows.append(dict(**info,scope=scope,parser=parser,n=n,n_groups=h.group.nunique(),gold_nonempty_n=int(nz.sum()),gold_empty_n=int(ez.sum()),empty_gold_rate=ez.mean(),complete_rate=complete.mean(),schema_valid_rate=h.normalized_valid.mean(),macro_f1=f1.mean(),micro_f1=fnum(div(2*TP,G+Pd)),micro_precision=fnum(div(TP,Pd)),micro_recall=fnum(div(TP,G)),gold_items=int(G),pred_items=int(Pd),tp=int(TP),empty_prediction_rate=(p==0).mean(),complete_empty_rate=(complete&(p==0)).mean(),nonempty_gold_empty_pred_rate=fnum(div((nz&(p==0)).sum(),nz.sum())),empty_gold_false_positive_rate=fnum(div((ez&(p>0)).sum(),ez.sum())),malformed_items=int(bad.sum()),answerability_accuracy=(well&((z>0)==(p>0))).mean(),positive_detection_recall=fnum(div((well&nz&(p>0)).sum(),nz.sum())),negative_detection_specificity=fnum(div((well&ez&(p==0)).sum(),ez.sum()))))
        for name,delta in [('v4_vs_v3','delta_v4'),('prefix_vs_v4','delta_prefix')]:
            d=g[delta].to_numpy(float);diag.append(dict(**info,comparison=name,n=len(g),mean_delta=d.mean(),positive=int((d>1e-10).sum()),negative=int((d<-1e-10).sum()),equal=int((abs(d)<=1e-10).sum()),adapted_n=int((g['complete_adapters' if name=='v4_vs_v3' else 'prefix_adapters']>0).sum())))
    out=save(folder,'RQ1_quality_empty_stratified.csv',rows);save(folder,'RQ1_parser_deltas.csv',diag)
    focused=out[(out.split=='evaluation')&(out.block=='main')&(out.primary==1)]
    save(folder,'RQ1_primary_evaluation.csv',focused)
    fi=focused[focused.setting=='FiNER-139'];save(folder,'RQ1_FiNER_139_detailed.csv',fi)
    return out

def quality_transitions(v,folder,B):
    # Match exactly the same primary-field record for the two prompts. No test-set selection.
    rows=[];ev=v[(v.split=='evaluation')&(v.primary==1)]
    for (s,m),g in ev.groupby(GROUP,sort=True):
        for parser in ['strict','v4','prefix']:
            y=g.pivot(index='k',columns='condition',values=parser+'_f1');meta=g[g.condition=='P1'].set_index('k')[['group','strict_gold']];y=y.join(meta,validate='one_to_one')
            for block,pairs in [('main',list(zip(P[:-1],P[1:]))),('ablation',[('P5','A2'),('P3','A3'),('P3','A4'),('P6','A5'),('P6','A6')])]:
                for src,tgt in pairs:
                    if src not in y or tgt not in y:continue
                    h0=y[y[src].notna()&y[tgt].notna()]
                    for scope,h in [('all',h0),('gold_nonempty',h0[h0.strict_gold>0])]:
                        if not len(h):continue
                        delta=(h[tgt]-h[src]).to_numpy(float);W,iv=boot_weights(h,B,('quality_effect',s,m,block,src,tgt,scope));rep=[]
                        if W is not None and h.group.nunique()>=5:
                            n=np.bincount(iv,minlength=W.shape[1]);d=np.bincount(iv,weights=delta,minlength=W.shape[1]);rep=div(W@d,W@n)
                        lo,hi,nn=ci(rep,B);rows.append(dict(setting=s,model=m,parser=parser,block=block,scope=scope,transition=src+'->'+tgt,n=len(h),n_groups=h.group.nunique(),from_f1=h[src].mean(),to_f1=h[tgt].mean(),mean_delta=delta.mean(),median_delta=np.median(delta),gain_n=int((delta>1e-10).sum()),loss_n=int((delta<-1e-10).sum()),tie_n=int((abs(delta)<=1e-10).sum()),ci_lo=lo,ci_hi=hi,usable_boot=nn))
    return save(folder,'RQ1_paired_prompt_effects_by_gold_support.csv',rows)

def clusters(g):return np.unique(g.group.to_numpy(str),return_inverse=True)
def boot_weights(g,B,label):
    ids,iv=clusters(g);n=len(ids)
    if n<2 or B<=0:return None,iv
    W=rng('bootstrap',label).multinomial(n,np.full(n,1/n),size=B).astype(np.float64);return W,iv

def roc_ap(y,x,w):
    ix=np.argsort(-x,kind='stable'); xx=x[ix];y=y[ix];starts=np.r_[0,np.flatnonzero(np.diff(xx)!=0)+1]
    wp=w[:,ix]*y;wn=w[:,ix]*(1-y);tp=np.add.reduceat(wp,starts,axis=1);fp=np.add.reduceat(wn,starts,axis=1);pt=tp.cumsum(1);nt=fp.cumsum(1);pos=pt[:,-1];neg=nt[:,-1]
    auc=div((fp*(pt-.5*tp)).sum(1),pos*neg);ap=div((tp*np.nan_to_num(div(pt,pt+nt))).sum(1),pos);ap[neg==0]=np.nan;return auc,ap

def corr(x,y):
    if len(x)<3 or len(np.unique(x))<2 or len(np.unique(y))<2:return np.nan
    return float(np.corrcoef(rankdata(x),rankdata(y))[0,1])

def ci(x,B):
    x=np.asarray(x,float);z=x[np.isfinite(x)];return (*np.quantile(z,[.025,.975]),len(z)) if len(z)>=max(5,int(B*.8)) else (np.nan,np.nan,len(z))

def infer(point,rep,B):
    lo,hi,n=ci(rep,B);z=np.asarray(rep,float);z=z[np.isfinite(z)]
    if not np.isfinite(lo) or not np.isfinite(point):p=np.nan
    elif np.ptp(z)<1e-12: p=1.0 if abs(point)<1e-12 else np.nan
    else:p=(1+np.sum(abs(z-point)>=abs(point)-1e-12))/(len(z)+1)
    return dict(delta=point,ci_lo=lo,ci_hi=hi,p_boot_centered=p,usable_boot=n)

def holm_frame(df,cols):
    df=df.copy();df['p_holm']=np.nan;df['holm_n']=0
    for _,g in df.groupby(cols,dropna=False):
        ix=g.index[g.p_boot_centered.notna()];ix=g.loc[ix].sort_values('p_boot_centered').index
        if len(ix):
            q=np.minimum(1,np.maximum.accumulate(df.loc[ix,'p_boot_centered'].to_numpy()*np.arange(len(ix),0,-1)))
            df.loc[ix,'p_holm']=q;df.loc[ix,'holm_n']=len(ix)
    return df

def weighted_cal(g):
    # Equal weight to each dataset family; equal weight to its settings.
    n=g.groupby('setting').k.transform('size').to_numpy(float);d=g.groupby('family').setting.transform('nunique').to_numpy(float);w=1/(n*d);return w/w.sum()

def cal_source(a,s,m,mode,ev):
    pool=a[(a.split=='calibration')&(a.model==m)].copy()
    pool=pool[pool.family!=family(s)] if mode=='heldout_family' else pool[pool.setting==s]
    # No test text or group is allowed in a training/calibration sample.
    # group IDs need not be globally unique, so compare groups within setting.
    pool=pool[~pool.text_hash.isin(set(ev.text_hash))].copy()
    overlap=set(zip(pool.setting,pool.group))&set(zip(ev.setting,ev.group));require(not overlap,f'Calibration group overlap {s}/{m}/{mode}')
    require(len(pool)>0,f'Empty calibration {s}/{m}/{mode}')
    return pool

def fusion(cal,ev):
    cols=['token_jaccard','mpnet'];fit=cal[(cal.both_valid==1)&finite(cal,cols)]
    ca=cal.copy();te=ev.copy();ca['fusion']=np.nan;te['fusion']=np.nan
    if len(fit)<2 or fit['drop'].nunique()<2:return ca,te,dict(fitted=0,n_fit=len(fit))
    X=fit[cols].to_numpy(float);y=fit['drop'].to_numpy(float);w=weighted_cal(fit);mu=np.average(X,axis=0,weights=w);sd=np.maximum(np.sqrt(np.average((X-mu)**2,axis=0,weights=w)),1e-6);Z=np.c_[np.ones(len(X)),(X-mu)/sd]
    def obj(b):
        h=Z@b;return np.sum(w*(np.logaddexp(0,h)-y*h))+.005*np.sum(b[1:]**2), Z.T@(w*(expit(h)-y))+.01*np.r_[0,b[1:]]
    z=minimize(obj,np.zeros(3),method='L-BFGS-B',jac=True);require(z.success,f'Fusion fit failed: {z.message}')
    for g in [ca,te]:
        ok=finite(g,cols)&g.both_valid.eq(1).to_numpy();g.loc[ok,'fusion']=expit(z.x[0]+((g.loc[ok,cols].to_numpy(float)-mu)/sd)@z.x[1:])
    return ca,te,dict(fitted=1,n_fit=len(fit),intercept=z.x[0],token_coef=z.x[1],psi_coef=z.x[2],token_center=mu[0],psi_center=mu[1],token_scale=sd[0],psi_scale=sd[1])

# Repeat RQ2/RQ3 on common support; include equally normalized lexical baselines.
COMPARISONS=[('mpnet_active','mpnet'),('mpnet_active','token_jaccard'),('mpnet_active','set_jaccard'),('mpnet_active','token_jaccard_active'),('mpnet_active','set_jaccard_active'),('mpnet_active','posix'),('mpnet_active','fusion'),('clip_active','token_jaccard_active'),('specter_active','token_jaccard_active')]
def detection(a,folder,B,transition_boot=False):
    corrows=[];results=[];tests=[];fits=[];ft=[]
    ev=a[a.split=='evaluation'];
    for (s,m),g in ev.groupby(GROUP,sort=True):
        print(f'[RQ2/RQ3] {s} / {m}',flush=True)
        cal=cal_source(a,s,m,'heldout_family',g);ca,g,fit=fusion(cal,g);fits.append(dict(setting=s,model=m,**fit));ft.append(g[PAIRKEY+['fusion']])
        det=DETECTORS if fit['fitted'] else RAW
        base=g[g.both_valid.eq(1)&finite(g,det)].copy()
        for scope,h in [('valid',base),('gold_nonempty',base[base.gold_nonempty.eq(1)]),('both_predictions_nonempty',base[base.both_pred_nonempty.eq(1)])]:
            for transition in ['ALL']+T:
                u=h if transition=='ALL' else h[h.transition.eq(transition)]
                n=len(u);ng=u.group.nunique();info=dict(setting=s,family=family(s),model=m,support=scope,transition=transition,n=n,n_groups=ng,n_total=len(g if transition=='ALL' else g[g.transition.eq(transition)]),fusion_in_support=int('fusion' in det))
                for name in DETECTORS:
                    if name not in det:continue
                    for target in ['magnitude','delta']:
                        if n:corrows.append(dict(**info,metric=name,target=target,rho=corr(u[name].to_numpy(float),u[target].to_numpy(float))))
                        else:corrows.append(dict(**info,metric=name,target=target,rho=np.nan))
                # Threshold sensitivity on all adjacent transitions; individual transitions at .10.
                do_boot=transition=='ALL' or transition_boot
                W,iv=boot_weights(u,B,('detect',s,m,scope,transition)) if n and do_boot else (None,None)
                for tau in TAUS if transition=='ALL' else [.10]:
                    for event in ['drop','change']:
                        y=((u.delta.to_numpy(float)<=-tau+1e-12) if event=='drop' else (u.magnitude.to_numpy(float)>=tau-1e-12)).astype(float);positive=int(y.sum());eligible=0<positive<n
                        pg=u.loc[y==1,'group'].nunique();ng0=u.loc[y==0,'group'].nunique();ref=dict(**info,event=event,cutoff=tau,positive=positive,negative=n-positive,positive_groups=pg,negative_groups=ng0,prevalence=positive/n if n else np.nan)
                        point={};rep={}
                        # Bootstrap prespecified .10 on valid and nonempty-gold supports; other cohorts/tau descriptive.
                        infer_requested=do_boot and tau==.1 and scope in ['valid','gold_nonempty']
                        boot_ok=eligible and W is not None and infer_requested and ng>=5 and pg>=3 and ng0>=3
                        for name in det:
                            point[name]=(np.nan,np.nan);rep[name]=(np.array([]),np.array([]))
                            if eligible:
                                x=u[name].to_numpy(float);pt=roc_ap(y,x,np.ones((1,n)));point[name]=(pt[0][0],pt[1][0])
                                if boot_ok:
                                    temp=[roc_ap(y,x,W[j:j+128,iv]) for j in range(0,B,128)];rep[name]=tuple(np.concatenate([t[i] for t in temp]) for i in [0,1])
                            r=dict(**ref,metric=name,auroc=point[name][0],ap=point[name][1]);
                            for j,k in enumerate(['auroc','ap']):
                                lo,hi,nn=ci(rep[name][j],B);r.update({k+'_lo':lo,k+'_hi':hi,k+'_boot_n':nn})
                            results.append(r)
                        if infer_requested:
                            for left,right in COMPARISONS:
                                if left not in point or right not in point:continue
                                for j,metric in enumerate(['auroc','ap']):
                                    tests.append(dict(**ref,measure=metric,detector=left,baseline=right,detector_value=point[left][j],baseline_value=point[right][j],inference_status='cluster_bootstrap' if boot_ok else 'insufficient_class_or_cluster_support',**infer(point[left][j]-point[right][j],rep[left][j]-rep[right][j],B)))
    save(folder,'RQ2_correlations_by_transition_and_support.csv',corrows)
    results=save(folder,'RQ3_detectors_by_transition_and_support.csv',results)
    df=pd.DataFrame(tests)
    if len(df):
        # Holm across settings/models; primary active-vs-active token contrast separate from secondary comparisons. Exploratory inference after existing results.
        df['holm_family']=np.where((df.detector=='mpnet_active')&(df.baseline=='token_jaccard_active'),'primary_active_vs_active_token','secondary_comparisons');df=holm_frame(df,['event','measure','support','transition','cutoff','holm_family'])
    else: df=pd.DataFrame(columns=['setting','model','event','measure','support','transition','cutoff','detector','baseline','delta','ci_lo','ci_hi','p_boot_centered','p_holm','inference_status'])
    tests=save(folder,'RQ3_paired_cluster_bootstrap_Holm.csv',df)
    save(folder,'RQ3_fusion_calibration.csv',fits);save(folder,'RQ3_fusion_scores.csv',pd.concat(ft,ignore_index=True))
    # All rows have the same valid support per setting/model. Never average prompt-level F1 here.
    primary=results[(results.transition=='ALL')&(results.cutoff==.1)&(results.support=='valid')]
    for name,sub in [('all',primary),('without_SciER',primary[primary.setting!='SciER'])]:
        cols=['auroc','ap'];x=sub.groupby(['event','metric'])[cols].agg(['mean','median','count']);x.columns=['_'.join(c) for c in x.columns];save(folder,'RQ3_group_macro_'+name+'.csv',x.reset_index())
    return pd.DataFrame(corrows),results,tests

# RQ4: exact budget rank (no labels), external threshold and local threshold.
# Full policies budget is number of ALL transitions. Valid-only budgets refer to valid comparable pairs.
# A missing signal is never a review candidate except a schema failure in schema policies.
def tie(g):return np.array([int.from_bytes(hashlib.sha256(f'{k}|{t}'.encode()).digest()[:8],'big')/2**64 for k,t in zip(g.k,g.transition)])

def threshold(score,candidate,w,budget):
    cand=np.flatnonzero(candidate&np.isfinite(score));avail=float(w[cand].sum())
    if not len(cand) or budget<=0:return np.inf,0.,avail
    if avail<=budget+1e-15:return -np.inf,0.,avail
    rank=cand[np.argsort(-score[cand],kind='stable')];j=min(len(rank)-1,int(np.searchsorted(np.cumsum(w[rank]),budget,side='left')));v=score[rank[j]]
    eq=candidate&(score==v);greater=candidate&(score>v);frac=float(np.clip((budget-w[greater].sum())/w[eq].sum(),0,1));return float(v),frac,avail

def apply(score,eligible,bits,v,frac):return eligible&np.isfinite(score)&((score>v)|((score==v)&(bits<frac)))
def rank_budget(score,eligible,bits,budget,n):
    ix=np.flatnonzero(eligible&np.isfinite(score));order=ix[np.lexsort((bits[ix],-score[ix]))];out=np.zeros(len(score),bool);out[order[:min(len(order),int(np.floor(budget*n+.5)))]]=True;return out

def score_policy(g,det,policy,common):
    gate=g.invalid_to.eq(1).to_numpy();usable=common.copy()
    if policy=='random':return np.zeros(len(g)),np.ones(len(g),bool)
    if policy=='schema_only':return np.zeros(len(g)),gate
    x=g[det].to_numpy(float);usable &= np.isfinite(x)
    if policy=='semantic_only' or policy=='valid_only':return x,usable
    if policy=='schema_plus_semantic':return np.where(gate,1e12,x),gate|usable
    raise ValueError(policy)

def risk(y,mask,gate,comparable,scope):
    n=int(scope.sum());rev=mask&scope;pos=y&scope;hit=rev&pos;return dict(n=n,positive=int(pos.sum()),reviewed=int(rev.sum()),caught=int(hit.sum()),missed=int((pos&~rev).sum()),unnecessary=int((rev&~y).sum()),review_rate=fnum(div(rev.sum(),n)),recall=fnum(div(hit.sum(),pos.sum())),precision=fnum(div(hit.sum(),rev.sum())),fpr=fnum(div((rev&~y).sum(),n-pos.sum())),prevalence=fnum(div(pos.sum(),n)),schema_alerts=int((gate&scope).sum()),schema_reviewed=int((rev&gate).sum()),semantic_reviewed=int((rev&comparable&~gate).sum()),caught_schema=int((hit&gate).sum()),caught_semantic=int((hit&comparable&~gate).sum()),unscorable_n=int((scope&~gate&~comparable).sum()))

def policy_intervals(rows,masklist,g,B,label):
    # Resample clusters as units; learned thresholds and selected masks remain fixed.
    if not rows:return
    W,iv=boot_weights(g,B,('policy',label));
    if W is None:return
    nclusters=W.shape[1]
    # Vectorized, aggregated counts per cluster (small enough for CPU).
    for start in range(0,len(rows),128):
        block=masklist[start:start+128];n=len(block);Y=np.empty((nclusters,n));R=Y.copy();H=Y.copy()
        for j,(y,mask,scope) in enumerate(block):
            Y[:,j]=np.bincount(iv,weights=(y&scope).astype(float),minlength=nclusters);R[:,j]=np.bincount(iv,weights=(mask&scope).astype(float),minlength=nclusters);H[:,j]=np.bincount(iv,weights=(y&mask&scope).astype(float),minlength=nclusters)
        h=W@H;rec=div(h,W@Y);prec=div(h,W@R)
        for j in range(n):
            for key,vals in [('recall',rec[:,j]),('precision',prec[:,j])]:
                lo,hi,nb=ci(vals,B);rows[start+j].update({key+'_lo':lo,key+'_hi':hi,key+'_boot_n':nb})

def policies(a,folder,B):
    rows=[];fits=[];by_transition=[]
    for (s,m),g0 in a[a.split=='evaluation'].groupby(GROUP,sort=True):
        print(f'[RQ4] {s} / {m}',flush=True)
        group_rows=[];bootrows=[];bootmasks=[];whole=np.ones(len(g0),bool);gate=g0.invalid_to.eq(1).to_numpy();gold=g0.gold_nonempty.eq(1).to_numpy();bits=tie(g0)
        for mode in ['heldout_family','local_cal','rank_budget']:
            # Rank-budget uses held-out-trained fusion, never test labels.
            source='heldout_family' if mode=='rank_budget' else mode
            ca=cal_source(a,s,m,source,g0);ca,g,fit=fusion(ca,g0);fits.append(dict(setting=s,model=m,policy_mode=mode,**fit))
            # Common valid support includes raw detector scores; missing fusion is omitted, not imputed.
            det=DETECTORS if fit['fitted'] else RAW
            cv=ca.both_valid.eq(1).to_numpy()&finite(ca,det);tv=g.both_valid.eq(1).to_numpy()&finite(g,det)
            if mode=='heldout_family':
                # Descriptive unbudgeted schema-only policy and valid-pair coverage, reported just once.
                for event in ['drop','change']:
                    y=g[event].eq(1).to_numpy()
                    for scope,scope_mask in [('all',whole),('gold_nonempty_audit',gold)]:
                        rr=dict(setting=s,family=family(s),model=m,mode='unbudgeted',policy='schema_only_all',metric='schema',event=event,scope=scope,budget=np.nan,n_cal=0,cut=np.nan,tie_fraction=np.nan,cal_candidate_share=np.nan,support_n=int(tv.sum()),**risk(y,gate,gate,tv,scope_mask));group_rows.append(rr)
            for policy,names in [('random',['random']),('schema_only',['schema']),('semantic_only',det),('schema_plus_semantic',det),('valid_only',det),('mandatory_schema_plus_valid',det)]:
                if policy=='mandatory_schema_plus_valid' and mode=='rank_budget':continue
                for name in names:
                    cs,ce=score_policy(ca,name,'valid_only' if policy=='mandatory_schema_plus_valid' else policy,cv);ts,te=score_policy(g,name,'valid_only' if policy=='mandatory_schema_plus_valid' else policy,tv)
                    valid_budget=policy in ('valid_only','mandatory_schema_plus_valid')
                    cscope=cv if valid_budget else np.ones(len(ca),bool);tscope=tv if policy=='valid_only' else whole
                    if not cscope.any() and mode!='rank_budget':continue
                    calidx=np.flatnonzero(cscope); cw=weighted_cal(ca.iloc[calidx]) if source=='heldout_family' and len(calidx) else np.full(len(calidx),1/max(1,len(calidx)))
                    for budget in BUDGETS:
                        cut=frac=avail=np.nan
                        if mode=='rank_budget':mask=rank_budget(ts,te,bits,budget,int(tscope.sum()))
                        else:
                            cut,frac,avail=threshold(cs[calidx],ce[calidx],cw,budget);mask=apply(ts,te,bits,cut,frac)
                        if policy=='mandatory_schema_plus_valid':mask=mask|gate
                        for event in ['drop','change']:
                            y=g[event].eq(1).to_numpy()
                            for scope,scope_mask in [('valid_pairs',tscope)] if policy=='valid_only' else [('all',whole),('gold_nonempty_audit',gold)]:
                                rr=dict(setting=s,family=family(s),model=m,mode=mode,policy=policy,metric=name,event=event,scope=scope,budget=budget,budget_denominator='valid_pairs' if valid_budget else 'all_transitions',n_cal=0 if mode=='rank_budget' else len(calidx),cut=cut,tie_fraction=frac,cal_candidate_share=avail,support_n=int(tv.sum()),**risk(y,mask,gate,tv,scope_mask));group_rows.append(rr)
                                # Transition-specific performance of the SAME policy masks; no test subgroup recalibration.
                                if event=='drop' and scope!='gold_nonempty_audit' and name in ['schema','random','mpnet','mpnet_active','token_jaccard','token_jaccard_active','posix','fusion']:
                                    for trans in T:
                                        sm=scope_mask&g.transition.eq(trans).to_numpy();by_transition.append(dict(setting=s,model=m,mode=mode,policy=policy,metric=name,scope=scope,budget=budget,budget_denominator=rr['budget_denominator'],transition=trans,**risk(y,mask,gate,tv,sm)))
                                # Focused CIs on the prespecified primary endpoint, budgeted held-out policies.
                                if mode=='heldout_family' and event=='drop' and scope!='gold_nonempty_audit' and name in ['mpnet_active','mpnet','token_jaccard','token_jaccard_active','posix','fusion','schema']:
                                    bootrows.append(rr);bootmasks.append((y,mask,scope_mask))
        policy_intervals(bootrows,bootmasks,g0,B,(s,m));rows.extend(group_rows)
    out=save(folder,'RQ4_review_policies.csv',rows);save(folder,'RQ4_fusion_calibration.csv',fits);save(folder,'RQ4_review_by_transition.csv',by_transition)
    # First average settings inside family, then equally weight families. Report support counts.
    cols=['review_rate','recall','precision','fpr','prevalence','schema_reviewed','semantic_reviewed','caught_schema','caught_semantic']
    key=['model','mode','policy','metric','event','scope','budget','budget_denominator'];out['budget_denominator']=out.budget_denominator.fillna('unbudgeted')
    fam=out.groupby(key+['family'],dropna=False)[cols].mean().reset_index();macro=fam.groupby(key,dropna=False)[cols].mean().reset_index();cnt=fam.groupby(key,dropna=False).recall.count().rename('families_with_recall').reset_index();macro=macro.merge(cnt,on=key,validate='one_to_one')
    save(folder,'RQ4_family_macro.csv',macro)
    focused=out[(out.event=='drop')&(out['mode']=='heldout_family')&(out.budget==.2)&(out.scope!='gold_nonempty_audit')];require(len(focused)>0,'Empty focus table');save(folder,'RQ4_heldout_20pct_by_setting_model.csv',focused)
    gates=out[(out['mode']=='unbudgeted')&(out.scope=='all')];require(len(gates)==66,'Missing schema-only policies');save(folder,'RQ4_schema_gate_unbudgeted.csv',gates)
    # Compare budgeted policies at the SAME TARGET, retaining actual budget differences.
    k=['setting','model','mode','event','scope','budget'];vals=['review_rate','recall','precision','reviewed','caught','missed','caught_schema','caught_semantic'];base=out[out.policy=='schema_only'][k+vals];unique(base,k,'schema baseline');base=base.rename(columns={c:c+'_schema_only' for c in vals});inc=out[out.policy=='schema_plus_semantic'].merge(base,on=k,validate='many_to_one')
    for c in vals:inc[c+'_delta_vs_schema_only']=inc[c]-inc[c+'_schema_only']
    save(folder,'RQ4_incremental_vs_schema.csv',inc)
    k+=['policy'];base=out[out.metric=='token_jaccard_active'][k+vals];unique(base,k,'active token baseline');base=base.rename(columns={c:c+'_active_token' for c in vals});cmp=out[out.metric=='mpnet_active'].merge(base,on=k,validate='one_to_one')
    for c in vals:cmp[c+'_delta_vs_active_token']=cmp[c]-cmp[c+'_active_token']
    save(folder,'RQ4_active_PSI_vs_active_Jaccard.csv',cmp)
    return out,macro

# Figures: cream background, Viridis gradients, translucent panels, black outlines,
# boxed numerical annotations, explicit per-model / per-setting panels.
def figures(folder,quality,cor,det,tests,pol,macro,old):
    plt.rcParams.update({'figure.facecolor':COL,'axes.facecolor':PANEL,'axes.edgecolor':INK,'axes.linewidth':1.2,'font.family':'DejaVu Sans','font.size':12,'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':COL,'legend.frameon':True,'legend.facecolor':PANEL,'legend.edgecolor':INK})
    cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#DFDCD5');diffc=LinearSegmentedColormap.from_list('delta',['#733D6C','#F8F5EA','#279A89']);diffc.set_bad('#DFDCD5')
    short=lambda s:s.replace('CrossNER-','CN-')
    def finish(fig,name):
        for ext in ['pdf','png']:fig.savefig(folder/(name+'.'+ext),dpi=260,bbox_inches='tight',pad_inches=.16)
        plt.close(fig);print('[FIG]',name,flush=True)
    def frame(ax):
        ax.grid(axis='y',color='black',alpha=.09,ls='--',zorder=0)
        for spine in ax.spines.values():spine.set_color(INK);spine.set_linewidth(1.15)
    def note(ax,x,y,t,fc=PANEL,color=INK,**kw):
        ax.text(x,y,t,color=color,fontsize=10,ha=kw.pop('ha','center'),va=kw.pop('va','center'),bbox=dict(boxstyle='round,pad=.17',fc=fc,ec=INK,lw=.65,alpha=.86),**kw)
    def heat(df,title,subtitle,col,order,value,name,vmin=0,vmax=1,center=False,labels=None,fmt='.2f'):
        fig,axs=plt.subplots(1,3,figsize=(17.5,7.5),sharey=True,layout='constrained');fig.suptitle(title,fontsize=20,fontweight='bold')
        cm=diffc if center else cmap;norm=TwoSlopeNorm(vmin=vmin,vcenter=0,vmax=vmax) if center else Normalize(vmin,vmax)
        for i,(ax,m) in enumerate(zip(axs,MODELS)):
            h=df[df.model.eq(m)];require(not h.duplicated(['setting',col]).any(),f'Nonunique heatmap {name}/{m}')
            mat=h.pivot(index='setting',columns=col,values=value).reindex(index=SETS,columns=order).to_numpy(float)
            im=ax.imshow(np.ma.masked_invalid(mat),aspect='auto',cmap=cm,norm=norm,alpha=.92)
            ax.set_title(MN[m],fontsize=13,fontweight='bold',pad=10);ax.set_xticks(np.arange(len(order)),labels or order,rotation=35 if len(order)>6 or labels else 0,ha='right' if len(order)>6 or labels else 'center');ax.set_yticks(range(len(SETS)),[short(s) for s in SETS]);ax.tick_params(length=0,pad=4)
            ax.set_xticks(np.arange(-.5,len(order),1),minor=True);ax.set_yticks(np.arange(-.5,len(SETS),1),minor=True);ax.grid(which='minor',color=INK,lw=.45,alpha=.50);ax.tick_params(which='minor',length=0)
            for (r,c),z in np.ndenumerate(mat):
                rgba=cm(norm(z)) if np.isfinite(z) else (.8,.8,.8,1); lum=np.dot(rgba[:3],[.2126,.7152,.0722]);color='white' if lum<.38 else INK;fc='#202020' if lum<.38 else PANEL
                ax.text(c,r,format(z,fmt) if np.isfinite(z) else '—',ha='center',va='center',fontsize=9.4,color=color,bbox=dict(boxstyle='round,pad=.12',fc=fc,ec=INK,lw=.45,alpha=.65))
            for k in [2.5,7.5]:ax.axhline(k,color=INK,lw=1.3)
        cb=fig.colorbar(im,ax=axs,shrink=.82,pad=.018);cb.ax.tick_params(labelsize=11);fig.supxlabel(subtitle,fontsize=10);finish(fig,name)
    q=quality[(quality.split=='evaluation')&(quality.block=='main')&(quality.primary==1)]
    for i,(parser,scope,metric,title) in enumerate([('strict','all','macro_f1','Strict schema-gated exact quality'),('strict','gold_nonempty','macro_f1','Strict F1 on records with nonempty gold'),('strict','all','micro_f1','Strict pooled item F1'),('v4','all','micro_f1','V4 content: pooled item F1'),('v4','gold_nonempty','macro_f1','V4 content: nonempty-gold macro F1')],1):
        heat(q[(q.parser==parser)&(q.scope==scope)],title,'Each cell uses its own dataset, model and prompt. DocRED uses relation F1. — = undefined. SciER n=16.','condition',P,metric,f'{i:02d}_quality_{parser}_{scope}_{metric}')
    # FiNER: same per-prompt bars show the macro / micro divergence, never choose prompts by test metrics.
    fig,axs=plt.subplots(3,3,figsize=(17,10.5),sharey=True,layout='constrained');fig.suptitle('FiNER-139: empty records and extraction quality',fontsize=20,fontweight='bold')
    barcols=['#3F8278','#E1C65A','#725A91'];legend=['All-record macro F1','Nonempty-gold macro F1','All-record micro F1']
    def gradbar(ax,x,z,width,c):
        if not np.isfinite(z):return
        r=Rectangle((x-width/2,0),width,z,facecolor='none',edgecolor=INK,lw=1.05,zorder=3);ax.add_patch(r)
        if z>0:
            grad=LinearSegmentedColormap.from_list('bar',[matplotlib.colors.to_rgba(c,.30),matplotlib.colors.to_rgba(c,.94)])
            ax.imshow(np.linspace(0,1,128).reshape(-1,1),extent=[x-width/2,x+width/2,0,z],origin='lower',cmap=grad,aspect='auto',zorder=2,clip_path=r,clip_on=True)
        else:ax.plot([x-width/2,x+width/2],[0,0],color=INK,lw=1.0)
        note(ax,x,z+.045,f'{z:.2f}')
    for i,m in enumerate(MODELS):
        h=q[(q.setting=='FiNER-139')&(q.model==m)&(q.parser=='v4')];aa=h[h.scope=='all'].set_index('condition').reindex(P);nn=h[h.scope=='gold_nonempty'].set_index('condition').reindex(P)
        for j,vals in enumerate([aa.macro_f1,nn.macro_f1,aa.micro_f1]):
            ax=axs[j,i];x=np.arange(6)
            for k,z in enumerate(vals):gradbar(ax,x[k],z,.66,barcols[j])
            ax.set(xlim=(-.55,5.55),ylim=(0,1.14),xticks=x,xticklabels=P)
            if j==0:ax.set_title(f'{MN[m]} | gold empty {aa.empty_gold_rate.iloc[0]:.1%}',fontsize=12,fontweight='bold')
            if i==0:ax.set_ylabel(legend[j],fontsize=12)
            frame(ax)
    finish(fig,'06_finer_empty_gold_diagnostic')
    parser=q[q.scope=='all'].pivot(index=['setting','model','condition'],columns='parser',values='macro_f1').reset_index();parser['delta']=parser.v4-parser.v3;parser['prefix_delta']=parser.prefix-parser.v4
    heat(parser,'Complete-output adapter sensitivity (V4 − V3)','Content scoring only; schema-validity decisions remain unchanged.','condition',P,'delta','07_v4_adapter_delta',-.35,.35,True)
    heat(parser,'Observed truncated-prefix sensitivity','Diagnostic only: prefix scores are not counted as complete extraction outputs.','condition',P,'prefix_delta','08_truncated_prefix_delta',-.25,.25,True)
    v=q[(q.parser=='strict')&(q.scope=='all')];heat(v,'Structured response validity','Fraction of schema-valid logical outputs.','condition',P,'schema_valid_rate','09_schema_validity')
    # Preserve all five adjacent prompt steps and ablation contrasts.
    if (old/'RQ1_effects.csv').is_file():
        ef=pd.read_csv(old/'RQ1_effects.csv');
        if {'setting','model','transition','mean'}<=set(ef):heat(ef,'Adjacent changes in strict extraction quality','Signed mean F1 difference, target minus source.','transition',T,'mean','10_adjacent_quality_change',-.4,.4,True,labels=[s.replace('->','→') for s in T])
    ab=pd.read_csv(old/'RQ1_ablation_quality.csv') if (old/'RQ1_ablation_quality.csv').is_file() else None
    if ab is not None and {'setting','model','condition','quality'}<=set(ab):
        ap=ab.pivot(index=['setting','model'],columns='condition',values='quality');abrows=[]
        for left,right in [('A2','P5'),('A3','P3'),('A4','P3'),('A5','P6'),('A6','P6')]:
            if left in ap and right in ap:
                x=(ap[left]-ap[right]).rename('delta').reset_index();x['contrast']=left+'−'+right;abrows.append(x)
        if abrows:heat(pd.concat(abrows,ignore_index=True),'Matched prompt-component ablations','Mean strict F1 change on the original ablation subset, not the full P1–P6 sample.','contrast',[x+'−'+y for x,y in [('A2','P5'),('A3','P3'),('A4','P3'),('A5','P6'),('A6','P6')]],'delta','11_ablation_contrasts',-.4,.4,True)
    names=['mpnet','mpnet_active','token_jaccard','token_jaccard_active','set_jaccard_active','posix'];labels=['MPNet','MPNet act.','Token','Token act.','Set act.','POSIX']
    rc=cor[(cor.transition=='ALL')&(cor.support=='valid')&(cor.target=='magnitude')]
    heat(rc,'Sensitivity and absolute extraction-quality change','Spearman ρ on a common comparable support; columns are separate detectors.','metric',names,'rho','12_magnitude_correlations',-1,1,True,labels=labels)
    d=det[(det.transition=='ALL')&(det.support=='valid')&(det.cutoff==.1)]
    for event,idx in [('drop',13),('change',15)]:
        for j,(metric,title) in enumerate([('auroc','AUROC'),('ap','Average precision')]):
            heat(d[d.event==event],f'{title}: detecting '+('F1 losses ≥ 0.10' if event=='drop' else '|ΔF1| ≥ 0.10'),'Common valid-pair support; class-degenerate combinations are undefined.','metric',names,metric,f'{idx+j:02d}_{event}_{metric}',labels=labels)
    # Paired forest plots, keep each setting/model separate. CIs from cluster bootstrap.
    for event,idx in [('drop',17),('change',18)]:
        h=tests[(tests.transition=='ALL')&(tests.support=='valid')&(tests.event==event)&(tests.measure=='auroc')&(tests.detector=='mpnet_active')&(tests.baseline=='token_jaccard_active')]
        if len(h):
            fig,axs=plt.subplots(1,3,figsize=(17,7.0),sharey=True,layout='constrained');fig.suptitle('Active MPNet vs active token-Jaccard — '+event,fontsize=19,fontweight='bold');values=h[['ci_lo','ci_hi','delta']].to_numpy(float);lim=max(.10,min(1,float(np.nanmax(abs(values)))+.08)) if np.isfinite(values).any() else .5
            for ax,m in zip(axs,MODELS):
                sub=h[h.model==m].set_index('setting').reindex(SETS);ax.axvline(0,color=INK,lw=1.1,ls='--');
                for i,r in enumerate(sub.itertuples()):
                    if not np.isfinite(r.delta):continue
                    color='#278C80' if r.delta>=0 else '#965881';sig=np.isfinite(r.p_holm) and r.p_holm<.05
                    if np.isfinite(r.ci_lo) and np.isfinite(r.ci_hi):ax.plot([r.ci_lo,r.ci_hi],[i,i],color=color,lw=2,solid_capstyle='round',zorder=2)
                    ax.scatter(r.delta,i,s=68,marker='D' if sig else 'o',fc=color,ec=INK,lw=.9,zorder=3)
                ax.set(yticks=np.arange(len(SETS)),yticklabels=[short(s) for s in SETS],ylim=(len(SETS)-.5,-.5),xlim=(-lim,lim),xlabel='Paired ΔAUROC',title=MN[m]);frame(ax)
            fig.supxlabel('95% cluster-bootstrap intervals. Diamond: Holm-adjusted p < 0.05; circles: other / undefined.',fontsize=10);finish(fig,f'{idx:02d}_paired_active_vs_active_{event}')
    # Review transfer: x is ACTUAL review rate. Never call it a fixed 20% quota.
    policies_show=[('schema_plus_semantic','mpnet_active','Schema + active PSI','#278C80','o'),('schema_plus_semantic','token_jaccard_active','Schema + active token','#CCA34D','s'),('semantic_only','mpnet_active','Active PSI only','#695A99','D'),('schema_only','schema','Schema only','#606060','^'),('random','random','Random','#B4ACA0','x')]
    def curve(mode,valid_only,name):
        h=macro[(macro['mode']==mode)&(macro.event=='drop')&(macro.scope==('valid_pairs' if valid_only else 'all'))];mx=h.review_rate.max();xmax=max(.5,min(1.0,float(mx)+.08)) if np.isfinite(mx) else 1.0
        if not valid_only:
            gm=macro[(macro['mode']=='unbudgeted')&(macro.policy=='schema_only_all')&(macro.scope=='all')&(macro.event=='drop')].review_rate.max()
            if np.isfinite(gm):xmax=max(xmax,min(1.,gm+.08))
        lines=([('valid_only','mpnet_active','Active PSI','#278C80','o'),('valid_only','token_jaccard_active','Active token-Jaccard','#CCA34D','s'),('valid_only','mpnet','MPNet','#695A99','D'),('valid_only','posix','POSIX','#4C6C9D','^')] if valid_only else policies_show)
        fig,axs=plt.subplots(1,3,figsize=(16,5.8),sharey=True,layout='constrained');fig.suptitle(('Comparable valid-pair review' if valid_only else 'Operational review on all adjacent transitions')+' — '+mode.replace('_',' '),fontsize=19,fontweight='bold')
        for ax,m in zip(axs,MODELS):
            for po,me,label,c,mk in lines:
                z=h[(h.model==m)&(h.policy==po)&(h.metric==me)].sort_values('budget');x=z.review_rate.to_numpy(float);y=z.recall.to_numpy(float)
                if len(z):ax.plot(x,y,color=c,lw=2,marker=mk,ms=8,mec=INK,mew=.7,label=label);ax.fill_between(x,0,y,color=c,alpha=.055)
            if not valid_only:
                g=macro[(macro.model==m)&(macro['mode']=='unbudgeted')&(macro.policy=='schema_only_all')&(macro.scope=='all')&(macro.event=='drop')]
                if len(g):ax.scatter(g.review_rate,g.recall,marker='*',s=130,color='#575757',edgecolor=INK,zorder=6)
            ax.plot([0,xmax],[0,xmax],color=INK,ls=':',alpha=.32);ax.set(xlim=(0,xmax),ylim=(0,1.04),xlabel='Observed fraction reviewed',title=MN[m]);frame(ax)
        axs[0].set_ylabel('Recall of F1 losses ≥ 0.10');handles=[Line2D([],[],c=c,marker=mk,mec=INK,label=label,lw=2) for _,_,label,c,mk in lines];fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,-.085),ncol=min(3,len(lines)),fontsize=10);finish(fig,name)
    curve('heldout_family',False,'19_heldout_review_all');curve('heldout_family',True,'20_heldout_review_valid_only');curve('local_cal',True,'21_local_review_valid_only');curve('rank_budget',False,'22_rank_budget_review_all')
    hh=pol[(pol['mode']=='heldout_family')&(pol.event=='drop')&(pol.scope=='all')&(pol.budget==.2)].copy();hh['name']=hh.policy+'|'+hh.metric;sel=[('schema_only','schema'),('semantic_only','mpnet_active'),('schema_plus_semantic','mpnet_active'),('schema_plus_semantic','token_jaccard_active')];ordr=['|'.join(t) for t in sel];lbl=['Schema','Active PSI','Schema+PSI','Schema+Token']
    heat(hh[hh.name.isin(ordr)],'Actual review workload under 20% calibration target','Transferred thresholds; observed review rates may differ substantially from the calibration target.','name',ordr,'review_rate','23_review_budget_transfer',labels=lbl)
    hh['schema_recall']=div(hh.caught_schema,hh.positive);hh['semantic_recall']=div(hh.caught_semantic,hh.positive)
    heat(hh[hh.name.isin(ordr)],'Losses caught by schema alerts','Fraction of all actual losses caught through target-schema failure.','name',ordr,'schema_recall','24_review_schema_component',labels=lbl)
    heat(hh[hh.name.isin(ordr)],'Losses caught by semantic prioritization','Fraction of all actual losses caught via comparable valid pairs.','name',ordr,'semantic_recall','25_review_semantic_component',labels=lbl)
    # Agreement (document, transition, ever-active field rankings) from audited original table.
    p=old/'RQ2_encoder_agreement.csv'
    if p.is_file():
        z=pd.read_csv(p);z['pair']=z.a+' / '+z.b
        orders=['mpnet / clip','mpnet / specter','specter / clip'];ls=['MPNet/CLIP','MPNet/SPECTER','SPECTER/CLIP']
        for i,u in enumerate(['transition','document','field_rank_ever_active'],26):
            heat(z[z.unit==u],'Encoder agreement — '+u.replace('_',' '),'Spearman rank agreement; undefined when the support or variation is insufficient.','pair',orders,'rho',f'{i:02d}_encoder_agreement_{u}',-1,1,True,labels=ls)

def report(folder,q,det,tests,pol,macro):
    f=folder/'FINAL_POSTHOC_RESULTS.txt'
    def table(name,x,cols=None):
        print('\n'+'='*105+'\n'+name+'\n'+'='*105,file=out)
        if cols is not None:x=x[cols]
        print(x.to_string(index=False,float_format=lambda x:f'{x:.4f}'),file=out)
    with f.open('w',encoding='utf-8') as out:
        print('CPU-ONLY POSTHOC — STRICT AND CONTENT SCORES SEPARATE\nMicro-F1 undefined when pooled denominator is zero. Empty-prediction rate includes invalid/absent predictions; complete-empty rate requires available output. Inference is exploratory, threshold-specific and conditional on frozen data.',file=out)
        h=q[(q.split=='evaluation')&(q.block=='main')&(q.primary==1)]
        for p in ['strict','v4','prefix']:
            for scope,metric in [('all','macro_f1'),('all','micro_f1'),('gold_nonempty','macro_f1')]:
                z=h[(h.parser==p)&(h.scope==scope)].pivot(index=['setting','model'],columns='condition',values=metric).reindex(columns=P).reset_index();table(f'RQ1 | {p} | {scope} | {metric}',z)
        table('FiNER-139 / all levels (strict and content)',h[(h.setting=='FiNER-139')&(h.parser.isin(['strict','v4']))],['model','condition','scope','parser','n','gold_empty_n','gold_nonempty_n','complete_rate','macro_f1','micro_f1','empty_prediction_rate','answerability_accuracy'])
        d=det[(det.transition=='ALL')&(det.cutoff==.1)&(det.support=='valid')]
        for event in ['drop','change']:
            for metric in ['auroc','ap']:
                table(f'RQ3 {event} {metric} by dataset/model',d[d.event==event].pivot(index=['setting','model'],columns='metric',values=metric).reset_index())
        if len(tests):
            t=tests[(tests.transition=='ALL')&(tests.support=='valid')&(tests.detector=='mpnet_active')&(tests.baseline.isin(['token_jaccard','token_jaccard_active','set_jaccard_active','posix']))];table('RQ3 primary paired inference',t,['setting','model','event','measure','detector','baseline','n','n_groups','positive','delta','ci_lo','ci_hi','p_boot_centered','p_holm','inference_status'])
        for po in ['schema_only_all','schema_only','semantic_only','schema_plus_semantic','valid_only','mandatory_schema_plus_valid']:
            sel=macro[(macro.policy==po)&(macro.event=='drop')&(macro['mode'].isin(['heldout_family','unbudgeted']))&(macro.scope!='gold_nonempty_audit')&(macro.metric.isin(['schema','mpnet','mpnet_active','token_jaccard','token_jaccard_active','posix']))];table(f'RQ4 FAMILY MACRO {po}',sel,['model','mode','metric','scope','budget','review_rate','recall','precision','families_with_recall'])
        table('RQ4 20% HELDOUT (per setting/model)',pol[(pol['mode']=='heldout_family')&(pol.budget==.2)&(pol.event=='drop')&(pol.scope=='all')&(pol.policy.isin(['schema_only','semantic_only','schema_plus_semantic']))&(pol.metric.isin(['schema','mpnet_active','token_jaccard_active']))],['setting','model','metric','policy','n','positive','review_rate','recall','precision','schema_reviewed','semantic_reviewed','caught_schema','caught_semantic'])
    print('[TEXT]',f,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',default='/home/tahiti/PromptStressLab');ap.add_argument('--run');ap.add_argument('--out');ap.add_argument('--boot',type=int,default=6000);ap.add_argument('--transition-boot',action='store_true',help='Also bootstrap each individual P_i->P_(i+1) contrast (slower)');ap.add_argument('--no-figures',action='store_true');ap.add_argument('--fixture',action='store_true',help=argparse.SUPPRESS);args=ap.parse_args()
    require(args.boot>=20,'Use at least 20 bootstrap draws for smoke, 2000+ for final')
    root=Path(args.root).resolve();run=Path(args.run).resolve() if args.run else root/'EXTENDED_V2'/'RQ_RUN_1_RECOVERED';out=Path(args.out).resolve() if args.out else run/'FINAL_POSTHOC';require(not out.exists(),f'Output already exists: {out}. Use --out with a new directory; no overwrites.')
    # Validate all inputs before creating output folders. Work in a temporary sibling; publish only if everything succeeds.
    q,v,a,audit,paths=load(run,args.fixture);paths += [p for p in (run/'STATS'/'RQ1_effects.csv',run/'STATS'/'RQ1_ablation_quality.csv',run/'STATS'/'RQ2_encoder_agreement.csv') if p.is_file()];finger={str(x):sha(x) for x in paths};stage=out.with_name(out.name+'.working-'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));stage.mkdir(parents=True,exist_ok=False);st=stage/'STATS';fig=stage/'FIGURES';st.mkdir();fig.mkdir()
    t=time.monotonic();print(f'[PLAN] CPU only | bootstrap={args.boot} | source={run}\n[OUTPUT] {out}\n[WORKING] {stage}',flush=True)
    quality=quality_summary(v,st);quality_transitions(v,st,args.boot);cor,det,tests=detection(a,st,args.boot,args.transition_boot);pol,macro=policies(a,st,args.boot)
    if not args.no_figures:figures(fig,quality,cor,det,tests,pol,macro,run/'STATS')
    report(st,quality,det,tests,pol,macro)
    require(all(sha(Path(x))==h for x,h in finger.items()),'Source files changed during postprocessing')
    stat=dict(status='complete',source_run=str(run),source_sha256=finger,script_sha256=sha(Path(__file__)),bootstrap=args.boot,transition_bootstrap=args.transition_boot,primary_utility='strict schema-gated quality',parser_v4='content-only diagnostic',prefix='incomplete prefix diagnostic only',event='drop: delta <= -0.10; change: abs(delta) >= 0.10',detector_support='matched finite scores on jointly schema-valid endpoints, optional nonempty gold/prediction support',comparison_p='two-sided centered cluster bootstrap approximation; Holm across settings/models/comparisons within event, measure, support, transition and cutoff, separate primary active vs active token comparison and secondary comparisons; >=5 clusters and >=3 clusters per class; exploratory after December results',review_modes=['heldout_family','local_cal','rank_budget'],policy_confidence='conditional on fitted score and threshold, clusters resampled in test only',new_generations=0,new_likelihoods=0,gpu=False,source_audit=audit,logical_outputs=len(q),pair_rows=len(a),figures=len(list(fig.glob('*.pdf'))),statistics=len(list(st.glob('*.csv'))),elapsed_minutes=(time.monotonic()-t)/60,fixture=args.fixture)
    (stage/'AUDIT.json').write_text(json.dumps(stat,indent=2,ensure_ascii=False)+'\n');require(not out.exists(),'Output path appeared during run');os.rename(stage,out)
    print('\n[DONE]',out,'\n[STATS]',out/'STATS','\n[FIGURES]',out/'FIGURES','\n[REPORT]',out/'STATS'/'FINAL_POSTHOC_RESULTS.txt','\n[NEW LLM GENERATIONS] 0\n[NEW POSIX SCORES] 0',flush=True)

if __name__=='__main__':main()
