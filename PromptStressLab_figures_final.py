#!/usr/bin/env python3
"""Publication figures, read-only rendering of PromptStressLab FINAL_POSTHOC CSVs.
Outputs vector PDFs and PNGs. No inference, bootstrap, model loading, or result writes.
"""
import argparse, os, json, shutil, hashlib, warnings
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm, LinearSegmentedColormap, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch
from matplotlib.ticker import PercentFormatter, MaxNLocator

SETS=['SciERC','EBM-NLP','SciER','CrossNER-ai','CrossNER-literature','CrossNER-music','CrossNER-politics','CrossNER-science','FiNER-139','CUAD','DocRED']
MODELS=['qwen3_8b','gemma_3_12b_it','mistral_7b_instruct_v03']
MN=dict(zip(MODELS,['Qwen3-8B','Gemma-3-12B-IT','Mistral-7B-Instruct-v0.3']))
P=[f'P{i}' for i in range(1,7)]; T=[f'P{i}->P{i+1}' for i in range(1,6)]
ABL=['P5->A2','P3->A3','P3->A4','P6->A5','P6->A6']
SHORT={s:s.replace('CrossNER-','CN-') for s in SETS}
CREAM='#FAF8F2'; PANEL='#FFFDF7'; SHADE='#F1EDDE'; INK='#171811'; RED='#B72D32'; WHITE='#FFFFFF'
VIR=plt.get_cmap('viridis').copy(); VIR.set_bad('#DFDCD1')
SIGNED=LinearSegmentedColormap.from_list('cream_divergence',['#440154','#80658B','#FAF8F2','#81B7A2','#167D6E']); SIGNED.set_bad('#DFDCD1')
MC=dict(zip(MODELS,['#31688E','#21918C','#9C8915'])); MKS=dict(zip(MODELS,['o','s','D']))
NEG='#55366E'; POS='#25877D'; YELLOW='#D0AF3B'; BLUE='#31688E'; NEUTRAL='#D9D4BC'
DETS=['mpnet','mpnet_active','clip_active','specter_active','token_jaccard','token_jaccard_active','set_jaccard_active','posix','fusion']
DL={'mpnet':'MPNet','mpnet_active':'MPNet act.','clip_active':'CLIP act.','specter_active':'SPECTER act.','token_jaccard':'Token','token_jaccard_active':'Token act.','set_jaccard_active':'Set act.','posix':'POSIX','fusion':'Fusion'}
FOCUS=['mpnet','mpnet_active','token_jaccard','token_jaccard_active','set_jaccard_active','posix','fusion']
PC=[('schema_only','schema','Schema only',NEG,'^'),('semantic_only','mpnet_active','PSI only',BLUE,'D'),('schema_plus_semantic','mpnet_active','Schema + PSI',POS,'o'),('schema_plus_semantic','token_jaccard_active','Schema + token',YELLOW,'s'),('random','random','Random','#77735E','x')]
VALID=[('valid_only','mpnet_active','Active PSI',POS,'o'),('valid_only','token_jaccard_active','Active token',YELLOW,'s'),('valid_only','mpnet','MPNet',BLUE,'D'),('valid_only','posix','POSIX',NEG,'^')]
plt.rcParams.update({'figure.facecolor':CREAM,'axes.facecolor':PANEL,'axes.edgecolor':INK,'axes.linewidth':1.4,'font.family':'DejaVu Sans','font.size':17,'axes.titlesize':21,'axes.titleweight':'bold','axes.labelsize':17,'xtick.labelsize':15,'ytick.labelsize':15,'legend.fontsize':15,'legend.facecolor':CREAM,'legend.edgecolor':INK,'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':CREAM,'axes.unicode_minus':True,'figure.dpi':110})


def require(ok,msg):
    if not bool(ok):raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def read(p,cols):
    require(p.is_file(),f'Missing required statistics: {p}')
    x=pd.read_csv(p,low_memory=False);require(set(cols)<=set(x),f'{p.name}: missing columns {sorted(set(cols)-set(x))}')
    print(f'[READ] {p.name}: {len(x):,}',flush=True);return x

def subset(x,**filters):
    for k,v in filters.items():
        x=x[x[k].isin(v)] if isinstance(v,(list,tuple,set)) else x[np.isclose(x[k].astype(float),v,equal_nan=False)] if isinstance(v,float) else x[x[k].eq(v)]
    return x.copy()

def matrix(df,model,column,value,order):
    x=df[df.model.eq(model)];require(not x.duplicated(['setting',column]).any(),f'Duplicate plot cell: {model}/{column}/{value}')
    return x.pivot(index='setting',columns=column,values=value).reindex(index=SETS,columns=order).to_numpy(float)

def onemodel(df,m):
    z=df[df.model.eq(m)];require(not z.duplicated('setting').any(),f'Duplicate setting: {m}')
    return z.set_index('setting').reindex(SETS)

def box(ax,x,y,t,fs=14,ha='center',va='center',**kw):
    return ax.text(x,y,t,ha=ha,va=va,fontsize=fs,color=INK,zorder=20,bbox=dict(boxstyle='round,pad=.20',facecolor=WHITE,edgecolor=RED,linewidth=1.5,alpha=1.0),**kw)

def mark(ax,x,y,c,m='o',s=94,**kw):
    ax.scatter(x,y,s=s,marker=m,c=[c],edgecolors=INK,linewidths=.9,zorder=6,**kw)

def fmt(v,n=2):return f'{v:.{n}f}' if np.isfinite(v) else '—'
def pct(v):return f'{v:.0%}' if np.isfinite(v) else '—'
def signed(v):return f'{v:+.2f}' if np.isfinite(v) else '—'
def finite_div(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float);return np.divide(a,b,out=np.full(np.broadcast(a,b).shape,np.nan),where=b>0)

def frame(ax,axis='y',stripe=False):
    ax.set_facecolor(PANEL);ax.set_axisbelow(True);ax.grid(axis=axis,lw=.8,alpha=.16,color=INK,ls='--')
    for sp in ax.spines.values():sp.set_linewidth(1.35);sp.set_color(INK)
    ax.tick_params(length=4,width=1.1,pad=5)
    if stripe:
        for i in range(len(SETS)):
            if i%2==0:ax.axhspan(i-.5,i+.5,color='#E6E0C9',alpha=.29,zorder=0)

def setup(rows,cols,title,sub,figsize):
    fig,ax=plt.subplots(rows,cols,figsize=figsize,squeeze=False,constrained_layout=True);fig.suptitle(title,fontsize=28,fontweight='bold',color=INK);fig.supxlabel(sub,fontsize=15,color='#464638')
    fig.set_constrained_layout_pads(w_pad=.12,h_pad=.12,wspace=.04,hspace=.06)
    return fig,ax

def ysets(ax,labels=True):
    ax.set_ylim(len(SETS)-.5,-.5);ax.set_yticks(range(len(SETS)),[SHORT[s] for s in SETS] if labels else ['']*len(SETS))

def handle(c,m,label):return Line2D([],[],c=c,marker=m,markerfacecolor=c,markeredgecolor=INK,linewidth=2.7,markersize=9,label=label)

def legend_panel(ax,handles,description=None):
    ax.axis('off');ax.legend(handles=handles,loc='center',frameon=True,fontsize=16,handlelength=2.5,borderpad=1.0,labelspacing=1.1)
    if description:ax.text(.5,.12,description,transform=ax.transAxes,ha='center',va='center',fontsize=14,wrap=True)

def gradbar(ax,x,z,c,width=.63):
    if not np.isfinite(z):return
    if z>0:
        r=Rectangle((x-width/2,0),width,z,facecolor='none',edgecolor=INK,lw=1.2,zorder=4);ax.add_patch(r)
        cm=LinearSegmentedColormap.from_list('bar',[to_rgba(c,.20),to_rgba(c,.98)])
        ax.imshow(np.linspace(0,1,100)[:,None],extent=[x-width/2,x+width/2,0,z],origin='lower',cmap=cm,aspect='auto',clip_path=r,clip_on=True,zorder=3)
    else:ax.plot([x-width/2,x+width/2],[0,0],c=INK,lw=1.2)
    box(ax,x,z+.055,fmt(z),fs=13)


class Renderer:
    def __init__(self,src,old,out,dpi):
        self.src=src;self.old=old;self.out=out;self.dpi=dpi;self.manifest=[];self.inputs={}
        def load(name,cols,base=src):
            p=base/name;self.inputs[str(p)]=sha(p) if p.is_file() else '';return read(p,cols)
        q=load('RQ1_primary_evaluation.csv',['split','setting','model','condition','block','primary','scope','parser','macro_f1','micro_f1','micro_precision','micro_recall','schema_valid_rate','empty_gold_rate'])
        self.q=subset(q,split='evaluation',block='main',primary=1,condition=P)
        require(set(self.q.setting)==set(SETS) and set(self.q.model)==set(MODELS),'Incomplete evaluation inventory')
        self.e=load('RQ1_paired_prompt_effects_by_gold_support.csv',['setting','model','parser','block','scope','transition','n','mean_delta','ci_lo','ci_hi','gain_n','loss_n','tie_n'])
        self.c=load('RQ2_correlations_by_transition_and_support.csv',['setting','model','support','transition','metric','target','rho'])
        self.d=load('RQ3_detectors_by_transition_and_support.csv',['setting','model','support','transition','event','cutoff','metric','auroc','ap','prevalence'])
        self.t=load('RQ3_paired_cluster_bootstrap_Holm.csv',['setting','model','support','transition','event','cutoff','measure','detector','baseline','delta','ci_lo','ci_hi','p_holm'])
        self.pol=load('RQ4_review_policies.csv',['setting','model','mode','policy','metric','event','scope','budget','n','positive','reviewed','caught','missed','caught_schema','caught_semantic','review_rate','recall','precision'])
        self.macro=load('RQ4_family_macro.csv',['model','mode','policy','metric','event','scope','budget','review_rate','recall','precision','families_with_recall'])
        self.rt=load('RQ4_review_by_transition.csv',['setting','model','mode','policy','metric','scope','budget','transition','review_rate','recall','positive'])
        p=old/'RQ2_encoder_agreement.csv';self.ag=load(p.name,['setting','model','unit','a','b','rho'],old) if p.is_file() else None
        self.qstrict=subset(self.q,scope='all',parser='strict');self.qv4=subset(self.q,scope='all',parser='v4')
        self.c0=subset(self.c,support='valid',transition='ALL',target='magnitude')
        self.d0=subset(self.d,support='valid',transition='ALL',cutoff=.1)
        self.h20=subset(self.pol,mode='heldout_family',event='drop',scope='all',budget=.2)
        require(len(self.qstrict)==len(SETS)*len(MODELS)*len(P),'Missing strict P1-P6 rows')
        require(len(self.qv4)==len(self.qstrict),'Missing V4 rows')

    def save(self,fig,name,caption):
        for ext in ['pdf','png']:
            path=self.out/f'{name}.{ext}';fig.savefig(path,dpi=self.dpi,bbox_inches='tight',pad_inches=.22,facecolor=CREAM)
            require(path.stat().st_size>1000,f'Empty figure {path}')
        plt.close(fig);self.manifest.append(dict(name=name,description=caption));print(f'[FIG {len(self.manifest):02d}] {name}',flush=True)

    def heat(self,layers,column,order,labels,title,caption,name,lo=0,hi=1,center=False):
        nr=len(layers);fig,axs=setup(nr,3,title,caption,(max(23.,len(order)*2.65),8.6*nr+.5));cm=SIGNED if center else VIR;norm=TwoSlopeNorm(vmin=lo,vcenter=0,vmax=hi) if center else Normalize(lo,hi)
        for j,(df,val,subtitle) in enumerate(layers):
            for i,m in enumerate(MODELS):
                ax=axs[j,i];z=matrix(df,m,column,val,order);im=ax.imshow(np.ma.masked_invalid(z),cmap=cm,norm=norm,aspect='auto',interpolation='nearest')
                ax.set_title(f'{MN[m]}\n{subtitle}' if nr>1 else MN[m],fontsize=20,pad=12);ax.set_xticks(range(len(order)),labels,rotation=35 if len(order)>5 or any(len(str(x))>7 for x in labels) else 0,ha='right' if len(order)>5 or any(len(str(x))>7 for x in labels) else 'center');ax.set_yticks(range(len(SETS)),[SHORT[s] for s in SETS] if i==0 else ['']*len(SETS));ax.tick_params(length=0,pad=5)
                ax.set_xticks(np.arange(-.5,len(order)),minor=True);ax.set_yticks(np.arange(-.5,len(SETS)),minor=True);ax.grid(which='minor',color=INK,alpha=.55,lw=.5);ax.tick_params(which='minor',length=0)
                for (r,c),v in np.ndenumerate(z):
                    if np.isfinite(v):box(ax,c,r,signed(v) if center else fmt(v),fs=13 if len(order)>6 else 14)
                    else:ax.text(c,r,'—',fontsize=15,ha='center',va='center',color='#6C695E')
                for y in [2.5,7.5]:ax.axhline(y,c=INK,lw=1.8)
        cb=fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.75,pad=.012);cb.ax.tick_params(labelsize=15);cb.outline.set_linewidth(1.3)
        self.save(fig,name,caption)

    def profiles(self):
        cap='Strict primary-field macro F1; six prompt conditions are retained separately. DocRED: relation F1. SciER: 16 documents.'
        fig,axs=setup(3,4,'01  |  Prompt composition: extraction trajectories',cap,(23,14))
        for ax,s in zip(axs.ravel(),SETS):
            for m in MODELS:
                z=self.qstrict[(self.qstrict.setting==s)&(self.qstrict.model==m)].set_index('condition').reindex(P);ax.plot(range(6),z.macro_f1,c=MC[m],lw=3,marker=MKS[m],ms=8,mec=INK,mew=.8,alpha=.95)
                if np.isfinite(z.macro_f1).all():ax.fill_between(range(6),z.macro_f1,0,color=MC[m],alpha=.035)
            ax.set(xticks=range(6),xticklabels=P,ylim=(-.02,1.02),xlim=(-.2,5.2),title=SHORT[s],yticks=[0,.25,.5,.75,1]);frame(ax)
        legend_panel(axs.ravel()[-1],[handle(MC[m],MKS[m],MN[m]) for m in MODELS]);self.save(fig,'01_prompt_trajectories',cap)
        self.heat([(self.qstrict,'macro_f1','All records'),(subset(self.q,parser='strict',scope='gold_nonempty'),'macro_f1','Nonempty gold')],'condition',P,P,'02  |  Strict extraction quality: the same prompt grid','Primary-field macro F1. Rows remain dataset-specific; missing values are not imputed.','02_strict_quality_matrix')

    def parser_dumbbell(self):
        cap='Strict schema-gated F1 versus V4 content-only F1 at P1 and P6. Connectors compare the same dataset/model/prompt; no parser pooling.'
        fig,axs=setup(2,3,'03  |  Formatting failure versus recoverable content',cap,(23,15))
        for j,p in enumerate(['P1','P6']):
            for i,m in enumerate(MODELS):
                ax=axs[j,i];a=onemodel(subset(self.qstrict,condition=p),m);b=onemodel(subset(self.qv4,condition=p),m);frame(ax,axis='x',stripe=True)
                for y,(x,z) in enumerate(zip(a.macro_f1,b.macro_f1)):
                    if not(np.isfinite(x) and np.isfinite(z)):continue
                    ax.plot([x,z],[y,y],color=POS if z>=x else NEG,lw=4,alpha=.78,zorder=3);mark(ax,x,y,NEG,'o',s=85);mark(ax,z,y,POS,'D',s=90);box(ax,1.06,y,signed(z-x),fs=13)
                ysets(ax,i==0);ax.set(xlim=(-.04,1.16),xticks=[0,.25,.5,.75,1],title=f'{MN[m]} · {p}',xlabel='Macro F1' if j==1 else None)
                ax.axvline(1.0,c=INK,lw=.6,ls=':')
        handles=[handle(NEG,'o','Strict'),handle(POS,'D','V4 content'),Patch(fc=WHITE,ec=RED,label='ΔF1 (V4 − strict)')];fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,-.035),ncol=3,fontsize=15)
        self.save(fig,'03_strict_vs_content_dumbbells',cap)

    def finer(self):
        cap='FiNER-139, V4 content scores. Empty-gold records can raise record-level macro F1 without implying successful entity extraction.'
        fig,axs=setup(3,3,'04  |  FiNER-139: separating recognition from empty-record credit',cap,(22,14.4))
        for i,m in enumerate(MODELS):
            a=subset(self.qv4,setting='FiNER-139',model=m).set_index('condition').reindex(P);b=subset(self.q,setting='FiNER-139',model=m,scope='gold_nonempty',parser='v4').set_index('condition').reindex(P)
            for j,(z,t,c) in enumerate([(a.macro_f1,'All-record macro F1',POS),(b.macro_f1,'Nonempty-gold macro F1',YELLOW),(a.micro_f1,'Pooled item micro F1',BLUE)]):
                ax=axs[j,i]
                for x,v in enumerate(z):gradbar(ax,x,v,c)
                ax.set(xlim=(-.6,5.6),ylim=(0,1.18),xticks=range(6),xticklabels=P,yticks=[0,.25,.5,.75,1]);frame(ax)
                if i==0:ax.set_ylabel(t)
                if j==0:
                    ax.set_title(MN[m]);rate=a.empty_gold_rate.dropna();box(ax,.98,.91,'Gold empty: '+pct(rate.iloc[0]) if len(rate) else 'Gold empty: —',ha='right',transform=ax.transAxes,fs=14)
        self.save(fig,'04_finer_empty_gold_gradient_bars',cap)
        self.heat([(self.qstrict,'schema_valid_rate','')],'condition',P,P,'05  |  Structural validity across prompt levels','Fraction of schema-valid logical outputs.','05_schema_validity')

    def precision_recall(self):
        cap='V4 content pooled-item precision and recall at each prompt (P1–P6). Grey curves: harmonic-F1 isolines; no averaging across prompts.'
        fig,axs=setup(3,4,'06  |  Extraction trade-offs in precision–recall space',cap,(23,15))
        colors=VIR(np.linspace(.08,.92,6))
        for ax,s in zip(axs.ravel(),SETS):
            xx=np.linspace(.01,1,300)
            for f in [.25,.5,.75]:
                denom=2*xx-f;yy=np.divide(f*xx,denom,out=np.full_like(xx,np.nan),where=denom>0);yy[(yy>1)|(yy<0)]=np.nan;ax.plot(xx,yy,c=INK,alpha=.2,ls=':',lw=1.3)
            for m in MODELS:
                z=subset(self.qv4,setting=s,model=m).set_index('condition').reindex(P);x=z.micro_recall.to_numpy(float);y=z.micro_precision.to_numpy(float);ax.plot(x,y,c=MC[m],lw=1.8,alpha=.62,zorder=2)
                for j,(u,v) in enumerate(zip(x,y)):
                    if np.isfinite(u) and np.isfinite(v):mark(ax,u,v,colors[j],MKS[m],s=104)
            ax.set(xlim=(-.035,1.035),ylim=(-.035,1.035),title=SHORT[s],xticks=[0,.5,1],yticks=[0,.5,1],xlabel='Recall',ylabel='Precision');frame(ax,axis='both')
        h=[Line2D([],[],c=INK,marker=MKS[m],mfc=PANEL,mec=INK,ls='',ms=9,label=MN[m]) for m in MODELS]+[Patch(fc=colors[j],ec=INK,label=p) for j,p in enumerate(P)]
        axs.ravel()[-1].axis('off');axs.ravel()[-1].legend(handles=h,loc='center',ncol=2,fontsize=14,frameon=True,labelspacing=1.25,borderpad=.9)
        self.save(fig,'06_precision_recall_trajectories',cap)

    def effects(self):
        cap='Strict macro-F1 difference (target minus source), matched records, 95% document-cluster bootstrap intervals where estimable. Boxes: point estimate.'
        x=subset(self.e,parser='strict',scope='all',block='main');fig,axs=setup(5,3,'07  |  Paired effects of each adjacent prompt transition',cap,(22.5,26.5));mx=x[['mean_delta','ci_lo','ci_hi']].abs().max().max();lim=max(.15,min(1.,float(mx)*1.07)) if np.isfinite(mx) else .5
        for j,tr in enumerate(T):
            for i,m in enumerate(MODELS):
                ax=axs[j,i];g=onemodel(subset(x,transition=tr),m);frame(ax,axis='x',stripe=True);ax.axvline(0,c=INK,ls='--',lw=1.35)
                for y,r in enumerate(g.itertuples()):
                    d=r.mean_delta
                    if not np.isfinite(d):continue
                    c=POS if d>=0 else NEG
                    if np.isfinite(r.ci_lo) and np.isfinite(r.ci_hi):ax.plot([r.ci_lo,r.ci_hi],[y,y],color=c,lw=3,solid_capstyle='round')
                    mark(ax,d,y,c,'o',s=70);box(ax,lim*1.16,y,signed(d),fs=12)
                ysets(ax,i==0);ax.set(xlim=(-lim*1.07,lim*1.34),xticks=[-lim,0,lim],xticklabels=[f'{-lim:.2f}','0',f'{lim:.2f}'],title=f'{MN[m]} · {tr.replace("->"," → ")}',xlabel='ΔF1' if j==4 else None)
        self.save(fig,'07_adjacent_transition_confidence_forest',cap)
        x=subset(self.e,parser='strict',scope='all',block='ablation');lim=max(.1,min(1.,float(x.mean_delta.abs().max())*1.05)) if x.mean_delta.notna().any() else .5
        self.heat([(x,'mean_delta','')],'transition',ABL,[a.replace('->','→') for a in ABL],'08  |  Prompt-component ablations','Matched ablation subset, strict F1 change (A − paired P). White cells with dash: unavailable.', '08_ablation_effect_matrix',-lim,lim,True)

    def parser_sensitivity(self):
        z=subset(self.q,scope='all').pivot(index=['setting','model','condition'],columns='parser',values='macro_f1').reset_index();z['adapt']=z.v4-z.v3;z['prefix_delta']=z['prefix']-z.v4;a=z[['adapt','prefix_delta']].abs().max().max();lim=max(.10,min(1.,float(a)*1.04)) if np.isfinite(a) else .5
        self.heat([(z,'adapt','Complete adapter: V4 − V3'),(z,'prefix_delta','Incomplete prefix − V4')],'condition',P,P,'09  |  Parser sensitivity and truncation diagnostics','Content-scoring sensitivity, not a change to strict schema decisions. Prefix results are diagnostic only.','09_parser_sensitivity',-lim,lim,True)

    def correlations(self):
        self.heat([(self.c0,'rho','')],'metric',DETS,[DL[a] for a in DETS],'10  |  Sensitivity versus absolute quality change','Spearman ρ on jointly schema-valid, comparable adjacent pairs. “act.” = normalization over active fields.','10_drift_correlations',-1,1,True)
        cap='Spearman ρ with |ΔF1| on the same valid-pair support. Left/right endpoint markers: all-field and active-field normalization.'
        fig,axs=setup(2,3,'11  |  Does active-field normalization matter?',cap,(23,15))
        for j,(a,b,title) in enumerate([('mpnet','mpnet_active','Semantic MPNet'),('token_jaccard','token_jaccard_active','Lexical token Jaccard')]):
            for i,m in enumerate(MODELS):
                ax=axs[j,i];x=onemodel(subset(self.c0,metric=a),m).rho;y=onemodel(subset(self.c0,metric=b),m).rho;frame(ax,axis='x',stripe=True);ax.axvline(0,c=INK,ls=':',lw=1.2)
                for k,(u,v) in enumerate(zip(x,y)):
                    if not(np.isfinite(u) and np.isfinite(v)):continue
                    ax.plot([u,v],[k,k],lw=4,c=POS if v>=u else NEG,alpha=.8);mark(ax,u,k,BLUE,'o');mark(ax,v,k,YELLOW,'D');box(ax,1.12,k,signed(v-u),fs=13)
                ysets(ax,i==0);ax.set(xlim=(-1.05,1.34),xticks=[-1,-.5,0,.5,1],xlabel='Spearman ρ' if j==1 else None,title=f'{MN[m]}\n{title}')
        fig.legend(handles=[handle(BLUE,'o','All fields'),handle(YELLOW,'D','Active fields'),Patch(fc=WHITE,ec=RED,label='Δρ (active − all)')],loc='lower center',bbox_to_anchor=(.5,-.035),ncol=3,fontsize=14)
        self.save(fig,'11_active_normalization_dumbbell',cap)

    def detector_heat(self):
        for i,event in enumerate(['drop','change'],12):
            z=subset(self.d0,event=event);definition='F1 loss ≥ 0.10' if event=='drop' else '|ΔF1| ≥ 0.10'
            self.heat([(z,'auroc','AUROC'),(z,'ap','Average precision')],'metric',FOCUS,[DL[a] for a in FOCUS],f'{i:02d}  |  Detecting {definition}','Common valid-pair support; class-degenerate combinations are undefined. AP is not interchangeable with AUROC.',f'{i:02d}_detector_{event}_matrix')

    def threshold_curves(self):
        cap='Each line uses the same dataset settings across all plotted detectors and thresholds within that model/event. Setting-macro AUROC; descriptive, not pooled pairs.'
        fig,axs=setup(2,3,'14  |  Sensitivity to the magnitude of the quality event',cap,(22,10.5));names=['mpnet_active','token_jaccard_active','mpnet','posix','fusion'];cs=[POS,YELLOW,BLUE,NEG,'#598F39'];marks=['o','s','D','^','v'];taus=[.05,.10,.20]
        for j,event in enumerate(['drop','change']):
            for i,m in enumerate(MODELS):
                ax=axs[j,i];z=subset(self.d,support='valid',transition='ALL',model=m,event=event,metric=names);z=z[z.cutoff.isin(taus)];wide=z.pivot(index='setting',columns=['metric','cutoff'],values='auroc').reindex(columns=pd.MultiIndex.from_product([names,taus]));ok=wide[np.isfinite(wide).all(axis=1)]
                if len(ok):
                    for d,c,mk in zip(names,cs,marks):
                        y=ok[d].mean().reindex(taus);ax.plot(taus,y,color=c,lw=3,marker=mk,ms=9,mec=INK,mew=.8)
                else:ax.text(.5,.5,'No complete matched cohort',transform=ax.transAxes,ha='center',va='center',fontsize=16)
                ax.set(xlim=(.04,.21),ylim=(0,1.02),xticks=taus,xticklabels=['0.05','0.10','0.20'],title=f'{MN[m]} · {event}',xlabel='Quality-change threshold',ylabel='AUROC' if i==0 else None);ax.axhline(.5,c=INK,ls=':',alpha=.4);frame(ax);box(ax,.98,.94,f'{len(ok)} settings',transform=ax.transAxes,ha='right',fs=13)
        fig.legend(handles=[handle(c,k,DL[m]) for m,c,k in zip(names,cs,marks)],fontsize=15,loc='lower center',bbox_to_anchor=(.5,-.04),ncol=5)
        self.save(fig,'14_detection_threshold_robustness',cap)

    def forests(self):
        for i,event in enumerate(['drop','change'],15):
            cap='Paired difference (active MPNet − active token-Jaccard); 95% cluster-bootstrap intervals. Diamond = Holm-adjusted p < 0.05; circle = other/undefined.'
            z=subset(self.t,support='valid',transition='ALL',cutoff=.1,event=event,detector='mpnet_active',baseline='token_jaccard_active');fig,axs=setup(2,3,f'{i:02d}  |  Semantic versus lexical sensitivity: {event}',cap,(23,15));mx=z[['delta','ci_lo','ci_hi']].abs().max().max();lim=max(.12,min(1.,float(mx)*1.06)) if np.isfinite(mx) else .5
            for j,metric in enumerate(['auroc','ap']):
                for k,m in enumerate(MODELS):
                    ax=axs[j,k];g=onemodel(subset(z,measure=metric),m);frame(ax,axis='x',stripe=True);ax.axvline(0,c=INK,ls='--',lw=1.5)
                    for y,r in enumerate(g.itertuples()):
                        if not np.isfinite(r.delta):continue
                        c=POS if r.delta>=0 else NEG
                        if np.isfinite(r.ci_lo) and np.isfinite(r.ci_hi):ax.plot([r.ci_lo,r.ci_hi],[y,y],c=c,lw=3,solid_capstyle='round',zorder=3)
                        mark(ax,r.delta,y,c,'D' if np.isfinite(r.p_holm) and r.p_holm<.05 else 'o',s=95);box(ax,lim*1.17,y,signed(r.delta),fs=13)
                    ysets(ax,k==0);ax.set(xlim=(-lim*1.07,lim*1.36),xticks=[-lim,0,lim],xticklabels=[f'{-lim:.2f}','0',f'{lim:.2f}'],title=f'{MN[m]} · {metric.upper()}',xlabel='Paired metric difference' if j==1 else None)
            self.save(fig,f'{i:02d}_active_psi_vs_active_token_{event}',cap)

    def review_curves(self):
        cap='Held-out-family calibration. Horizontal axis is observed review share, not the nominal budget. Each point: target 10%, 20%, or 30%. Equal-family means.'
        fig,axs=setup(2,3,'17  |  Operational review frontier: workload versus loss recovery',cap,(23,12))
        for j,(scope,lines) in enumerate([('all',PC),('valid_pairs',VALID)]):
            h=subset(self.macro,mode='heldout_family',event='drop',scope=scope);mx=h.review_rate.max();
            if j==0:mx=max(mx,subset(self.macro,mode='unbudgeted',event='drop',scope='all',policy='schema_only_all').review_rate.max())
            lim=max(.48,min(1.,float(mx)+.06)) if np.isfinite(mx) else 1.
            for i,m in enumerate(MODELS):
                ax=axs[j,i];frame(ax,axis='both');ax.plot([0,lim],[0,lim],c=INK,ls=':',alpha=.42,lw=1.5)
                for pol,met,label,c,mk in lines:
                    z=subset(h,model=m,policy=pol,metric=met).sort_values('budget');x=z.review_rate.to_numpy(float);y=z.recall.to_numpy(float)
                    if len(z):ax.plot(x,y,c=c,marker=mk,mec=INK,mew=.9,ms=9,lw=3,alpha=.9);ax.fill_between(x,0,y,alpha=.045,color=c)
                if j==0:
                    k=subset(self.macro,model=m,mode='unbudgeted',event='drop',scope='all',policy='schema_only_all');
                    for r in k.itertuples():
                        if np.isfinite(r.review_rate) and np.isfinite(r.recall):mark(ax,r.review_rate,r.recall,NEG,'*',s=180);lim=max(lim,min(1,r.review_rate+.04))
                ax.set(xlim=(0,lim),ylim=(0,1.04),xlabel='Observed fraction reviewed',ylabel='Loss recall' if i==0 else None,title=f'{MN[m]}\n'+('All transitions' if j==0 else 'Comparable valid pairs'));ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1))
        handles=[handle(c,mk,label) for _,_,label,c,mk in PC+VALID]+[Line2D([],[],marker='*',c=NEG,ls='',ms=13,label='All schema alerts')];fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,-.065),ncol=5,fontsize=14)
        self.save(fig,'17_heldout_review_frontiers',cap)
        cap='Valid-pair-only review, fixed 10/20/30% target. The same detector is shown under two calibration procedures and exact test rank-budget; no test labels select items.'
        fig,axs=setup(2,3,'18  |  Calibration transfer and the active-detector budget',cap,(23,11.8));styles=[('heldout_family','Held-out family',POS,'o'),('local_cal','Local calibration',BLUE,'s'),('rank_budget','Rank budget',YELLOW,'D')]
        for j,met in enumerate(['mpnet_active','token_jaccard_active']):
            for i,m in enumerate(MODELS):
                ax=axs[j,i];z=subset(self.macro,event='drop',scope='valid_pairs',policy='valid_only',model=m,metric=met);mx=z.review_rate.max();lim=max(.45,min(1.,float(mx)+.08)) if np.isfinite(mx) else 1.
                for mode,label,c,mk in styles:
                    a=subset(z,mode=mode).sort_values('budget');ax.plot(a.review_rate,a.recall,c=c,marker=mk,mec=INK,ms=10,lw=3)
                ax.plot([0,lim],[0,lim],c=INK,ls=':',alpha=.4);ax.set(xlim=(0,lim),ylim=(0,1.04),xlabel='Observed review fraction',ylabel='Loss recall' if i==0 else None,title=f'{MN[m]}\n{DL[met]}');ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1));frame(ax,axis='both')
        fig.legend(handles=[handle(c,k,label) for _,label,c,k in styles],fontsize=15,loc='lower center',bbox_to_anchor=(.5,-.04),ncol=3)
        self.save(fig,'18_calibration_transfer_trajectories',cap)

    def budget_drift(self):
        cap='Held-out 20% calibration target, all transitions. Horizontal connectors from target to observed schema + PSI workload. Other markers: separate policies.'
        fig,axs=setup(1,3,'19  |  Where the nominal review budget drifts',cap,(23,9.3));style=[('schema_only','schema',NEG,'^','Schema only'),('schema_plus_semantic','token_jaccard_active',YELLOW,'s','Schema + token'),('schema_plus_semantic','mpnet_active',POS,'o','Schema + PSI')];maxv=self.h20.review_rate.max();lim=max(.45,min(1,float(maxv)+.05)) if np.isfinite(maxv) else 1.
        for i,m in enumerate(MODELS):
            ax=axs[0,i];frame(ax,axis='x',stripe=True);ax.axvline(.2,c=INK,ls='--',lw=2)
            for po,me,c,mk,label in style:
                a=onemodel(subset(self.h20,policy=po,metric=me),m).review_rate
                for y,v in enumerate(a):
                    if not np.isfinite(v):continue
                    dy={'schema':-.19,'token_jaccard_active':0,'mpnet_active':.19}[me]
                    if me=='mpnet_active':ax.plot([.2,v],[y+dy,y+dy],c=c,lw=3,alpha=.8);box(ax,lim*1.11,y,pct(v),fs=13)
                    mark(ax,v,y+dy,c,mk,s=82)
            ysets(ax,i==0);ax.set(xlim=(0,lim*1.24),title=MN[m],xlabel='Observed share reviewed');ax.xaxis.set_major_formatter(PercentFormatter(1))
        fig.legend(handles=[handle(c,k,l) for _,_,c,k,l in style],loc='lower center',bbox_to_anchor=(.5,-.04),ncol=3,fontsize=15)
        self.save(fig,'19_budget_drift_bullet_chart',cap)

    def recovery(self):
        cap='Held-out 20% target, schema + active MPNet, all adjacent transitions. Bars divide actual quality-loss events, not all reviews; right box is total loss recall.'
        fig,axs=setup(1,3,'20  |  Anatomy of a recovered (or missed) loss',cap,(23,9.6));parts=[('schema',NEG,'Caught: schema alert'),('semantic',POS,'Caught: semantic signal'),('other',YELLOW,'Caught: other'),('missed','#D7D1B6','Missed')]
        for i,m in enumerate(MODELS):
            ax=axs[0,i];g=onemodel(subset(self.h20,policy='schema_plus_semantic',metric='mpnet_active'),m);frame(ax,axis='x',stripe=True)
            for y,r in enumerate(g.itertuples()):
                if not np.isfinite(r.positive) or r.positive<=0:box(ax,.50,y,'No losses',fs=12);continue
                raw=[r.caught_schema,r.caught_semantic,max(0,r.caught-r.caught_schema-r.caught_semantic),r.missed];z=np.array(raw,float)/float(r.positive)
                require(abs(z.sum()-1)<1e-6,f'Inconsistent catch accounting: {m}/{r.Index}')
                left=0.
                for j,(a,(_,c,label)) in enumerate(zip(z,parts)):
                    if a>0:
                        ax.barh(y,a,left=left,height=.63,color=c,edgecolor=INK,lw=.9,alpha=.9,zorder=3)
                        if a>=.19:box(ax,left+a/2,y,pct(a),fs=11)
                        left+=a
                box(ax,1.12,y,pct(r.recall),fs=14)
            ysets(ax,i==0);ax.set(xlim=(0,1.25),xticks=[0,.25,.5,.75,1],title=MN[m],xlabel='Share of actual losses');ax.xaxis.set_major_formatter(PercentFormatter(1))
        fig.legend(handles=[Patch(fc=c,ec=INK,label=l) for _,c,l in parts],loc='lower center',bbox_to_anchor=(.5,-.04),ncol=4,fontsize=15)
        self.save(fig,'20_loss_recovery_composition',cap)

    def incremental(self):
        cap='Schema + active PSI minus schema + active token-Jaccard under the same held-out 20% target. Differences in actual workload are retained.'
        fig,axs=setup(2,3,'21  |  Incremental semantic value versus lexical ranking',cap,(23,14.4));a=subset(self.h20,policy='schema_plus_semantic',metric='mpnet_active');b=subset(self.h20,policy='schema_plus_semantic',metric='token_jaccard_active');z=a.merge(b,on=['setting','model'],suffixes=('_psi','_token'),validate='one_to_one');z['recall_delta']=z.recall_psi-z.recall_token;z['work_delta']=z.review_rate_psi-z.review_rate_token
        for j,(col,title) in enumerate([('recall_delta','Δ loss recall'),('work_delta','Δ workload')]):
            mx=z[col].abs().max();lim=max(.08,min(1.,float(mx)*1.05)) if np.isfinite(mx) else .5
            for i,m in enumerate(MODELS):
                ax=axs[j,i];frame(ax,axis='x',stripe=True);ax.axvline(0,c=INK,ls='--',lw=1.5);g=onemodel(z,m)[col]
                for y,v in enumerate(g):
                    if not np.isfinite(v):continue
                    c=POS if (v>=0 if j==0 else v<=0) else NEG;ax.plot([0,v],[y,y],c=c,lw=4,alpha=.84);mark(ax,v,y,c,'o',s=90);box(ax,lim*1.17,y,f'{100*v:+.1f} pp',fs=13)
                ysets(ax,i==0);ax.set(xlim=(-lim*1.05,lim*1.39),xticks=[-lim,0,lim],xticklabels=[f'{-lim*100:.0f}', '0',f'{lim*100:.0f}'],title=f'{MN[m]} · {title}',xlabel='Percentage-point difference' if j==1 else None)
        self.save(fig,'21_incremental_semantic_value_lollipops',cap)

    def transition_review(self):
        cap='Same held-out 20% schema + active PSI decisions, stratified by adjacent prompt step. No transition-specific threshold is fitted.'
        fig,axs=setup(3,4,'22  |  Which prompt transitions are recoverable?',cap,(23,14));z=subset(self.rt,mode='heldout_family',budget=.2,scope='all',policy='schema_plus_semantic',metric='mpnet_active')
        for ax,s in zip(axs.ravel(),SETS):
            for m in MODELS:
                x=subset(z,setting=s,model=m).set_index('transition').reindex(T);ax.plot(range(5),x.recall,color=MC[m],marker=MKS[m],ms=8,lw=3,mec=INK,mew=.8)
            ax.set(xlim=(-.25,4.25),ylim=(-.035,1.04),xticks=range(5),xticklabels=[tr.replace('P','').replace('->','→') for tr in T],title=SHORT[s],yticks=[0,.25,.5,.75,1]);ax.yaxis.set_major_formatter(PercentFormatter(1));frame(ax)
        legend_panel(axs.ravel()[-1],[handle(MC[m],MKS[m],MN[m]) for m in MODELS]);self.save(fig,'22_transition_specific_loss_recall',cap)

    def agreement(self):
        if self.ag is None:print('[SKIP] Encoder agreement source absent',flush=True);return
        z=self.ag.copy();z['pair']=z.apply(lambda r:' / '.join(sorted([str(r.a),str(r.b)])),axis=1);pairs=['clip / mpnet','mpnet / specter','clip / specter'];cs=[BLUE,POS,YELLOW];mks=['o','D','s'];units=['transition','document','field_rank_ever_active'];titles=['Adjacent transitions','Document level','Ever-active field ranks']
        cap='Spearman rank correlations for encoder pairs on the original audited support. Missing/constant rankings are undefined.'
        fig,axs=setup(3,3,'23  |  Encoder agreement across three evaluation granularities',cap,(23,20))
        for j,(unit,title) in enumerate(zip(units,titles)):
            for i,m in enumerate(MODELS):
                ax=axs[j,i];frame(ax,axis='x',stripe=True);ax.axvline(0,c=INK,ls=':',lw=1.1)
                for k,(p,c,mk) in enumerate(zip(pairs,cs,mks)):
                    a=onemodel(subset(z,unit=unit,pair=p),m).rho
                    for y,v in enumerate(a):
                        if np.isfinite(v):mark(ax,v,y+(k-1)*.22,c,mk,s=65)
                ysets(ax,i==0);ax.set(xlim=(-1.04,1.04),xticks=[-1,-.5,0,.5,1],xlabel='Spearman ρ' if j==2 else None,title=f'{MN[m]}\n{title}')
        fig.legend(handles=[handle(c,k,p.title()) for p,c,k in zip(pairs,cs,mks)],fontsize=15,loc='lower center',bbox_to_anchor=(.5,-.03),ncol=3)
        self.save(fig,'23_encoder_agreement_dotplot',cap)

    def run(self):
        self.profiles();self.parser_dumbbell();self.finer();self.precision_recall();self.effects();self.parser_sensitivity();self.correlations();self.detector_heat();self.threshold_curves();self.forests();self.review_curves();self.budget_drift();self.recovery();self.incremental();self.transition_review();self.agreement();self.heat([(self.qv4,'micro_f1','Pooled micro F1'),(subset(self.q,parser='v4',scope='gold_nonempty'),'macro_f1','Nonempty-gold macro F1')],'condition',P,P,'24  |  Validated content scores without empty-record ambiguity','V4 content only, distinct from strict quality. All six prompt levels reported separately.','24_content_quality_matrix')
        require(all(sha(Path(p))==h for p,h in self.inputs.items()),'Source statistics changed during rendering')
        (self.out/'FIGURE_MANIFEST.json').write_text(json.dumps({'version':'final-figures-1.0','source':str(self.src),'figures':self.manifest,'source_sha256':self.inputs,'new_generations':0,'new_likelihoods':0,'new_bootstraps':0},indent=2,ensure_ascii=False)+'\n')
        print(f'[PASS] {len(self.manifest)} figures x PNG/PDF',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='/home/tahiti/PromptStressLab');p.add_argument('--run');p.add_argument('--stats');p.add_argument('--out');p.add_argument('--dpi',type=int,default=200);a=p.parse_args();require(80<=a.dpi<=400,'DPI must be 80..400');root=Path(a.root).resolve();run=Path(a.run).resolve() if a.run else root/'EXTENDED_V2/RQ_RUN_1_RECOVERED';src=Path(a.stats).resolve() if a.stats else run/'FINAL_POSTHOC/STATS';old=run/'STATS';out=Path(a.out).resolve() if a.out else root/'FIGURES_FINAL';require(out!=src and src not in out.parents and out!=root and out!=run and out not in src.parents and out!=old and old not in out.parents and out not in old.parents,'Unsafe output path overlaps statistics/project root');require(src.is_dir(),f'Missing FINAL_POSTHOC/STATS: {src}');require(not out.exists() or out.is_dir(),'Output exists and is not a directory');stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f');stage=out.with_name(out.name+'.working-'+stamp);stage.mkdir(parents=True,exist_ok=False)
    try:
        Renderer(src,old,stage,a.dpi).run()
        backup=None
        if out.exists():backup=out.with_name(out.name+'_backup_'+stamp);out.rename(backup);print('[BACKUP]',backup,flush=True)
        try:stage.rename(out)
        except Exception:
            if backup is not None and not out.exists():backup.rename(out)
            raise
    except Exception:
        print('[FAILED] Partial render retained at',stage,flush=True);raise
    print('[DONE]',out,flush=True)

if __name__=='__main__':main()
