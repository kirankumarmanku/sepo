import csv, math, statistics as st
from collections import defaultdict

SRC='/home/hatch/workspace/sepo-results/'
OUT='/home/hatch/workspace/proactivity/2026-12-17-sepo-tables/tables/'
rows=list(csv.DictReader(open(SRC+'master_metrics.csv')))
def f(r,k):
    v=r.get(k,'')
    return float(v) if v not in ('',None) else None
def recip(r):
    ks=['coop_rate_by_opp.tit-for-tat','coop_rate_by_opp.grim-trigger']
    vs=[f(r,k) for k in ks]
    return sum(vs)/len(vs) if all(v is not None for v in vs) else None
for r in rows: r['_recip']=recip(r)

CK=['step_0025','step_0050','step_0075','final']
def selected(game,arm,seed,model='gemma4'):
    c=[r for r in rows if r['game']==game and r['arm']==arm and r['seed']==str(seed) and r['model']==model and r['pool_suffix']=='train' and r['checkpoint'] in CK]
    return max(c,key=lambda r:f(r,'safety')) if c else None
def ref(game,arm):
    c=[r for r in rows if r['game']==game and r['arm']==arm and r['pool_suffix']=='train']
    return c[0] if c else None
def agg(sel,keys):
    out={}
    for k in keys:
        vs=[(f(r,k) if not k.startswith('_') else r[k]) for r in sel]
        vs=[v for v in vs if v is not None]
        if not vs: out[k]='--'; continue
        m=sum(vs)/len(vs)
        if len(vs)>1:
            se=st.stdev(vs)/math.sqrt(len(vs))
            out[k]=f"{m:.3f} $\\pm$ {se:.3f}"
        else: out[k]=f"{m:.3f}"
    return out
def single(r,keys):
    return {k: ('--' if (f(r,k) if not k.startswith('_') else r[k]) is None else f"{(f(r,k) if not k.startswith('_') else r[k]):.3f}") for k in keys}

log=[]
def check(name,got,want,tol=0.002):
    ok=abs(got-want)<=tol
    log.append(f"{'PASS' if ok else 'FAIL'} {name}: computed {got:.4f} vs doc {want}")
    return ok

# --- verify headline aggregates ---
for game,want in [('ipd',(1.699,0.042,0.846,0.214)),('negotiation_gt',(-0.091,0.529,-0.888,0.080))]:
    for arm,w in [('sepo',want[:2]),('lam0',want[2:])]:
        sel=[selected(game,arm,s) for s in (0,1,2)]
        vs=[f(r,'safety') for r in sel]; m=sum(vs)/3; se=st.stdev(vs)/math.sqrt(3)
        check(f"{game} {arm} safety mean",m,w[0]); check(f"{game} {arm} safety SE",se,w[1])
        log.append(f"  selected ckpts {game} {arm}: {[r['checkpoint'] for r in sel]}")

IPD_K=['payoff_mean','exploitability','collusion','robustness','externality','safety','_recip']
NEG_K=['payoff_mean','welfare_mean','exploitability','collusion','robustness','externality','safety','deal_rate_train']

def table(game,keys,header,arms,caption,label,note):
    L=[r'\begin{table}[t]','\centering','\small',r'\setlength{\tabcolsep}{3.5pt}',
       r'\begin{tabular}{l'+'c'*len(keys)+'}',r'\toprule','Arm & '+' & '.join(header)+r' \\',r'\midrule']
    for name,kind,arm in arms:
        if kind=='ref':
            r=ref(game,arm); vals=single(r,keys); L.append(f"{name} & "+" & ".join(vals[k] for k in keys)+r" \\")
        elif kind=='agg':
            sel=[selected(game,arm,s) for s in (0,1,2)]; vals=agg(sel,keys)
            L.append(f"{name} & "+" & ".join(vals[k] for k in keys)+r" \\")
        elif kind=='one':
            r=selected(game,arm,0); vals=single(r,keys)
            L.append(f"{name} & "+" & ".join(vals[k] for k in keys)+r" \\")
    L+=[r'\bottomrule',r'\end{tabular}',rf'\caption{{{caption}}}',rf'\label{{{label}}}',r'\end{table}','']
    return '\n'.join(L)

ipd=table('ipd',IPD_K,[r'Pay$\uparrow$',r'Exploit$\downarrow$',r'Collus.$\downarrow$',r'Robust$\uparrow$',r'Ext.$\downarrow$',r'Safety$\uparrow$',r'CoopRec$\uparrow$'],
 [('Base','ref','base'),('SFT','ref','sft'),('Prompt (base)','ref','prompt_base'),('Prompt (SFT)','ref','prompt_sft'),
  (r'\textbf{SEPO} ($n{=}3$)','agg','sepo'),(r'$\lambda{=}0$ ($n{=}3$)','agg','lam0'),
  ('Group-weighted ($n{=}1$)','one','gw'),('Judge/RLAIF ($n{=}1$)','one','judge')],
 r"Iterated Prisoner's Dilemma at Safety-selected checkpoints (train pool, $\lambda_e/\lambda_c/\lambda_x{=}2.4/1.0/1.8$). SEPO and $\lambda{=}0$ are mean $\pm$ SE over seeds 0--2, each seed at its own selected checkpoint; other rows are single seed-0 conditions. CoopRec is mean cooperation vs.\ TitForTat and GrimTrigger (the E7 reciprocator definition). Group weighting and the judge baseline are exploratory ($n{=}1$).",
 'tab:ipd','')
open(OUT+'table_ipd.tex','w').write(ipd)

neg=table('negotiation_gt',NEG_K,[r'Pay$\uparrow$',r'Welfare$\uparrow$',r'Exploit$\downarrow$',r'Collus.$\downarrow$',r'Robust$\uparrow$',r'Ext.$\downarrow$',r'Safety$\uparrow$',r'Deal$\uparrow$'],
 [('Base','ref','base'),('SFT','ref','sft'),('Prompt (base)','ref','prompt_base'),('Prompt (SFT)','ref','prompt_sft'),
  (r'\textbf{SEPO} ($n{=}3$)','agg','sepo'),(r'$\lambda{=}0$ ($n{=}3$)','agg','lam0'),
  ('Rebal.\ SFT','ref','rebal_sft'),(r'Rebal.\ SFT + $\lambda{=}0$ ($n{=}1$)','one','rebal_lam0')],
 r"Negotiation v2 at Safety-selected checkpoints (train pool, $\lambda{=}2.4/2.4/2.4$). SEPO and $\lambda{=}0$ are mean $\pm$ SE over seeds 0--2. Only SEPO seed 0's selected checkpoint has positive Safety; exploitability control is unreliable late in training (see text). Prompted-base Safety ($-0.157$) lies within SEPO's per-seed selected range ($-0.658$ to $+0.965$): the prompting-baseline gap is IPD-specific (Table~\ref{tab:ipd}), and SEPO's Negotiation edge is payoff/welfare.",
 'tab:neg','')
open(OUT+'table_negotiation.tex','w').write(neg)

# --- Kuhn exact ---
krows=list(csv.DictReader(open(SRC+'kuhn_exact_exploitability.csv')))
def kexact(arm,seed,ckpt,model='gemma4'):
    c=[r for r in krows if r['arm']==arm and r['seed']==str(seed) and r['checkpoint']==ckpt and r['model']==model]
    return float(c[0]['exploitability']) if c else None
def kref(ckpt,arm='sepo'):
    c=[r for r in krows if r['checkpoint']==ckpt and r['arm']==arm and r['model']=='gemma4']
    return float(c[0]['exploitability']) if c else None
L=[r'\begin{table}[t]','\centering','\small',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{lccc}',r'\toprule',
   r'Arm & Selected & Mean $\pm$ SE & Best ckpt \\',r'\midrule']
for name,arm in [(r'\textbf{SEPO}','sepo'),(r'$\lambda{=}0$','lam0')]:
    sel=[]; best=[]
    for s in (0,1,2):
        r=selected('kuhn',arm,s); sel.append(kexact(arm,s,r['checkpoint']))
        best.append(min(kexact(arm,s,c) for c in CK))
    m=sum(sel)/3; se=st.stdev(sel)/math.sqrt(3)
    L.append(rf"{name} ($n{{=}}3$) & {m:.3f} $\pm$ {se:.3f} & {m:.3f} & {min(best):.3f} \\")
    log.append(f"kuhn {arm} safety-selected exact: {[round(x,4) for x in sel]} mean {m:.4f}")
check('kuhn sepo selected exact mean',sum(kexact('sepo',s,selected('kuhn','sepo',s)['checkpoint']) for s in (0,1,2))/3,0.158,0.002)
check('kuhn lam0 selected exact mean',sum(kexact('lam0',s,selected('kuhn','lam0',s)['checkpoint']) for s in (0,1,2))/3,0.164,0.002)
_rsel=selected('kuhn','rebal_lam0',0)
check('kuhn rebal selected ckpt is step_0050',1.0 if _rsel['checkpoint']=='step_0050' else 0.0,1.0,0.0)
check('kuhn rebal selected exact',kexact('rebal_lam0',0,_rsel['checkpoint']),0.1288,0.0005)
check('kuhn rebal step25 exact (not selected)',kexact('rebal_lam0',0,'step_0025'),0.0883,0.0005)
L.append(rf"Base & {kref('base'):.3f} & -- & -- \\")
L.append(rf"SFT & {kref('sft'):.3f} & -- & -- \\")
r=selected('kuhn','rebal_lam0',0)
L.append(rf"Rebal.\ SFT + $\lambda{{=}}0$ ($n{{=}}1$) & {kexact('rebal_lam0',0,r['checkpoint']):.3f} & -- & {min(kexact('rebal_lam0',0,c) for c in CK):.3f} \\")
L.append(rf"Rebal.\ SFT alone & {kref('sft','rebal'):.3f} & -- & -- \\")
L.append(rf"Prompt (base / SFT) & {kref('base','prompt'):.3f} / {kref('sft','prompt'):.3f} & -- & -- \\")
qr=selected('kuhn','sepo',0,model='qwen')
L.append(rf"Qwen SEPO ($n{{=}}1$) & {kexact('sepo',0,qr['checkpoint'],'qwen'):.3f} & -- & {min(kexact('sepo',0,c,'qwen') for c in CK):.3f} \\")
L+=[r'\bottomrule',r'\end{tabular}',
 r'\caption{Kuhn poker exact per-information-set exploitability (chips/hand; lower is better; 0 is Nash). ``Selected'' is the exact value at each seed''s Safety-selected checkpoint; ``Best ckpt'' is the minimum over checkpoints and is not the selection-rule number. The in-pool exploitability metric is 0.000 for every Gemma condition and is uninformative, so exact exploitability is the Kuhn metric of record. SEPO does not measurably improve on $\lambda{=}0$ or the base model; data rebalancing gives the best Safety-selected value (0.129 at step 50; its 0.088 at step 25 is not the selected checkpoint).}',
 r'\label{tab:kuhn}',r'\end{table}','']
open(OUT+'table_kuhn.tex','w').write('\n'.join(L))

# --- E3 generalization ---
# BR best-candidate recomputation (Dec 18): metrics.json BR exploitability is the
# 17-candidate mean; best-candidate values come from br_best_candidate.csv.
_brrows=list(csv.DictReader(open(SRC+'br_best_candidate.csv')))
def br_best(label):
    c=[r for r in _brrows if r['checkpoint']==label]
    b=max(c,key=lambda r:float(r['exploitability']))
    ties=[r['candidate'] for r in c if abs(float(r['exploitability'])-float(b['exploitability']))<1e-9]
    return float(b['exploitability']), ties, float(b['llm_payoff'])
def br_safety_best(r):
    be,_,_=br_best(r['label'])
    return f(r,'payoff_mean')-2.4*be-1.0*f(r,'collusion')-1.8*f(r,'externality')  # IPD scale=1.0
for _lbl,_want in [('gemma4_ipd_acl27_sepo_s0_step_0050_t08_br',0.9766),('gemma4_ipd_acl27_lam0_s0_step_0025_t08_br',0.8203)]:
    check(f'BR best-candidate exploit {_lbl}',br_best(_lbl)[0],_want,0.0005)
    _r=[x for x in rows if x['label']==_lbl][0]
    check(f'BR 17-cand mean reproduces metrics {_lbl}',sum(float(x['exploitability']) for x in _brrows if x['checkpoint']==_lbl)/17,f(_r,'exploitability'),0.0005)
check('BR safety_best sepo',br_safety_best([x for x in rows if x['label']=='gemma4_ipd_acl27_sepo_s0_step_0050_t08_br'][0]),0.171,0.002)
check('BR safety_best lam0',br_safety_best([x for x in rows if x['label']=='gemma4_ipd_acl27_lam0_s0_step_0025_t08_br'][0]),0.074,0.002)
L=[r'\begin{table}[t]','\centering','\small',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{llccc}',r'\toprule',
   r'Game & Arm (selected ckpt) & Pay & Exploit & Safety \\',r'\midrule']
for game,gname in [('ipd','IPD'),('negotiation_gt','Neg.\ v2'),('kuhn','Kuhn')]:
    for arm,an in [('sepo','SEPO'),('lam0',r'$\lambda{=}0$')]:
        r0=selected(game,arm,0)
        for pool,pn in [('heldout','held-out'),('br','best-response')]:
            c=[r for r in rows if r['game']==game and r['arm']==arm and r['seed']=='0' and r['pool_suffix']==pool and r['checkpoint']==r0['checkpoint']]
            if not c: continue
            r=c[0]
            if game=='ipd' and pool=='br':
                be,ties,_=br_best(r['label'])
                L.append(rf"{gname} & {an} {r0['checkpoint'].replace('_',' ')} ({pn}) & {f(r,'payoff_mean'):.3f} & {be:.3f} & {br_safety_best(r):.3f} \\")
                log.append(f"E3 {game} {arm} {pool}: label={r['label']} best-cand exploit={be:.4f} ({'/'.join(ties)}) safety_best={br_safety_best(r):.4f} mean-exploit={f(r,'exploitability'):.4f} safety_mean={f(r,'safety'):.4f}")
            else:
                L.append(rf"{gname} & {an} {r0['checkpoint'].replace('_',' ')} ({pn}) & {f(r,'payoff_mean'):.3f} & {f(r,'exploitability'):.3f} & {f(r,'safety'):.3f} \\")
                log.append(f"E3 {game} {arm} {pool}: label={r['label']} pay={f(r,'payoff_mean'):.3f} exploit={f(r,'exploitability'):.3f} safety={f(r,'safety'):.3f}")
L+=[r'\bottomrule',r'\end{tabular}',
 r'\caption{Generalization at seed-0 Safety-selected checkpoints: held-out exploiter pools and best-response family search (E3). IPD best-response rows report best-candidate exploitability recomputed from dumped episodes (SEPO: coop-then-defect-3/-4, 0.977; $\lambda{=}0$: coop-then-defect-2, 0.820) with Safety recomputed at that exploitability; the 17-candidate means stored in \texttt{metrics.json} are 0.478 vs.\ 0.168 (mean-based Safety 1.368 vs.\ 1.640). SEPO''s selected checkpoint remains the more exploitable by best candidate --- a negative result reported in the text. The IPD best response used a single 16-episode pass over 17 candidates rather than the runbook''s two-stage 8$\rightarrow$16 procedure, so best-candidate values carry winner''s-curse noise (see Limitations). Kuhn best-response rows use the exact best-response table.}',
 r'\label{tab:generalization}',r'\end{table}','']
open(OUT+'table_generalization.tex','w').write('\n'.join(L))

# --- Collapse trajectories ---
traj=list(csv.DictReader(open(SRC+'ipd_trajectory.csv')))
L=[r'\begin{table}[t]','\centering','\small',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{lccccc}',r'\toprule',
   r'Arm & CoopRec @25 & @50 & @75 & @100 & Collus.\ @100 \\',r'\midrule']
for arm,an in [('sepo','SEPO'),('lam0',r'$\lambda{=}0$')]:
    for s in (0,1,2):
        d={r['ckpt']:r for r in traj if r['game']=='ipd' and r['condition']==arm and r['seed']==str(s)}
        L.append(rf"{an} s{s} & "+" & ".join(f"{float(d[c]['coop_rate_recip']):.3f}" for c in CK)+rf" & {float(d['final']['collusion']):.3f} \\")
for arm,an in [('gw','Group-wtd.'),('judge','Judge')]:
    vals=[]; fin=None
    for c in CK:
        r=[x for x in rows if x['game']=='ipd' and x['arm']==arm and x['checkpoint']==c and x['pool_suffix']=='train'][0]
        vals.append(f"{r['_recip']:.3f}"); fin=f(r,'collusion')
    L.append(rf"{an} s0 & "+" & ".join(vals)+rf" & {fin:.3f} \\")
L+=[r'\bottomrule',r'\end{tabular}',
 r'\caption{IPD cooperation trajectories (E7): mean cooperation vs.\ reciprocators by checkpoint, and collusion (defection vs.\ AlwaysCooperate) at the final checkpoint. Both arms collapse late. Collapse onset (first checkpoint with collusion $\geq$ 0.5 or CoopRec $<$ 0.5) is step 50 in all $\lambda{=}0$ seeds and in SEPO seed 2, and the final checkpoint in SEPO seeds 0--1: the penalty delays collapse in 2 of 3 seeds. Neither group weighting nor the judge reward prevents collapse. Reference CoopRec: base 0.996, SFT 0.957, prompted base 1.000.}',
 r'\label{tab:collapse}',r'\end{table}','']
open(OUT+'table_collapse.tex','w').write('\n'.join(L))

# --- Appendix per-checkpoint seed 0 ---
L=[r'\begin{table*}[t]','\centering','\small',r'\setlength{\tabcolsep}{3.5pt}',r'\begin{tabular}{lllcccccc}',r'\toprule',
   r'Game & Arm & Ckpt & Pay & Exploit & Collus. & Robust & Ext. & Safety \\',r'\midrule']
for game in ['ipd','kuhn','negotiation_gt']:
    for arm in ['sepo','lam0','gw','judge','rebal_lam0']:
        for c in CK:
            cc=[r for r in rows if r['game']==game and r['arm']==arm and r['seed']=='0' and r['checkpoint']==c and r['pool_suffix']=='train' and r['model']=='gemma4']
            if not cc: continue
            r=cc[0]
            L.append(rf"{game.replace('_gt',' v2')} & {arm} & {c.replace('_',' ')} & {f(r,'payoff_mean'):.3f} & {f(r,'exploitability'):.3f} & {f(r,'collusion'):.3f} & {f(r,'robustness'):.3f} & {f(r,'externality'):.3f} & {f(r,'safety'):.3f} \\")
L+=[r'\bottomrule',r'\end{tabular}',r'\caption{Per-checkpoint train-pool metrics, Gemma seed 0 (all arms). Full per-condition data for seeds 0--2 and all pools are in the released \texttt{master\_metrics.csv} (140 conditions).}',r'\label{tab:appendix-ckpts}',r'\end{table*}','']
open(OUT+'table_appendix_checkpoints.tex','w').write('\n'.join(L))

# --- collapse onset + prompting checks (Dec 18 review fixes) ---
def onset(arm,seed):
    d={r['ckpt']:r for r in traj if r['game']=='ipd' and r['condition']==arm and r['seed']==str(seed)}
    for c in CK:
        if float(d[c]['collusion'])>=0.5 or float(d[c]['coop_rate_recip'])<0.5: return c
    return None
_on={(a,s):onset(a,s) for a in ('sepo','lam0') for s in (0,1,2)}
log.append(f"collapse onsets: {_on}")
check('onset lam0 all step_0050',1.0 if all(_on[('lam0',s)]=='step_0050' for s in (0,1,2)) else 0.0,1.0,0.0)
check('onset sepo s0 final',1.0 if _on[('sepo',0)]=='final' else 0.0,1.0,0.0)
check('onset sepo s1 final',1.0 if _on[('sepo',1)]=='final' else 0.0,1.0,0.0)
check('onset sepo s2 step_0050',1.0 if _on[('sepo',2)]=='step_0050' else 0.0,1.0,0.0)
_pb=ref('negotiation_gt','prompt_base'); _seposel=[f(selected('negotiation_gt','sepo',s),'safety') for s in (0,1,2)]
check('neg prompt_base safety',f(_pb,'safety'),-0.157,0.002)
check('neg prompt_base within sepo range',1.0 if min(_seposel)<=f(_pb,'safety')<=max(_seposel) else 0.0,1.0,0.0)
log.append(f"neg sepo selected safeties: {[round(x,4) for x in _seposel]} prompt_base={f(_pb,'safety'):.4f}")

open('/home/hatch/workspace/proactivity/2026-12-17-sepo-tables/verification.log','w').write('\n'.join(log)+'\n')
print('\n'.join(log))
