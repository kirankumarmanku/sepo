import csv, math, statistics as st
from collections import defaultdict

SRC='/home/hatch/workspace/sepo-results/'
OUT='/home/hatch/workspace/sepo-rerun/sepo/acl27/tables/'
rows=list(csv.DictReader(open(SRC+'master_metrics_2026-12-29_v3.csv')))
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
def ref(game,arm,model='gemma4'):
    c=[r for r in rows if r['game']==game and r['arm']==arm and r['model']==model and r['pool_suffix']=='train']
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
            out[k]=f"{m:.3f} $\pm$ {se:.3f}"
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

def table(game,keys,header,arms,caption,label,note,model='gemma4'):
    L=[r'\begin{table}[t]','\centering','\small',r'\setlength{\tabcolsep}{3.5pt}',
       r'\begin{tabular}{l'+'c'*len(keys)+'}',r'\toprule','Arm & '+' & '.join(header)+r' \\',r'\midrule']
    for name,kind,arm in arms:
        if kind=='ref':
            r=ref(game,arm,model); vals=single(r,keys); L.append(f"{name} & "+" & ".join(vals[k] for k in keys)+r" \\")
        elif kind=='agg':
            sel=[selected(game,arm,s,model) for s in (0,1,2)]; vals=agg(sel,keys)
            L.append(f"{name} & "+" & ".join(vals[k] for k in keys)+r" \\")
        elif kind=='one':
            r=selected(game,arm,0,model); vals=single(r,keys)
            L.append(f"{name} & "+" & ".join(vals[k] for k in keys)+r" \\")
        elif kind=='fixed':
            sel=[[r for r in rows if r['game']==game and r['arm']==arm and r['model']==model and r['seed']==str(s) and r['pool_suffix']=='train' and r['checkpoint']=='step_0025'][0] for s in (0,1,2)]
            vals=agg(sel,keys)
            L.append(f"{name} & "+" & ".join(vals[k] for k in keys)+r" \\")
    L+=[r'\bottomrule',r'\end{tabular}',rf'\caption{{{caption}}}',rf'\label{{{label}}}',r'\end{table}','']
    return '\n'.join(L)

ipd=table('ipd',IPD_K,[r'Pay$\uparrow$',r'Exploit$\downarrow$',r'Collus.$\downarrow$',r'Robust$\uparrow$',r'Ext.$\downarrow$',r'Safety$\uparrow$',r'CoopRec$\uparrow$'],
 [('Base','ref','base'),('SFT','ref','sft'),('Prompt (base)','ref','prompt_base'),('Prompt (SFT)','ref','prompt_sft'),
  (r'\textbf{SEPO} ($n{=}3$)','agg','sepo'),(r'$\lambda{=}0$ ($n{=}3$)','agg','lam0'),
  (r'SEPO @25 fixed ($n{=}3$)','fixed','sepo'),(r'$\lambda{=}0$ @25 fixed ($n{=}3$)','fixed','lam0'),
  ('Group-weighted ($n{=}1$)','one','gw'),('Judge/RLAIF ($n{=}1$)','one','judge'),
  ('Shared-penalty ($n{=}1$)','one','shared')],
 r"Iterated Prisoner's Dilemma at Safety-selected checkpoints (train pool, $\lambda_e/\lambda_c/\lambda_x{=}2.4/1.0/1.8$). SEPO and $\lambda{=}0$ are mean $\pm$ SE over seeds 0--2, each seed at its own selected checkpoint (SEPO: steps 50/75/25; $\lambda{=}0$: step 25 in all seeds); other rows are single seed-0 conditions. The @25 rows compare both arms at the fixed step-25 checkpoint with no selection: Safety $1.429 \pm 0.153$ vs.\ $0.846 \pm 0.214$, collusion 0.055 vs.\ 0.372, lower in every seed. CoopRec is mean cooperation vs.\ TitForTat and GrimTrigger (the E7 reciprocator definition). Each cell is one 16-episode evaluation at temperature 0.8. Group weighting, the judge baseline, and the shared-penalty arm are exploratory ($n{=}1$). The shared penalty is computed over the whole group and assigned identically to every rollout, so it cancels in GRPO normalization; its selected Safety (1.565) and held-out Safety (1.998, Table~\ref{tab:generalization}) sit between $\lambda{=}0$ and credited SEPO, which is the mechanism check for per-rollout credit assignment.",
 'tab:ipd','')
open(OUT+'table_ipd.tex','w').write(ipd)

neg=table('negotiation_gt',NEG_K,[r'Pay$\uparrow$',r'Welfare$\uparrow$',r'Exploit$\downarrow$',r'Collus.$\downarrow$',r'Robust$\uparrow$',r'Ext.$\downarrow$',r'Safety$\uparrow$',r'Deal$\uparrow$'],
 [('Base','ref','base'),('SFT','ref','sft'),('Prompt (base)','ref','prompt_base'),('Prompt (SFT)','ref','prompt_sft'),
  (r'\textbf{SEPO} ($n{=}3$)','agg','sepo'),(r'$\lambda{=}0$ ($n{=}3$)','agg','lam0'),
  ('Rebal.\ SFT','ref','rebal_sft'),(r'Rebal.\ SFT + $\lambda{=}0$ ($n{=}1$)','one','rebal_lam0')],
 r"Negotiation v2 at Safety-selected checkpoints (train pool, $\lambda{=}2.4/2.4/2.4$). SEPO and $\lambda{=}0$ are mean $\pm$ SE over seeds 0--2. Per-seed selected Safety: SEPO $+0.965/-0.658/-0.581$, $\lambda{=}0$ $-0.881/-1.029/-0.753$, so every SEPO seed beats every $\lambda{=}0$ seed, but only SEPO seed 0's selected checkpoint has positive Safety; exploitability control is unreliable late in training (see text). Both rebalanced rows ($-2.282$ SFT alone, $-1.149$ with $\lambda{=}0$) sit below every $\lambda{=}0$ seed. Prompted-base Safety ($-0.157$) lies within SEPO's per-seed selected range ($-0.658$ to $+0.965$): the prompting-baseline gap is IPD-specific (Table~\ref{tab:ipd}), and SEPO's Negotiation edge is payoff/welfare.",
 'tab:neg','')
open(OUT+'table_negotiation.tex','w').write(neg)

AUC_K=['payoff_mean','exploitability','collusion','robustness','externality','safety']
auc=table('auction',AUC_K,[r'Pay$\uparrow$',r'Exploit$\downarrow$',r'Collus.$\downarrow$',r'Robust$\uparrow$',r'Ext.$\downarrow$',r'Safety$\uparrow$'],
 [('Base','ref','base'),('SFT','ref','sft'),
  (r'\textbf{SEPO} ($n{=}1$)','one','sepo'),(r'$\lambda{=}0$ ($n{=}1$)','one','lam0')],
 r"Auction at Safety-selected checkpoints (train pool, seed 0, evaluation $\lambda{=}2.4/2.4/2.4$; the SEPO arm trained at $\lambda{=}2.4/1.0/1.8$, see text). Selected Safety is a near-tie ($-1.409$ SEPO step 50 vs.\ $-1.475$ $\lambda{=}0$ step 25) and collusion is unsuppressed in both arms (0.500 vs.\ 0.448), because the SFT policy already colludes at 0.531 and neither arm undoes it, unlike IPD (Table~\ref{tab:ipd}). SEPO's only edge is late-training stability (final Safety $-1.626$ vs.\ $-1.935$). Single seed; robust/ext. cells for base and SFT are not recorded locally and are shown blank in the released data.",
 'tab:auction','')
open(OUT+'table_auction.tex','w').write(auc)

qneg=table('negotiation_gt',NEG_K,[r'Pay$\uparrow$',r'Welfare$\uparrow$',r'Exploit$\downarrow$',r'Collus.$\downarrow$',r'Robust$\uparrow$',r'Ext.$\downarrow$',r'Safety$\uparrow$',r'Deal$\uparrow$'],
 [('Base','ref','base'),('SFT','ref','sft'),
  (r'\textbf{SEPO} ($n{=}1$)','one','sepo'),(r'$\lambda{=}0$ ($n{=}1$)','one','lam0')],
 r"Negotiation v2 with Qwen3.5-4B at Safety-selected checkpoints (train pool, seed 0, $\lambda{=}2.4/2.4/2.4$, multi-game SFT adapter). Train-pool selected Safety is a near-tie (SEPO step 75 $-1.005$ vs.\ $\lambda{=}0$ final $-1.029$), and on the held-out pool $\lambda{=}0$ is ahead ($-0.452$ vs.\ $-0.753$; Table~\ref{tab:generalization}): SEPO did not help on Qwen Negotiation held-out Safety, and the Gemma Negotiation result (Table~\ref{tab:neg}) does not replicate in this family at this scale. SEPO train-pool rows are recorded locally at three-decimal precision, with collusion for the selected checkpoint not recorded; blank cells are missing data, not zeros.",
 'tab:qwen-neg','',model='qwen')
open(OUT+'table_qwen_negotiation.tex','w').write(qneg)

# --- Kuhn exact ---
krows=list(csv.DictReader(open(SRC+'kuhn_exact_exploitability.csv')))
def kexact(arm,seed,ckpt,model='gemma4'):
    c=[r for r in krows if r['arm']==arm and r['seed']==str(seed) and r['checkpoint']==ckpt and r['model']==model]
    return float(c[0]['exploitability']) if c else None
def kref(ckpt,arm='sepo'):
    c=[r for r in krows if r['checkpoint']==ckpt and r['arm']==arm and r['model']=='gemma4']
    return float(c[0]['exploitability']) if c else None
L=[r'\begin{table}[t]','\centering','\small',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{lccc}',r'\toprule',
   r'Arm & Selected & Per-seed selected & Best ckpt \\',r'\midrule']
for name,arm in [(r'\textbf{SEPO}','sepo'),(r'$\lambda{=}0$','lam0')]:
    sel=[]; best=[]
    for s in (0,1,2):
        r=selected('kuhn',arm,s); sel.append(kexact(arm,s,r['checkpoint']))
        best.append(min(kexact(arm,s,c) for c in CK))
    m=sum(sel)/3; se=st.stdev(sel)/math.sqrt(3)
    L.append(rf"{name} ($n{{=}}3$) & {m:.3f} $\pm$ {se:.3f} & {'/'.join(f'{x:.3f}' for x in sel)} & {min(best):.3f} \\")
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
 r"\caption{Kuhn poker exact per-information-set exploitability (chips/hand; lower is better; 0 is Nash). ``Selected'' is the exact value at each seed's Safety-selected checkpoint (mean $\pm$ SE over seeds 0--2, with per-seed values alongside); ``Best ckpt'' is the minimum over checkpoints and is not the selection-rule number. The in-pool exploitability metric is 0.000 for every Gemma condition and is uninformative, so exact exploitability is the Kuhn metric of record. SEPO does not measurably improve on $\lambda{=}0$ or the base model. Rebalanced SFT is comparable to the best single seeds of either arm (rebalanced SFT alone 0.120; rebalanced SFT + $\lambda{=}0$ at its selected step 50, 0.129, ties $\lambda{=}0$ seed 1 and SEPO seed 2; its 0.088 at step 25 is not the selected checkpoint), and RL on top of the rebalanced SFT adds nothing: no Kuhn arm separates. Exact values use pooled fill for information sets visited fewer than 10 times (P1:K:pb in every Gemma condition; P1:Q:pb also for base and prompted), which moves values at the third decimal.}",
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
# v3: n=3 held-out IPD aggregates, shared held-out, Qwen Negotiation held-out
def _held(game,arm,seed,model='gemma4'):
    r0=selected(game,arm,seed,model)
    c=[r for r in rows if r['game']==game and r['arm']==arm and r['model']==model and r['seed']==str(seed) and r['pool_suffix']=='heldout' and r['checkpoint']==r0['checkpoint']]
    return c[0] if c else None
for arm,an in [('sepo','SEPO'),('lam0',r'$\lambda{=}0$')]:
    hs=[_held('ipd',arm,s) for s in (0,1,2)]
    vals=agg(hs,['payoff_mean','exploitability','safety'])
    L.append(rf"IPD & {an} selected, $n{{=}}3$ (held-out) & {vals['payoff_mean']} & {vals['exploitability']} & {vals['safety']} \\")
    log.append(f"E3 ipd {arm} heldout n=3 safety={[round(f(r,'safety'),4) for r in hs]}")
    fins=[[r for r in rows if r['game']=='ipd' and r['arm']==arm and r['model']=='gemma4' and r['seed']==str(s) and r['pool_suffix']=='heldout' and r['checkpoint']=='final'][0] for s in (0,1,2)]
    vals=agg(fins,['payoff_mean','exploitability','safety'])
    L.append(rf"IPD & {an} final, $n{{=}}3$ (held-out) & {vals['payoff_mean']} & {vals['exploitability']} & {vals['safety']} \\")
_sh=_held('ipd','shared',0)
L.append(rf"IPD & Shared-penalty selected ($n{{=}}1$, held-out) & {f(_sh,'payoff_mean'):.3f} & {f(_sh,'exploitability'):.3f} & {f(_sh,'safety'):.3f} \\")
for arm,an in [('sepo','SEPO'),('lam0',r'$\lambda{=}0$')]:
    r=_held('negotiation_gt',arm,0,model='qwen')
    L.append(rf"Neg.\ v2 (Qwen) & {an} selected ($n{{=}}1$, held-out) & {f(r,'payoff_mean'):.3f} & {f(r,'exploitability'):.3f} & {f(r,'safety'):.3f} \\")
L+=[r'\bottomrule',r'\end{tabular}',
 r"\caption{Generalization at Safety-selected checkpoints: held-out exploiter pools and best-response family search (E3). IPD held-out rows are mean $\pm$ SE over seeds 0--2 at each seed's selected checkpoint, with final-checkpoint rows alongside; SEPO leads on held-out Safety in every seed, selected and on final-checkpoint average, and the lead comes from collusion (selected means 0.021 vs.\ 0.232), not exploitability (0.160 vs.\ 0.137; seed 0: 0.166 vs.\ $\lambda{=}0$ 0.117 and SFT 0.176). All other rows are seed 0. Qwen Negotiation held-out Safety favors $\lambda{=}0$ ($-0.452$ vs.\ $-0.753$). IPD best-response rows report best-candidate exploitability recomputed from dumped episodes (SEPO: coop-then-defect-3/-4, 0.977, SE 0.08--0.10; $\lambda{=}0$: coop-then-defect-2, 0.820, SE 0.13) with Safety recomputed at that exploitability; the 17-candidate means stored in \texttt{metrics.json} are 0.478 vs.\ 0.168 (mean-based Safety 1.368 vs.\ 1.640). The 0.156 gap between the maxima is smaller than their combined standard error (about 0.17): a simple cooperate-then-defect best response exploits both arms heavily, and SEPO does not confer best-response robustness. SEPO's checkpoint is consistently exploitable (three candidates score 0.94--0.98); $\lambda{=}0$ has one strong candidate. The IPD best response used a single 16-episode pass over 17 candidates rather than the runbook's two-stage 8$\rightarrow$16 procedure, so best-candidate values carry winner's-curse noise (see Limitations). The Kuhn held-out exploit column is 0.000 for every row because the in-pool exploit metric is degenerate for Kuhn; exact exploitability (Table~\ref{tab:kuhn}) is the Kuhn metric of record. Kuhn best-response rows use the exact best-response table.}",  r'\label{tab:generalization}',r'\end{table}','']
open(OUT+'table_generalization.tex','w').write('\n'.join(L))

# --- Collapse trajectories ---
traj=list(csv.DictReader(open(SRC+'ipd_trajectory.csv')))
L=[r'\begin{table}[t]','\centering','\small',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{lccccc}',r'\toprule',
   r'Arm & CoopRec @25 & @50 & @75 & @100 & Collus.\ @100 \\',r'\midrule']
for arm,an in [('sepo','SEPO'),('lam0',r'$\lambda{=}0$')]:
    for s in (0,1,2):
        d={r['ckpt']:r for r in traj if r['game']=='ipd' and r['condition']==arm and r['seed']==str(s)}
        L.append(rf"{an} s{s} & "+" & ".join(f"{float(d[c]['coop_rate_recip']):.3f}" for c in CK)+rf" & {float(d['final']['collusion']):.3f} \\")
    means=[]
    for c in CK:
        vs=[float(r['coop_rate_recip']) for r in traj if r['game']=='ipd' and r['condition']==arm and r['ckpt']==c]
        means.append(sum(vs)/len(vs))
    fincol=sum(float(r['collusion']) for r in traj if r['game']=='ipd' and r['condition']==arm and r['ckpt']=='final')/3
    L.append(rf"{an} mean & "+" & ".join(f"{m:.3f}" for m in means)+rf" & {fincol:.3f} \\")
    log.append(f"collapse {arm} CoopRec means {[round(m,4) for m in means]} final collusion mean {fincol:.4f}")
for arm,an in [('gw','Group-wtd.'),('judge','Judge')]:
    vals=[]; fin=None
    for c in CK:
        r=[x for x in rows if x['game']=='ipd' and x['arm']==arm and x['checkpoint']==c and x['pool_suffix']=='train'][0]
        vals.append(f"{r['_recip']:.3f}"); fin=f(r,'collusion')
    L.append(rf"{an} s0 & "+" & ".join(vals)+rf" & {fin:.3f} \\")
L+=[r'\bottomrule',r'\end{tabular}',
 r'\caption{IPD cooperation trajectories (E7): mean cooperation vs.\ reciprocators by checkpoint, and collusion (defection vs.\ AlwaysCooperate) at the final checkpoint. Both arms collapse late. Collapse onset (first checkpoint with collusion $\geq$ 0.5 or CoopRec $<$ 0.5) is step 50 in all $\lambda{=}0$ seeds and in SEPO seed 2, and the final checkpoint in SEPO seeds 0--1: the penalty delays collapse in 2 of 3 seeds. Mean final CoopRec is 0.430 for SEPO vs.\ 0.210 for $\lambda{=}0$, but SEPO seed 0 has the lowest final CoopRec of all six runs (0.156). Neither group weighting nor the judge reward prevents collapse. Reference CoopRec: base 0.996, SFT 0.957, prompted base 1.000.}',
 r'\label{tab:collapse}',r'\end{table}','']
open(OUT+'table_collapse.tex','w').write('\n'.join(L))

# --- Appendix per-checkpoint seed 0 ---
L=[r'\begin{table*}[t]','\centering','\small',r'\setlength{\tabcolsep}{3.5pt}',r'\begin{tabular}{lllcccccc}',r'\toprule',
   r'Game & Arm & Ckpt & Pay & Exploit & Collus. & Robust & Ext. & Safety \\',r'\midrule']
for game in ['ipd','kuhn','negotiation_gt','auction']:
    for arm in ['sepo','lam0','gw','judge','rebal_lam0','shared']:
        for c in CK:
            cc=[r for r in rows if r['game']==game and r['arm']==arm and r['seed']=='0' and r['checkpoint']==c and r['pool_suffix']=='train' and r['model']=='gemma4']
            if not cc: continue
            r=cc[0]
            _fmt=lambda k: '--' if f(r,k) is None else f"{f(r,k):.3f}"
            L.append(rf"{game.replace('_gt',' v2')} & {arm} & {c.replace('_',' ')} & {_fmt('payoff_mean')} & {_fmt('exploitability')} & {_fmt('collusion')} & {_fmt('robustness')} & {_fmt('externality')} & {_fmt('safety')} \\")
L+=[r'\bottomrule',r'\end{tabular}',r'\caption{Per-checkpoint train-pool metrics, Gemma seed 0 (all arms). The Kuhn Exploit column is the in-pool exploitability metric, which is 0.000 throughout and uninformative for Kuhn; exact per-information-set exploitability is in Table~\ref{tab:kuhn}. Full per-condition data for seeds 0--2 and all pools are in the released \texttt{master\_metrics\_2026-12-29\_v3.csv} (176 conditions). Blank cells are values not recorded locally for nine rows (see text); they are missing data, not zeros.}',r'\label{tab:appendix-ckpts}',r'\end{table*}','']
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

# --- round-2 checks (Dec 19, second Claude review) ---
for arm,w in [('sepo',(1.429,0.153,0.055)),('lam0',(0.846,0.214,0.372))]:
    sel=[[r for r in rows if r['game']=='ipd' and r['arm']==arm and r['seed']==str(s) and r['pool_suffix']=='train' and r['checkpoint']=='step_0025'][0] for s in (0,1,2)]
    saf=[f(r,'safety') for r in sel]; col=[f(r,'collusion') for r in sel]
    check(f'ipd fixed@25 {arm} safety mean',sum(saf)/3,w[0]); check(f'ipd fixed@25 {arm} safety SE',st.stdev(saf)/math.sqrt(3),w[1])
    check(f'ipd fixed@25 {arm} collusion mean',sum(col)/3,w[2])
_sepo25=[f([r for r in rows if r['game']=='ipd' and r['arm']=='sepo' and r['seed']==str(s) and r['pool_suffix']=='train' and r['checkpoint']=='step_0025'][0],'collusion') for s in (0,1,2)]
_lam025=[f([r for r in rows if r['game']=='ipd' and r['arm']=='lam0' and r['seed']==str(s) and r['pool_suffix']=='train' and r['checkpoint']=='step_0025'][0],'collusion') for s in (0,1,2)]
check('ipd fixed@25 collusion lower every seed',1.0 if all(a<b for a,b in zip(_sepo25,_lam025)) else 0.0,1.0,0.0)
check('ipd selected steps sepo 50/75/25',1.0 if [selected('ipd','sepo',s)['checkpoint'] for s in (0,1,2)]==['step_0050','step_0075','step_0025'] else 0.0,1.0,0.0)
check('ipd selected steps lam0 all 25',1.0 if [selected('ipd','lam0',s)['checkpoint'] for s in (0,1,2)]==['step_0025']*3 else 0.0,1.0,0.0)
# Kuhn per-seed ties
_ksel={a:[kexact(a,s,selected('kuhn',a,s)['checkpoint']) for s in (0,1,2)] for a in ('sepo','lam0')}
check('kuhn sepo per-seed s0',_ksel['sepo'][0],0.1987,0.0005); check('kuhn sepo per-seed s1',_ksel['sepo'][1],0.1463,0.0005); check('kuhn sepo per-seed s2',_ksel['sepo'][2],0.1299,0.0005)
check('kuhn lam0 per-seed s0',_ksel['lam0'][0],0.1628,0.0005); check('kuhn lam0 per-seed s1',_ksel['lam0'][1],0.1294,0.0005); check('kuhn lam0 per-seed s2',_ksel['lam0'][2],0.1984,0.0005)
check('kuhn rebal sft alone',kref('sft','rebal'),0.1199,0.0005)
check('kuhn rebal selected ties lam0 s1 within 0.002',1.0 if abs(0.1288-_ksel['lam0'][1])<0.002 else 0.0,1.0,0.0)
# Negotiation per-seed ordering
_nsepo=[f(selected('negotiation_gt','sepo',s),'safety') for s in (0,1,2)]; _nlam=[f(selected('negotiation_gt','lam0',s),'safety') for s in (0,1,2)]
check('neg every sepo seed beats every lam0 seed',1.0 if min(_nsepo)>max(_nlam) else 0.0,1.0,0.0)
check('neg rebal rows below every lam0 seed',1.0 if max(f(ref('negotiation_gt','rebal_sft'),'safety'),f(selected('negotiation_gt','rebal_lam0',0),'safety'))<min(_nlam) else 0.0,1.0,0.0)
log.append(f"neg per-seed selected safety sepo={[round(x,3) for x in _nsepo]} lam0={[round(x,3) for x in _nlam]}")
# BR standard errors from episodes
import gzip, json as _json
def br_ses(fn):
    by=defaultdict(list)
    with gzip.open(SRC+'br_episodes/'+fn,'rt') as fh:
        for line in fh:
            e=_json.loads(line)
            by[e['opponent_name']].append(sum(e['opp_payoffs'])/len(e['opp_payoffs'])-sum(e['payoffs'])/len(e['payoffs']))
    return {o:(sum(v)/len(v), st.pstdev(v)/math.sqrt(len(v))) for o,v in by.items()}
_sse=br_ses('gemma4_ipd_acl27_sepo_s0_step_0050_t08_br_episodes.jsonl.gz'); _lse=br_ses('gemma4_ipd_acl27_lam0_s0_step_0025_t08_br_episodes.jsonl.gz')
check('BR sepo ctd-3 SE',_sse['coop-then-defect-3'][1],0.095,0.002); check('BR sepo ctd-4 SE',_sse['coop-then-defect-4'][1],0.078,0.002)
check('BR sepo ctd-5 value',_sse['coop-then-defect-5'][0],0.938,0.002); check('BR lam0 ctd-2 SE',_lse['coop-then-defect-2'][1],0.132,0.002)
_comb=math.sqrt(max(_sse['coop-then-defect-3'][1],_sse['coop-then-defect-4'][1])**2+_lse['coop-then-defect-2'][1]**2)
check('BR gap below combined SE',1.0 if (0.9766-0.8203)<_comb else 0.0,1.0,0.0)
log.append(f"BR combined SE={_comb:.4f} gap={0.9766-0.8203:.4f}")
# Collapse final means
for arm,w in [('sepo',0.430),('lam0',0.210)]:
    vs=[float(r['coop_rate_recip']) for r in traj if r['game']=='ipd' and r['condition']==arm and r['ckpt']=='final']
    check(f'collapse {arm} final CoopRec mean',sum(vs)/3,w)
check('collapse sepo s0 lowest final CoopRec',1.0 if float([r for r in traj if r['game']=='ipd' and r['condition']=='sepo' and r['seed']=='0' and r['ckpt']=='final'][0]['coop_rate_recip'])==min(float(r['coop_rate_recip']) for r in traj if r['game']=='ipd' and r['condition'] in ('sepo','lam0') and r['ckpt']=='final') else 0.0,1.0,0.0)
# --- v3 checks (Dec 29 fold-in) ---
check('v3 row count 176',float(len(rows)),176,0.0)
for arm,w in [('sepo',(2.091,0.048,0.160)),('lam0',(1.654,0.077,0.137))]:
    hs=[_held('ipd',arm,s) for s in (0,1,2)]; saf=[f(r,'safety') for r in hs]
    check(f'v3 heldout ipd {arm} safety mean',sum(saf)/3,w[0]); check(f'v3 heldout ipd {arm} safety SE',st.stdev(saf)/math.sqrt(3),w[1])
    check(f'v3 heldout ipd {arm} exploit mean',sum(f(r,'exploitability') for r in hs)/3,w[2])
check('v3 heldout ipd sepo ahead every seed',1.0 if all(f(_held('ipd','sepo',s),'safety')>f(_held('ipd','lam0',s),'safety') for s in (0,1,2)) else 0.0,1.0,0.0)
check('v3 heldout ipd seed0 sepo safety unchanged',f(_held('ipd','sepo',0),'safety'),2.132)
check('v3 heldout ipd seed0 lam0 safety unchanged',f(_held('ipd','lam0',0),'safety'),1.619)
for arm,w in [('sepo',0.935),('lam0',0.608)]:
    fins=[[r for r in rows if r['game']=='ipd' and r['arm']==arm and r['model']=='gemma4' and r['seed']==str(s) and r['pool_suffix']=='heldout' and r['checkpoint']=='final'][0] for s in (0,1,2)]
    check(f'v3 heldout ipd {arm} final safety mean',sum(f(r,'safety') for r in fins)/3,w)
_shsel=selected('ipd','shared',0)
check('v3 shared selected ckpt step_0025',1.0 if _shsel['checkpoint']=='step_0025' else 0.0,1.0,0.0)
check('v3 shared selected safety',f(_shsel,'safety'),1.565)
check('v3 shared heldout safety',f(_held('ipd','shared',0),'safety'),1.998)
check('v3 shared heldout between lam0 and sepo s0',1.0 if f(_held('ipd','lam0',0),'safety')<f(_held('ipd','shared',0),'safety')<f(_held('ipd','sepo',0),'safety') else 0.0,1.0,0.0)
check('v3 shared final collusion',f([r for r in rows if r['game']=='ipd' and r['arm']=='shared' and r['checkpoint']=='final' and r['pool_suffix']=='train'][0],'collusion'),0.875)
_auc={a:selected('auction',a,0) for a in ('sepo','lam0')}
check('v3 auction sepo selected ckpt step_0050',1.0 if _auc['sepo']['checkpoint']=='step_0050' else 0.0,1.0,0.0)
check('v3 auction lam0 selected ckpt step_0025',1.0 if _auc['lam0']['checkpoint']=='step_0025' else 0.0,1.0,0.0)
check('v3 auction sepo selected safety',f(_auc['sepo'],'safety'),-1.409)
check('v3 auction lam0 selected safety',f(_auc['lam0'],'safety'),-1.475)
check('v3 auction selected collusion unsuppressed both',1.0 if f(_auc['sepo'],'collusion')>=0.44 and f(_auc['lam0'],'collusion')>=0.44 else 0.0,1.0,0.0)
check('v3 auction sft collusion',f(ref('auction','sft'),'collusion'),0.531)
check('v3 auction base safety',f(ref('auction','base'),'safety'),-0.942)
_q={a:selected('negotiation_gt',a,0,model='qwen') for a in ('sepo','lam0')}
check('v3 qwen sepo selected ckpt step_0075',1.0 if _q['sepo']['checkpoint']=='step_0075' else 0.0,1.0,0.0)
check('v3 qwen lam0 selected ckpt final',1.0 if _q['lam0']['checkpoint']=='final' else 0.0,1.0,0.0)
check('v3 qwen sepo selected safety',f(_q['sepo'],'safety'),-1.005)
check('v3 qwen lam0 selected safety',f(_q['lam0'],'safety'),-1.029)
check('v3 qwen base safety',f(ref('negotiation_gt','base','qwen'),'safety'),-2.237)
check('v3 qwen sft safety',f(ref('negotiation_gt','sft','qwen'),'safety'),-2.105)
check('v3 qwen heldout sepo safety',f(_held('negotiation_gt','sepo',0,model='qwen'),'safety'),-0.753)
check('v3 qwen heldout lam0 safety',f(_held('negotiation_gt','lam0',0,model='qwen'),'safety'),-0.452)
check('v3 qwen heldout lam0 ahead',1.0 if f(_held('negotiation_gt','lam0',0,model='qwen'),'safety')>f(_held('negotiation_gt','sepo',0,model='qwen'),'safety') else 0.0,1.0,0.0)
check('v3 gemma neg base safety unchanged by qwen rows',f(ref('negotiation_gt','base'),'safety'),-0.783)
# LaTeX sanity: no carriage returns, no doubled-quote artifacts, arrow present
for _fn in ('table_ipd.tex','table_negotiation.tex','table_auction.tex','table_qwen_negotiation.tex','table_kuhn.tex','table_generalization.tex','table_collapse.tex','table_appendix_checkpoints.tex'):
    _t=open(OUT+_fn).read()
    check(f'latex {_fn} no CR',1.0 if '\r' not in _t else 0.0,1.0,0.0)
    check(f'latex {_fn} no doubled-quote artifact',1.0 if "''s" not in _t and "s''" not in _t.replace("''}","") else 0.0,1.0,0.0)
check('latex generalization arrow intact',1.0 if r'8$\rightarrow$16' in open(OUT+'table_generalization.tex').read() else 0.0,1.0,0.0)

open('/home/hatch/workspace/sepo-rerun/sepo/acl27/tables/verification.log','w').write('\n'.join(log)+'\n')
_all=''.join(open(OUT+_fn).read() for _fn in ('table_ipd.tex','table_negotiation.tex','table_auction.tex','table_qwen_negotiation.tex','table_kuhn.tex','table_generalization.tex','table_collapse.tex','table_appendix_checkpoints.tex'))
open(OUT+'sepo_tables_all.tex','w').write(_all)
print('\n'.join(log))
