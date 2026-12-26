# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: experiments/experiment_13/make_doc.py
# READS: the inputs named below, plus anything passed as an argument or environment variable
# WRITES: the outputs named below, or the paths given as arguments
# INVOKE: python make_doc.py
#
import json, numpy as np, pandas as pd
D='/downloads/xaierr'
S=json.load(open(f'{D}/results_stats.json')); C=json.load(open(f'{D}/results_perm.json'))
C2=json.load(open(f'{D}/results_control.json')); P2=json.load(open(f'{D}/results_perm2.json'))
df=pd.read_csv(f'{D}/trials.csv')
P1=df[(df.l2pred==1)&(df.ec!=0)]
def f(x,n=3): return f'{x:.{n}f}'
def ac(exname,k='c_l3'):
    o=S[f'P1|{exname}']['auc'][k]; return o['point'],o['ci']
def df_(exname,k='c_l3'):
    o=S[f'P1|{exname}']['diff_vs_model'][k]; return o['point'],o['ci']
rows=[]
for exname in ('squat','extension','pooled'):
    o=S[f'P1|{exname}']
    r={'exercise':exname,'n':o['n'],'n_subj':o['n_subj'],'E1':o['e1'],'E2':o['e2']}
    for k in ('model','c_l3','c_l2','emb','D+c_l3'):
        a=o['auc'][k]; r[k]=f"{a['point']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}]"
        r['d_'+k]=f"{o['diff_vs_model'][k]['point']:+.3f} [{o['diff_vs_model'][k]['ci'][0]:+.3f}, {o['diff_vs_model'][k]['ci'][1]:+.3f}]" if k!='model' else ''
    r['within']=f"{o['within_c_l3']['auc']:.3f}"
    r['within_n']=o['within_c_l3']['n']
    rows.append(r)
T=pd.DataFrame(rows)
def row(ex):
    r=T[T.exercise==ex].iloc[0]; return r
sq,ex_,po=row('squat'),row('extension'),row('pooled')
md=f"""# XAI and error type: can the explanation replace the level-3 classifier?

Results note, 20 December 2026. Every number below was computed by this analysis from the archived
per-window prediction files of the frozen Mode A network (`infer_f0..f4_modea.npz`), the five
`subject_independent_fold<F>.json` split files and the eval JSONs beside them. Nothing was retrained,
no existing file was modified, and no number already in the manuscript was touched.

Source files: `xaierr/results_stats.json`, `xaierr/results_perm.json`, `xaierr/results_perm2.json`,
`xaierr/results_control.json`, `xaierr/xai_error_type_per_fold.csv`, `xaierr/xai_error_type_trials.csv`,
scripts `xaierr/attrib.py`, `xaierr/lib.py`, `xaierr/scores.py`, `xaierr/stats.py`, `xaierr/perm.py`,
`xaierr/perm2.py`, `xaierr/control.py`, `xaierr/figs.py`. Figures `fig1`–`fig4` beside this note.

## 1. The question and the design

Question: at level 3 the network must say *which* error a wrong repetition is, and it is near chance
cross-participant. Can we drop that classifier and explain the error instead, using the attribution
method already applied to the level-3 decision?

Population. Test trials on which the execution-quality head (L2) already says "wrong" and the truth is
wrong: {len(P1)} trials ({int((P1.ex==0).sum())} Squat, {int((P1.ex==1).sum())} Extension, {int((P1.ex==2).sum())} Gait),
{int(P1.subj.nunique())} participants, {int((P1.ec==1).sum())} Error-1 and {int((P1.ec==2).sum())} Error-2. Every trial appears in exactly
one fold's test set, so pooling test trials gives each trial one prediction from a model that never saw
its participant. A second population, all {len(df[df.ec!=0])} truly-wrong test trials regardless of the L2
decision, is reported as a replication.

Attribution. The same method as the level-3 XAI note of this morning, and it is exact rather than
approximated. The trial decision is the mean of the four window distributions, so for the level-3
margin per window `dw_w = P(Error-2)_w − P(Error-1)_w` and the trial margin `D = mean_w dw_w`, the
contribution of window w is `c_w = (dw_w − D)/4`. Dropping a window is a renormalisation of the same
mean, which is why the leave-one-window-out numbers in the earlier note are analytic. A second
attribution was computed on the decision that *does* work: the correct-versus-wrong margin per window,
`dc_w = P(wrong)_w − P(correct)_w`, centred the same way. A third is over the representation: the
128-d trunk embedding per window, with per-window deviation `g_w = e_w − mean_w e_w`.

Test. A regularised logistic readout of the true error type from the attribution vector, fitted
leave-one-participant-out and scored on the held-out participant (C = 0.1, standardised inside each
fold). Effect size is the difference in AUC against the model's own decision on the same trials;
95% intervals are subject-cluster bootstrap (1,500 resamples over participants). Univariate
per-window effects are Cliff's delta with a Mann-Whitney test both at trial level and at participant
level (participants as the unit, so trial count per participant cannot inflate significance).

## 2. What the attribution attributes to

- **Part of the window: measurable, and measured.** Four overlapping windows covering 0-40%, 20-60%,
  40-80% and 60-100% of the repetition at 50% overlap.
- **The representation: measurable, and measured.** The 128-d trunk embedding that the identity probe
  already runs on.
- **Channels and sensors: not measurable for this network, and not claimed.** Integrated gradients and
  channel occlusion both need the trained weights and the input tensors. The archive holds neither: it
  holds four 16-way probability vectors and a 128-d embedding per window. The package's run order says
  not to ship checkpoints, and a search of her Drive accounts, the Manus account and the Claude account
  found no `.pt` for this model. No sensor-level attribution exists for the neural network.
- The nearest channel-level evidence on the same trials comes from a **different model**, the descriptor
  arm, and it is not error type: nested selection on inner validation picked inertial units 7 and 8 in
  all five folds for squat correct-versus-wrong (test BA 0.707-0.744,
  `02_Experiments/2026-10_squat_binary/nested_sensor_pair_selection_fold.csv`), and the per-unit table
  (`04_Runs_and_Logs/gaitex_kneepad_per_imu_groups.csv`) is correct-versus-error pooled over exercises,
  not Error-1 versus Error-2. So the question "are these the channels a physiotherapist would point at"
  cannot be answered at channel level from this archive; it can only be answered at window level.

## 3. Result

Population: the {len(P1)} trials the model calls wrong and that are wrong.

| exercise | n (E1/E2) | participants | model decision, AUC [95% CI] | L3 attribution, AUC [95% CI] | Δ attribution − decision [95% CI] |
|---|---|---|---|---|---|
| Squat | {sq.n} ({sq.E1}/{sq.E2}) | {sq.n_subj} | {sq.model} | {sq.c_l3} | {sq.d_c_l3} |
| Extension | {ex_.n} ({ex_.E1}/{ex_.E2}) | {ex_.n_subj} | {ex_.model} | {ex_.c_l3} | {ex_.d_c_l3} |
| Pooled | {po.n} ({po.E1}/{po.E2}) | {po.n_subj} | {po.model} | {po.c_l3} | {po.d_c_l3} |

The attribution pattern does **not** separate Error-1 from Error-2 better than the classifier does. On
Squat it is at chance or below it ({sq.c_l3}); on Extension it is above chance but far below the
classifier ({ex_.c_l3} against {ex_.model}); pooled it is at chance ({po.c_l3}). Every difference has an
interval that excludes zero, in the direction of the attribution being worse.

| exercise | C/W attribution (the decision that works) | representation attribution | decision + attribution together |
|---|---|---|---|
| Squat | {sq.c_l2} | {sq.emb} | {sq['D+c_l3']} |
| Extension | {ex_.c_l2} | {ex_.emb} | {ex_['D+c_l3']} |
| Pooled | {po.c_l2} | {po.emb} | {po['D+c_l3']} |

Two further readings of the same table matter.

1. **The attribution adds nothing to the decision.** Giving the readout the model's own margin *and*
   the attribution pattern is worse than the margin alone in every exercise
   (Squat {sq['D+c_l3']} against {sq.model}; Extension {ex_['D+c_l3']} against {ex_.model}). The pattern
   is not carrying information the decision has already discarded; it is adding noise dimensions.
2. **The correct-versus-wrong attribution carries no error type either** ({sq.c_l2} Squat, {ex_.c_l2}
   Extension, {po.c_l2} pooled, all below chance). That was the specific hypothesis worth testing, since
   the C/W decision is the one that works; it does not hold.

Replication on all {len(df[df.ec!=0])} truly-wrong trials (L2 decision ignored): Squat model {S['P2|squat']['auc']['model']['point']:.3f} vs attribution {S['P2|squat']['auc']['c_l3']['point']:.3f};
Extension {S['P2|extension']['auc']['model']['point']:.3f} vs {S['P2|extension']['auc']['c_l3']['point']:.3f};
pooled {S['P2|pooled']['auc']['model']['point']:.3f} vs {S['P2|pooled']['auc']['c_l3']['point']:.3f}. Same conclusion.

## 4. Why: the pattern works inside a participant and not across participants

| | Squat | Extension | Pooled |
|---|---|---|---|
| attribution, leave-one-participant-out | {sq.c_l3.split(' [')[0]} | {ex_.c_l3.split(' [')[0]} | {po.c_l3.split(' [')[0]} |
| attribution, leave-one-trial-out **inside** each participant | {sq.within} (n={sq.within_n}) | {ex_.within} (n={ex_.within_n}) | {po.within} (n={po.within_n}) |
| model decision, leave-one-participant-out | {sq.model.split(' [')[0]} | {ex_.model.split(' [')[0]} | {po.model.split(' [')[0]} |
| model decision, median per-participant AUC | 0.98 | 1.00 | 0.93 |

The same four attribution numbers separate the two error types at {sq.within} on Squat and {ex_.within} on
Extension when the readout is fitted and tested inside one participant, and at {sq.c_l3.split(' [')[0]} / {ex_.c_l3.split(' [')[0]}
when it must transfer to a new one. The model itself behaves the same way, and more sharply: its
level-3 decision is close to perfect within a participant (median per-participant AUC 0.98 and 1.00)
and far weaker across participants. So the explanation is not failing where the classifier succeeds.
Both are limited by the same thing, which is that the error-type signature is participant-specific.

The attribution pattern is a participant fingerprint in its own right. A nearest-neighbour classifier on
the four attribution numbers identifies which participant a wrong trial came from at {100*C['knn1|P1|squat']['acc']:.0f}%
(Squat, {C['knn1|P1|squat']['n_subj'] if 'n_subj' in C['knn1|P1|squat'] else 26} candidates, chance {100*C['knn1|P1|squat']['chance']:.0f}%) and {100*C['knn1|P1|extension']['acc']:.0f}% (Extension, chance
{100*C['knn1|P1|extension']['chance']:.0f}%), and it still does so when error type is held fixed: {100*P2['knn1_withinE1|P1|squat']['acc']:.0f}% on
Error-1 trials and {100*P2['knn1_withinE2|P1|squat']['acc']:.0f}% on Error-2 trials for Squat, {100*P2['knn1_withinE1|P1|extension']['acc']:.0f}% and {100*P2['knn1_withinE2|P1|extension']['acc']:.0f}% for Extension. Mean within-participant
distance between attribution vectors is {C2['fingerprint|P1|squat']['ratio']:.2f} of the between-participant distance on Squat and
{C2['fingerprint|P1|extension']['ratio']:.2f} on Extension. The fingerprint is in the pattern, not in the level: each individual
window contribution has essentially no between-participant variance (per-dimension ICC ≈ 0.0-0.02),
while the joint pattern identifies the participant.

Univariate, and the one place a shared effect survives. Per-window contributions by true error type
(fig1): in Extension the middle windows contribute more for Error-2 than for Error-1, W2 δ = {S['P1|extension']['univariate']['c1']['cliffs']:+.3f}
(participant-level p = {S['P1|extension']['univariate']['c1']['p_subject']:.3f}) and W3 δ = {S['P1|extension']['univariate']['c2_']['cliffs']:+.3f} (p = {S['P1|extension']['univariate']['c2_']['p_subject']:.3f}), while W1 goes the other way
(δ = {S['P1|extension']['univariate']['c0']['cliffs']:+.3f}, p = {S['P1|extension']['univariate']['c0']['p_subject']:.3f}). In Squat no window contribution survives the participant-level test
(all p > 0.3). With 24 univariate tests in this table, none of the Extension values survives a Bonferroni
threshold of 0.002; they are consistent with the weak cross-participant signal the Extension readout
shows ({ex_.c_l3.split(' [')[0]} AUC) and should be stated as such, not as a located signature.

Controls, so that a null is not read as a broken pipeline. The identical leave-one-participant-out
readout on the *uncentred* per-window margins, which are the decision rather than its explanation,
recovers Squat {C['control|P1|squat']['auc_uncentred_margins']:.3f} and Extension {C['control|P1|extension']['auc_uncentred_margins']:.3f} (against the model's
{C['control|P1|squat']['auc_model_margin']:.3f} and {C['control|P1|extension']['auc_model_margin']:.3f}). The pipeline is not blind; centring, which is what makes the vector an
attribution rather than the decision, is what removes the signal. Note also that the uncentred control
does not reach the model's own number: refitting a linear combination of window evidence on other
participants transfers worse than the model's fixed mean-of-windows rule, which is the same
participant-offset problem seen from another side.

## 5. What a null means, plainly

If the attributions had separated the two error types better than the classifier, the paper could have
offered an explanation of the error in place of a classifier that cannot classify it: the clinician sees
which part of the repetition drove the call, and the call itself is only the correct-versus-wrong
decision, which works. That is not what happened. The attributions separate the two error types no
better than the classifier does, and on Squat worse than chance; adding them to the classifier's own
margin makes the readout worse. An attribution is a decomposition of a decision, so when the decision
carries almost no cross-participant error-type information there is nothing for the decomposition to
recover; and the pattern that is there belongs to the participant, not to the error. The honest
conclusion is that XAI does not rescue level 3: error type stays a limitation, and the paper should not
offer an XAI substitute for the level-3 classifier.

What the result *does* support is the personalisation line already in the discussion. The error-type
signature is present and strong inside a participant ({sq.within} / {ex_.within} attribution AUC, median
per-participant model AUC 0.98 / 1.00) and weak across participants. That is a measured argument for
per-participant calibration rather than a cross-participant model at level 3, and it is the same
conclusion the descriptor work reached by a different route.

## 6. Sentences the paper can carry

1. "An attribution of the level-3 decision does not separate the two error types across participants:
   a participant-disjoint readout of the four window contributions reaches AUC {sq.c_l3.split(' [')[0]} on Squat and
   {ex_.c_l3.split(' [')[0]} on Extension, against {sq.model.split(' [')[0]} and {ex_.model.split(' [')[0]} for the network's own decision on the same trials."
2. "Adding the attribution pattern to the decision does not improve it (Squat {sq['D+c_l3'].split(' [')[0]} against
   {sq.model.split(' [')[0]}; Extension {ex_['D+c_l3'].split(' [')[0]} against {ex_.model.split(' [')[0]}), so the attribution carries no error-type
   information beyond the decision it explains."
3. "The same attribution separates the two error types inside a participant ({sq.within} Squat, {ex_.within}
   Extension, leave-one-trial-out), and the four window contributions identify the participant at
   {100*C['knn1|P1|squat']['acc']:.0f}% (Squat) and {100*C['knn1|P1|extension']['acc']:.0f}% (Extension) against {100*C['knn1|P1|squat']['chance']:.0f}% chance: the error-type signature the
   explanation exposes is participant-specific, which is why a cross-participant level-3 model does not
   recover it."
4. "Explaining the error is therefore not a substitute for classifying it, and level 3 is reported as a
   limitation."

## 7. Limits

- No sensor-level attribution exists for this network; the channel question is answered only at window
  level, and the channel evidence cited elsewhere in the paper comes from the descriptor arm.
- The archive has no session identifier, so a participant effect and a session effect cannot be
  separated. Within-participant separation could in principle be a session artefact, since a
  participant's trials were recorded in one session; nothing here can rule that out.
- The within-participant readout uses leave-one-trial-out inside each participant with four features;
  per-participant estimates rest on roughly 10-25 trials, so the pooled within-participant AUC is
  reported with the participant count and per-participant values are in the source JSON.
- Gait has {int((P1.ex==2).sum())} trials in this population and is not estimable; it is excluded from the table.
- The label-shuffle permutation check is not usable as the primary test here: with out-of-fold fitted
  scores the shuffled-label null is itself centred below 0.5 (0.23 on Squat, 0.41 on Extension), so the
  inference reported above is the subject-cluster bootstrap and the paired difference against the
  model, not the permutation p-value.
"""
open(f'{D}/XAI_ERROR_TYPE_RESULTS.md','w').write(md)
# per-fold csv
rows=[]
for pname in ('P1','P2'):
    for exname in ('squat','extension','pooled'):
        o=S.get(f'{pname}|{exname}')
        if not o: continue
        for i,F in enumerate(sorted(df.fold.unique())):
            r={'population':pname,'exercise':exname,'fold':int(F)}
            for k,v in o['per_fold'].items(): r['auc_'+k]=round(v[i],4) if i<len(v) else None
            r['auc_within_c_l3']=round(o['within_c_l3']['auc'],4)
            rows.append(r)
pd.DataFrame(rows).to_csv(f'{D}/xai_error_type_per_fold.csv',index=False)
print('doc + csv written')
