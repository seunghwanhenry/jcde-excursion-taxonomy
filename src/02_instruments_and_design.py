#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 2 - train-calibrated monitoring instruments, exhaustive design enumeration with the matched-budget
score channel, separation map, and achievable coverage versus budget.

Tables 5-8 and the data of Figures 5 and 6. Every rule, threshold and calibration is fixed on the training
period; the held-out period is used only for evaluation. Requires the outputs of step 1.
"""
import json, itertools, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from common import (out, load, budget_threshold, cap_threshold, search_rule, apply_rule, N_DRIVERS, ALARM_MAX,
                    PREC_MULT, MIN_ALARMS, clopper_pearson)

rs = np.random.RandomState(1)
X, y, yv, feat, n, cut = load()
Xtr, Xte = X.iloc[:cut], X.iloc[cut:]; ytr, yte = y[:cut], y[cut:]
SV_tr = np.load(out('SV_tr.npy')); lab_tr = np.load(out('lab_tr.npy')); lab_te = np.load(out('lab_te.npy'))
pred_tr = np.load(out('pred_tr_oof.npy')); pred_te = np.load(out('pred_te.npy'))
A_tr = np.where(ytr == 1)[0]; A_te = np.where(yte == 1)[0]
N_tr = ytr == 0; N_te = yte == 0
OUT = {'n_normal_train': int(N_tr.sum()), 'n_normal_test': int(N_te.sum()), 'base_rate_train': float(ytr.mean())}

# ---------- 1) instruments, all calibrated on training normal production ----------
v28_tr = Xtr['PARA28'].values[N_tr]; s_tr = pred_tr[N_tr]
def chart(a, data):                    # upper-tail chart on PARA28, at most floor(a N) training false alarms
    return data['PARA28'].values > budget_threshold(v28_tr, a)
def score(a, pred):                    # model-score channel, same calibration
    return pred > budget_threshold(s_tr, a)
def score_k(k, pred):                  # score channel allowed at most k training false alarms (matched baseline)
    return pred > cap_threshold(s_tr, k)

prof = pd.DataFrame(SV_tr, columns=feat).groupby(lab_tr).mean()
drivers = {t: list(prof.loc[t].abs().sort_values(ascending=False).head(N_DRIVERS).index) for t in range(3)}
OUT['type_drivers_train'] = drivers; print('drivers:', drivers)
rules = {}
for t in range(3):
    isT = np.zeros(cut, bool); isT[A_tr[lab_tr == t]] = True
    rules[t] = search_rule(Xtr, ytr, isT, drivers[t])
    print(f'rule for Type {t}:', rules[t]['rule'], {k: round(v, 4) for k, v in rules[t].items() if k not in ('rule', 'key')})
OUT['rules'] = {f'T{t}': {'rule': {f: [int(sg), th] for f, (sg, th) in rules[t]['rule'].items()},   # full precision
                          **{k: v for k, v in rules[t].items() if k not in ('rule', 'key')}} for t in range(3)}
OUT['rule_search'] = {'alarm_max': ALARM_MAX, 'precision_floor': PREC_MULT * float(ytr.mean()), 'min_alarms': MIN_ALARMS}

LIB = {'chart1': lambda D, p: chart(0.01, D), 'rule_T2': lambda D, p: apply_rule(rules[2]['rule'], D),
       'rule_T1': lambda D, p: apply_rule(rules[1]['rule'], D), 'rule_T0': lambda D, p: apply_rule(rules[0]['rule'], D),
       'score3': lambda D, p: score(0.03, p)}
masks_tr = {k: f(Xtr, pred_tr) for k, f in LIB.items()}; masks_te = {k: f(Xte, pred_te) for k, f in LIB.items()}
np.savez(out('instrument_masks.npz'), **{f'tr_{k}': v for k, v in masks_tr.items()}, **{f'te_{k}': v for k, v in masks_te.items()})

def evaluate(m_te, m_tr=None):
    am = m_te[A_te]
    row = {'test_fpr': float(m_te[N_te].mean()), 'test_alarm_rate': float(m_te.mean()),
           'precision': float(yte[m_te].mean()) if m_te.sum() else 0.0, 'recall_all': float(am.mean()),
           'n_detected': int(am.sum())}
    for c in range(3):
        row[f'T{c}'] = float(am[lab_te == c].mean()); row[f'T{c}_x'] = int(am[lab_te == c].sum())
        row[f'T{c}_cp'] = clopper_pearson(row[f'T{c}_x'], int((lab_te == c).sum()))
    row['worst'] = min(row[f'T{c}'] for c in range(3))
    if m_tr is not None:
        row['train_fpr'] = float(m_tr[N_tr].mean()); row['train_false_alarms'] = int(m_tr[N_tr].sum())
    return row
single = {k: evaluate(masks_te[k], masks_tr[k]) for k in LIB}
OUT['single_instruments'] = single
print(pd.DataFrame(single).T[['train_fpr', 'test_fpr', 'test_alarm_rate', 'precision', 'recall_all', 'T0', 'T1', 'T2']].round(4))

# ---------- 2) all 31 unions, exact alarm sets, matched-budget score channel (Table 7) ----------
def union(keys, masks):
    m = np.zeros(len(next(iter(masks.values()))), bool)
    for k in keys: m |= masks[k]
    return m
def paired(mA, mB, B=1000):
    """Observed paired difference in held-out worst-type and aggregate recall, with bootstrap 95% intervals
    over held-out excursions."""
    def stats(a, b, l):
        ra = [a[l == c].mean() for c in range(3)]; rb = [b[l == c].mean() for c in range(3)]
        return min(ra) - min(rb), a.mean() - b.mean()
    w0, a0 = stats(mA[A_te], mB[A_te], lab_te); dw, da = [], []
    for _ in range(B):
        idx = rs.choice(len(A_te), len(A_te)); l = lab_te[idx]
        if len(np.unique(l)) < 3: continue
        w, a = stats(mA[A_te[idx]], mB[A_te[idx]], l); dw.append(w); da.append(a)
    return {'d_worst': [float(w0), float(np.percentile(dw, 2.5)), float(np.percentile(dw, 97.5))],
            'd_all': [float(a0), float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))]}
designs, union_masks = [], {}
for r in range(1, len(LIB) + 1):
    for keys in itertools.combinations(LIB.keys(), r):
        name = '+'.join(keys); mtr = union(keys, masks_tr); mte = union(keys, masks_te); union_masks[name] = (mtr, mte)
        k_fa = int(mtr[N_tr].sum()); amtr = mtr[A_tr]
        tr_rec = [amtr[lab_tr == c].mean() for c in range(3)]
        sm_tr = score_k(k_fa, pred_tr); sm_te = score_k(k_fa, pred_te)
        ev = evaluate(mte, mtr); evm = evaluate(sm_te, sm_tr)
        designs.append({'design': name, 'train_fpr': ev['train_fpr'], 'train_false_alarms': k_fa, 'train_worst': float(min(tr_rec)),
                        'train_all': float(amtr.mean()), 'test_fpr': ev['test_fpr'], 'test_alarm_rate': ev['test_alarm_rate'],
                        'test_T0': ev['T0'], 'test_T1': ev['T1'], 'test_T2': ev['T2'], 'test_worst': ev['worst'], 'test_all': ev['recall_all'],
                        'ms_train_fpr': evm['train_fpr'], 'ms_test_fpr': evm['test_fpr'], 'ms_T0': evm['T0'], 'ms_T1': evm['T1'],
                        'ms_T2': evm['T2'], 'ms_worst': evm['worst'], 'ms_all': evm['recall_all'],
                        'd_worst': ev['worst'] - evm['worst'], 'd_all': ev['recall_all'] - evm['recall_all']})
D = pd.DataFrame(designs).sort_values(['train_fpr', 'design']).reset_index(drop=True)

# post hoc only: score channel given the same number of held-out false alarms as the union (not used for any choice)
def score_test_k(k):
    return pred_te > cap_threshold(pred_te[N_te], k)
D['ph_score_worst'] = [evaluate(score_test_k(int(union_masks[d][1][N_te].sum())))['worst'] for d in D.design]
D['ph_d_worst'] = D.test_worst - D.ph_score_worst
D.to_csv(out('design_enum.csv'), index=False)
print(D[['design', 'train_fpr', 'test_fpr', 'train_worst', 'test_worst', 'test_all', 'ms_test_fpr', 'ms_worst', 'ms_all',
         'd_worst', 'ph_d_worst']].round(3).to_string(index=False))

# selection on the training period at each budget B: maximise training worst-type recall subject to the exact
# training false-alarm rate of the union <= B; ties: aggregate training recall, then fewer training false alarms
sel = []
for B in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]:
    feas = D[D.train_fpr <= B]
    if len(feas) == 0:
        sel.append({'B': B, 'selected': None}); continue
    best = feas.sort_values(['train_worst', 'train_all', 'train_false_alarms'], ascending=[False, False, True]).iloc[0]
    mtr, mte = union_masks[best.design]; sm_te = score_k(int(best.train_false_alarms), pred_te)
    sel.append({'B': B, 'selected': best.design, 'n_feasible': int(len(feas)), 'train_fpr': float(best.train_fpr),
                'test': evaluate(mte, mtr), 'matched': evaluate(sm_te, score_k(int(best.train_false_alarms), pred_tr)),
                'paired': paired(mte, sm_te)})
OUT['selection_by_budget'] = sel
for s_ in sel:
    if s_['selected'] is None: print(f"B={s_['B']}: no feasible design"); continue
    print(f"B={s_['B']}: {s_['selected']} train FPR {s_['train_fpr']:.4f} test FPR {s_['test']['test_fpr']:.4f} | worst {s_['test']['worst']:.3f}"
          f" vs matched {s_['matched']['worst']:.3f} (test FPR {s_['matched']['test_fpr']:.4f}) | d_worst {np.round(s_['paired']['d_worst'], 3)}")
pairs = {}
for d in D.design:
    if d == 'score3': continue
    k_fa = int(D.loc[D.design == d, 'train_false_alarms'].iloc[0])
    pairs[d] = paired(union_masks[d][1], score_k(k_fa, pred_te))
OUT['paired_all_unions'] = pairs

# ---------- 3) achievable coverage versus budget on the held-out period (Figure 6) ----------
curves = []
for a in [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20]:
    for name, mt, mr in [('chart', chart(a, Xte), chart(a, Xtr)), ('score', score(a, pred_te), score(a, pred_tr))]:
        e = evaluate(mt, mr); curves.append({'budget_train': a, 'instrument': name, **{k: v for k, v in e.items() if not k.endswith('_cp')}})
C = pd.DataFrame(curves); C.to_csv(out('coverage_vs_budget_test.csv'), index=False)
print(C.pivot(index='budget_train', columns='instrument', values='T0').round(3))

# ---------- 4) separation map on the held-out period (Table 6) ----------
def edges(v_train, bins):              # equal-width bins fixed on the training-period range
    return np.linspace(v_train.min(), v_train.max(), bins + 1)
def hist(V, es):
    if V.ndim == 1:
        return np.histogram(np.clip(V, es[0], es[-1]), es)[0] / len(V)
    W = np.column_stack([np.clip(V[:, k], es[k][0], es[k][-1]) for k in range(V.shape[1])])
    return np.histogramdd(W, es)[0] / len(V)
def tv(a, b, es): return 0.5 * np.abs(hist(a, es) - hist(b, es)).sum()
def ksplus(vt, v0):                    # one-sided KS distance, exact on the pooled sample
    c = np.unique(np.concatenate([vt, v0]))
    Ft = 1 - np.searchsorted(np.sort(vt), c, side='left') / len(vt); F0 = 1 - np.searchsorted(np.sort(v0), c, side='left') / len(v0)
    return float(max(0.0, np.max(Ft - F0)))
r0vars = list(rules[0]['rule'].keys())
inst = {'chart': (Xtr['PARA28'].values, Xte['PARA28'].values, 'chart1', [10, 20, 40]),
        'rule_T0': (Xtr[r0vars].values, Xte[r0vars].values, 'rule_T0', [5, 10, 20]),
        'score': (pred_tr, pred_te, 'score3', [10, 20, 40])}
sep = []
for name, (Vtr, Vte, key, bin_list) in inst.items():
    alpha = single[key]['test_fpr']
    for t in range(3):
        T = A_te[lab_te == t]; vt = Vte[T]; v0 = Vte[N_te]; row = {'instrument': name, 'type': t, 'alpha_test': alpha,
                                                                    'alpha_train': single[key]['train_fpr'], 'observed': single[key][f'T{t}']}
        for b in bin_list:
            es = edges(Vtr, b) if Vtr.ndim == 1 else [edges(Vtr[:, k], b) for k in range(Vtr.shape[1])]
            row[f'TV_{b}'] = float(tv(vt, v0, es))
        b = bin_list[1]; es = edges(Vtr, b) if Vtr.ndim == 1 else [edges(Vtr[:, k], b) for k in range(Vtr.shape[1])]
        bs = [tv(vt[rs.choice(len(vt), len(vt))], v0[rs.choice(len(v0), len(v0))], es) for _ in range(300)]
        row.update({'TV': row[f'TV_{b}'], 'TV_lo': float(np.percentile(bs, 2.5)), 'TV_hi': float(np.percentile(bs, 97.5)),
                    'alpha_plus_TV': alpha + row[f'TV_{b}']})
        if Vte.ndim == 1:
            row['KSplus'] = ksplus(vt, v0); row['alpha_plus_KSplus'] = alpha + row['KSplus']
        sep.append(row)
S = pd.DataFrame(sep); S.to_csv(out('separation_map_test.csv'), index=False); print(S.round(3).to_string(index=False))
json.dump(OUT, open(out('part2.json'), 'w'), indent=1, default=float); print('saved', out('part2.json'))
