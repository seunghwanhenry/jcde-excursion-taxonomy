#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 2 - train-calibrated monitoring instruments, matched-budget design enumeration, separation map.

Reproduces Tables 5-7 (single instruments, separation map, design enumeration) and the data of Figure 6.
Every rule, threshold and calibration is fixed on the training period; the held-out period is used
only for evaluation. Requires the outputs of 01_explain_and_cluster.py.
"""
import json, itertools, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.cluster import KMeans
from common import out, load, RNG

rs = np.random.RandomState(1)
X, y, yv, feat, n, cut = load()
Xtr, Xte = X.iloc[:cut], X.iloc[cut:]; ytr, yte = y[:cut], y[cut:]
SV_tr = np.load(out('SV_tr.npy')); lab_tr = np.load(out('lab_tr.npy')); lab_te = np.load(out('lab_te.npy'))
pred_tr = np.load(out('pred_tr_oof.npy')); pred_te = np.load(out('pred_te.npy'))
A_tr = np.where(ytr == 1)[0]; A_te = np.where(yte == 1)[0]
OUT = {}

# ---------- 0) k = 2 versus k = 3 correspondence (Section 5.1) ----------
lab2 = KMeans(2, n_init=20, random_state=RNG).fit_predict(SV_tr)
ct = pd.crosstab(lab2, lab_tr); OUT['k2_vs_k3_crosstab'] = ct.values.tolist(); print('k = 2 versus k = 3:\n', ct)

# ---------- 1) instruments derived on the training period ----------
N_tr = ytr == 0
def q_thr(v, q): return float(np.quantile(v[N_tr], q))
def chart(a, data):                                        # upper-tail chart on PARA28 at training alarm rate a
    return data['PARA28'].values >= q_thr(Xtr['PARA28'].values, 1 - a)

prof = pd.DataFrame(SV_tr, columns=feat).groupby(lab_tr).mean()
GRID = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60]
ALARM_MAX, PREC_MIN, MIN_ALARMS = 0.05, 0.0134, 50       # 0.0134 = 2 x training excursion base rate

def search_rule(t, drivers, alarm_max=ALARM_MAX, prec_min=PREC_MIN):
    """Exhaustive 1-2 variable threshold conjunctions over the type's leading drivers (Section 3.4)."""
    isT = np.zeros(cut, bool); isT[A_tr[lab_tr == t]] = True; best = None; cand = []
    for f1 in drivers:
        sgn1 = 1 if prof.loc[t, f1] > 0 and Xtr[f1].values[isT].mean() > Xtr[f1].values[N_tr].mean() else -1
        for q1 in GRID:
            thr1 = q_thr(Xtr[f1].values, 1 - q1) if sgn1 > 0 else q_thr(Xtr[f1].values, q1)
            m1 = (Xtr[f1].values >= thr1) if sgn1 > 0 else (Xtr[f1].values <= thr1)
            cand.append(({f1: (sgn1, thr1)}, m1))
            for f2 in drivers:
                if f2 <= f1: continue
                sgn2 = 1 if Xtr[f2].values[isT].mean() > Xtr[f2].values[N_tr].mean() else -1
                for q2 in GRID:
                    thr2 = q_thr(Xtr[f2].values, 1 - q2) if sgn2 > 0 else q_thr(Xtr[f2].values, q2)
                    m2 = (Xtr[f2].values >= thr2) if sgn2 > 0 else (Xtr[f2].values <= thr2)
                    cand.append(({f1: (sgn1, thr1), f2: (sgn2, thr2)}, m1 & m2))
    for rule, m in cand:
        a = m[N_tr].mean(); prec = ytr[m].mean() if m.sum() else 0; rec = m[isT].mean() if isT.sum() else 0
        if a > alarm_max or prec < prec_min or m.sum() < MIN_ALARMS: continue
        key = (rec, -m.sum())                              # maximize target-type recall; ties -> fewer alarms
        if best is None or key > best[0]: best = (key, rule, float(a), float(prec), float(rec))
    return best

drivers = {t: list(prof.loc[t].abs().sort_values(ascending=False).head(5).index) for t in range(3)}
OUT['type_drivers_train'] = drivers; print('drivers:', drivers)
rules = {}
for t in range(3):
    b = search_rule(t, drivers[t]); rules[t] = b
    print(f'rule for Type {t}:', b[1], f'alarm={b[2]:.4f} precision={b[3]:.3f} training recall={b[4]:.3f}')

def apply_rule(rule, data):
    m = np.ones(len(data), bool)
    for f, (sg, thr) in rule.items(): m &= (data[f].values >= thr) if sg > 0 else (data[f].values <= thr)
    return m
OUT['rules'] = {f'T{t}': {'rule': {f: [int(s), round(th, 4)] for f, (s, th) in rules[t][1].items()},
                          'train_alarm_rate': rules[t][2], 'train_precision': rules[t][3], 'train_type_recall': rules[t][4]}
                for t in range(3)}
def score(a, pred, _unused=None):                          # score channel calibrated on training normal production
    return pred >= float(np.quantile(pred_tr[N_tr], 1 - a))

# ---------- 2) instrument library, evaluated on the held-out period (Table 5) ----------
LIB = {'chart1': lambda D, p: chart(0.01, D), 'rule_T2': lambda D, p: apply_rule(rules[2][1], D),
       'rule_T1': lambda D, p: apply_rule(rules[1][1], D), 'rule_T0': lambda D, p: apply_rule(rules[0][1], D),
       'score3': lambda D, p: score(0.03, p)}
def evaluate(mask_te):
    am = mask_te[A_te]
    row = {'test_alarm_rate': float(mask_te.mean()), 'precision': float(yte[mask_te].mean()) if mask_te.sum() else 0.0,
           'recall_all': float(am.mean())}
    for c in range(3): row[f'T{c}'] = float(am[lab_te == c].mean())
    row['worst'] = min(row[f'T{c}'] for c in range(3))
    return row
def boot_ci(mask_te, B=500):
    vals = {f'T{c}': [] for c in range(3)}; vals['worst'] = []; vals['all'] = []
    for _ in range(B):
        idx = rs.choice(len(A_te), len(A_te)); am = mask_te[A_te[idx]]; l = lab_te[idx]
        r = [am[l == c].mean() if (l == c).sum() else np.nan for c in range(3)]
        for c in range(3): vals[f'T{c}'].append(r[c])
        vals['worst'].append(np.nanmin(r)); vals['all'].append(am.mean())
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in vals.items()}
masks_te = {k: f(Xte, pred_te) for k, f in LIB.items()}; masks_tr = {k: f(Xtr, pred_tr) for k, f in LIB.items()}
single = {k: evaluate(m) for k, m in masks_te.items()}; print(pd.DataFrame(single).T.round(3))
OUT['single_instruments_test'] = single

# ---------- 3) design enumeration with exact unions and the matched-budget baseline (Table 7) ----------
def union(keys, masks):
    m = np.zeros(len(next(iter(masks.values()))), bool)
    for k in keys: m |= masks[k]
    return m
designs = []
for r in range(1, len(LIB) + 1):
    for keys in itertools.combinations(LIB.keys(), r):
        mtr = union(keys, masks_tr); mte = union(keys, masks_te)
        a_tr = float(mtr[N_tr].mean())
        amtr = mtr[A_tr]; tr_worst = min(amtr[lab_tr == c].mean() for c in range(3)); tr_all = amtr.mean()
        sm_te = score(a_tr, pred_te)                       # same training alarm rate, spent on the score channel
        ev = evaluate(mte); evm = evaluate(sm_te)
        designs.append({'design': '+'.join(keys), 'train_alarm_rate': a_tr, 'train_worst': float(tr_worst), 'train_all': float(tr_all),
                        **{('test_' + k if not k.startswith('test_') else k): v for k, v in ev.items()},
                        'matched_score_test_alarm': evm['test_alarm_rate'], 'matched_score_T0': evm['T0'],
                        'matched_score_worst': evm['worst'], 'matched_score_all': evm['recall_all'],
                        'delta_worst_vs_matched': ev['worst'] - evm['worst'], 'delta_all_vs_matched': ev['recall_all'] - evm['recall_all']})
D = pd.DataFrame(designs).sort_values('train_alarm_rate'); D.to_csv(out('design_enum_temporal.csv'), index=False)
print(D[['design', 'train_alarm_rate', 'train_worst', 'test_alarm_rate', 'test_worst', 'test_recall_all',
         'matched_score_worst', 'matched_score_all', 'delta_worst_vs_matched']].round(3).to_string(index=False))
sel = {}
for B in [0.01, 0.02, 0.03, 0.04, 0.06]:
    feas = D[D.train_alarm_rate <= B + 1e-9]
    if len(feas) == 0: continue
    best = feas.sort_values(['train_worst', 'train_all'], ascending=False).iloc[0]
    keys = best['design'].split('+'); mte = union(keys, masks_te); ci = boot_ci(mte)
    sm = score(best['train_alarm_rate'], pred_te); cim = boot_ci(sm)
    sel[f'B={B}'] = {'selected': best['design'], 'train_alarm': float(best['train_alarm_rate']), 'test': evaluate(mte), 'test_ci': ci,
                     'matched_score_test': evaluate(sm), 'matched_ci': cim}
OUT['selection_by_budget'] = sel
for k, v in sel.items():
    print(k, v['selected'], '| held-out worst', round(v['test']['worst'], 3), v['test_ci']['worst'],
          '| matched score worst', round(v['matched_score_test']['worst'], 3), v['matched_ci']['worst'])

# ---------- 4) achievable coverage versus budget on the held-out period (Figure 6) ----------
curves = []
for a in [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20]:
    for name, m in [('chart', chart(a, Xte)), ('score', score(a, pred_te))]:
        curves.append({'budget_train': a, 'instrument': name, **evaluate(m)})
C = pd.DataFrame(curves); C.to_csv(out('coverage_vs_budget_test.csv'), index=False)
print(C.pivot(index='budget_train', columns='instrument', values='T0').round(3))

# ---------- 5) separation map on the held-out period (Table 6) ----------
def tv(a, b, bins):
    if a.ndim == 1:
        e = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), bins + 1)
        p = np.histogram(a, e)[0] / len(a); q = np.histogram(b, e)[0] / len(b)
    else:
        es = [np.linspace(min(a[:, k].min(), b[:, k].min()), max(a[:, k].max(), b[:, k].max()), bins + 1) for k in range(a.shape[1])]
        p = np.histogramdd(a, es)[0] / len(a); q = np.histogramdd(b, es)[0] / len(b)
    return 0.5 * np.abs(p - q).sum()
N_te = yte == 0; sep = []
r0vars = list(rules[0][1].keys())
inst = {'chart (PARA28)': (Xte['PARA28'].values, 20, 0.01), f'rule_T0 ({",".join(r0vars)})': (Xte[r0vars].values, 10, rules[0][2]),
        'score': (pred_te, 20, 0.03)}
obs = {'chart (PARA28)': single['chart1'], f'rule_T0 ({",".join(r0vars)})': single['rule_T0'], 'score': single['score3']}
for name, (V, b, a) in inst.items():
    for t in range(3):
        T = A_te[lab_te == t]; vt = V[T]; v0 = V[N_te]; base = tv(vt, v0, b)
        bs = [tv(vt[rs.choice(len(T), len(T))], v0, b) for _ in range(300)]
        sep.append({'instrument': name, 'type': t, 'alpha': a, 'TV': float(base), 'TV_ci_lo': float(np.percentile(bs, 2.5)),
                    'TV_ci_hi': float(np.percentile(bs, 97.5)), 'bound': float(a + base), 'observed': obs[name][f'T{t}']})
S = pd.DataFrame(sep); S.to_csv(out('separation_map_test.csv'), index=False); print(S.round(3).to_string(index=False))
json.dump(OUT, open(out('part2.json'), 'w'), indent=1, default=float); print('saved', out('part2.json'))
