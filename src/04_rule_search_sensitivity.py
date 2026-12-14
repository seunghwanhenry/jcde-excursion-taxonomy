#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 4 - sensitivity of the matched-budget conclusion to the rule-search constraints (Section 5.7).

Sweeps the alarm cap (3, 5, 8%) and the precision floor (1, 2, 3 x the training base rate), re-derives the
rules on the training period, and counts unions of chart and rules whose held-out worst-type or aggregate
recall exceeds the matched-budget score channel (paired bootstrap 95% interval above zero).
Requires the outputs of step 1.
"""
import itertools, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from common import out, load

rs = np.random.RandomState(3)
X, y, yv, feat, n, cut = load()
Xtr, Xte = X.iloc[:cut], X.iloc[cut:]; ytr, yte = y[:cut], y[cut:]
SV_tr = np.load(out('SV_tr.npy')); lab_tr = np.load(out('lab_tr.npy')); lab_te = np.load(out('lab_te.npy'))
pred_tr = np.load(out('pred_tr_oof.npy')); pred_te = np.load(out('pred_te.npy'))
A_tr = np.where(ytr == 1)[0]; A_te = np.where(yte == 1)[0]; N_tr = ytr == 0
base_rate = ytr.mean()
prof = pd.DataFrame(SV_tr, columns=feat).groupby(lab_tr).mean()
drivers = {t: list(prof.loc[t].abs().sort_values(ascending=False).head(5).index) for t in range(3)}
GRID = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60]
def q_thr(v, q): return float(np.quantile(v[N_tr], q))

def search_rule(t, alarm_max, prec_min):
    isT = np.zeros(cut, bool); isT[A_tr[lab_tr == t]] = True; best = None
    for f1 in drivers[t]:
        sgn1 = 1 if Xtr[f1].values[isT].mean() > Xtr[f1].values[N_tr].mean() else -1
        for q1 in GRID:
            thr1 = q_thr(Xtr[f1].values, 1 - q1) if sgn1 > 0 else q_thr(Xtr[f1].values, q1)
            m1 = (Xtr[f1].values >= thr1) if sgn1 > 0 else (Xtr[f1].values <= thr1)
            cands = [({f1: (sgn1, thr1)}, m1)]
            for f2 in drivers[t]:
                if f2 <= f1: continue
                sgn2 = 1 if Xtr[f2].values[isT].mean() > Xtr[f2].values[N_tr].mean() else -1
                for q2 in GRID:
                    thr2 = q_thr(Xtr[f2].values, 1 - q2) if sgn2 > 0 else q_thr(Xtr[f2].values, q2)
                    m2 = (Xtr[f2].values >= thr2) if sgn2 > 0 else (Xtr[f2].values <= thr2)
                    cands.append(({f1: (sgn1, thr1), f2: (sgn2, thr2)}, m1 & m2))
            for rule, m in cands:
                a = m[N_tr].mean(); prec = ytr[m].mean() if m.sum() else 0; rec = m[isT].mean()
                if a > alarm_max or prec < prec_min or m.sum() < 50: continue
                key = (rec, -m.sum())
                if best is None or key > best[0]: best = (key, rule)
    return best[1] if best else None

def apply_rule(rule, data):
    m = np.ones(len(data), bool)
    for f, (sg, th) in rule.items(): m &= (data[f].values >= th) if sg > 0 else (data[f].values <= th)
    return m
def chart(a, D): return D['PARA28'].values >= q_thr(Xtr['PARA28'].values, 1 - a)
def score(a, p): return p >= float(np.quantile(pred_tr[N_tr], 1 - a))
def paired(mA, mB, B=300):
    dw, da = [], []
    for _ in range(B):
        idx = rs.choice(len(A_te), len(A_te)); l = lab_te[idx]; a = mA[A_te[idx]]; b = mB[A_te[idx]]
        ra = [a[l == c].mean() if (l == c).sum() else np.nan for c in range(3)]
        rb = [b[l == c].mean() if (l == c).sum() else np.nan for c in range(3)]
        dw.append(np.nanmin(ra) - np.nanmin(rb)); da.append(a.mean() - b.mean())
    return np.percentile(dw, [2.5, 97.5]), np.percentile(da, [2.5, 97.5]), np.mean(dw), np.mean(da)

rows = []
for amax in [0.03, 0.05, 0.08]:
    for pmul in [1, 2, 3]:
        rules = {t: search_rule(t, amax, pmul * base_rate) for t in range(3)}
        LIBtr = {'chart': chart(0.01, Xtr), 'score': score(0.03, pred_tr)}; LIBte = {'chart': chart(0.01, Xte), 'score': score(0.03, pred_te)}
        for t in range(3):
            if rules[t] is not None: LIBtr[f'r{t}'] = apply_rule(rules[t], Xtr); LIBte[f'r{t}'] = apply_rule(rules[t], Xte)
        wins_w = wins_a = 0; n_un = 0; gaps = []
        for r_ in range(1, len(LIBtr) + 1):
            for keys in itertools.combinations(LIBtr.keys(), r_):
                if keys == ('score',): continue
                mtr = np.zeros(cut, bool); mte = np.zeros(n - cut, bool)
                for k in keys: mtr |= LIBtr[k]; mte |= LIBte[k]
                ms = score(mtr[N_tr].mean(), pred_te)
                (wlo, _), (alo, _), dw, _ = paired(mte, ms)
                n_un += 1; gaps.append(dw); wins_w += wlo > 0; wins_a += alo > 0
        rows.append({'alarm_cap': amax, 'prec_floor': f'{pmul}x', 'rules_found': sum(r is not None for r in rules.values()),
                     'unions': n_un, 'unions_beating_matched_score_worst': wins_w, 'unions_beating_matched_score_all': wins_a,
                     'max_mean_delta_worst': round(max(gaps), 3), 'type0_rule': str(rules[0])})
R = pd.DataFrame(rows); R.to_csv(out('rule_sensitivity.csv'), index=False)
print(R.drop(columns=['type0_rule']).to_string(index=False))
