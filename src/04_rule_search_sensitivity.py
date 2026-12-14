#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 4 - sensitivity of the matched-budget comparison to the rule-search constraints (Section 5.7).

Sweeps the alarm cap (3, 5, 8%) and the precision floor (1, 2, 3 x the training base rate), re-derives the
rules on the training period with the same search as step 2, and compares every union of chart and rules
(and of these with the score) with the score channel given the same number of training false alarms.
For each setting it reports how many unions have a positive observed difference in held-out worst-type
recall and how many have a paired bootstrap 95% interval lying above zero (worst-type or aggregate recall).
Requires the outputs of step 1.
"""
import itertools, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from common import out, load, budget_threshold, cap_threshold, search_rule, apply_rule, N_DRIVERS

rs = np.random.RandomState(3)
X, y, yv, feat, n, cut = load()
Xtr, Xte = X.iloc[:cut], X.iloc[cut:]; ytr, yte = y[:cut], y[cut:]
SV_tr = np.load(out('SV_tr.npy')); lab_tr = np.load(out('lab_tr.npy')); lab_te = np.load(out('lab_te.npy'))
pred_tr = np.load(out('pred_tr_oof.npy')); pred_te = np.load(out('pred_te.npy'))
A_tr = np.where(ytr == 1)[0]; A_te = np.where(yte == 1)[0]; N_tr = ytr == 0
prof = pd.DataFrame(SV_tr, columns=feat).groupby(lab_tr).mean()
drivers = {t: list(prof.loc[t].abs().sort_values(ascending=False).head(N_DRIVERS).index) for t in range(3)}
v28 = Xtr['PARA28'].values[N_tr]; s_tr = pred_tr[N_tr]

def worst(m, l): return min(m[l == c].mean() for c in range(3))
def paired(mA, mB, B=300):
    w0 = worst(mA[A_te], lab_te) - worst(mB[A_te], lab_te); a0 = mA[A_te].mean() - mB[A_te].mean(); dw, da = [], []
    for _ in range(B):
        idx = rs.choice(len(A_te), len(A_te)); l = lab_te[idx]; a = mA[A_te[idx]]; b = mB[A_te[idx]]
        dw.append(worst(a, l) - worst(b, l)); da.append(a.mean() - b.mean())
    return w0, a0, np.percentile(dw, 2.5), np.percentile(da, 2.5)

rows = []
for amax in [0.03, 0.05, 0.08]:
    for pmul in [1, 2, 3]:
        rules = {}
        for t in range(3):
            isT = np.zeros(cut, bool); isT[A_tr[lab_tr == t]] = True
            rules[t] = search_rule(Xtr, ytr, isT, drivers[t], alarm_max=amax, prec_min=pmul * ytr.mean())
        LIBtr = {'chart': Xtr['PARA28'].values > budget_threshold(v28, 0.01), 'score': pred_tr > budget_threshold(s_tr, 0.03)}
        LIBte = {'chart': Xte['PARA28'].values > budget_threshold(v28, 0.01), 'score': pred_te > budget_threshold(s_tr, 0.03)}
        for t in range(3):
            if rules[t] is not None:
                LIBtr[f'r{t}'] = apply_rule(rules[t]['rule'], Xtr); LIBte[f'r{t}'] = apply_rule(rules[t]['rule'], Xte)
        n_un = pos = up_w = up_a = 0; obs = []
        for r_ in range(1, len(LIBtr) + 1):
            for keys in itertools.combinations(LIBtr.keys(), r_):
                if keys == ('score',): continue
                mtr = np.zeros(cut, bool); mte = np.zeros(n - cut, bool)
                for k in keys: mtr |= LIBtr[k]; mte |= LIBte[k]
                ms = pred_te > cap_threshold(s_tr, int(mtr[N_tr].sum()))
                w0, a0, wlo, alo = paired(mte, ms)
                n_un += 1; obs.append(w0); pos += w0 > 0; up_w += wlo > 0; up_a += alo > 0
        rows.append({'alarm_cap': amax, 'precision_floor': f'{pmul}x', 'rules_found': sum(r is not None for r in rules.values()),
                     'unions': n_un, 'positive_observed_d_worst': pos, 'interval_above_zero_worst': up_w,
                     'interval_above_zero_all': up_a, 'max_observed_d_worst': round(max(obs), 3),
                     'type0_rule': str({f: (s, round(th, 4)) for f, (s, th) in rules[0]['rule'].items()} if rules[0] else None)})
R = pd.DataFrame(rows); R.to_csv(out('rule_sensitivity.csv'), index=False)
print(R.drop(columns=['type0_rule']).to_string(index=False)); print(R[['alarm_cap', 'precision_floor', 'type0_rule']].to_string(index=False))
